#include "freeane.h"
#include "scaling.h"
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include <dlfcn.h>
#include <sys/stat.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>
#include <stdexcept>

// Resolve private classes at runtime; do not link the private framework.
@protocol FreeANEPrivate
+ (unsigned)numANECores;
+ (id)modelWithMILText:(NSData *)text weights:(NSDictionary *)weights optionsPlist:(id)options;
+ (id)inMemoryModelWithDescriptor:(id)descriptor;
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
+ (id)requestWithInputs:(NSArray *)inputs inputIndices:(NSArray *)ii outputs:(NSArray *)outputs
          outputIndices:(NSArray *)oi procedureIndex:(NSNumber *)index;
- (NSString *)hexStringIdentifier;
- (NSDictionary *)modelAttributes;
- (BOOL)compileWithQoS:(unsigned)qos options:(NSDictionary *)opts error:(NSError **)error;
- (BOOL)loadWithQoS:(unsigned)qos options:(NSDictionary *)opts error:(NSError **)error;
- (BOOL)evaluateWithQoS:(unsigned)qos options:(NSDictionary *)opts request:(id)req error:(NSError **)error;
- (BOOL)unloadWithQoS:(unsigned)qos error:(NSError **)error;
@end

namespace {
// A narrow program dispatches faster, a wide one amortizes better per row.
constexpr int narrow_batch = 32, wide_batch = 128, wider_batch = 256, widest_batch = 512;

Class<FreeANEPrivate> api(NSString * name) { return (Class<FreeANEPrivate>)NSClassFromString(name); }

struct surface {
    IOSurfaceRef ref = nullptr;
    size_t stride = 0, width = 0, height = 0;
    ~surface() { if (ref) CFRelease(ref); }
    id bind(NSDictionary * desc, size_t rows, size_t cols) {
        height = rows;
        width = cols*2;
        stride = [desc[@"RowStride"] unsignedLongLongValue];
        size_t bytes = [desc[@"BatchStride"] unsignedLongLongValue];
        if (![desc[@"Type"] isEqual:@"Float16"] || [desc[@"Channels"] intValue] != 1 ||
            [desc[@"Height"] unsignedLongLongValue] != rows || [desc[@"Width"] unsignedLongLongValue] != cols ||
            stride < width || bytes > (256u<<20) || stride > bytes/rows) return nil;
        ref = IOSurfaceCreate((__bridge CFDictionaryRef)@{
            (__bridge id)kIOSurfaceWidth:@(bytes), (__bridge id)kIOSurfaceHeight:@1,
            (__bridge id)kIOSurfaceBytesPerElement:@1, (__bridge id)kIOSurfaceBytesPerRow:@(bytes),
            (__bridge id)kIOSurfaceAllocSize:@(bytes)});
        return ref ? [api(@"_ANEIOSurfaceObject") objectWithIOSurface:ref] : nil;
    }
    bool transfer(void * data, bool read, size_t rows) {
        IOSurfaceLockOptions flags = read ? kIOSurfaceLockReadOnly : (IOSurfaceLockOptions)0;
        if (IOSurfaceLock(ref, flags, nullptr)) return false;
        auto base = static_cast<char *>(IOSurfaceGetBaseAddress(ref));
        for (size_t i = 0; base && i < rows; ++i) {
            auto row = static_cast<char *>(data) + i*width;
            if (read) std::memcpy(row, base+i*stride, width);
            else std::memcpy(base+i*stride, row, width);
        }
        return !IOSurfaceUnlock(ref, flags, nullptr) && base;
    }
};

// Share a compiled MIL program per shape. Each plan binds its own weights.
struct program {
    id<FreeANEPrivate> model = nil;
    NSString * directory = nil;
    bool loaded = false;
    int cap = 0;
    surface lhs, result;
    id x = nil, y = nil, weights = nil;
    NSUInteger ix = 0, iw = 0;
    std::vector<__fp16> input, output;
    ~program() {
        @autoreleasepool {
            @try { if (loaded) [model unloadWithQoS:21 error:nullptr]; }
            @catch (NSException * ex) { NSLog(@"FreeANE unload: %@", ex); }
            if (directory) [[NSFileManager defaultManager] removeItemAtPath:directory error:nullptr];
        }
    }
    bool build(int n, int k, int rows) {
        cap = rows;
        input.resize(cap*k);
        output.resize(cap*n);
        NSString * mil = [NSString stringWithFormat:
            @"program(1.3) {\n func main<ios18>(tensor<fp16,[1,1,%d,%d]> lhs, tensor<fp16,[1,1,%d,%d]> rhs) {\n"
             " bool tx = const()[name=string(\"tx\"), val=bool(false)];\n"
             " bool ty = const()[name=string(\"ty\"), val=bool(true)];\n"
             " tensor<fp16,[1,1,%d,%d]> product = matmul(x=lhs,y=rhs,transpose_x=tx,transpose_y=ty)"
             "[name=string(\"product\")];\n } -> (product);\n}\n", cap,k,n,k,cap,n];
        NSData * text = [mil dataUsingEncoding:NSUTF8StringEncoding];
        id desc = [api(@"_ANEInMemoryModelDescriptor") modelWithMILText:text weights:@{} optionsPlist:nil];
        if (!desc) return false;
        model = [api(@"_ANEInMemoryModel") inMemoryModelWithDescriptor:desc];
        NSString * key = [model hexStringIdentifier];
        if (key.length < 32 || key.length > 240 || [key rangeOfCharacterFromSet:
            [[NSCharacterSet characterSetWithCharactersInString:@"0123456789abcdefABCDEF_"] invertedSet]].location != NSNotFound) return false;
        NSString * path = [NSTemporaryDirectory() stringByAppendingPathComponent:key];
        if (mkdir(path.fileSystemRepresentation, 0700)) { std::perror("FreeANE staging"); return false; }
        directory = path;
        NSError * error = nil;
        if (![text writeToFile:[path stringByAppendingPathComponent:@"model.mil"] atomically:YES] ||
            ![model compileWithQoS:21 options:@{} error:&error] || ![model loadWithQoS:21 options:@{} error:&error]) {
            NSLog(@"FreeANE compile/load: %@", error);
            return false;
        }
        loaded = true;
        NSDictionary * attrs = [model modelAttributes];
        NSDictionary * net = [attrs[@"NetworkStatusList"] firstObject];
        NSArray * symbols = attrs[@"ANEFModelDescription"][@"kANEFModelInputSymbolsArrayKey"];
        NSArray * outputs = net[@"LiveOutputList"];
        if (symbols.count != 2 || outputs.count != 1) return false;
        for (NSDictionary * port in net[@"LiveInputList"]) {
            NSUInteger index = [symbols indexOfObject:port[@"Symbol"]];
            if ([port[@"Name"] isEqual:@"lhs"] && !x) { ix = index; x = lhs.bind(port, cap, k); }
            else if ([port[@"Name"] isEqual:@"rhs"] && !weights) { iw = index; weights = port; }
            else return false;
        }
        y = result.bind(outputs[0], cap, n);
        return x && weights && y && ix < 2 && iw < 2 && ix != iw;
    }
};

// One plan's weight surface and request on a shared program.
struct binding {
    std::shared_ptr<program> owner;
    surface rhs;
    id request = nil;
    bool build(const std::shared_ptr<program> & model, int n, int k) {
        owner = model;
        id w = rhs.bind(owner->weights, size_t(n), size_t(k));
        if (!w) return false;
        request = [api(@"_ANERequest") requestWithInputs:@[owner->x,w] inputIndices:@[@(owner->ix),@(owner->iw)]
                    outputs:@[owner->y] outputIndices:@[@0] procedureIndex:@0];
        return request != nil;
    }
};
}

// A whole FFN block: y = down(silu(gate(x)) * up(x)).
struct ffn_program {
    id model = nil, request = nil;
    NSString * directory = nil;
    bool loaded = false;
    int n = 0, k = 0, dn = 0;
    surface x, wg, wu, wd, s, y;
    std::vector<__fp16> input, output, inverse;
    ~ffn_program() {
        @autoreleasepool {
            @try { if (loaded) [model unloadWithQoS:21 error:nullptr]; }
            @catch (NSException * ex) { NSLog(@"FreeANE unload: %@", ex); }
            if (directory) [[NSFileManager defaultManager] removeItemAtPath:directory error:nullptr];
        }
    }
    bool build(int cols, int inner, int out_cols) {
        n = cols; k = inner; dn = out_cols;
        input.resize(narrow_batch*k);
        output.resize(narrow_batch*dn);
        inverse.resize(narrow_batch);
        NSString * mil = [NSString stringWithFormat:
            @"program(1.3) {\n"
             " func main<ios18>(tensor<fp16,[1,1,%d,%d]> x, tensor<fp16,[1,1,%d,%d]> wg, tensor<fp16,[1,1,%d,%d]> wu, tensor<fp16,[1,1,%d,%d]> wd, tensor<fp16,[1,1,%d,1]> s) {\n"
             " bool tx = const()[name=string(\"tx\"), val=bool(false)];\n"
             " bool ty = const()[name=string(\"ty\"), val=bool(true)];\n"
             " tensor<fp16,[1,1,%d,%d]> g = matmul(x=x,y=wg,transpose_x=tx,transpose_y=ty)[name=string(\"g\")];\n"
             " tensor<fp16,[1,1,%d,%d]> u = matmul(x=x,y=wu,transpose_x=tx,transpose_y=ty)[name=string(\"u\")];\n"
             " tensor<fp16,[1,1,%d,%d]> g2 = mul(x=g,y=s)[name=string(\"g2\")];\n"
             " tensor<fp16,[1,1,%d,%d]> u2 = mul(x=u,y=s)[name=string(\"u2\")];\n"
             " tensor<fp16,[1,1,%d,%d]> sg = sigmoid(x=g2)[name=string(\"sg\")];\n"
             " tensor<fp16,[1,1,%d,%d]> a = mul(x=g2,y=sg)[name=string(\"a\")];\n"
             " tensor<fp16,[1,1,%d,%d]> b = mul(x=a,y=u2)[name=string(\"b\")];\n"
             " tensor<fp16,[1,1,%d,%d]> out = matmul(x=b,y=wd,transpose_x=tx,transpose_y=ty)[name=string(\"out\")];\n"
             " } -> (out);\n}\n",
            narrow_batch,k, n,k, n,k, dn,n, narrow_batch,
            narrow_batch,n, narrow_batch,n, narrow_batch,n, narrow_batch,n, narrow_batch,n,
            narrow_batch,n, narrow_batch,n, narrow_batch,dn];
        NSData * text = [mil dataUsingEncoding:NSUTF8StringEncoding];
        id desc = [api(@"_ANEInMemoryModelDescriptor") modelWithMILText:text weights:@{} optionsPlist:nil];
        if (!desc) return false;
        model = [api(@"_ANEInMemoryModel") inMemoryModelWithDescriptor:desc];
        NSString * key = [model hexStringIdentifier];
        if (key.length < 32 || key.length > 240 || [key rangeOfCharacterFromSet:
            [[NSCharacterSet characterSetWithCharactersInString:@"0123456789abcdefABCDEF_"] invertedSet]].location != NSNotFound) return false;
        NSString * path = [NSTemporaryDirectory() stringByAppendingPathComponent:key];
        if (mkdir(path.fileSystemRepresentation, 0700)) { std::perror("FreeANE staging"); return false; }
        directory = path;
        NSError * error = nil;
        if (![text writeToFile:[path stringByAppendingPathComponent:@"model.mil"] atomically:YES] ||
            ![model compileWithQoS:21 options:@{} error:&error] || ![model loadWithQoS:21 options:@{} error:&error]) {
            NSLog(@"FreeANE compile/load: %@", error);
            return false;
        }
        loaded = true;
        NSDictionary * attrs = [model modelAttributes];
        NSDictionary * net = [attrs[@"NetworkStatusList"] firstObject];
        NSArray * symbols = attrs[@"ANEFModelDescription"][@"kANEFModelInputSymbolsArrayKey"];
        NSArray * outputs = net[@"LiveOutputList"];
        if (symbols.count != 5 || outputs.count != 1) return false;
        NSMutableArray * objects = [NSMutableArray array];
        NSMutableArray * indices = [NSMutableArray array];
        for (NSDictionary * port in net[@"LiveInputList"]) {
            NSString * name = port[@"Name"];
            surface * target = [name isEqual:@"x"] ? &x : [name isEqual:@"wg"] ? &wg :
                               [name isEqual:@"wu"] ? &wu : [name isEqual:@"wd"] ? &wd :
                               [name isEqual:@"s"] ? &s : nullptr;
            if (!target) return false;
            const size_t r = target == &x || target == &s ? narrow_batch : target == &wd ? size_t(dn) : size_t(n);
            const size_t c = target == &wd ? size_t(n) : target == &s ? 1 : size_t(k);
            id obj = target->bind(port, r, c);
            if (!obj) return false;
            [objects addObject:obj];
            [indices addObject:@([symbols indexOfObject:port[@"Symbol"]])];
        }
        id out = y.bind(outputs[0], narrow_batch, dn);
        if (!out) return false;
        request = [api(@"_ANERequest") requestWithInputs:objects inputIndices:indices
                    outputs:@[out] outputIndices:@[@0] procedureIndex:@0];
        return request != nil;
    }
};

struct freeane_device {
    std::mutex mutex;
    uint64_t submissions = 0;
    std::map<std::tuple<int,int,int>, std::weak_ptr<program>> programs;
};

struct freeane_weight {
    freeane_device * device;
    int n, k;
    float limit;
    std::vector<uint16_t> data;
    std::shared_ptr<binding> op;
    mutable std::shared_ptr<binding> wide, wider, widest;
    std::shared_ptr<ffn_program> ffn;
};

freeane_device * freeane_open() {
    @autoreleasepool {
        static void * framework = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        @try {
            if (!framework || ![api(@"_ANEDeviceInfo") numANECores] ||
                ![NSClassFromString(@"_ANERequest") respondsToSelector:@selector(requestWithInputs:inputIndices:outputs:outputIndices:procedureIndex:)] ||
                ![NSClassFromString(@"_ANEInMemoryModel") instancesRespondToSelector:@selector(evaluateWithQoS:options:request:error:)]) return nullptr;
            return new (std::nothrow) freeane_device;
        } @catch (NSException * ex) { NSLog(@"FreeANE probe: %@", ex); return nullptr; }
    }
}

void freeane_close(freeane_device * d) { delete d; }

uint64_t freeane_submissions(freeane_device * d) {
    if (!d) return 0;
    std::lock_guard<std::mutex> lock(d->mutex);
    return d->submissions;
}

int freeane_supported(int n, int k) {
    // One IOSurface holds each operand; 256 MiB is the transfer limit.
    return n > 0 && k > 0 && int64_t(n)*k <= (1<<27);
}

// Build or reuse the compiled program for a shape and bind one plan to it.
static std::shared_ptr<binding> bind_plan(freeane_device * d, const uint16_t * weights, int n, int k, int cap) {
    auto & slot = d->programs[{n,k,cap}];
    auto model = slot.lock();
    if (!model) {
        model = std::make_shared<program>();
        @autoreleasepool {
            @try { if (!model->build(n,k,cap)) model = nullptr; }
            @catch (NSException * ex) { NSLog(@"FreeANE build %d rows: %@", cap, ex); model = nullptr; }
        }
        if (model) slot = model;
    }
    if (!model) return nullptr;
    auto op = std::make_shared<binding>();
    @autoreleasepool {
        @try {
            if (!op->build(model, n, k) ||
                !op->rhs.transfer(const_cast<uint16_t *>(weights), false, size_t(n))) op = nullptr;
        } @catch (NSException * ex) { NSLog(@"FreeANE bind %d rows: %@", cap, ex); op = nullptr; }
    }
    return op;
}

freeane_weight * freeane_prepare(freeane_device * d, int n, int k, const uint16_t * w) try {
    if (!d || !w || !freeane_supported(n, k)) return nullptr;
    float bound = 1;
    for (int i = 0; i < n; ++i) {
        float sum = 0;
        for (int j = 0; j < k; ++j) {
            __fp16 v;
            std::memcpy(&v, w+i*k+j, 2);
            sum += std::fabs(float(v));
        }
        if (!std::isfinite(sum)) return nullptr;
        bound = std::max(bound, sum);
    }
    std::lock_guard<std::mutex> lock(d->mutex);
    auto op = bind_plan(d, w, n, k, narrow_batch);
    if (!op) return nullptr;
    return new freeane_weight{d, n, k, 32736.f/bound, {w, w+n*k}, op};
} catch (const std::exception & e) {
    std::fprintf(stderr, "FreeANE: prepare %dx%d: %s\n", n, k, e.what());
    return nullptr;
}

static float weight_bound(const uint16_t * w, int rows, int cols) {
    float bound = 0;
    for (int i = 0; i < rows; ++i) {
        float sum = 0;
        for (int j = 0; j < cols; ++j) {
            __fp16 v;
            std::memcpy(&v, w+i*cols+j, 2);
            sum += std::fabs(float(v));
        }
        if (!std::isfinite(sum)) return -1;
        bound = std::max(bound, sum);
    }
    return std::max(bound, 1.f);
}

freeane_weight * freeane_prepare_ffn(freeane_device * d, int n, int k, const uint16_t * gate,
    const uint16_t * up, int down_n, const uint16_t * down) try {
    if (!d || !gate || !up || !down || !freeane_supported(n, k) || !freeane_supported(down_n, n)) return nullptr;
    const float bg = weight_bound(gate, n, k), bu = weight_bound(up, n, k), bd = weight_bound(down, down_n, n);
    if (bg < 0 || bu < 0 || bd < 0) return nullptr;
    // Keep both projections, their product and the down projection in fp16 range.
    float limit = std::min(32736.f/bg, 32736.f/bu);
    limit = std::min(limit, std::sqrt(32736.f/(bg*bu)));
    limit = std::min(limit, std::sqrt(32736.f/(bd*bg*bu)));
    if (!(limit > 0)) return nullptr;
    std::lock_guard<std::mutex> lock(d->mutex);
    auto chain = std::make_shared<ffn_program>();
    @autoreleasepool {
        @try { if (!chain->build(n, k, down_n)) return nullptr; }
        @catch (NSException * ex) { NSLog(@"FreeANE ffn: %@", ex); return nullptr; }
    }
    if (!chain->wg.transfer(const_cast<uint16_t *>(gate), false, size_t(n)) ||
        !chain->wu.transfer(const_cast<uint16_t *>(up), false, size_t(n)) ||
        !chain->wd.transfer(const_cast<uint16_t *>(down), false, size_t(down_n))) return nullptr;
    return new freeane_weight{d, down_n, k, limit, {}, nullptr, nullptr, nullptr, nullptr, chain};
} catch (const std::exception & e) {
    std::fprintf(stderr, "FreeANE: ffn %dx%d: %s\n", down_n, k, e.what());
    return nullptr;
}

void freeane_weight_free(freeane_weight * p) {
    if (!p) return;
    std::lock_guard<std::mutex> lock(p->device->mutex);
    delete p;
}

// Reverse the row scale and reject non-finite results. The common path (a
// representable inverse) runs eight lanes at a time.
static bool undo_row(const __fp16 * src, float * dst, int n, const row_scale & s) {
#if defined(__aarch64__)
    if (s.inv) {
        const float32x4_t inv = vdupq_n_f32(s.inv);
        const uint32x4_t magnitude = vdupq_n_u32(0x7fffffffu), infinity = vdupq_n_u32(0x7f800000u);
        uint32x4_t bad = vdupq_n_u32(0);
        int j = 0;
        for (; j + 8 <= n; j += 8) {
            const float32x4_t v0 = vmulq_f32(vcvt_f32_f16(vld1_f16(reinterpret_cast<const float16_t *>(src + j))), inv);
            const float32x4_t v1 = vmulq_f32(vcvt_f32_f16(vld1_f16(reinterpret_cast<const float16_t *>(src + j + 4))), inv);
            vst1q_f32(dst + j, v0);
            vst1q_f32(dst + j + 4, v1);
            bad = vorrq_u32(bad, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(v0), magnitude), infinity));
            bad = vorrq_u32(bad, vcgeq_u32(vandq_u32(vreinterpretq_u32_f32(v1), magnitude), infinity));
        }
        uint32_t lanes[4];
        vst1q_u32(lanes, bad);
        if (lanes[0] | lanes[1] | lanes[2] | lanes[3]) return false;
        for (; j < n; ++j) {
            dst[j] = float(src[j]) * s.inv;
            if (!std::isfinite(dst[j])) return false;
        }
        return true;
    }
#endif
    for (int j = 0; j < n; ++j) {
        dst[j] = s.undo(float(src[j]));
        if (!std::isfinite(dst[j])) return false;
    }
    return true;
}

template<class Input>
static int run(const freeane_weight * p, int m, const Input * x, float * y) try {
    if (!p || !x || !y || m < 1) return 0;
    std::lock_guard<std::mutex> lock(p->device->mutex);
    constexpr int caps[] = {narrow_batch, wide_batch, wider_batch, widest_batch};
    int tier = 0;
    while (tier < 3 && caps[tier] < m) ++tier;
    if (p->n > 16384) tier = std::min(tier, 1); // very wide matrices gain less from large row tiers
    std::shared_ptr<binding> holder;
    for (; tier >= 0; --tier) {
        if (tier == 0) { holder = p->op; break; }
        std::shared_ptr<binding> & slot = tier == 1 ? p->wide : tier == 2 ? p->wider : p->widest;
        if (!slot) slot = bind_plan(p->device, p->data.data(), p->n, p->k, caps[tier]);
        if (slot) { holder = slot; break; }
    }
    auto & op = *holder;
    auto & shape = *op.owner;
    while (m) {
        int rows = std::min(m, shape.cap);
        row_scale scale[widest_batch];
        for (int i = 0; i < rows; ++i) {
            if (!scale_row(x+i*p->k, p->k, p->limit, shape.input.data()+i*p->k, scale[i])) return 0;
        }
        if (!shape.lhs.transfer(shape.input.data(), false, size_t(rows))) return 0;
        @autoreleasepool {
            NSError * error = nil;
            @try {
                if (![shape.model evaluateWithQoS:21 options:@{} request:op.request error:&error]) {
                    NSLog(@"FreeANE evaluate: %@", error);
                    return 0;
                }
            } @catch (NSException * ex) { NSLog(@"FreeANE evaluate: %@", ex); return 0; }
        }
        ++p->device->submissions;
        if (!shape.result.transfer(shape.output.data(), true, size_t(rows))) return 0;
        for (int i = 0; i < rows; ++i) {
            if (!undo_row(shape.output.data() + i*p->n, y + i*p->n, p->n, scale[i])) return 0;
        }
        m -= rows;
        x += rows*p->k;
        y += rows*p->n;
    }
    return 1;
} catch (const std::exception & e) {
    std::fprintf(stderr, "FreeANE: evaluate: %s\n", e.what());
    return 0;
}

int freeane_run(const freeane_weight * p, int m, const float * x, float * y) {
    return run(p, m, x, y);
}

int freeane_run_fp16(const freeane_weight * p, int m, const uint16_t * x, float * y) {
    return run(p, m, x, y);
}

int freeane_run_ffn(const freeane_weight * p, int m, const float * x, float * y) try {
    if (!p || !p->ffn || !x || !y || m < 1) return 0;
    std::lock_guard<std::mutex> lock(p->device->mutex);
    auto & op = *p->ffn;
    while (m) {
        int rows = std::min(m, narrow_batch);
        row_scale scale[narrow_batch];
        for (int i = 0; i < rows; ++i) {
            if (!scale_row(x+i*p->k, p->k, p->limit, op.input.data()+i*p->k, scale[i]) || !scale[i].inv) return 0;
            op.inverse[i] = __fp16(scale[i].inv);
            if (!std::isnormal(float(op.inverse[i])) || float(op.inverse[i]) < 0x1p-14f) return 0;
        }
        if (!op.x.transfer(op.input.data(), false, size_t(rows)) ||
            !op.s.transfer(op.inverse.data(), false, size_t(rows))) return 0;
        @autoreleasepool {
            NSError * error = nil;
            @try {
                if (![op.model evaluateWithQoS:21 options:@{} request:op.request error:&error]) {
                    NSLog(@"FreeANE evaluate: %@", error);
                    return 0;
                }
            } @catch (NSException * ex) { NSLog(@"FreeANE evaluate: %@", ex); return 0; }
        }
        ++p->device->submissions;
        if (!op.y.transfer(op.output.data(), true, size_t(rows))) return 0;
        for (int i = 0; i < rows*op.dn; ++i) {
            y[i] = float(op.output[i]);
            if (!std::isfinite(y[i])) return 0;
        }
        m -= rows;
        x += rows*p->k;
        y += rows*op.dn;
    }
    return 1;
} catch (const std::exception & e) {
    std::fprintf(stderr, "FreeANE: ffn: %s\n", e.what());
    return 0;
}
