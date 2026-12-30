#include "freeane.h"
#include "scaling.h"
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include <dlfcn.h>
#include <cstdlib>
#include <sys/stat.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <cstdio>
#include <cstring>
#ifdef FREEANE_PHASE_PROBE
#include <chrono>
#endif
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
    template<class Fn>
    bool mapped(IOSurfaceLockOptions flags, Fn fn) {
        if (stride % sizeof(__fp16) || IOSurfaceLock(ref, flags, nullptr)) return false;
        auto base = static_cast<__fp16 *>(IOSurfaceGetBaseAddress(ref));
        const bool ok = base && fn(base, stride/sizeof(__fp16));
        return !IOSurfaceUnlock(ref, flags, nullptr) && ok;
    }
    id bind(NSDictionary * desc, size_t rows, size_t cols, size_t channels = 1) {
        height = rows;
        width = cols*2;
        stride = [desc[@"RowStride"] unsignedLongLongValue];
        size_t bytes = [desc[@"BatchStride"] unsignedLongLongValue];
        if (![desc[@"Type"] isEqual:@"Float16"] || [desc[@"Channels"] unsignedLongLongValue] != channels ||
            [desc[@"Height"] unsignedLongLongValue] != rows || [desc[@"Width"] unsignedLongLongValue] != cols ||
            stride < width || bytes > (256u<<20) || stride > bytes/rows/channels ||
            (channels > 1 && [desc[@"PlaneStride"] unsignedLongLongValue] != stride*rows)) return nil;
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
    bool transpose(const uint16_t * w, int n, int k) {
        if (IOSurfaceLock(ref, 0, nullptr)) return false;
        auto base = static_cast<char *>(IOSurfaceGetBaseAddress(ref));
        if (base) {
            for (int i = 0; i < n; i += 32) {
                for (int j = 0; j < k; ++j) {
                    auto dst = reinterpret_cast<uint16_t *>(base+j*stride);
                    for (int r = i; r < std::min(i+32, n); ++r) dst[r] = w[r*k+j];
                }
            }
        }
        return !IOSurfaceUnlock(ref, 0, nullptr) && base;
    }
};

// Share a compiled MIL program per shape. Each plan binds its own weights.
struct program {
    id<FreeANEPrivate> model = nil;
    NSString * directory = nil;
    bool loaded = false;
    int cap = 0;
    bool packed = false;
    surface lhs, result;
    id x = nil, y = nil, weights = nil;
    NSUInteger ix = 0, iw = 0;
    ~program() {
        @autoreleasepool {
            @try { if (loaded) [model unloadWithQoS:21 error:nullptr]; }
            @catch (NSException * ex) { NSLog(@"FreeANE unload: %@", ex); }
            if (directory) [[NSFileManager defaultManager] removeItemAtPath:directory error:nullptr];
        }
    }
    bool build(int n, int k, int rows) {
        cap = rows;
        // Prepack the four measured SmolLM2 shapes across all row tiers.
        packed = (k == 576 && (n == 192 || n == 576 || n == 1536)) || (k == 1536 && n == 576);
        NSString * mil = [NSString stringWithFormat:
            @"program(1.3) {\n func main<ios18>(tensor<fp16,[1,1,%d,%d]> lhs, tensor<fp16,[1,1,%d,%d]> rhs) {\n"
             " bool tx = const()[name=string(\"tx\"), val=bool(false)];\n"
             " bool ty = const()[name=string(\"ty\"), val=bool(%@)];\n"
             " tensor<fp16,[1,1,%d,%d]> product = matmul(x=lhs,y=rhs,transpose_x=tx,transpose_y=ty)"
             "[name=string(\"product\")];\n } -> (product);\n}\n", cap,k,packed?k:n,packed?n:k,packed?@"false":@"true",cap,n];
        NSData * text = [mil dataUsingEncoding:NSUTF8StringEncoding];
        if (!compile(text, nil)) return false;
        return bind_linear(n, k);
    }
    bool compile(NSData * text, NSData * blob) {
        NSDictionary * files = blob ? @{@"@model_path/weights.bin":@{@"offset":@0,@"data":blob}} : @{};
        id desc = [api(@"_ANEInMemoryModelDescriptor") modelWithMILText:text weights:files optionsPlist:nil];
        if (!desc) return false;
        model = [api(@"_ANEInMemoryModel") inMemoryModelWithDescriptor:desc];
        NSString * key = [model hexStringIdentifier];
        if (key.length < 32 || key.length > 240 || [key rangeOfCharacterFromSet:
            [[NSCharacterSet characterSetWithCharactersInString:@"0123456789abcdefABCDEF_"] invertedSet]].location != NSNotFound) return false;
        NSString * path = [NSTemporaryDirectory() stringByAppendingPathComponent:key];
        if (mkdir(path.fileSystemRepresentation, 0700)) { std::perror("FreeANE staging"); return false; }
        directory = path;
        NSError * error = nil;
        // The system retains compiled weighted graphs across processes. On a
        // miss, stage the MIL and weights and retry through the compiler.
        // FREEANE_MIL_DUMP_DIR forces staging (even on a cache hit) and
        // copies model.mil/weights.bin there for offline ANECCompile HWX
        // export; diagnostic only, no effect on execution otherwise.
        const char * dump_dir = std::getenv("FREEANE_MIL_DUMP_DIR");
        if (blob && !dump_dir && [model loadWithQoS:21 options:@{} error:&error]) {
            loaded = true;
            return true;
        }
        error = nil;
        if ((blob && ![blob writeToFile:[path stringByAppendingPathComponent:@"weights.bin"] atomically:YES]) ||
            ![text writeToFile:[path stringByAppendingPathComponent:@"model.mil"] atomically:YES] ||
            ![model compileWithQoS:21 options:@{} error:&error] || ![model loadWithQoS:21 options:@{} error:&error]) {
            NSLog(@"FreeANE compile/load: %@", error);
            return false;
        }
        if (dump_dir && *dump_dir) {
            NSString * dest = [NSString stringWithUTF8String:dump_dir];
            dest = [dest stringByAppendingPathComponent:key];
            [[NSFileManager defaultManager] createDirectoryAtPath:dest withIntermediateDirectories:YES attributes:nil error:nil];
            [[NSFileManager defaultManager] copyItemAtPath:[path stringByAppendingPathComponent:@"model.mil"]
                toPath:[dest stringByAppendingPathComponent:@"model.mil"] error:nil];
            if (blob)
                [[NSFileManager defaultManager] copyItemAtPath:[path stringByAppendingPathComponent:@"weights.bin"]
                    toPath:[dest stringByAppendingPathComponent:@"weights.bin"] error:nil];
        }
        loaded = true;
        return true;
    }
    bool bind_linear(int n, int k) {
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
        id w = rhs.bind(owner->weights, owner->packed ? k : n, owner->packed ? n : k);
        if (!w) return false;
        request = [api(@"_ANERequest") requestWithInputs:@[owner->x,w] inputIndices:@[@(owner->ix),@(owner->iw)]
                    outputs:@[owner->y] outputIndices:@[@0] procedureIndex:@0];
        return request != nil;
    }
};
}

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
    // Exact-row window plans, keyed by row count (1500, 3000, and the
    // deduped convolution row counts such as 1105 and 554).
    mutable std::map<int, std::shared_ptr<binding>> windows;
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
#if defined(FREEANE_WHISPER_MIL) || defined(FREEANE_NATIVE_GRAPH)
#include "whisper_macos.inc"
#endif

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
                !(model->packed ? op->rhs.transpose(weights, n, k) :
                  op->rhs.transfer(const_cast<uint16_t *>(weights), false, size_t(n)))) op = nullptr;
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

void freeane_weight_free(freeane_weight * p) {
    if (!p) return;
    std::lock_guard<std::mutex> lock(p->device->mutex);
    delete p;
}

template<class Input>
static int run(const freeane_weight * p, int m, const Input * x, float * y, bool window=false) try {
    if (!p || !x || !y || m < 1) return 0;
    std::lock_guard<std::mutex> lock(p->device->mutex);
    constexpr int caps[] = {narrow_batch, wide_batch, wider_batch, widest_batch};
    int tier = 0;
    while (tier < 3 && caps[tier] < m) ++tier;
    if (p->n > 16384) tier = std::min(tier, 1); // very wide matrices gain less from large row tiers
    std::shared_ptr<binding> holder;
    if (window && m > widest_batch) {
        // One exact-cap evaluation beats several widest-batch chunks.
        auto & slot = p->windows[m];
        if (!slot) slot = bind_plan(p->device,p->data.data(),p->n,p->k,m);
        if (slot && slot->owner->cap == m) holder = slot;
    }
    for (; !holder && tier >= 0; --tier) {
        if (tier == 0) { holder = p->op; break; }
        std::shared_ptr<binding> & slot = tier == 1 ? p->wide : tier == 2 ? p->wider : p->widest;
        if (!slot) slot = bind_plan(p->device, p->data.data(), p->n, p->k, caps[tier]);
        if (slot) { holder = slot; break; }
    }
    auto & op = *holder;
    auto & shape = *op.owner;
    row_scale local[widest_batch];
    std::vector<row_scale> extra(shape.cap > widest_batch ? shape.cap : 0);
    auto * scale = extra.empty() ? local : extra.data();
    while (m) {
        int rows = std::min(m, shape.cap);
#ifdef FREEANE_PHASE_PROBE
        using clock = std::chrono::steady_clock;
        auto t0 = clock::now();
#endif
        if (!shape.lhs.mapped((IOSurfaceLockOptions)0, [&](__fp16 *base, size_t stride) {
            for (int i = 0; i < rows; ++i)
                if (!scale_row(x+i*p->k, p->k, p->limit, base+i*stride, scale[i])) return false;
            return true;
        })) return 0;
#ifdef FREEANE_PHASE_PROBE
        auto t1 = clock::now();
#endif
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
#ifdef FREEANE_PHASE_PROBE
        auto t2 = clock::now();
#endif
        if (!shape.result.mapped(kIOSurfaceLockReadOnly, [&](const __fp16 *base, size_t stride) {
            for (int i = 0; i < rows; ++i)
                if (!undo_row(base+i*stride, y+i*p->n, p->n, scale[i])) return false;
            return true;
        })) return 0;
#ifdef FREEANE_PHASE_PROBE
        auto t3 = clock::now();
        if (p->n == 576 && p->k == 576 && rows == 32)
            std::fprintf(stderr, "phase32x576x576 scale=%lld eval=%lld undo=%lld total=%lld\n",
                (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t1-t0).count(),
                (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t2-t1).count(),
                (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t3-t2).count(),
                (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t3-t0).count());
#endif
        m -= rows;
        x += rows*p->k;
        y += rows*p->n;
    }
    return 1;
} catch (const std::exception & e) {
    std::fprintf(stderr, "FreeANE: evaluate: %s\n", e.what());
    return 0;
}

#ifdef FREEANE_NATIVE_GRAPH
int whisper_window_run(const freeane_weight * p, int m, const float * x, float * y) {
    return run(p,m,x,y,true);
}
#endif
int freeane_run(const freeane_weight * p, int m, const float * x, float * y) {
    return run(p, m, x, y);
}

int freeane_run_fp16(const freeane_weight * p, int m, const uint16_t * x, float * y) {
    return run(p, m, x, y);
}
