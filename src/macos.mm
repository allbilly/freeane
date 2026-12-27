#include "freeane.h"
#include "scaling.h"
#if FREEANE_IR
#include <chrono>
#include <cstdlib>
namespace {
using timer = std::chrono::steady_clock;
struct ir_stats {
    uint64_t input = 0, evaluate = 0, output = 0, count = 0;
};
ir_stats stats;
const bool profiling = std::getenv("FREEANE_PROFILE") != nullptr;
}
extern "C" void freeane_profile_report() {
    if (!profiling || !stats.count) return;
    const double divisor = 1000.*stats.count;
    fprintf(stderr, "IR profile %llu calls: input %.2f evaluate %.2f output %.2f us/call\n",
            stats.count, stats.input/divisor, stats.evaluate/divisor, stats.output/divisor);
    stats = {};
}
#endif
#import <Foundation/Foundation.h>
#import <TargetConditionals.h>
#if TARGET_OS_IOS || FREEANE_IR
#include <atomic>
#include <sys/statvfs.h>
#include <sys/utsname.h>
#endif
// See ngxson, llama.cpp PR #31969, ggml-ane-runtime.h (iOS SDK header).
#import <IOSurface/IOSurfaceRef.h>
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
+ (id)sharedConnection;
+ (id)modelAtURL:(NSURL *)url key:(NSString *)key;
- (BOOL)loadModel:(id)m options:(NSDictionary *)o qos:(unsigned)q error:(NSError **)e;
- (BOOL)unloadModel:(id)m options:(NSDictionary *)o qos:(unsigned)q error:(NSError **)e;
- (BOOL)evaluateWithModel:(id)m options:(NSDictionary *)o request:(id)r qos:(unsigned)q error:(NSError **)e;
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
#if TARGET_OS_IOS || FREEANE_IR
#if FREEANE_IR
extern "C" bool freeane_use_anecir() {
#if TARGET_OS_IOS && FREEANE_TEST_MIL
    static const bool enabled = [NSProcessInfo.processInfo.arguments containsObject:@"--anecir"];
    return enabled;
#elif FREEANE_TEST_MIL
    return false;
#else
    return true;
#endif
}
#endif
// Limit the research app to four distinct MIL programs. Apple's separate
// compiler cache is opaque. Reserve a persistent attempt before compiling,
// including failures and interrupted runs.
std::atomic<uint64_t> ios_calls{0};
std::atomic<bool> ios_enabled{true};
bool reserve_compile() {
    static std::mutex guard;
    static bool failed = false;
    std::lock_guard<std::mutex> lock(guard);
    if (failed) return false;
    failed = true;
    struct statvfs fs{};
    if (statvfs(NSTemporaryDirectory().fileSystemRepresentation, &fs) ||
        uint64_t(fs.f_bavail)*fs.f_frsize < (4ull<<30)) return false;
    NSString * ledger = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/freeane-attempts"];
    NSData * old = [NSData dataWithContentsOfFile:ledger];
    if (!old && [[NSFileManager defaultManager] fileExistsAtPath:ledger]) return false;
    if (old.length >= 24) return false;
    NSMutableData * next = [NSMutableData dataWithLength:old.length+1];
    if (![next writeToFile:ledger atomically:YES]) return false;
    failed = false;
    return true;
}
#endif
// A narrow program dispatches faster, a wide one amortizes better per row.
constexpr int narrow_batch = 32, wide_batch = 128, wider_batch = 256, widest_batch = 512;

Class<FreeANEPrivate> api(NSString * name) { return (Class<FreeANEPrivate>)NSClassFromString(name); }

struct surface {
    IOSurfaceRef ref = nullptr;
    size_t stride = 0, width = 0, height = 0;
    ~surface() { if (ref) CFRelease(ref); }
#if FREEANE_IR
    template<class Fn>
    bool mapped(IOSurfaceLockOptions flags, Fn fn) {
        if (stride % sizeof(__fp16) || IOSurfaceLock(ref, flags, nullptr)) return false;
        auto base = static_cast<__fp16 *>(IOSurfaceGetBaseAddress(ref));
        const bool ok = base && fn(base, stride/sizeof(__fp16));
        return !IOSurfaceUnlock(ref, flags, nullptr) && ok;
    }
#endif
    id bind(NSDictionary * desc, size_t rows, size_t cols) {
        height = rows;
        width = cols*2;
        size_t ch = [desc[@"Channels"] unsignedLongLongValue];
        size_t h = [desc[@"Height"] unsignedLongLongValue];
        bool ch_major = (ch == rows && h == 1);
        stride = [desc[ch_major ? @"PlaneStride" : @"RowStride"] unsignedLongLongValue];
        size_t bytes = [desc[@"BatchStride"] unsignedLongLongValue];
        if (![desc[@"Type"] isEqual:@"Float16"] || (!ch_major && (ch != 1 || h != rows)) ||
            [desc[@"Width"] unsignedLongLongValue] != cols ||
            stride < width || bytes > (256u<<20) || stride > bytes/rows) return nil;
        ref = IOSurfaceCreate((__bridge CFDictionaryRef)@{
            (__bridge id)kIOSurfaceWidth:@(bytes), (__bridge id)kIOSurfaceHeight:@1,
            (__bridge id)kIOSurfaceBytesPerElement:@1, (__bridge id)kIOSurfaceBytesPerRow:@(bytes),
            (__bridge id)kIOSurfaceAllocSize:@(bytes)});
        return ref ? [api(@"_ANEIOSurfaceObject") objectWithIOSurface:ref] : nil;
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
#if FREEANE_IR
    id<FreeANEPrivate> client = nil;
    NSDictionary *options = @{};
#endif
    id<FreeANEPrivate> model = nil;
    NSString * directory = nil;
    bool loaded = false;
    int cap = 0;
    surface lhs, result;
    id x = nil, y = nil, weights = nil;
    NSUInteger ix = 0, iw = 0;
#if !FREEANE_IR
    std::vector<__fp16> input, output;
#endif
    ~program() {
        @autoreleasepool {
            @try {
#if FREEANE_IR
                if (client) {
                    if (loaded) [client unloadModel:model options:@{} qos:25 error:nullptr];
                } else
#endif
                if (loaded) [model unloadWithQoS:21 error:nullptr];
            }
            @catch (NSException * ex) { NSLog(@"FreeANE unload: %@", ex); }
            if (directory) [[NSFileManager defaultManager] removeItemAtPath:directory error:nullptr];
        }
    }
    bool build(int n, int k, int rows) {
        cap = rows;
#if FREEANE_IR
        if (freeane_use_anecir()) {
        NSString *name = [NSString stringWithFormat:@"ir-p-%d-%d-%d", cap, n, k];
        NSURL *url = [NSBundle.mainBundle.bundleURL URLByAppendingPathComponent:name isDirectory:YES];
        client = [api(@"_ANEClient") sharedConnection];
        model = [api(@"_ANEModel") modelAtURL:url key:@"net"];
        if (!client || !model || cap != IR_ROWS) return false;
#if TARGET_OS_IOS
        if (!reserve_compile()) return false;
#endif
        // Legacy bundle keys documented by freedomtan/ane_pmu_profiler.
        NSDictionary *options = @{@"kANEFModelType":@"kANEFModelANECIR",
            @"kANEFCompilerOptionsFilenameKey":@"compiler_options_net.plist",
            @"kANEFNetPlistFilenameKey":@"net.plist",
            @"kANEFTargetArchitectureKey":TARGET_OS_IOS ?
#if FREEANE_TEST_MIL
                @"h15" :
#else
                @"h12" :
#endif
                @"h13"};
        NSError *error = nil;
        if (![client loadModel:model options:options qos:25 error:&error]) {
            NSLog(@"ANECIR load failed: %@", error);
            return false;
        }
        fprintf(stderr, "ANECIR loaded %dx%d\n", n,k);
        } else
#endif
        {
#if !FREEANE_IR
        input.resize(cap*k);
        output.resize(cap*n);
#endif
        NSString * mil = [NSString stringWithFormat:
            @"program(1.3) {\n func main<ios18>(tensor<fp16,[1,1,%d,%d]> lhs, tensor<fp16,[1,1,%d,%d]> rhs) {\n"
             " bool tx = const()[name=string(\"tx\"), val=bool(false)];\n"
             " bool ty = const()[name=string(\"ty\"), val=bool(false)];\n"
             " tensor<fp16,[1,1,%d,%d]> product = matmul(x=lhs,y=rhs,transpose_x=tx,transpose_y=ty)"
             "[name=string(\"product\")];\n } -> (product);\n}\n", cap,k,k,n,cap,n];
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
#if TARGET_OS_IOS
        if (!reserve_compile()) {
            NSLog(@"FreeANE: iOS compile budget exhausted, storage low or ledger unavailable");
            return false;
        }
#endif
        NSError * error = nil;
        if (![text writeToFile:[path stringByAppendingPathComponent:@"model.mil"] atomically:YES] ||
            ![model compileWithQoS:21 options:@{} error:&error] || ![model loadWithQoS:21 options:@{} error:&error]) {
            NSLog(@"FreeANE compile/load: %@", error);
            return false;
        }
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
        id w = rhs.bind(owner->weights, size_t(k), size_t(n));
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
#if FREEANE_IR
    std::map<std::tuple<int,int,int>, std::shared_ptr<program>> resident;
#else
    std::map<std::tuple<int,int,int>, std::weak_ptr<program>> programs;
#endif
};

struct freeane_weight {
    freeane_device * device;
    int n, k;
    float limit;
    std::vector<uint16_t> data;
    std::shared_ptr<binding> op;
    mutable std::shared_ptr<binding> wide, wider, widest;
};

#if TARGET_OS_IOS || FREEANE_IR
extern "C" const char * freeane_ios_incompatibility() {
#if TARGET_OS_IOS && FREEANE_TEST_MIL
    struct utsname target{};
    if (uname(&target) || std::strcmp(target.machine, "iPhone15,4") != 0)
        return "This benchmark requires iPhone 15 (A16).";
    if (@available(iOS 18.0, *)) return nullptr;
    return "This benchmark requires iOS 18 or newer.";
#endif
#if FREEANE_IR
    return nullptr;
#endif
    struct utsname info{};
    if (uname(&info) == 0 && std::strcmp(info.machine, "iPhone12,8") == 0) {
        return "iPhone SE 2 (A13): Apple's ANE compiler requires H13+ for MIL. "
               "FreeANE cannot use this path on this device.";
    }
    return nullptr;
}
#endif

freeane_device * freeane_open() {
#if TARGET_OS_IOS
    if (freeane_ios_incompatibility()) return nullptr;
#endif
    @autoreleasepool {
        static void * framework = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        @try {
            if (!framework || ![api(@"_ANEDeviceInfo") numANECores] ||
                ![NSClassFromString(@"_ANERequest") respondsToSelector:@selector(requestWithInputs:inputIndices:outputs:outputIndices:procedureIndex:)] ||
                ![NSClassFromString(@"_ANEInMemoryModel") instancesRespondToSelector:@selector(evaluateWithQoS:options:request:error:)]) return nullptr;
#if FREEANE_IR
            static freeane_device shared;
            return &shared;
#else
            return new (std::nothrow) freeane_device;
#endif
        } @catch (NSException * ex) { NSLog(@"FreeANE probe: %@", ex); return nullptr; }
    }
}

void freeane_close(freeane_device * d) {
#if FREEANE_IR
    (void)d;
#else
    delete d;
#endif
}

uint64_t freeane_submissions(freeane_device * d) {
    if (!d) return 0;
    std::lock_guard<std::mutex> lock(d->mutex);
    return d->submissions;
}

int freeane_supported(int n, int k) {
#if TARGET_OS_IOS || FREEANE_IR
    return ios_enabled && ((k == 576 && (n == 192 || n == 576 || n == 1536)) || (n == 576 && k == 1536));
#else
    // One IOSurface holds each operand; 256 MiB is the transfer limit.
    return n > 0 && k > 0 && int64_t(n)*k <= (1<<27);
#endif
}

#if TARGET_OS_IOS || FREEANE_IR
extern "C" uint64_t freeane_ios_calls() { return ios_calls.load(); }
extern "C" void freeane_ios_enable(bool enabled) { ios_enabled = enabled; }
#endif

// Build or reuse the compiled program for a shape and bind one plan to it.
static std::shared_ptr<binding> bind_plan(freeane_device * d, const uint16_t * weights, int n, int k, int cap) {
#if FREEANE_IR
    // Keep the four programs alive across model reloads on this device.
    // The caller holds d->mutex, which also serializes shared I/O.
    auto & model = d->resident[{n,k,cap}];
#else
    auto & slot = d->programs[{n,k,cap}];
    auto model = slot.lock();
#endif
    if (!model) {
        model = std::make_shared<program>();
        @autoreleasepool {
            @try { if (!model->build(n,k,cap)) model = nullptr; }
            @catch (NSException * ex) { NSLog(@"FreeANE build %d rows: %@", cap, ex); model = nullptr; }
        }
#if !FREEANE_IR
        if (model) slot = model;
#endif
    }
    if (!model) return nullptr;
    auto op = std::make_shared<binding>();
    @autoreleasepool {
        @try {
            if (!op->build(model, n, k) ||
                !op->rhs.transpose(weights, n, k)) op = nullptr;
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
#if FREEANE_IR
    auto op = bind_plan(d, w, n, k, IR_ROWS);
#else
    auto op = bind_plan(d, w, n, k, narrow_batch);
#endif
    if (!op) return nullptr;
#if FREEANE_IR
    // The only tier already owns its weight IOSurface.
    return new freeane_weight{d, n, k, 32736.f/bound, {}, op};
#else
    return new freeane_weight{d, n, k, 32736.f/bound, {w, w+n*k}, op};
#endif
} catch (const std::exception & e) {
    std::fprintf(stderr, "FreeANE: prepare %dx%d: %s\n", n, k, e.what());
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
    if (s.inv && s.shift >= -110) {
        const float32x4_t inv = vdupq_n_f32(s.inv);
        const uint16x8_t mask = vdupq_n_u16(0x7fffu);
        uint16x8_t m0 = vdupq_n_u16(0), m1 = vdupq_n_u16(0);
        int j = 0;
        const auto * p = reinterpret_cast<const float16_t *>(src);
        for (; j + 16 <= n; j += 16) {
            const float16x8_t h0 = vld1q_f16(p + j);
            const float16x8_t h1 = vld1q_f16(p + j + 8);
            m0 = vmaxq_u16(m0, vandq_u16(vreinterpretq_u16_f16(h0), mask));
            m1 = vmaxq_u16(m1, vandq_u16(vreinterpretq_u16_f16(h1), mask));
            vst1q_f32(dst + j,      vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)), inv));
            vst1q_f32(dst + j + 4,  vmulq_f32(vcvt_high_f32_f16(h0), inv));
            vst1q_f32(dst + j + 8,  vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)), inv));
            vst1q_f32(dst + j + 12, vmulq_f32(vcvt_high_f32_f16(h1), inv));
        }
        if (vmaxvq_u16(vmaxq_u16(m0, m1)) >= 0x7c00u) return false;
        for (; j < n; ++j) {
            dst[j] = float(src[j]) * s.inv;
            if (!std::isfinite(dst[j])) return false;
        }
        return true;
    }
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
        if (vmaxvq_u32(bad)) return false;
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
#if FREEANE_IR
    auto & op = *p->op;
#else
    constexpr int caps[] = {narrow_batch, wide_batch, wider_batch, widest_batch};
    int tier = 0;
#if !TARGET_OS_IOS && !FREEANE_IR
    while (tier < 3 && caps[tier] < m) ++tier;
    if (p->n > 16384) tier = std::min(tier, 1); // very wide matrices gain less from large row tiers
#endif
    std::shared_ptr<binding> holder;
    for (; tier >= 0; --tier) {
        if (tier == 0) { holder = p->op; break; }
        std::shared_ptr<binding> & slot = tier == 1 ? p->wide : tier == 2 ? p->wider : p->widest;
        if (!slot) slot = bind_plan(p->device, p->data.data(), p->n, p->k, caps[tier]);
        if (slot) { holder = slot; break; }
    }
    auto & op = *holder;
#endif
    auto & shape = *op.owner;
    while (m) {
#if FREEANE_IR
        timer::time_point start, ready, done;
        if (profiling) start = timer::now();
#endif
        int rows = std::min(m, shape.cap);
#if FREEANE_IR
        row_scale scale[IR_ROWS];
        if (!shape.lhs.mapped((IOSurfaceLockOptions)0, [&](__fp16 *base, size_t stride) {
            for (int i = 0; i < rows; ++i)
                if (!scale_row(x+i*p->k, p->k, p->limit, base+i*stride, scale[i])) return false;
            return true;
        })) return 0;
#else
        row_scale scale[widest_batch];
        for (int i = 0; i < rows; ++i) {
            if (!scale_row(x+i*p->k, p->k, p->limit, shape.input.data()+i*p->k, scale[i])) return 0;
        }
        if (!shape.lhs.transfer(shape.input.data(), false, size_t(rows))) return 0;
#endif
#if FREEANE_IR
        if (profiling) ready = timer::now();
#endif
        @autoreleasepool {
            NSError * error = nil;
            @try {
                BOOL ok =
#if FREEANE_IR
                    shape.client ? [shape.client evaluateWithModel:shape.model options:shape.options request:op.request qos:25 error:&error] :
#endif
                    [shape.model evaluateWithQoS:21 options:@{} request:op.request error:&error];
                if (!ok) {
                    NSLog(@"FreeANE evaluate: %@", error);
                    return 0;
                }
            } @catch (NSException * ex) { NSLog(@"FreeANE evaluate: %@", ex); return 0; }
        }
#if FREEANE_IR
        if (profiling) done = timer::now();
#endif
        ++p->device->submissions;
#if TARGET_OS_IOS || FREEANE_IR
        ++ios_calls;
#endif
#if FREEANE_IR
        if (!shape.result.mapped(kIOSurfaceLockReadOnly, [&](const __fp16 *base, size_t stride) {
            for (int i = 0; i < rows; ++i)
                if (!undo_row(base+i*stride, y+i*p->n, p->n, scale[i])) return false;
            return true;
        })) return 0;
#else
        if (!shape.result.transfer(shape.output.data(), true, size_t(rows))) return 0;
        for (int i = 0; i < rows; ++i) {
            if (!undo_row(shape.output.data() + i*p->n, y + i*p->n, p->n, scale[i])) return 0;
        }
#endif
#if FREEANE_IR
        if (profiling) {
            auto ns = [](timer::duration d) { return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count(); };
            stats.input += ns(ready-start);
            stats.evaluate += ns(done-ready);
            stats.output += ns(timer::now()-done);
            ++stats.count;
        }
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

int freeane_run(const freeane_weight * p, int m, const float * x, float * y) {
    return run(p, m, x, y);
}

int freeane_run_fp16(const freeane_weight * p, int m, const uint16_t * x, float * y) {
    return run(p, m, x, y);
}
