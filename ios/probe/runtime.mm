// Test-only GGML runtime. Each of block zero's seven FP16 projections is
// a fixed 1x1 convolution. Its 128 spatial positions represent prompt rows.
#import <CoreML/CoreML.h>
#import <objc/runtime.h>
#import <CommonCrypto/CommonDigest.h>
#include "freeane.h"
#include "scaling.h"
#include <atomic>
#include <mutex>
#include <vector>
#include <sys/statvfs.h>
#if !__has_feature(objc_arc)
#error "Core ML model ownership requires ARC"
#endif

static std::atomic<bool> enabled{false};
static std::atomic<uint64_t> calls{0};
static std::mutex serial;
static NSMutableDictionary<NSString *, MLModel *> *models;
struct freeane_device { uint64_t count = 0; };
struct freeane_weight {
    freeane_device *dev;
    int n, k;
    MLModel *model;
    std::vector<uint16_t> weights;
};

extern "C" uint64_t freeane_ios_calls() { return calls.load(); }
extern "C" void freeane_ios_enable(bool on) { enabled = on; }
extern "C" const char *freeane_ios_incompatibility() { return nullptr; }
freeane_device *freeane_open() { return new freeane_device; }
void freeane_close(freeane_device *d) { delete d; }
uint64_t freeane_submissions(freeane_device *d) {
    std::lock_guard<std::mutex> lock(serial);
    return d ? d->count : 0;
}
int freeane_supported(int n, int k) {
    return enabled && ((k == 576 && (n == 192 || n == 576 || n == 1536)) || (n == 576 && k == 1536));
}

static MLModel *load(int n, int k, const uint16_t *w) {
    unsigned char hash[32];
    CC_SHA256(w, n*k*2, hash);
    NSMutableString *key = [NSMutableString stringWithFormat:@"conv-%d-%d-", n, k];
    for (auto b : hash) [key appendFormat:@"%02x", b];
    if (!models) models = [NSMutableDictionary dictionary];
    if (models[key]) return models[key];
    if (models.count >= 11) return nil;
    NSFileManager *fm = NSFileManager.defaultManager;
    NSURL *cache = [fm URLsForDirectory:NSCachesDirectory inDomains:NSUserDomainMask].firstObject;
#if !TARGET_OS_IOS
    cache = NSBundle.mainBundle.bundleURL;
#endif
    NSURL *dest = [cache URLByAppendingPathComponent:[key stringByAppendingString:@".mlmodelc"]];
    NSError *error = nil;
    if (![fm fileExistsAtPath:dest.path]) {
#if TARGET_OS_IOS
        if ([NSProcessInfo.processInfo.arguments containsObject:@"--h12-timing"]) return nil;
#endif
        struct statvfs fs{};
        if (statvfs(cache.fileSystemRepresentation, &fs) || uint64_t(fs.f_bavail)*fs.f_frsize < (4ull<<30))
            return nil;
        NSString *budget = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/coreml-attempts"];
#if !TARGET_OS_IOS
        budget = [cache.path stringByAppendingPathComponent:@"coreml-attempts"];
#endif
        NSData *old = [NSData dataWithContentsOfFile:budget];
        if ((!old && [fm fileExistsAtPath:budget]) || old.length >= 12 ||
            ![[NSMutableData dataWithLength:old.length+1] writeToFile:budget atomically:YES]) return nil;
        NSString *base = [NSString stringWithFormat:@"conv-%d-%d", n, k];
        NSBundle *bundle = NSBundle.mainBundle;
        NSMutableData *data = [NSMutableData dataWithContentsOfURL:[bundle URLForResource:base withExtension:@"head"]];
        NSData *tail = [NSData dataWithContentsOfURL:[bundle URLForResource:base withExtension:@"tail"]];
        if (!data || !tail) return nil;
        [data appendBytes:w length:n*k*2];
        [data appendData:tail];
        NSURL *src = [fm.temporaryDirectory URLByAppendingPathComponent:[key stringByAppendingString:@".mlmodel"]];
        if (![data writeToURL:src atomically:YES]) return nil;
        NSURL *tmp = [MLModel compileModelAtURL:src error:&error];
        [fm removeItemAtURL:src error:nullptr];
        if (!tmp || ![fm moveItemAtURL:tmp toURL:dest error:&error]) {
            if (tmp) [fm removeItemAtURL:tmp error:nullptr];
            NSLog(@"Core ML compile: %@", error);
            return nil;
        }
    }
    MLModelConfiguration *config = [MLModelConfiguration new];
    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    double start = NSProcessInfo.processInfo.systemUptime;
    MLModel *model = [MLModel modelWithContentsOfURL:dest configuration:config error:&error];
    double loaded = NSProcessInfo.processInfo.systemUptime;
    if (!model) { NSLog(@"Core ML load: %@", error); return nil; }
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block BOOL ane = NO;
    [MLComputePlan loadContentsOfURL:dest configuration:config completionHandler:^(MLComputePlan *plan, NSError *err) {
        auto layer = plan.modelStructure.neuralNetwork.layers.firstObject;
        id device = layer ? [plan computeDeviceUsageForNeuralNetworkLayer:layer].preferredComputeDevice : nil;
        fprintf(stderr, "Core ML %dx%d plan: %s\n", n, k, device ? class_getName([device class]) : "unknown");
        ane = [device isKindOfClass:MLNeuralEngineComputeDevice.class];
        dispatch_semaphore_signal(done);
    }];
    if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 20*NSEC_PER_SEC)) || !ane) return nil;
    models[key] = model;
    fprintf(stderr, "Setup load %.3f plan %.3f ms\n", (loaded-start)*1000, (NSProcessInfo.processInfo.systemUptime-loaded)*1000);
    return model;
}

freeane_weight *freeane_prepare(freeane_device *d, int n, int k, const uint16_t *w) {
    if (!d || !w || !freeane_supported(n,k)) return nullptr;
    std::lock_guard<std::mutex> lock(serial);
    @autoreleasepool {
        MLModel *model = load(n,k,w);
        return model ? new freeane_weight{d,n,k,model,{w,w+n*k}} : nullptr;
    }
}
void freeane_weight_free(freeane_weight *p) { delete p; }

template<typename T>
static int project(const freeane_weight *p, int m, const T *x, float *y) {
    if (!p || !x || !y || m < 1 || m > 128) return 0;
    std::lock_guard<std::mutex> lock(serial);
    @autoreleasepool {
        NSError *error = nil;
        auto a = [[MLMultiArray alloc] initWithShape:@[@1,@(p->k),@1,@128]
            dataType:MLMultiArrayDataTypeFloat32 error:&error];
        if (!a) return 0;
        auto dst = static_cast<float *>(a.dataPointer);
        for (int j = 0; j < p->k; ++j)
            for (int i = 0; i < 128; ++i)
                dst[j*128+i] = i < m ? activation(x[i*p->k+j]) : 0.f;
        auto inputs = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"lhs":a} error:&error];
        if (!inputs) return 0;
        auto prediction = [p->model predictionFromFeatures:inputs error:&error];
        auto b = [prediction featureValueForName:@"product"].multiArrayValue;
        if (b.dataType != MLMultiArrayDataTypeFloat32 ||
            ![b.shape isEqualToArray:@[@1,@(p->n),@1,@128]]) return 0;
        auto src = static_cast<float *>(b.dataPointer);
        const auto stride = b.strides[1].integerValue, step = b.strides[3].integerValue;
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < p->n; ++j) {
                float v = src[j*stride+i*step];
                if (!std::isfinite(v)) return 0;
                y[i*p->n+j] = v;
            }
        // Independent FP32 reference for every real projection and smoke test.
        if (![NSProcessInfo.processInfo.arguments containsObject:@"--h12-timing"]) {
        double squared_error = 0, squared_reference = 0;
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < p->n; ++j) {
                float ref = 0;
                for (int l = 0; l < p->k; ++l)
                    ref += activation(x[i*p->k+l])*activation(p->weights[j*p->k+l]);
                double diff = y[i*p->n+j]-ref;
                squared_error += diff*diff;
                squared_reference += double(ref)*ref;
            }
        double relative = std::sqrt(squared_error/std::max(squared_reference, 1e-20));
        fprintf(stderr, "Core ML projection: %dx%dx%d relative L2 %.6f\n", m, p->n, p->k, relative);
        if (!(relative <= 0.01)) return 0;
        }
        ++p->dev->count;
        ++calls;
        return 1;
    }
}
int freeane_run(const freeane_weight *p, int m, const float *x, float *y) { return project(p,m,x,y); }
int freeane_run_fp16(const freeane_weight *p, int m, const uint16_t *x, float *y) { return project(p,m,x,y); }
