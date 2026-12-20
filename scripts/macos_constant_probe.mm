// Probe: constant (baked) weights vs FreeANE's runtime weight surface.
// Build from the FreeANE root with:
//   clang++ -std=c++17 -fobjc-arc -O2 -Iinclude scripts/macos_constant_probe.mm \
//       build/libfreeane.a -framework Foundation -framework IOSurface \
//       -framework CoreFoundation -lobjc -o /tmp/const_probe
// The 64-byte descriptor per BLOBFILE (magic, version, payload size at +8,
// payload offset at +16) follows a CoreML weight file in ~/ane/whisper.
// On M1 at 49152x576, 32 rows: baked 1,372-1,393 us (40.6-41.3 GB/s) versus
// 1,519-1,522 us (37.2-37.3 GB/s) through the runtime weight surface, about
// 10%. The output is checked against a CPU dot product. macOS only; uses the
// private AppleNeuralEngine classes.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include "freeane.h"
#include <chrono>
#include <algorithm>
#include <dlfcn.h>
#include <objc/message.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include <vector>

@protocol P
+ (id)modelWithMILText:(NSData *)t weights:(NSDictionary *)w optionsPlist:(id)o;
+ (id)inMemoryModelWithDescriptor:(id)d;
+ (id)objectWithIOSurface:(IOSurfaceRef)s;
- (NSString *)hexStringIdentifier;
- (NSDictionary *)modelAttributes;
- (BOOL)compileWithQoS:(unsigned)q options:(NSDictionary *)o error:(NSError **)e;
- (BOOL)loadWithQoS:(unsigned)q options:(NSDictionary *)o error:(NSError **)e;
- (BOOL)evaluateWithQoS:(unsigned)q options:(NSDictionary *)o request:(id)r error:(NSError **)e;
@end

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size()/2];
}

int main() {
    @autoreleasepool {
        dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        const int rows = 32, n = 49152, k = 576;
        std::vector<uint16_t> w(size_t(n)*k), x(size_t(rows)*k);
        for (size_t i = 0; i < w.size(); ++i) w[i] = 0x2400 | (i % 64);
        for (size_t i = 0; i < x.size(); ++i) x[i] = 0x3800;

        // maderix-style weight blob: 64-byte header, 64-byte chunk header, payload.
        std::vector<uint8_t> blob(128 + w.size()*2, 0);
        blob[0] = 0x01; blob[4] = 0x02;
        uint8_t * chunk = blob.data() + 64;
        uint32_t magic = 0xDEADBEEF, version = 1, size = uint32_t(w.size()*2), zero = 0, payload = 0x80;
        std::memcpy(chunk, &magic, 4);
        std::memcpy(chunk + 4, &version, 4);
        std::memcpy(chunk + 8, &size, 4);
        std::memcpy(chunk + 12, &zero, 4);
        std::memcpy(chunk + 16, &payload, 4);
        std::memcpy(chunk + 20, &zero, 4);
        std::memcpy(blob.data() + 128, w.data(), w.size()*2);
        NSDictionary * weights = @{@"@model_path/weights/weight.bin": @{@"offset": @0,
            @"data": [NSData dataWithBytesNoCopy:blob.data() length:blob.size() freeWhenDone:NO]}};

        NSString * mil = [NSString stringWithFormat:
            @"program(1.3) {\n"
             " func main<ios18>(tensor<fp16,[1,1,%d,%d]> x) {\n"
             " bool tx = const()[name=string(\"tx\"), val=bool(false)];\n"
             " bool ty = const()[name=string(\"ty\"), val=bool(true)];\n"
             " tensor<fp16,[%d,%d]> W = const()[name=string(\"W\"), val=tensor<fp16,[%d,%d]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(64)))];\n"
             " tensor<fp16,[1,1,%d,%d]> y = matmul(x=x,y=W,transpose_x=tx,transpose_y=ty)[name=string(\"y\")];\n"
             " } -> (y);\n}\n", rows,k, n,k, n,k, rows,n];
        NSData * text = [mil dataUsingEncoding:NSUTF8StringEncoding];
        id desc = [NSClassFromString(@"_ANEInMemoryModelDescriptor") modelWithMILText:text weights:weights optionsPlist:nil];
        if (!desc) { std::printf("descriptor nil\n"); return 1; }
        id model = [NSClassFromString(@"_ANEInMemoryModel") inMemoryModelWithDescriptor:desc];
        NSString * path = [NSTemporaryDirectory() stringByAppendingPathComponent:[model hexStringIdentifier]];
        NSString * wdir = [path stringByAppendingPathComponent:@"weights"];
        [[NSFileManager defaultManager] createDirectoryAtPath:wdir withIntermediateDirectories:YES attributes:nil error:nil];
        [text writeToFile:[path stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        [[NSData dataWithBytes:blob.data() length:blob.size()] writeToFile:[wdir stringByAppendingPathComponent:@"weight.bin"] atomically:YES];
        NSError * error = nil;
        if (![model compileWithQoS:21 options:@{} error:&error]) { std::printf("compile FAILED %s\n", error.localizedDescription.UTF8String); return 1; }
        if (![model loadWithQoS:21 options:@{} error:&error]) { std::printf("load FAILED %s\n", error.localizedDescription.UTF8String); return 1; }
        NSDictionary * net = [[model modelAttributes][@"NetworkStatusList"] firstObject];
        std::printf("constant model compiled\n");
        for (NSDictionary * port in net[@"LiveInputList"])
            std::printf("  in  h=%llu w=%llu c=%d rs=%llu bs=%llu\n", [port[@"Height"] unsignedLongLongValue],
                [port[@"Width"] unsignedLongLongValue], [port[@"Channels"] intValue],
                [port[@"RowStride"] unsignedLongLongValue], [port[@"BatchStride"] unsignedLongLongValue]);
        for (NSDictionary * port in net[@"LiveOutputList"])
            std::printf("  out h=%llu w=%llu c=%d rs=%llu bs=%llu\n", [port[@"Height"] unsignedLongLongValue],
                [port[@"Width"] unsignedLongLongValue], [port[@"Channels"] intValue],
                [port[@"RowStride"] unsignedLongLongValue], [port[@"BatchStride"] unsignedLongLongValue]);

        NSDictionary * inPort = [net[@"LiveInputList"] firstObject];
        NSDictionary * outPort = [net[@"LiveOutputList"] firstObject];
        IOSurfaceRef xi = IOSurfaceCreate((__bridge CFDictionaryRef)@{
            (__bridge id)kIOSurfaceWidth:@([inPort[@"BatchStride"] unsignedLongLongValue]), (__bridge id)kIOSurfaceHeight:@1,
            (__bridge id)kIOSurfaceBytesPerElement:@1, (__bridge id)kIOSurfaceBytesPerRow:@([inPort[@"BatchStride"] unsignedLongLongValue]),
            (__bridge id)kIOSurfaceAllocSize:@([inPort[@"BatchStride"] unsignedLongLongValue])});
        IOSurfaceRef yo = IOSurfaceCreate((__bridge CFDictionaryRef)@{
            (__bridge id)kIOSurfaceWidth:@([outPort[@"BatchStride"] unsignedLongLongValue]), (__bridge id)kIOSurfaceHeight:@1,
            (__bridge id)kIOSurfaceBytesPerElement:@1, (__bridge id)kIOSurfaceBytesPerRow:@([outPort[@"BatchStride"] unsignedLongLongValue]),
            (__bridge id)kIOSurfaceAllocSize:@([outPort[@"BatchStride"] unsignedLongLongValue])});
        IOSurfaceLock(xi, 0, nullptr);
        std::memcpy(IOSurfaceGetBaseAddress(xi), x.data(), size_t(rows)*k*2);
        IOSurfaceUnlock(xi, 0, nullptr);
        id xo = [NSClassFromString(@"_ANEIOSurfaceObject") objectWithIOSurface:xi];
        id yoObj = [NSClassFromString(@"_ANEIOSurfaceObject") objectWithIOSurface:yo];
        id request = ((id(*)(Class,SEL,id,id,id,id,id))objc_msgSend)(NSClassFromString(@"_ANERequest"),
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:procedureIndex:),
            @[xo], @[@0], @[yoObj], @[@0], @0);
        if (![model evaluateWithQoS:21 options:@{} request:request error:&error]) { std::printf("evaluate FAILED %s\n", error.localizedDescription.UTF8String); return 1; }
        IOSurfaceLock(yo, kIOSurfaceLockReadOnly, nullptr);
        std::vector<uint16_t> got(size_t(rows)*n);
        std::memcpy(got.data(), IOSurfaceGetBaseAddress(yo), got.size()*2);
        IOSurfaceUnlock(yo, kIOSurfaceLockReadOnly, nullptr);
        double expect = 0;
        for (int j = 0; j < k; ++j) {
            __fp16 wv, xv;
            std::memcpy(&wv, &w[j], 2);
            std::memcpy(&xv, &x[j], 2);
            expect += double(wv)*double(xv);
        }
        __fp16 first;
        std::memcpy(&first, &got[0], 2);
        std::printf("constant y[0]=%g expect=%g\n", double(first), expect);
        std::vector<double> us;
        for (int t = 0; t < 20; ++t) {
            auto start = std::chrono::steady_clock::now();
            [model evaluateWithQoS:21 options:@{} request:request error:&error];
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count());
        }
        std::printf("constant vocab evaluate: median %.1f us (%.1f GB/s)\n", median(us), (n*k*2.0/1e9)/(median(us)/1e6));
        CFRelease(xi); CFRelease(yo);

        // Runtime surface path for the same shape.
        std::vector<float> xf(size_t(rows)*k, 1.f), yf(size_t(rows)*n);
        auto d = freeane_open();
        auto p = freeane_prepare(d, n, k, w.data());
        if (!p) { std::printf("runtime prepare failed\n"); return 1; }
        freeane_run(p, rows, xf.data(), yf.data());
        std::vector<double> rus;
        for (int t = 0; t < 8; ++t) {
            auto start = std::chrono::steady_clock::now();
            freeane_run(p, rows, xf.data(), yf.data());
            rus.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count());
        }
        std::printf("runtime  vocab evaluate: median %.1f us (%.1f GB/s)\n", median(rus), (n*k*2.0/1e9)/(median(rus)/1e6));
        freeane_weight_free(p);
        freeane_close(d);
    }
}
