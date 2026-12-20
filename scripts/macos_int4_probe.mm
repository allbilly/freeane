// Probe: int4 LUT constant weights vs FreeANE's runtime fp16 weight surface.
// Build from the FreeANE root with:
//   clang++ -std=c++17 -fobjc-arc -O2 -Iinclude scripts/macos_int4_probe.mm \
//       build/libfreeane.a -framework Foundation -framework IOSurface \
//       -framework CoreFoundation -lobjc -o /tmp/probe_int4
// On M1 at 49152x576, 32 rows: int4 LUT 846.0 us versus 1,567.8 us for the
// runtime fp16 surface, 1.85x, with the checked output matching. The weight
// file uses the 64-byte BLOBFILE descriptors resolved for macos_constant_probe.
// macOS only; uses the private AppleNeuralEngine classes.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include "freeane.h"
#include <algorithm>
#include <chrono>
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

        // int4 palette: packed indices then a shared 16-entry fp16 LUT.
        std::vector<uint8_t> idx(size_t(n)*k/2);
        std::vector<uint16_t> lut(16);
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = uint8_t(arc4random());
        for (int i = 0; i < 16; ++i) lut[i] = uint16_t(0x2000 | (i * 0x20));

        const size_t idx_bytes = idx.size(), lut_bytes = lut.size()*2;
        const size_t desc1 = 64, payload1 = 128;
        const size_t desc2 = payload1 + idx_bytes, payload2 = desc2 + 64;
        std::vector<uint8_t> blob(payload2 + lut_bytes, 0);
        uint32_t count = 2, kind = 2;
        std::memcpy(blob.data(), &count, 4);
        std::memcpy(blob.data() + 4, &kind, 4);
        auto descriptor = [&](size_t at, uint32_t size, uint32_t payload) {
            uint32_t magic = 0xDEADBEEF, version = 1, zero = 0;
            std::memcpy(blob.data()+at, &magic, 4);
            std::memcpy(blob.data()+at+4, &version, 4);
            std::memcpy(blob.data()+at+8, &size, 4);
            std::memcpy(blob.data()+at+12, &zero, 4);
            std::memcpy(blob.data()+at+16, &payload, 4);
        };
        descriptor(desc1, uint32_t(idx_bytes), uint32_t(payload1));
        descriptor(desc2, uint32_t(lut_bytes), uint32_t(payload2));
        std::memcpy(blob.data()+payload1, idx.data(), idx_bytes);
        std::memcpy(blob.data()+payload2, lut.data(), lut_bytes);
        NSDictionary * weights = @{@"@model_path/weights/weight.bin": @{@"offset": @0,
            @"data": [NSData dataWithBytesNoCopy:blob.data() length:blob.size() freeWhenDone:NO]}};

        NSString * mil = [NSString stringWithFormat:
            @"program(1.3) {\n"
             " func main<ios18>(tensor<fp16,[1,1,%d,%d]> x) {\n"
             " bool tx = const()[name=string(\"tx\"), val=bool(false)];\n"
             " bool ty = const()[name=string(\"ty\"), val=bool(true)];\n"
             " tensor<uint4,[%d,%d]> idx = const()[name=string(\"idx\"), val=tensor<uint4,[%d,%d]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%zu)))];\n"
             " tensor<fp16,[1,1,16,1]> lut = const()[name=string(\"lut\"), val=tensor<fp16,[1,1,16,1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%zu)))];\n"
             " tensor<fp16,[%d,%d]> W = constexpr_lut_to_dense(indices=idx, lut=lut)[name=string(\"W\")];\n"
             " tensor<fp16,[1,1,%d,%d]> y = matmul(x=x,y=W,transpose_x=tx,transpose_y=ty)[name=string(\"y\")];\n"
             " } -> (y);\n}\n", rows,k, n,k, n,k, desc1, desc2, n,k, rows,n];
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
        std::printf("int4 LUT model compiled\n");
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
        id xo = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(NSClassFromString(@"_ANEIOSurfaceObject"), @selector(objectWithIOSurface:), xi);
        id yoObj = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(NSClassFromString(@"_ANEIOSurfaceObject"), @selector(objectWithIOSurface:), yo);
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
            const size_t e = size_t(j);
            const int index = (idx[e/2] >> (4*(e%2))) & 15;
            __fp16 lv, xv;
            std::memcpy(&lv, &lut[index], 2);
            std::memcpy(&xv, &x[j], 2);
            expect += double(lv)*double(xv);
        }
        __fp16 first;
        std::memcpy(&first, &got[0], 2);
        std::printf("int4 y[0]=%g expect=%g\n", double(first), expect);
        std::vector<double> us;
        for (int t = 0; t < 20; ++t) {
            auto start = std::chrono::steady_clock::now();
            [model evaluateWithQoS:21 options:@{} request:request error:&error];
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count());
        }
        std::printf("int4 LUT evaluate: median %.1f us (%.1f GB/s of packed weights)\n", median(us), (idx_bytes/1e9)/(median(us)/1e6));
        CFRelease(xi); CFRelease(yo);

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
        std::printf("runtime fp16 evaluate: median %.1f us (%.1f GB/s)\n", median(rus), (n*k*2.0/1e9)/(median(rus)/1e6));
        freeane_weight_free(p);
        freeane_close(d);
    }
}
