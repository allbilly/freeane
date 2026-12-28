// Probe: compile a fused FFN block (up/gate/silu/mul/down) as one ANE program.
// Build from the FreeANE root with:
//   clang++ -std=c++17 -fobjc-arc -O2 scripts/macos_ffn_probe.mm \
//       -framework Foundation -framework IOSurface -o /tmp/ffn_probe
// It uses the private AppleNeuralEngine classes directly and runs on macOS only.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include <algorithm>
#include <chrono>
#include <dlfcn.h>
#include <objc/message.h>
#include <sys/stat.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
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

struct surface {
    IOSurfaceRef ref = nullptr;
    size_t stride = 0, width = 0, height = 0;
    ~surface() { if (ref) CFRelease(ref); }
    id bind(NSDictionary * desc, size_t rows, size_t cols) {
        height = rows; width = cols*2;
        stride = [desc[@"RowStride"] unsignedLongLongValue];
        size_t bytes = [desc[@"BatchStride"] unsignedLongLongValue];
        if (![desc[@"Type"] isEqual:@"Float16"] || [desc[@"Channels"] intValue] != 1 ||
            [desc[@"Height"] unsignedLongLongValue] != rows || [desc[@"Width"] unsignedLongLongValue] != cols ||
            stride < width || bytes > (256u<<20) || stride > bytes/rows) return nil;
        ref = IOSurfaceCreate((__bridge CFDictionaryRef)@{
            (__bridge id)kIOSurfaceWidth:@(bytes), (__bridge id)kIOSurfaceHeight:@1,
            (__bridge id)kIOSurfaceBytesPerElement:@1, (__bridge id)kIOSurfaceBytesPerRow:@(bytes),
            (__bridge id)kIOSurfaceAllocSize:@(bytes)});
        return ref ? [NSClassFromString(@"_ANEIOSurfaceObject") objectWithIOSurface:ref] : nil;
    }
    void write(const void * data) {
        IOSurfaceLock(ref, 0, nullptr);
        auto base = static_cast<char *>(IOSurfaceGetBaseAddress(ref));
        for (size_t i = 0; i < height; ++i) std::memcpy(base+i*stride, static_cast<const char *>(data)+i*width, width);
        IOSurfaceUnlock(ref, 0, nullptr);
    }
    void read(void * data) {
        IOSurfaceLock(ref, kIOSurfaceLockReadOnly, nullptr);
        auto base = static_cast<char *>(IOSurfaceGetBaseAddress(ref));
        for (size_t i = 0; i < height; ++i) std::memcpy(static_cast<char *>(data)+i*width, base+i*stride, width);
        IOSurfaceUnlock(ref, kIOSurfaceLockReadOnly, nullptr);
    }
};

int main() {
    @autoreleasepool {
        dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        const int rows = 32, n = 576, k = 576;
        NSString * mil = [NSString stringWithFormat:
            @"program(1.3) {\n"
             " func main<ios18>(tensor<fp16,[1,1,%d,%d]> x, tensor<fp16,[1,1,%d,%d]> wg, tensor<fp16,[1,1,%d,%d]> wu, tensor<fp16,[1,1,%d,%d]> wd) {\n"
             " bool tx = const()[name=string(\"tx\"), val=bool(false)];\n"
             " bool ty = const()[name=string(\"ty\"), val=bool(true)];\n"
             " tensor<fp16,[1,1,%d,%d]> g = matmul(x=x,y=wg,transpose_x=tx,transpose_y=ty)[name=string(\"g\")];\n"
             " tensor<fp16,[1,1,%d,%d]> u = matmul(x=x,y=wu,transpose_x=tx,transpose_y=ty)[name=string(\"u\")];\n"
             " tensor<fp16,[1,1,%d,%d]> sg = sigmoid(x=g)[name=string(\"sg\")];\n"
             " tensor<fp16,[1,1,%d,%d]> a = mul(x=g,y=sg)[name=string(\"a\")];\n"
             " tensor<fp16,[1,1,%d,%d]> b = mul(x=a,y=u)[name=string(\"b\")];\n"
             " tensor<fp16,[1,1,%d,%d]> y = matmul(x=b,y=wd,transpose_x=tx,transpose_y=ty)[name=string(\"y\")];\n"
             " } -> (y);\n}\n", rows,k,n,k,n,k,n,k, rows,n, rows,n, rows,n, rows,n, rows,n, rows,n];
        NSData * text = [mil dataUsingEncoding:NSUTF8StringEncoding];
        id desc = [NSClassFromString(@"_ANEInMemoryModelDescriptor") modelWithMILText:text weights:@{} optionsPlist:nil];
        id model = [NSClassFromString(@"_ANEInMemoryModel") inMemoryModelWithDescriptor:desc];
        if (!model) { std::printf("descriptor nil\n"); return 1; }
        NSString * path = [NSTemporaryDirectory() stringByAppendingPathComponent:[model hexStringIdentifier]];
        mkdir(path.fileSystemRepresentation, 0700);
        [text writeToFile:[path stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        NSError * error = nil;
        if (![model compileWithQoS:21 options:@{} error:&error]) { std::printf("compile FAILED %s\n", error.localizedDescription.UTF8String); return 1; }
        if (![model loadWithQoS:21 options:@{} error:&error]) { std::printf("load FAILED %s\n", error.localizedDescription.UTF8String); return 1; }
        NSDictionary * net = [[model modelAttributes][@"NetworkStatusList"] firstObject];
        NSArray * symbols = [model modelAttributes][@"ANEFModelDescription"][@"kANEFModelInputSymbolsArrayKey"];
        std::printf("MIL compiled\n");

        const char * names[] = {"x", "wg", "wu", "wd"};
        std::vector<std::unique_ptr<surface>> inputs;
        NSMutableArray * objs = [NSMutableArray array];
        NSMutableArray * indices = [NSMutableArray array];
        for (NSDictionary * port in net[@"LiveInputList"]) {
            const char * name = [port[@"Name"] UTF8String];
            int which = -1;
            for (int i = 0; i < 4; ++i) if (!std::strcmp(name, names[i])) which = i;
            if (which < 0) { std::printf("unexpected port %s\n", name); return 1; }
            auto s = std::make_unique<surface>();
            const size_t r = which ? n : rows, c = k;
            id obj = s->bind(port, r, c);
            if (!obj) { std::printf("bind %s failed\n", name); return 1; }
            inputs.push_back(std::move(s));
            [objs addObject:obj];
            [indices addObject:@([symbols indexOfObject:port[@"Symbol"]])];
        }
        surface out;
        NSDictionary * outPort = [net[@"LiveOutputList"] firstObject];
        id outObj = out.bind(outPort, rows, n);
        if (!outObj || inputs.size() != 4) { std::printf("output bind failed\n"); return 1; }
        id request = ((id(*)(Class,SEL,id,id,id,id,id))objc_msgSend)(NSClassFromString(@"_ANERequest"),
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:procedureIndex:),
            objs, indices, @[outObj], @[@0], @0);

        std::vector<uint16_t> x(size_t(rows)*k), wg(size_t(n)*k), wu(size_t(n)*k), wd(size_t(n)*k);
        for (size_t i = 0; i < x.size(); ++i) x[i] = 0x3200 | (i % 64); // small values
        for (size_t i = 0; i < wg.size(); ++i) { wg[i] = 0x2a00 | (i % 32); wu[i] = 0x2c00 | (i % 32); wd[i] = 0x2800 | (i % 32); }
        inputs[0]->write(x.data());
        inputs[1]->write(wg.data());
        inputs[2]->write(wu.data());
        inputs[3]->write(wd.data());
        if (![model evaluateWithQoS:21 options:@{} request:request error:&error]) { std::printf("evaluate FAILED %s\n", error.localizedDescription.UTF8String); return 1; }
        std::vector<uint16_t> y(size_t(rows)*n);
        out.read(y.data());
        int nonzero = 0; bool finite = true;
        for (uint16_t v : y) { nonzero += v != 0; __fp16 h; std::memcpy(&h, &v, 2); finite = finite && std::isfinite(float(h)); }
        std::printf("evaluate OK, y nonzero %d/%zu, finite %d\n", nonzero, y.size(), finite);

        std::vector<double> us;
        for (int t = 0; t < 60; ++t) {
            auto start = std::chrono::steady_clock::now();
            [model evaluateWithQoS:21 options:@{} request:request error:&error];
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count());
        }
        std::sort(us.begin(), us.end());
        std::printf("fused FFN evaluate: median %.1f us (best %.1f)\n", us[us.size()/2], us.front());
    }
}
