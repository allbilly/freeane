#include "freeane_whisper.h"
#include <fstream>

struct freeane_encoder {
    program net;
    surface pos;
    id request = nil;
    size_t state;
};

static freeane_encoder * bind_encoder(int state, NSString * mel, NSString * pos,
                                     NSData * positions, NSData * text, NSData * blob) try {
    if (positions.length != state*3000u || !text.length || !blob.length) return nullptr;
    std::unique_ptr<freeane_device, decltype(&freeane_close)> device(freeane_open(), freeane_close);
    if (!device) return nullptr;
    @autoreleasepool {
        @try {
            auto e = std::make_unique<freeane_encoder>();
            e->state = state;
            auto & p = e->net;
            if (!p.compile(text,blob)) return nullptr;
            NSDictionary * attrs = [p.model modelAttributes];
            NSDictionary * net = [attrs[@"NetworkStatusList"] firstObject];
            NSArray * symbols = attrs[@"ANEFModelDescription"][@"kANEFModelInputSymbolsArrayKey"];
            NSArray * outputs = net[@"LiveOutputList"];
            if (symbols.count != 2 || outputs.count != 1) return nullptr;
            id z = nil;
            for (NSDictionary * port in net[@"LiveInputList"]) {
                NSUInteger i = [symbols indexOfObject:port[@"Symbol"]];
                if (i >= 2) return nullptr;
                if ([port[@"Name"] isEqual:mel]) {
                    p.ix = i;
                    p.x = p.lhs.bind(port,1,3000,80);
                } else if ([port[@"Name"] isEqual:pos]) {
                    p.iw = i;
                    z = e->pos.bind(port,1,1500,state);
                } else return nullptr;
            }
            p.y = p.result.bind(outputs[0],1500,state);
            if (!p.x || !z || !p.y || p.ix == p.iw) {
                NSLog(@"FreeANE invalid ports: %@ %@", net[@"LiveInputList"], outputs);
                return nullptr;
            }
            if (!e->pos.transfer(const_cast<void *>(positions.bytes),false,state)) return nullptr;
            e->request = [api(@"_ANERequest") requestWithInputs:@[p.x,z] inputIndices:@[@(p.ix),@(p.iw)]
                outputs:@[p.y] outputIndices:@[@0] procedureIndex:@0];
            return e->request ? e.release() : nullptr;
        } @catch (NSException * ex) { NSLog(@"FreeANE encoder: %@",ex); return nullptr; }
    }
} catch (...) { return nullptr; }

#ifdef FREEANE_WHISPER_MIL
freeane_encoder * freeane_encoder_open(const char * dir, int state, int layers) try {
    if (!dir || !*dir || !((state == 384 && layers == 4) || (state == 512 && layers == 6) ||
                           (state == 768 && layers == 12))) return nullptr;
    @autoreleasepool {
        NSString * root = [NSString stringWithUTF8String:dir];
        auto file = [&](NSString * name) {
            return [NSData dataWithContentsOfFile:[root stringByAppendingPathComponent:name]];
        };
        std::ifstream ports(std::string(dir)+"/ports.txt");
        std::string mel, pos, out;
        size_t a,b,c;
        if (!(ports >> mel >> a >> pos >> b >> out >> c) || a != 240000 ||
            b != state*1500u || c != b) return nullptr;
        return bind_encoder(state,@(mel.c_str()),@(pos.c_str()),file(@"pos.f16"),file(@"model.mil"),file(@"weights.bin"));
    }
} catch (...) { return nullptr; }

int freeane_encoder_run(freeane_encoder * e, const float * x, size_t nx, float * y, size_t ny) {
    if (!e || !x || !y || nx != 240000 || ny != 1500*e->state) return 0;
    auto & p = e->net;
    @autoreleasepool {
        @try {
            if (!p.lhs.mapped(0,[&](__fp16 * d,size_t stride) {
                for (size_t i=0;i<80;i++) for(size_t j=0;j<3000;j++) d[i*stride+j]=x[i*3000+j];
                return true;
            })) return 0;
            NSError * err = nil;
            if (![p.model evaluateWithQoS:21 options:@{} request:e->request error:&err]) {
                NSLog(@"FreeANE encoder: %@",err);
                return 0;
            }
            return p.result.mapped(kIOSurfaceLockReadOnly,[&](__fp16 * d,size_t stride) {
                for(size_t i=0;i<1500;i++) for(size_t j=0;j<e->state;j++) y[i*e->state+j]=d[i*stride+j];
                return true;
            });
        } @catch (NSException * ex) { NSLog(@"FreeANE encoder: %@",ex); return 0; }
    }
}
void freeane_encoder_close(freeane_encoder * e) { delete e; }
#endif

// Upstream whisper.cpp has already converted the mel to FP16.
extern "C" int freeane_encoder_half(freeane_encoder * e, uint16_t * x, uint16_t * y) {
    if (!e || !x || !y) return 0;
    auto & p = e->net;
    @autoreleasepool {
        @try {
            return p.lhs.transfer(x,false,80) &&
                   [p.model evaluateWithQoS:21 options:@{} request:e->request error:nullptr] &&
                   p.result.transfer(y,true,1500);
        } @catch (NSException * ex) { NSLog(@"FreeANE encoder: %@",ex); return 0; }
    }
}

#ifdef FREEANE_NATIVE_GRAPH
#include "whisper_graph.h"
struct whisper_graph : std::unique_ptr<freeane_encoder> {
    using std::unique_ptr<freeane_encoder>::unique_ptr;
};
whisper_graph * whisper_graph_bind(int d, const char * text, size_t n, const void * blob,
                                   size_t bytes, const uint16_t * positions) {
    @autoreleasepool {
        auto * e = bind_encoder(d,@"mel",@"pos",
                [NSData dataWithBytes:positions length:d*3000u],
                [NSData dataWithBytes:text length:n],
                [NSData dataWithBytes:blob length:bytes]);
        if (!e) return nullptr;
        auto * graph = new (std::nothrow) whisper_graph(e);
        if (!graph) delete e;
        return graph;
    }
}
int whisper_graph_run(whisper_graph * g, uint16_t * x, uint16_t * y) {
    return g && freeane_encoder_half(g->get(),x,y);
}
void whisper_graph_free(whisper_graph * g) { delete g; }

struct whisper_segment {
    program net;
    id request = nil;
    int width;
};

whisper_segment * whisper_segment_bind(int d, const char * text, size_t n, const void * blob, size_t bytes) {
    @autoreleasepool {
        @try {
            auto a = std::make_unique<whisper_segment>();
            auto & p = a->net;
            a->width = d;
            if (!p.compile([NSData dataWithBytes:text length:n], [NSData dataWithBytes:blob length:bytes])) return nullptr;
            NSDictionary * net = [[p.model modelAttributes][@"NetworkStatusList"] firstObject];
            NSArray * inputs = net[@"LiveInputList"], * outputs = net[@"LiveOutputList"];
            if (inputs.count != 1 || outputs.count != 1) return nullptr;
            p.x = p.lhs.bind(inputs[0],1500,d);
            p.y = p.result.bind(outputs[0],1500,d);
            if (!p.x || !p.y) return nullptr;
            a->request = [api(@"_ANERequest") requestWithInputs:@[p.x] inputIndices:@[@0]
                        outputs:@[p.y] outputIndices:@[@0] procedureIndex:@0];
            return a->request ? a.release() : nullptr;
        } @catch (NSException * ex) { NSLog(@"FreeANE segment bind: %@",ex); return nullptr; }
    }
}

bool whisper_segment_run(whisper_segment * a, freeane_device * dev, const float * input,
                           float * residual, const float * bias) {
    std::lock_guard<std::mutex> lock(dev->mutex);
    auto & p = a->net;
    const int d = a->width;
    @autoreleasepool {
        @try {
            if (!p.lhs.mapped(0,[&](__fp16 * dst,size_t stride) {
                for (int i=0;i<1500;++i) for (int j=0;j<d;++j) dst[i*stride+j] = input[i*d+j];
                return true;
            })) return false;
            NSError * error = nil;
            if (![p.model evaluateWithQoS:21 options:@{} request:a->request error:&error]) {
                NSLog(@"FreeANE segment: %@",error);
                return false;
            }
            ++dev->submissions;
            return p.result.mapped(kIOSurfaceLockReadOnly,[&](const __fp16 * src,size_t stride) {
                // Preserve the measured FP32 order; rounding the biased
                // projection to half before the residual loses precision.
                for (int i=0;i<1500;++i) for (int j=0;j<d;++j)
                    residual[i*d+j] = (residual[i*d+j] + float(src[i*stride+j])) + bias[j];
                return true;
            });
        } @catch (NSException * ex) { NSLog(@"FreeANE segment: %@",ex); return false; }
    }
}

void whisper_segment_free(whisper_segment * a) { delete a; }
#endif

#ifdef FREEANE_WHISPER_MIL
struct freeane_ffn {
    program net;
    id request = nil;
    size_t d;
};

freeane_ffn * freeane_ffn_open(int d, const void * up, const float * bias, const void * down) try {
    if ((d != 384 && d != 512 && d != 768) || !up || !down || !bias) return nullptr;
    std::unique_ptr<freeane_device, decltype(&freeane_close)> device(freeane_open(), freeane_close);
    if (!device) return nullptr;
    @autoreleasepool {
        @try {
            auto f = std::make_unique<freeane_ffn>();
            f->d = d;
            auto & p = f->net;
            uint32_t header[16] = {3, 2};
            NSMutableData * blob = [NSMutableData dataWithBytes:header length:64];
            auto append = [&](const void * src, size_t bytes) {
                const uint64_t offset = blob.length;
                uint64_t meta[8] = {0x1deadbeefULL, bytes, offset+64};
                [blob appendBytes:meta length:64];
                [blob appendBytes:src length:bytes];
                return (unsigned)offset;
            };
            const int h = 4*d;
            std::vector<__fp16> b(h);
            for (int i=0; i<h; ++i) b[i] = bias[i];
            unsigned u = append(up, 2*d*h);
            unsigned v = append(b.data(), 2*h);
            unsigned w = append(down, 2*d*h);
            NSString * mil = [NSString stringWithFormat:
                @"program(1.3) {\n func main<ios18>(tensor<fp16,[1,1,1500,%d]> x) {\n"
                 " bool tx = const()[name=string(\"tx\"),val=bool(false)];\n"
                 " bool ty = const()[name=string(\"ty\"),val=bool(true)];\n"
                 " tensor<fp16,[%d,%d]> u = const()[name=string(\"u\"),val=tensor<fp16,[%d,%d]>(BLOBFILE(path=string(\"@model_path/weights.bin\"),offset=uint64(%u)))];\n"
                 " tensor<fp16,[%d]> b = const()[name=string(\"b\"),val=tensor<fp16,[%d]>(BLOBFILE(path=string(\"@model_path/weights.bin\"),offset=uint64(%u)))];\n"
                 " tensor<fp16,[%d,%d]> w = const()[name=string(\"w\"),val=tensor<fp16,[%d,%d]>(BLOBFILE(path=string(\"@model_path/weights.bin\"),offset=uint64(%u)))];\n"
                 " tensor<fp16,[1,1,1500,%d]> a = matmul(x=x,y=u,transpose_x=tx,transpose_y=ty)[name=string(\"a\")];\n"
                 " tensor<fp16,[1,1,1500,%d]> c = add(x=a,y=b)[name=string(\"c\")];\n"
                 " string mode = const()[name=string(\"mode\"),val=string(\"EXACT\")];\n"
                 " tensor<fp16,[1,1,1500,%d]> g = gelu(x=c,mode=mode)[name=string(\"g\")];\n"
                 " tensor<fp16,[1,1,1500,%d]> y = matmul(x=g,y=w,transpose_x=tx,transpose_y=ty)[name=string(\"y\")];\n"
                 " } -> (y);\n}\n",d,h,d,h,d,u,h,h,v,d,h,d,h,w,h,h,h,d];
            if (!p.compile([mil dataUsingEncoding:NSUTF8StringEncoding],blob)) return nullptr;
            NSDictionary * net = [[p.model modelAttributes][@"NetworkStatusList"] firstObject];
            p.x = p.lhs.bind([net[@"LiveInputList"] firstObject],1500,d);
            p.y = p.result.bind([net[@"LiveOutputList"] firstObject],1500,d);
            if (!p.x || !p.y) return nullptr;
            f->request = [api(@"_ANERequest") requestWithInputs:@[p.x] inputIndices:@[@0]
                outputs:@[p.y] outputIndices:@[@0] procedureIndex:@0];
            return f->request ? f.release() : nullptr;
        } @catch (NSException * ex) { NSLog(@"FreeANE FFN: %@",ex); return nullptr; }
    }
} catch (...) { return nullptr; }

int freeane_ffn_run(freeane_ffn * f, const float * x, float * y, size_t n) {
    if (!f || !x || !y || n != 1500*f->d) return 0;
    auto & p = f->net;
    @autoreleasepool {
        @try {
            if (!p.lhs.mapped(0,[&](__fp16 * ptr, size_t stride) {
                for (size_t i=0;i<1500;i++) for(size_t j=0;j<f->d;j++) ptr[i*stride+j]=x[i*f->d+j];
                return true;
            })) return 0;
            if (![p.model evaluateWithQoS:21 options:@{} request:f->request error:nullptr]) return 0;
            return p.result.mapped(kIOSurfaceLockReadOnly,[&](__fp16 * ptr, size_t stride) {
                for (size_t i=0;i<1500;i++) for(size_t j=0;j<f->d;j++) y[i*f->d+j]=ptr[i*stride+j];
                return true;
            });
        } @catch (NSException * ex) { NSLog(@"FreeANE FFN: %@",ex); return 0; }
    }
}
void freeane_ffn_close(freeane_ffn * f) { delete f; }
#endif
