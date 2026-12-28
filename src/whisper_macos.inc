#include "freeane_whisper.h"
#include <fstream>

struct freeane_encoder {
    program net;
    surface pos;
    id request = nil;
    size_t state;
};

freeane_encoder * freeane_encoder_open(const char * dir, int state, int layers) try {
    if (!dir || !*dir || !((state == 384 && layers == 4) || (state == 512 && layers == 6) ||
                           (state == 768 && layers == 12))) return nullptr;
    std::unique_ptr<freeane_device, decltype(&freeane_close)> device(freeane_open(), freeane_close);
    if (!device) return nullptr;
    @autoreleasepool {
        @try {
            auto e = std::make_unique<freeane_encoder>();
            e->state = state;
            auto & p = e->net;
            NSString * root = [NSString stringWithUTF8String:dir];
            auto file = [&](NSString * name) {
                return [NSData dataWithContentsOfFile:[root stringByAppendingPathComponent:name]];
            };
            std::ifstream ports(std::string(dir)+"/ports.txt");
            std::string mel, pos, out;
            size_t a,b,c;
            NSData * positions = file(@"pos.f16");
            if (!(ports >> mel >> a >> pos >> b >> out >> c) || a != 240000 ||
                b != state*1500u || c != b || positions.length != b*2) return nullptr;
            NSData * text = file(@"model.mil"), * blob = file(@"weights.bin");
            if (!text.length || !blob.length || !p.compile(text,blob)) return nullptr;
            NSDictionary * attrs = [p.model modelAttributes];
            NSDictionary * net = [attrs[@"NetworkStatusList"] firstObject];
            NSArray * symbols = attrs[@"ANEFModelDescription"][@"kANEFModelInputSymbolsArrayKey"];
            NSArray * outputs = net[@"LiveOutputList"];
            if (symbols.count != 2 || outputs.count != 1) return nullptr;
            id z = nil;
            for (NSDictionary * port in net[@"LiveInputList"]) {
                NSUInteger i = [symbols indexOfObject:port[@"Symbol"]];
                if (i >= 2) return nullptr;
                if ([port[@"Name"] isEqual:@(mel.c_str())]) {
                    p.ix = i;
                    p.x = p.lhs.bind(port,1,3000,80);
                } else if ([port[@"Name"] isEqual:@(pos.c_str())]) {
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
