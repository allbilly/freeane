// T8103 only. Command bytes are generated at build time from geometry.
namespace programs {
#include "h13g_programs.inc"
}

struct RegisterProgram {
    h13g::buffer bars[8], bootstrap;
    h13g::submit request{};
    freeane_device * device;
    explicit RegisterProgram(freeane_device * d) : device(d) {}
    void allocate(int bank, size_t bytes) {
        check(bars[bank].allocate(h13g_segment_fd(device),bytes));
        std::memset(bars[bank].data,0,bytes);
        request.handles[bank] = bars[bank].bo.handle;
    }
    template<size_t N>
    void build(const unsigned char (&cmd)[N], const void * data, size_t bytes, int count) {
        // The Linux UAPI derives BAR 1 from BAR 0 + round_up(tsk_size,16).
        constexpr size_t offset = (N+15)&~size_t(15);
        static_assert(N >= 504);
        allocate(0,offset+bytes+1);
        auto * p = static_cast<unsigned char *>(bars[0].data);
        std::memcpy(p,cmd,N);
        std::memcpy(p+offset,data,bytes);
        request.tsk_size = offset;
        request.td_count = count;
        request.td_size = 504;
        check(bootstrap.allocate(h13g_segment_fd(device),request.td_size));
        std::memcpy(bootstrap.data,cmd,request.td_size);
        static_cast<unsigned char *>(bootstrap.data)[2] = 0x40;
        request.btsp_handle = bootstrap.bo.handle;
    }
    __fp16 * port(int bank) const { return static_cast<__fp16 *>(bars[bank].data); }
    void run() const {
        if (!h13g_segment_submit(device,request)) {
            const char * stage = request.td_count==4 ? "QKV" : request.td_count==23 ? "attention tile" : "FFN";
            std::fprintf(stderr,"FreeANE: %s failed (%u tasks)\n",stage,request.td_count);
            check(false);
        }
    }
};

// Channels are distributed across sixteen engines in groups of up to
// sixteen. A 384-channel projection ends with eight channels per engine.
void pack_slice(Half & packed, const Half & matrix, const Vec & bias, int k,
                int start, int n, bool activation) {
    check(matrix.size() >= size_t(start+n)*k && (bias.empty() || bias.size() >= size_t(start+n)));
    for (int engine=0;engine<16;++engine) {
        if (activation) {
            const size_t pos = packed.size();
            packed.resize(pos+64);
            std::memcpy(packed.data()+pos,programs::gelu,128);
        }
        for (int base=0;base<n;base+=256) {
            const int group = std::min(256,n-base)/16;
            const int row = start+base+group*engine;
            if (!bias.empty()) for (int j=0;j<group;++j) {
                __fp16 value = bias[row+j];
                uint16_t bits;
                std::memcpy(&bits,&value,2);
                packed.push_back(bits);
            }
            for (int col=0;col<k;++col) for (int j=0;j<group;++j)
                packed.push_back(matrix[(row+j)*k+col]);
        }
        packed.resize((packed.size()+31)&~size_t(31));
    }
}

struct RegisterAttention {
    RegisterProgram qkv, head;
    Linear out;
    int d;
    RegisterAttention(freeane_device * dev, Model & m, const std::string & key, int width)
        : qkv(dev), head(dev), out(dev,m,key+"attn.out",width,width,false,1.f/64), d(width) {
        Half packed;
        for (std::string name : {"value","key","query"}) {
            const auto prefix = key+"attn."+name;
            auto w = m.matrix(prefix+".weight",d*d);
            auto b = name == "key" ? Vec{} : m.values(prefix+".bias",d);
            if (name == "value") {
                scale_matrix(w,64);
                for (float & v:b) v *= 64;
            }
            pack_slice(packed,w,b,d,0,d,false);
        }
        check(packed.size()*2 == (d==384 ? programs::qkv384_bytes : programs::qkv512_bytes));
        if (d==384) qkv.build(programs::qkv384,packed.data(),packed.size()*2,4);
        else qkv.build(programs::qkv512,packed.data(),packed.size()*2,4);
        qkv.allocate(3,d*3008);
        qkv.allocate(4,d*S*2);
        qkv.allocate(5,3*d*3008);
        head.build(programs::head,programs::softmax,programs::head_bytes,23);
        head.allocate(2,512);
        head.allocate(3,192000+1504000);
        for (int bank : {4,5}) head.allocate(bank,H*3008);
        for (int bank : {6,7}) head.allocate(bank,H*1024);
    }
    void run(const Vec & x, Vec & residual, Vec & merged, Vec & tmp) const {
        for (int i=0;i<S*d;++i) qkv.port(4)[i] = x[i];
        qkv.run();
        merged.resize(S*d);
        for (int h=0;h<d;h+=H) {
            auto * q = qkv.port(5)+h*1504;
            std::memcpy(head.port(4),q+2*d*1504,H*3008);
            std::memcpy(head.port(5),q+d*1504,H*3008);
            for (int t=0;t<S;t+=500) {
                for (int j=0;j<H;++j)
                    std::memcpy(head.port(6)+512*j,q+1504*j+t,1000);
                head.run();
                // Interleave four channels while widening the tile to FP32.
                for (int j=0;j<H;j+=4) for (int i=0;i<500;i+=4) {
                    const auto * p = head.port(7)+512*j+i;
                    auto a = vtrn_f16(vld1_f16(p),vld1_f16(p+512));
                    auto b = vtrn_f16(vld1_f16(p+1024),vld1_f16(p+1536));
                    float * dst = merged.data()+(t+i)*d+h+j;
                    for (int k=0;k<2;++k) {
                        auto x0 = vreinterpret_u32_f16(a.val[k]);
                        auto x1 = vreinterpret_u32_f16(b.val[k]);
                        vst1q_f32(dst+k*d,vcvt_f32_f16(vreinterpret_f16_u32(vzip1_u32(x0,x1))));
                        vst1q_f32(dst+(k+2)*d,vcvt_f32_f16(vreinterpret_f16_u32(vzip2_u32(x0,x1))));
                    }
                }
            }
        }
        tmp.resize(S*d);
        check(freeane_run(out.w.get(),S,merged.data(),tmp.data()));
        for (int i=0;i<S*d;i+=d) for (int j=0;j<d;++j)
            residual[i+j] = (residual[i+j]+tmp[i+j])+out.bias[j];
    }
};

struct RegisterFFN {
    RegisterProgram program;
    Vec bias;
    RegisterFFN(freeane_device * dev, Model & m, const std::string & key, int d)
        : program(dev), bias(m.values(key+"mlp.2.bias",d)) {
        auto up = m.matrix(key+"mlp.0.weight",4*d*d);
        auto add = m.values(key+"mlp.0.bias",4*d);
        auto down = m.matrix(key+"mlp.2.weight",4*d*d);
        Half packed;
        int end = 4*d;
        while (end) {
            const int n = d==384 ? (end==4*d ? 256 : 1280) : (end==4*d ? 512 : 768);
            end -= n;
            pack_slice(packed,up,add,d,end,n,true);
        }
        pack_slice(packed,down,{},4*d,0,256,false);
        pack_slice(packed,down,{},4*d,256,d-256,false);
        check(packed.size()*2 == (d==384 ? programs::ffn384_bytes : programs::ffn512_bytes));
        if (d==384) program.build(programs::ffn384,packed.data(),packed.size()*2,5);
        else program.build(programs::ffn512,packed.data(),packed.size()*2,6);
        program.allocate(3,d*(S*8+3008));
        for (int bank : {4,5}) program.allocate(bank,d*S*2);
    }
    void run(const Vec & x, Vec & residual) const {
        for (size_t i=0;i<x.size();++i) program.port(4)[i] = x[i];
        program.run();
        const auto * y = program.port(5);
        const size_t d = bias.size();
        for (size_t i=0;i<x.size();i+=d) for (size_t j=0;j<d;++j)
            residual[i+j] = (residual[i+j]+float(y[i+j]))+bias[j];
    }
};
