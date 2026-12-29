// T8103 only. QKV and FFN use committed commands; generate the attention
// head at load time to select one or three query tiles per submission.
#include <cerrno>
#include <sys/stat.h>
namespace programs {
#include "h13g_programs.inc"
}

int layer_index(const std::string & key) {
    const auto dot = key.find('.', 7);
    if (dot == std::string::npos) return -1;
    return std::stoi(key.substr(7, dot - 7));
}

// Diagnostic only: write the exact BAR 0 payload and bootstrap used by a
// program. Normal inference does not need these files.
void dump_program(const std::string & label, const unsigned char * bar0, size_t bar_bytes,
                  const unsigned char * bootstrap, size_t bootstrap_bytes,
                  unsigned td_count, unsigned tsk_size, unsigned td_size,
                  size_t coeff_offset, size_t coeff_bytes) {
    const char * dir = std::getenv("FREEANE_H13G_DUMP_DIR");
    if (!dir || !*dir) return;
    if (mkdir(dir, 0777) && errno != EEXIST) {
        std::fprintf(stderr, "FreeANE: cannot create dump directory %s\n", dir);
        check(false);
    }
    auto write = [&](const char * suffix, const void * data, size_t bytes) {
        const std::string path = std::string(dir) + "/" + label + suffix;
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out.write(reinterpret_cast<const char *>(data), bytes)) {
            std::fprintf(stderr, "FreeANE: cannot write %s\n", path.c_str());
            check(false);
        }
    };
    write(".bar0.bin", bar0, bar_bytes);
    write(".bootstrap.bin", bootstrap, bootstrap_bytes);
    const std::string manifest = std::string(dir) + "/" + label + ".txt";
    std::ofstream txt(manifest, std::ios::trunc);
    if (!txt) {
        std::fprintf(stderr, "FreeANE: cannot write %s\n", manifest.c_str());
        check(false);
    }
    txt << "label " << label << "\n"
        << "td_count " << td_count << "\n"
        << "td_size " << td_size << "\n"
        << "tsk_size " << tsk_size << "\n"
        << "coeff_offset " << coeff_offset << "\n"
        << "coeff_bytes " << coeff_bytes << "\n";
    if (!txt) check(false);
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
    void build(const unsigned char (&cmd)[N], const void * data, size_t bytes, int count, const std::string & label) {
        // The Linux UAPI derives BAR 1 from BAR 0 + round_up(tsk_size,16).
        static_assert(N >= 504);
        build_bytes(cmd,N,data,bytes,count,label);
    }
    void build_bytes(const unsigned char *cmd, size_t length, const void *data,
                     size_t bytes, int count, const std::string &label) {
        check(length >= 504);
        const size_t offset = (length+15)&~size_t(15);
        allocate(0,offset+bytes+1);
        auto * p = static_cast<unsigned char *>(bars[0].data);
        std::memcpy(p,cmd,length);
        std::memcpy(p+offset,data,bytes);
        request.tsk_size = offset;
        request.td_count = count;
        request.td_size = 504;
        check(bootstrap.allocate(h13g_segment_fd(device),request.td_size));
        std::memcpy(bootstrap.data,cmd,request.td_size);
        static_cast<unsigned char *>(bootstrap.data)[2] = 0x40;
        request.btsp_handle = bootstrap.bo.handle;
        dump_program(label, p, offset + bytes, static_cast<unsigned char *>(bootstrap.data),
                     request.td_size, count, offset, request.td_size, offset, bytes);
    }
    __fp16 * port(int bank) const { return static_cast<__fp16 *>(bars[bank].data); }
    void run() const {
        if (!h13g_segment_submit(device,request)) {
            const char * stage = request.td_count==4 ? "QKV" : request.td_count>=h13g::head_tasks ? "attention" : "FFN";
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
    int tiles_per_run = 1;
    Linear out;
    int d, layer;
    RegisterAttention(freeane_device * dev, Model & m, const std::string & key, int width)
        : qkv(dev), head(dev), out(dev,m,key+"attn.out",width,width,false,1.f/64), d(width), layer(layer_index(key)) {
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
        if (d==384) qkv.build(programs::qkv384,packed.data(),packed.size()*2,4, "blocks."+std::to_string(layer)+".qkv");
        else qkv.build(programs::qkv512,packed.data(),packed.size()*2,4, "blocks."+std::to_string(layer)+".qkv");
        qkv.allocate(3,d*3008);
        qkv.allocate(4,d*S*2);
        qkv.allocate(5,3*d*3008);
        const char *chain = std::getenv("FREEANE_H13G_CHAIN_HEAD");
        const char *confirm = std::getenv("FREEANE_H13G_CHAIN_HEAD_CONFIRM");
        // The 69-task chained head wedged the driver on 2026-12-29; require
        // a second explicit confirmation before any multi-tile submission.
        if (chain && !std::strcmp(chain,"1") && confirm && !std::strcmp(confirm,"1"))
            tiles_per_run = h13g::head_tiles;
        const auto program = h13g::head_program(tiles_per_run > 1);
        head.build_bytes(program.command.data(),program.command.size(),program.data.data(),
                         program.data.size(),h13g::head_tasks*tiles_per_run,
                         "blocks."+std::to_string(layer)+".head");
        head.allocate(2,512);
        head.allocate(3,192000+1504000);
        for (int bank : {4,5}) head.allocate(bank,H*3008);
        for (int bank : {6,7}) head.allocate(bank,h13g::head_tile_bytes*tiles_per_run);
        if (tiles_per_run > 1)
            std::fprintf(stderr,"FreeANE chained head: layer=%d tasks=%u\n",layer,head.request.td_count);
    }
    void run(const Vec & x, Vec & residual, Vec & merged, Vec & tmp) const {
#ifdef FREEANE_WHISPER_PROFILE
        double qkv_copy = 0, qkv_submit = 0, head_copy = 0, head_submit = 0, merge = 0, out_proj = 0, residual_ms = 0;
        auto stage_begin = Clock::now();
#endif
        for (int i=0;i<S*d;++i) qkv.port(4)[i] = x[i];
#ifdef FREEANE_WHISPER_PROFILE
        qkv_copy = Ms(Clock::now()-stage_begin).count();
        stage_begin = Clock::now();
#endif
        qkv.run();
#ifdef FREEANE_WHISPER_PROFILE
        qkv_submit = Ms(Clock::now()-stage_begin).count();
        stage_begin = Clock::now();
#endif
        merged.resize(S*d);
        for (int h=0;h<d;h+=H) {
#ifdef FREEANE_WHISPER_PROFILE
            stage_begin = Clock::now();
#endif
            auto * q = qkv.port(5)+h*1504;
            std::memcpy(head.port(4),q+2*d*1504,H*3008);
            std::memcpy(head.port(5),q+d*1504,H*3008);
            for (int t=0;t<S;t+=500*tiles_per_run) {
                for (int tile=0;tile<tiles_per_run;++tile)
                    for (int j=0;j<H;++j)
                        std::memcpy(head.port(6)+tile*h13g::head_tile_bytes+512*j,q+1504*j+t+500*tile,1000);
#ifdef FREEANE_WHISPER_PROFILE
                head_copy += Ms(Clock::now()-stage_begin).count();
                stage_begin = Clock::now();
#endif
                head.run();
#ifdef FREEANE_WHISPER_PROFILE
                head_submit += Ms(Clock::now()-stage_begin).count();
                stage_begin = Clock::now();
#endif
                // Interleave four channels while widening the tile to FP32.
                for (int tile=0;tile<tiles_per_run;++tile)
                for (int j=0;j<H;j+=4) for (int i=0;i<500;i+=4) {
                    const auto * p = head.port(7)+tile*h13g::head_tile_bytes+512*j+i;
                    auto a = vtrn_f16(vld1_f16(p),vld1_f16(p+512));
                    auto b = vtrn_f16(vld1_f16(p+1024),vld1_f16(p+1536));
                    float * dst = merged.data()+(t+500*tile+i)*d+h+j;
                    for (int k=0;k<2;++k) {
                        auto x0 = vreinterpret_u32_f16(a.val[k]);
                        auto x1 = vreinterpret_u32_f16(b.val[k]);
                        vst1q_f32(dst+k*d,vcvt_f32_f16(vreinterpret_f16_u32(vzip1_u32(x0,x1))));
                        vst1q_f32(dst+(k+2)*d,vcvt_f32_f16(vreinterpret_f16_u32(vzip2_u32(x0,x1))));
                    }
                }
#ifdef FREEANE_WHISPER_PROFILE
                merge += Ms(Clock::now()-stage_begin).count();
                stage_begin = Clock::now();
#endif
            }
        }
        tmp.resize(S*d);
#ifdef FREEANE_WHISPER_PROFILE
        stage_begin = Clock::now();
#endif
        check(freeane_run(out.w.get(),S,merged.data(),tmp.data()));
#ifdef FREEANE_WHISPER_PROFILE
        out_proj = Ms(Clock::now()-stage_begin).count();
        stage_begin = Clock::now();
#endif
        for (int i=0;i<S*d;i+=d) for (int j=0;j<d;++j)
            residual[i+j] = (residual[i+j]+tmp[i+j])+out.bias[j];
#ifdef FREEANE_WHISPER_PROFILE
        residual_ms = Ms(Clock::now()-stage_begin).count();
        std::fprintf(stderr,"WhisperRegister layer=%d d=%d kind=attention qkv_copy=%.5f qkv=%.5f head_copy=%.5f head=%.5f merge=%.5f out=%.5f residual=%.5f tiles=%d\n",
                     layer,d,qkv_copy,qkv_submit,head_copy,head_submit,merge,out_proj,residual_ms,(d/H)*3);
#endif
    }
};

struct RegisterFFN {
    RegisterProgram program;
    Vec bias;
    int layer;
    RegisterFFN(freeane_device * dev, Model & m, const std::string & key, int d)
        : program(dev), bias(m.values(key+"mlp.2.bias",d)), layer(layer_index(key)) {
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
        if (d==384) program.build(programs::ffn384,packed.data(),packed.size()*2,5, "blocks."+std::to_string(layer)+".ffn");
        else program.build(programs::ffn512,packed.data(),packed.size()*2,6, "blocks."+std::to_string(layer)+".ffn");
        program.allocate(3,d*(S*8+3008));
        for (int bank : {4,5}) program.allocate(bank,d*S*2);
    }
    void run(const Vec & x, Vec & residual) const {
#ifdef FREEANE_WHISPER_PROFILE
        auto stage_begin = Clock::now();
#endif
        for (size_t i=0;i<x.size();++i) program.port(4)[i] = x[i];
#ifdef FREEANE_WHISPER_PROFILE
        const double copy_ms = Ms(Clock::now()-stage_begin).count();
        stage_begin = Clock::now();
#endif
        program.run();
#ifdef FREEANE_WHISPER_PROFILE
        const double submit_ms = Ms(Clock::now()-stage_begin).count();
        stage_begin = Clock::now();
#endif
        const auto * y = program.port(5);
        const size_t d = bias.size();
        for (size_t i=0;i<x.size();i+=d) for (size_t j=0;j<d;++j)
            residual[i+j] = (residual[i+j]+float(y[i+j]))+bias[j];
#ifdef FREEANE_WHISPER_PROFILE
        std::fprintf(stderr,"WhisperRegister layer=%d d=%d kind=ffn copy=%.5f submit=%.5f residual=%.5f\n",
                     layer,int(d),copy_ms,submit_ms,Ms(Clock::now()-stage_begin).count());
#endif
    }
};
