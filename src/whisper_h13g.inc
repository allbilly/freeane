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

float weight_row_limit(const Half & w, int rows, int cols, float safe=16384.f) {
    float bound = 1.f;
    for (int r = 0; r < rows; ++r) {
        float l1 = 0.f;
        for (int c = 0; c < cols; ++c) {
            __fp16 x; std::memcpy(&x, &w[size_t(r)*cols + c], 2);
            l1 += std::fabs(float(x));
        }
        bound = std::max(bound, l1);
    }
    return std::min(16384.f, safe / bound);
}

struct RegisterAttention {
    RegisterProgram qkv, head, out_prog;
    int tiles_per_run = 1;
    std::unique_ptr<Linear> out_kdm;
    Vec out_bias, out_w_inv_scale;
    float out_limit = 16384.f;
    int d, layer;
    Vec v_inv_scale;
    Vec projection_bias;
    Vec qkv_bias; // register path: QKV bias in [Q, K, V] layout, for input-scale compensation
    float projection_limit = 16384.f;
    void unpack_qkv(Vec & values) const {
        values.resize(3*S*d);
        const auto *p = qkv.port(5);
        for (int j=0;j<3*d;++j) {
            const float scale = j>=2*d ? v_inv_scale[j-2*d] : 1.f;
            for (int t=0;t<S;++t) values[t*3*d+j] = float(p[j*1504+t])*scale;
        }
    }
    RegisterAttention(freeane_device * dev, Model & m, const std::string & key, int width,
                      bool host_heads=false)
        : qkv(dev), head(dev), out_prog(dev), out_bias(m.values(key+"attn.out.bias",width)),
          out_w_inv_scale(width, 1.f), d(width), layer(layer_index(key)), v_inv_scale(width, 1.f) {
        // Normalize each V channel by an exact power-of-two factor targeting an L1
        // weight+bias bound of 2048 so every channel stays clear of FP16 underflow
        // inside the ANE head softmax*V accumulation without saturating 65504.
        constexpr float v_target = 2048.f;
        if (host_heads) projection_bias.resize(3*d);
        else qkv_bias.assign(3*d, 0.f);
        Half packed;
        for (std::string name : {"value","key","query"}) {
            const auto prefix = key+"attn."+name;
            auto w = m.matrix(prefix+".weight",d*d);
            auto b = name == "key" ? Vec{} : m.values(prefix+".bias",d);
            if (!host_heads) {
                // Register path: bound input rows by the QKV weight L1 bound so
                // scaled inputs stay clear of FP16 overflow in the QKV program.
                projection_limit = std::min(projection_limit,weight_row_limit(w,d,d,16384.f));
            }
            if (host_heads) {
                projection_limit = std::min(projection_limit,weight_row_limit(w,d,d,32736.f));
                if (!b.empty()) {
                    std::copy(b.begin(),b.end(),projection_bias.begin()+(name=="value" ? 2*d : 0));
                    std::fill(b.begin(),b.end(),0.f);
                }
            } else if (name == "value") {
                for (int row = 0; row < d; ++row) {
                    float l1 = std::fabs(b[row]);
                    for (int col = 0; col < d; ++col) {
                        __fp16 x; std::memcpy(&x, &w[row*d+col], 2);
                        l1 += std::fabs(float(x));
                    }
                    int exp = 0;
                    if (l1 > 0.f) std::frexp(v_target / l1, &exp);
                    exp = std::max(-4, std::min(12, exp));
                    const float s = std::ldexp(1.f, exp);
                    v_inv_scale[row] = std::ldexp(1.f, -exp);
                    b[row] *= s;
                    for (int col = 0; col < d; ++col) {
                        __fp16 x; std::memcpy(&x, &w[row*d+col], 2);
                        x = float(x) * s;
                        check(std::isfinite(float(x)));
                        std::memcpy(&w[row*d+col], &x, 2);
                    }
                }
                // Rescaled V weights (L1 ~2048) dominate the input bound;
                // the pre-rescale limit would overflow FP16 in the QKV device.
                projection_limit = std::min(projection_limit, weight_row_limit(w, d, d, 16384.f));
            }
            if (!host_heads && !b.empty())
                std::copy(b.begin(),b.end(),qkv_bias.begin()+(name=="value" ? 2*d : 0));
            pack_slice(packed,w,b,d,0,d,false);
        }
        check(packed.size()*2 == (d==384 ? programs::qkv384_bytes : programs::qkv512_bytes));
        if (d==384) qkv.build(programs::qkv384,packed.data(),packed.size()*2,4, "blocks."+std::to_string(layer)+".qkv");
        else qkv.build(programs::qkv512,packed.data(),packed.size()*2,4, "blocks."+std::to_string(layer)+".qkv");
        qkv.allocate(3,d*3008);
        qkv.allocate(4,d*S*2);
        qkv.allocate(5,3*d*3008);
        if (d == 384) {
            // Reuse verbatim qkv384 for the attention output projection (slot 1 = no bias;
            // out_bias stays in FP32 on the host) with per-row dynamic scaling matching KDM.
            Half out_packed, zeros(size_t(d)*d, 0);
            Vec zbias(d, 0.f);
            auto ow = m.matrix(key+"attn.out.weight",d*d);
            out_limit = weight_row_limit(ow, d, d, host_heads ? 32736.f : 16384.f);
            pack_slice(out_packed,zeros,zbias,d,0,d,false);
            pack_slice(out_packed,ow,{},d,0,d,false);
            pack_slice(out_packed,zeros,zbias,d,0,d,false);
            check(out_packed.size()*2 == programs::qkv384_bytes);
            out_prog.build(programs::qkv384,out_packed.data(),out_packed.size()*2,4, "blocks."+std::to_string(layer)+".out");
            out_prog.allocate(3,d*3008);
            out_prog.allocate(4,d*S*2);
            out_prog.allocate(5,3*d*3008);
        } else {
            out_kdm = std::make_unique<Linear>(dev,m,key+"attn.out",width,width,false,1.f);
        }
        if (host_heads) return;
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
    void run(const Vec & x, Vec & residual, Vec & merged, Vec & tmp, Vec & scratch) const {
#ifdef FREEANE_WHISPER_PROFILE
        double qkv_copy = 0, qkv_submit = 0, head_copy = 0, head_submit = 0, merge = 0, out_proj = 0, residual_ms = 0;
        auto stage_begin = Clock::now();
#endif
        row_scale input_scale[S];
        if (!projection_bias.empty()) {
            workers([&](int id) {
                for (int t=id*S/4;t<(id+1)*S/4;++t) {
                    const float *row=x.data()+t*d;
                    check(compute_row_scale(row,d,projection_limit,input_scale[t]));
                    scale_copy(row,d,input_scale[t].factor,qkv.port(4)+t*d);
                }
            });
        } else {
            // Register path: scale each input row by a power of two so QKV
            // accumulation stays in range; head copies de-scale by inv and
            // restore the packed bias (see the copy loops below).
            workers([&](int id) {
                for (int t=id*S/4;t<(id+1)*S/4;++t)
                    check(scale_row(x.data()+t*d, d, projection_limit, qkv.port(4)+t*d, input_scale[t]));
            });
        }
#ifdef FREEANE_WHISPER_PROFILE
        qkv_copy = Ms(Clock::now()-stage_begin).count();
        stage_begin = Clock::now();
#endif
        qkv.run();
#ifdef FREEANE_WHISPER_PROFILE
        qkv_submit = Ms(Clock::now()-stage_begin).count();
        stage_begin = Clock::now();
#endif
        const bool fast_out = (d == 384);
        merged.resize(S*d);
        // port() returns an FP16 pointer; DMA offsets and allocations use bytes.
        constexpr size_t tile_elements = h13g::head_tile_bytes / sizeof(__fp16);
        static_assert(tile_elements == 64 * 512);
        if (!projection_bias.empty()) {
            tmp.resize(3*S*d);
            const auto *p = qkv.port(5);
            workers([&](int id) {
                for (int t=id*S/4;t<(id+1)*S/4;++t)
                    for (int j=0;j<3*d;++j)
                        tmp[t*3*d+j] = float(p[j*1504+t])*input_scale[t].inv+projection_bias[j];
            });
            attention(tmp,d,merged,scratch);
        } else for (int h=0;h<d;h+=H) {
#ifdef FREEANE_WHISPER_PROFILE
            stage_begin = Clock::now();
#endif
            auto * qh = qkv.port(5) + h*1504;
            auto inv_of = [](const row_scale & s) {
                return s.inv ? s.inv : std::ldexp(1.f, -s.shift);
            };
            auto undo_bias = [&](__fp16 v, int row, float bias) {
                const float inv = inv_of(input_scale[row]);
                return static_cast<__fp16>(float(v)*inv + bias*(1.f-inv));
            };
            for (int t=0;t<S;t+=500*tiles_per_run) {
                if (t == 0) {
                    workers([&](int id) {
                        const int j0 = id*(H/4), j1 = (id+1)*(H/4);
                        for (int j=j0;j<j1;++j) {
                            for (int q=0;q<1500;++q) {
                                head.port(4)[size_t(j)*1504+q] = undo_bias(qh[2*d*1504+size_t(j)*1504+q], q, qkv_bias[2*d+h+j]);
                                head.port(5)[size_t(j)*1504+q] = undo_bias(qh[d*1504+size_t(j)*1504+q], q, 0.f);
                            }
                            // Copy the 4 pad elements verbatim (original memcpy
                            // covered all 1504; stale pads can poison the head).
                            std::memcpy(head.port(4) + size_t(j)*1504 + 1500,
                                        qh + 2*d*1504 + size_t(j)*1504 + 1500, 8);
                            std::memcpy(head.port(5) + size_t(j)*1504 + 1500,
                                        qh + d*1504 + size_t(j)*1504 + 1500, 8);
                            for (int tile=0;tile<tiles_per_run;++tile)
                                for (int q=0;q<500;++q)
                                    head.port(6)[tile*tile_elements+512*j+q] =
                                        undo_bias(qh[1504*j+500*tile+q], 500*tile+q, qkv_bias[h+j]);
                        }
                    });
                } else {
                    for (int tile=0;tile<tiles_per_run;++tile)
                        for (int j=0;j<H;++j)
                            for (int q=0;q<500;++q)
                                head.port(6)[tile*tile_elements+512*j+q] =
                                    undo_bias(qh[1504*j+t+500*tile+q], t+500*tile+q, qkv_bias[h+j]);
                }
#ifdef FREEANE_WHISPER_PROFILE
                head_copy += Ms(Clock::now()-stage_begin).count();
                stage_begin = Clock::now();
#endif
                head.run();
#ifdef FREEANE_WHISPER_PROFILE
                head_submit += Ms(Clock::now()-stage_begin).count();
                stage_begin = Clock::now();
#endif
                // Interleave four channels while widening to FP32 and undoing per-channel V scale.
                auto merge_range = [&](int i0, int i1) {
                    for (int tile=0;tile<tiles_per_run;++tile) {
                        const __fp16 * tbase = head.port(7)+tile*tile_elements;
                        float * mbase = merged.data()+(t+500*tile)*d+h;
                        for (int j=0;j<H;j+=4) {
                            const auto scale = vld1q_f32(v_inv_scale.data()+h+j);
                            const __fp16 * pbase = tbase+512*j;
                            for (int i=i0;i<i1;i+=4) {
                                const auto * p = pbase+i;
                                auto a = vtrn_f16(vld1_f16(p),vld1_f16(p+512));
                                auto b = vtrn_f16(vld1_f16(p+1024),vld1_f16(p+1536));
                                float * dst = mbase+i*d+j;
                                for (int k=0;k<2;++k) {
                                    auto x0 = vreinterpret_u32_f16(a.val[k]);
                                    auto x1 = vreinterpret_u32_f16(b.val[k]);
                                    vst1q_f32(dst+k*d,vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u32(vzip1_u32(x0,x1))),scale));
                                    vst1q_f32(dst+(k+2)*d,vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u32(vzip2_u32(x0,x1))),scale));
                                }
                            }
                        }
                    }
                };
                if (tiles_per_run > 1) {
                    workers([&](int id) {
                        const int i0 = (id*500/4)&~3, i1 = id==3 ? 500 : (((id+1)*500/4)&~3);
                        merge_range(i0, i1);
                    });
                } else {
                    merge_range(0, 500);
                }
#ifdef FREEANE_WHISPER_PROFILE
                merge += Ms(Clock::now()-stage_begin).count();
                stage_begin = Clock::now();
#endif
            }
        }
        if (fast_out) {
#ifdef FREEANE_WHISPER_PROFILE
            stage_begin = Clock::now();
#endif
            row_scale scales[S];
            __fp16 * out_in = out_prog.port(4);
            const float * msrc = merged.data();
            workers([&](int id) {
                const int t0 = id*S/4, t1 = (id+1)*S/4;
                for (int t=t0;t<t1;++t) {
                    check(compute_row_scale(msrc+t*d, d, out_limit, scales[t]));
                    scale_copy(msrc+t*d, d, scales[t].factor, out_in+t*d);
                }
            });
            out_prog.run();
#ifdef FREEANE_WHISPER_PROFILE
            out_proj = Ms(Clock::now()-stage_begin).count();
            stage_begin = Clock::now();
#endif
            // Transpose [d, 1504] FP16 output from slot 1, undo per-row scale, add FP32 residual + bias.
            const __fp16 * src = out_prog.port(5) + d*1504;
            const float * bias = out_bias.data();
            const float * ws = out_w_inv_scale.data();
            float * res = residual.data();
            workers([&](int id) {
                const int t0 = (id*S/4)&~3, t1 = id==3 ? S : (((id+1)*S/4)&~3);
                for (int j=0;j<d;j+=4) {
                    const auto vb = vld1q_f32(bias+j);
                    const auto vw = vld1q_f32(ws+j);
                    const __fp16 * s0 = src + (j+0)*1504;
                    const __fp16 * s1 = src + (j+1)*1504;
                    const __fp16 * s2 = src + (j+2)*1504;
                    const __fp16 * s3 = src + (j+3)*1504;
                    for (int t=t0;t<t1;t+=4) {
                        auto a = vtrn_f16(vld1_f16(s0+t),vld1_f16(s1+t));
                        auto b = vtrn_f16(vld1_f16(s2+t),vld1_f16(s3+t));
                        float * dst = res + t*d + j;
                        for (int k=0;k<2;++k) {
                            auto x0 = vreinterpret_u32_f16(a.val[k]);
                            auto x1 = vreinterpret_u32_f16(b.val[k]);
                            auto r0 = vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u32(vzip1_u32(x0,x1))), vmulq_n_f32(vw, scales[t+k].inv));
                            auto r2 = vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u32(vzip2_u32(x0,x1))), vmulq_n_f32(vw, scales[t+k+2].inv));
                            auto add = [&](float *p, float32x4_t value) {
                                auto prev = vld1q_f32(p);
                                vst1q_f32(p, projection_bias.empty() ? vaddq_f32(vaddq_f32(prev,value),vb)
                                                                     : vaddq_f32(prev,vaddq_f32(value,vb)));
                            };
                            add(dst+k*d,r0);
                            add(dst+(k+2)*d,r2);
                        }
                    }
                }
            });
        } else {
            tmp.resize(S*d);
#ifdef FREEANE_WHISPER_PROFILE
            stage_begin = Clock::now();
#endif
            check(freeane_run(out_kdm->w.get(),S,merged.data(),tmp.data()));
#ifdef FREEANE_WHISPER_PROFILE
            out_proj = Ms(Clock::now()-stage_begin).count();
            stage_begin = Clock::now();
#endif
            for (int i=0;i<S*d;i+=d) for (int j=0;j<d;++j)
                residual[i+j] = (residual[i+j]+tmp[i+j])+out_kdm->bias[j];
        }
#ifdef FREEANE_WHISPER_PROFILE
        residual_ms = Ms(Clock::now()-stage_begin).count();
        std::fprintf(stderr,"WhisperRegister layer=%d d=%d kind=attention qkv_copy=%.5f qkv=%.5f head_copy=%.5f head=%.5f merge=%.5f out=%.5f residual=%.5f tiles=%d\n",
                     layer,d,qkv_copy,qkv_submit,head_copy,head_submit,merge,out_proj,residual_ms,(d/H)*3);
#endif
    }
};

struct RegisterFFNUp {
    RegisterProgram p0, p1;
    Vec bias, w_inv_scale;
    float up_limit = 16384.f;
    int d;
    RegisterFFNUp(freeane_device * dev, Model & m, const std::string & key, int width)
        : p0(dev), p1(dev), bias(m.values(key+"mlp.0.bias",4*width)), w_inv_scale(4*width, 1.f), d(width) {
        check(d == 384);
        auto up = m.matrix(key+"mlp.0.weight",4*d*d);
        float bound = 1.f;
        Vec row_l1(4*d, 0.f);
        for (int r = 0; r < 4*d; ++r) {
            float l1 = 0.f;
            for (int c = 0; c < d; ++c) {
                __fp16 x; std::memcpy(&x, &up[size_t(r)*d+c], 2);
                l1 += std::fabs(float(x));
            }
            row_l1[r] = l1;
            bound = std::max(bound, l1);
        }
        const float target = std::min(bound, 16384.f);
        for (int r = 0; r < 4*d; ++r) {
            if (row_l1[r] > 0.f && row_l1[r] < target / 1024.f) {
                int exp = std::ilogb(target) - std::ilogb(row_l1[r]);
                if (std::ldexp(row_l1[r], exp) > target) --exp;
                if (exp > 0) {
                    const float s = std::ldexp(1.f, exp);
                    w_inv_scale[r] = std::ldexp(1.f, -exp);
                    for (int c = 0; c < d; ++c) {
                        __fp16 x; std::memcpy(&x, &up[size_t(r)*d+c], 2);
                        x = float(x) * s;
                        check(std::isfinite(float(x)));
                        std::memcpy(&up[size_t(r)*d+c], &x, 2);
                    }
                }
            }
        }
        up_limit = std::min(16384.f, 32736.f / bound);
        Vec zbias(d, 0.f);
        Half zeros(size_t(d)*d, 0);
        auto slice_w = [&](int start_row) {
            return Half(up.begin()+size_t(start_row)*d, up.begin()+size_t(start_row+d)*d);
        };
        Half pk0;
        pack_slice(pk0,slice_w(2*d),zbias,d,0,d,false);
        pack_slice(pk0,slice_w(1*d),{},d,0,d,false);
        pack_slice(pk0,slice_w(0*d),zbias,d,0,d,false);
        check(pk0.size()*2 == programs::qkv384_bytes);
        p0.build(programs::qkv384,pk0.data(),pk0.size()*2,4,key+"up0");
        p0.allocate(3,d*3008);
        p0.allocate(4,d*S*2);
        p0.allocate(5,3*d*3008);
        Half pk1;
        pack_slice(pk1,zeros,zbias,d,0,d,false);
        pack_slice(pk1,slice_w(3*d),{},d,0,d,false);
        pack_slice(pk1,zeros,zbias,d,0,d,false);
        check(pk1.size()*2 == programs::qkv384_bytes);
        p1.build(programs::qkv384,pk1.data(),pk1.size()*2,4,key+"up1");
        p1.allocate(3,d*3008);
        p1.request.handles[4] = p0.bars[4].bo.handle;
        p1.allocate(5,3*d*3008);
    }
    // Outputs channel-major [4*d, S] FP32 into hidden_cm and per-row max|val| into row_peaks[S].
    void run_cm(const Vec & x, Vec & hidden_cm, float * row_peaks) const {
#ifdef FREEANE_WHISPER_PROFILE
        StageTimer timer;
#endif
        row_scale scales[S];
        float inv_scales[S];
        {
            __fp16 * dst = p0.port(4);
            const float * src = x.data();
            workers([&](int id) {
                const int t0 = id*S/4, t1 = (id+1)*S/4;
                for (int t=t0;t<t1;++t) {
                    check(compute_row_scale(src+t*d, d, up_limit, scales[t]));
                    inv_scales[t] = scales[t].inv;
                    scale_copy(src+t*d, d, scales[t].factor, dst+t*d);
                }
            });
        }
        p0.run();
        p1.run();
#ifdef FREEANE_WHISPER_PROFILE
        const double projection = timer.lap();
#endif
        const int n = 4*d;
        hidden_cm.resize(size_t(n)*S);
        const __fp16 * src0 = p0.port(5);
        const __fp16 * src1 = p1.port(5) + size_t(d)*1504;
        const float * b = bias.data();
        const float * ws = w_inv_scale.data();
        float * out = hidden_cm.data();
        workers([&](int id) {
            const int t0 = (id*S/4)&~3, t1 = id==3 ? S : (((id+1)*S/4)&~3);
            const int len = t1 - t0;
            alignas(64) float lpeak[384] = {};
            for (int j = 0; j < n; ++j) {
                const __fp16 * s = (j < 3*d ? src0 + size_t(j)*1504 : src1 + size_t(j-3*d)*1504) + t0;
                float * dst = out + size_t(j)*S + t0;
                const auto vb = vdupq_n_f32(b[j]);
                const auto vw = vdupq_n_f32(ws[j]);
                int k = 0;
                for (; k + 8 <= len; k += 8) {
                    auto h8 = vld1q_f16(s + k);
                    auto v0 = vfmaq_f32(vb, vcvt_f32_f16(vget_low_f16(h8)),  vmulq_f32(vw, vld1q_f32(inv_scales + t0 + k)));
                    auto v1 = vfmaq_f32(vb, vcvt_f32_f16(vget_high_f16(h8)), vmulq_f32(vw, vld1q_f32(inv_scales + t0 + k + 4)));
                    auto g0 = whisper_gelu(v0);
                    auto g1 = whisper_gelu(v1);
                    vst1q_f32(dst + k,     g0);
                    vst1q_f32(dst + k + 4, g1);
                    vst1q_f32(lpeak + k,     vmaxq_f32(vld1q_f32(lpeak + k),     vabsq_f32(g0)));
                    vst1q_f32(lpeak + k + 4, vmaxq_f32(vld1q_f32(lpeak + k + 4), vabsq_f32(g1)));
                }
                for (; k < len; k += 4) {
                    auto v0 = vfmaq_f32(vb, vcvt_f32_f16(vld1_f16(s + k)), vmulq_f32(vw, vld1q_f32(inv_scales + t0 + k)));
                    auto g0 = whisper_gelu(v0);
                    vst1q_f32(dst + k, g0);
                    vst1q_f32(lpeak + k, vmaxq_f32(vld1q_f32(lpeak + k), vabsq_f32(g0)));
                }
            }
            std::memcpy(row_peaks + t0, lpeak, size_t(len)*sizeof(float));
        });
#ifdef FREEANE_WHISPER_PROFILE
        std::fprintf(stderr,"WhisperLinear m=%d k=%d n=%d projection=%.5f gelu=%.5f\n",
                     S,d,n,projection,timer.lap());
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
        {
            __fp16 * dst = program.port(4);
            const float * src = x.data();
            const int total = int(x.size());
            workers([&](int id) {
                const int beg = (id*total/4)&~7, end = id==3 ? total : (((id+1)*total/4)&~7);
                for (int i=beg;i<end;i+=8) {
                    auto lo = vcvt_f16_f32(vld1q_f32(src+i));
                    auto hi = vcvt_f16_f32(vld1q_f32(src+i+4));
                    vst1q_f16(dst+i,vcombine_f16(lo,hi));
                }
            });
        }
#ifdef FREEANE_WHISPER_PROFILE
        const double copy_ms = Ms(Clock::now()-stage_begin).count();
        stage_begin = Clock::now();
#endif
        program.run();
#ifdef FREEANE_WHISPER_PROFILE
        const double submit_ms = Ms(Clock::now()-stage_begin).count();
        stage_begin = Clock::now();
#endif
        const __fp16 * y = program.port(5);
        const int d = int(bias.size());
        const float * b = bias.data();
        float * res = residual.data();
        workers([&](int id) {
            const int t0 = id*S/4, t1 = (id+1)*S/4;
            for (int t=t0;t<t1;++t) {
                float * dst = res + t*d;
                const __fp16 * src = y + t*d;
                for (int j=0;j<d;j+=4) {
                    auto r = vaddq_f32(vld1q_f32(dst+j), vcvt_f32_f16(vld1_f16(src+j)));
                    vst1q_f32(dst+j, vaddq_f32(r, vld1q_f32(b+j)));
                }
            }
        });
#ifdef FREEANE_WHISPER_PROFILE
        std::fprintf(stderr,"WhisperRegister layer=%d d=%d kind=ffn copy=%.5f submit=%.5f residual=%.5f\n",
                     layer,d,copy_ms,submit_ms,Ms(Clock::now()-stage_begin).count());
#endif
    }
};

struct RegisterCrossKV {
    std::vector<std::unique_ptr<RegisterProgram>> progs;
    std::vector<Vec> w_inv_scale;
    std::vector<Vec> v_bias;
    float in_limit = 16384.f;
    int n_layers = 0, d = 0;

    RegisterCrossKV(freeane_device * dev, int layers, int width, float k_scale,
                    const uint16_t * const * k_w, const uint16_t * const * v_w,
                    const float * const * v_b)
        : n_layers(layers), d(width) {
        check(d == 384 && layers > 0 && k_w && v_w && v_b);
        const int n_mats = 2 * layers;
        std::vector<Half> mats(n_mats);
        w_inv_scale.assign(n_mats, Vec(d, 1.f));
        v_bias.resize(layers);
        std::vector<Vec> row_l1(n_mats, Vec(d, 0.f));
        float bound = 1.f;
        for (int il = 0; il < layers; ++il) {
            check(k_w[il] && v_w[il] && v_b[il]);
            mats[2*il].assign(k_w[il], k_w[il] + size_t(d)*d);
            mats[2*il+1].assign(v_w[il], v_w[il] + size_t(d)*d);
            v_bias[il].assign(v_b[il], v_b[il] + d);
        }
        for (int m = 0; m < n_mats; ++m) {
            for (int r = 0; r < d; ++r) {
                float l1 = 0.f;
                for (int c = 0; c < d; ++c) {
                    __fp16 x; std::memcpy(&x, &mats[m][size_t(r)*d+c], 2);
                    l1 += std::fabs(float(x));
                }
                row_l1[m][r] = l1;
                bound = std::max(bound, l1);
            }
        }
        const float target = std::min(bound, 16384.f);
        for (int m = 0; m < n_mats; ++m) {
            const float extra = (m % 2 == 0) ? k_scale : 1.f;
            for (int r = 0; r < d; ++r) {
                float inv = 1.f;
                if (row_l1[m][r] > 0.f && row_l1[m][r] < target / 1024.f) {
                    int exp = std::ilogb(target) - std::ilogb(row_l1[m][r]);
                    if (std::ldexp(row_l1[m][r], exp) > target) --exp;
                    if (exp > 0) {
                        const float s = std::ldexp(1.f, exp);
                        inv = std::ldexp(1.f, -exp);
                        for (int c = 0; c < d; ++c) {
                            __fp16 x; std::memcpy(&x, &mats[m][size_t(r)*d+c], 2);
                            x = float(x) * s;
                            check(std::isfinite(float(x)));
                            std::memcpy(&mats[m][size_t(r)*d+c], &x, 2);
                        }
                    }
                }
                w_inv_scale[m][r] = inv * extra;
            }
        }
        in_limit = std::min(16384.f, 16384.f / bound);
        Vec zbias(d, 0.f);
        Half zeros(size_t(d)*d, 0);
        const int n_progs = (n_mats + 2) / 3;
        progs.reserve(n_progs);
        for (int p = 0; p < n_progs; ++p) {
            const int m0 = 3*p, m1 = 3*p + 1, m2 = 3*p + 2;
            Half pk;
            pack_slice(pk, m2 < n_mats ? mats[m2] : zeros, zbias, d, 0, d, false);
            pack_slice(pk, m1 < n_mats ? mats[m1] : zeros, {},    d, 0, d, false);
            pack_slice(pk, mats[m0],                       zbias, d, 0, d, false);
            check(pk.size()*2 == programs::qkv384_bytes);
            auto prog = std::make_unique<RegisterProgram>(dev);
            prog->build(programs::qkv384, pk.data(), pk.size()*2, 4, "cross.kv." + std::to_string(p));
            prog->allocate(3, d*3008);
            if (p == 0) prog->allocate(4, d*S*2);
            else prog->request.handles[4] = progs[0]->bars[4].bo.handle;
            prog->allocate(5, 3*d*3008);
            progs.push_back(std::move(prog));
        }
    }

    void run(const Vec & x, uint16_t * kv_k, uint16_t * kv_v, int n_ctx_pad) const {
#ifdef FREEANE_WHISPER_PROFILE
        StageTimer timer;
#endif
        row_scale scales[S];
        {
            __fp16 * dst = progs[0]->port(4);
            const float * src = x.data();
            workers([&](int id) {
                const int t0 = id*S/4, t1 = (id+1)*S/4;
                for (int t = t0; t < t1; ++t) {
                    check(compute_row_scale(src + t*d, d, in_limit, scales[t]));
                    scale_copy(src + t*d, d, scales[t].factor, dst + t*d);
                }
            });
        }
#ifdef FREEANE_WHISPER_PROFILE
        const double copy_ms = timer.lap();
#endif
        for (const auto & p : progs) p->run();
#ifdef FREEANE_WHISPER_PROFILE
        const double submit_ms = timer.lap();
#endif
        const int n_mats = 2 * n_layers;
        workers([&](int id) {
            const int m0 = (id * n_mats) / 4, m1 = ((id + 1) * n_mats) / 4;
            for (int m = m0; m < m1; ++m) {
                const int p = m / 3, slot = m % 3;
                const int il = m / 2;
                const bool is_v = (m & 1) != 0;
                const __fp16 * src = progs[p]->port(5) + size_t(slot)*d*1504;
                __fp16 * out = reinterpret_cast<__fp16 *>(is_v ? kv_v : kv_k) + size_t(il)*n_ctx_pad*d;
                const float * ws = w_inv_scale[m].data();
                const float * vb_ptr = is_v ? v_bias[il].data() : nullptr;
                for (int j = 0; j < d; j += 4) {
                    const auto vw = vld1q_f32(ws + j);
                    const auto vb = is_v ? vld1q_f32(vb_ptr + j) : vdupq_n_f32(0.f);
                    const __fp16 * s0 = src + (j+0)*1504;
                    const __fp16 * s1 = src + (j+1)*1504;
                    const __fp16 * s2 = src + (j+2)*1504;
                    const __fp16 * s3 = src + (j+3)*1504;
                    for (int t = 0; t < S; t += 4) {
                        auto a = vtrn_f16(vld1_f16(s0+t), vld1_f16(s1+t));
                        auto c = vtrn_f16(vld1_f16(s2+t), vld1_f16(s3+t));
                        __fp16 * dst = out + size_t(t)*d + j;
                        for (int k = 0; k < 2; ++k) {
                            auto x0 = vreinterpret_u32_f16(a.val[k]);
                            auto x1 = vreinterpret_u32_f16(c.val[k]);
                            auto r0 = vcvt_f32_f16(vreinterpret_f16_u32(vzip1_u32(x0, x1)));
                            auto r2 = vcvt_f32_f16(vreinterpret_f16_u32(vzip2_u32(x0, x1)));
                            auto sc0 = vmulq_n_f32(vw, scales[t+k].inv);
                            auto sc2 = vmulq_n_f32(vw, scales[t+k+2].inv);
                            if (is_v) {
                                r0 = vfmaq_f32(vb, r0, sc0);
                                r2 = vfmaq_f32(vb, r2, sc2);
                            } else {
                                r0 = vmulq_f32(r0, sc0);
                                r2 = vmulq_f32(r2, sc2);
                            }
                            vst1_f16(dst + size_t(k)*d,   vcvt_f16_f32(r0));
                            vst1_f16(dst + size_t(k+2)*d, vcvt_f16_f32(r2));
                        }
                    }
                }
            }
        });
#ifdef FREEANE_WHISPER_PROFILE
        const double transpose_ms = timer.lap();
        std::fprintf(stderr,"WhisperCrossKV copy=%.5f submit=%.5f transpose=%.5f total=%.5f\n",
                     copy_ms, submit_ms, transpose_ms, copy_ms + submit_ms + transpose_ms);
#endif
    }
};
