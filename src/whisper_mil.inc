// Build a complete Whisper encoder directly from the indexed GGML checkpoint.
// The only external tensors are channel-major mel and positional embeddings.
namespace {
using Str = std::string;
using Shape = std::vector<int>;
using std::to_string;

struct EncoderMIL {
    Model & model;
    const int d;
    const bool selective;
    Str text;
    std::vector<uint8_t> blob;
    unsigned serial = 0, records = 0;

    EncoderMIL(Model & m, int width, bool precision) : model(m), d(width), selective(precision), blob(64) {
        text = "program(1.3) {\n func main<ios18>(tensor<fp16,[1,80,1,3000]> mel,"
               "tensor<fp16,[1,"+to_string(d)+",1,1500]> pos) {\n";
    }
    static Str list(const Shape & dims) {
        Str s;
        for (int i : dims) s += (s.empty() ? "" : ",")+to_string(i);
        return "["+s+"]";
    }
    static Str type(const Shape & dims) { return "tensor<fp16,"+list(dims)+">"; }
    Str name() { return "v"+to_string(++serial); }
    Str op(const Shape & dims, const Str & expression) {
        Str id = name();
        text += type(dims)+" "+id+" = "+expression+"[name=string(\""+id+"\")];\n";
        return id;
    }
    Str constant(const Str & t, const Str & value) {
        Str id = name();
        text += t+" "+id+" = const()[name=string(\""+id+"\"),val="+t+"("+value+")];\n";
        return id;
    }
    Str ints(const Shape & values) {
        return constant("tensor<int32,["+to_string(values.size())+"]>", list(values));
    }
    Str weight(const Str & key, const Shape & shape, float factor=1) {
        int count = 1;
        for (int n : shape) count *= n;
        const size_t offset = (blob.size()+63)&~size_t(63);
        const uint64_t header[8] = {0x1deadbeefULL,2u*count,offset+64};
        blob.resize(offset+64+2*count);
        std::memcpy(blob.data()+offset,header,64);
        auto dst = blob.data()+offset+64;
        if (factor == 1 && model.entries.at(key).kind == 1) {
            auto w = model.matrix(key,count);
            std::memcpy(dst,w.data(),2*count);
        } else {
            auto v = model.values(key,count);
            for (int i=0;i<count;++i) {
                __fp16 h = v[i]*factor;
                check(std::isfinite(float(h)));
                std::memcpy(dst+2*i,&h,2);
            }
        }
        ++records;
        return constant(type(shape),"BLOBFILE(path=string(\"@model_path/weights.bin\"),offset=uint64("+to_string(offset)+"))");
    }
    Str conv(Str x, const Str & key, int in, int out, int width=S, int kernel=1, int stride=1,
             bool bias=true, float matrix=1, float bias_scale=1) {
        const Shape shape{1,out,1,width};
        const int pad = kernel/2;
        Str w = weight(key+".weight",{out,in,1,kernel},matrix);
        Str args = "x="+x+",weight="+w+",pad_type="+constant("string","\"custom\"");
        args += ",pad="+ints({0,0,pad,pad})+",strides="+ints({1,stride});
        args += ",dilations="+ints({1,1})+",groups="+constant("int32","1");
        x = op(shape,"conv("+args+")");
        if (bias) x = op(shape,"add(x="+x+",y="+weight(key+".bias",{1,out,1,1},bias_scale)+")");
        return x;
    }
    Str gelu(const Str & x, int channels, int width=S, bool early=true, bool logistic=false) {
        if (selective && early) {
            // The MIL GELU mode switch alone produced identical M1 logits.
            // Spell out GGML's tanh polynomial at the sensitive sites.
            Shape shape{1,channels,1,width};
            auto mul = [&](Str a, Str b) { return op(shape,"mul(x="+a+",y="+b+")"); };
            const Str one = constant("fp16","1.0");
            auto shift = [&](Str a) { return op(shape,"add(x="+one+",y="+a+")"); };
            Str p = shift(mul(mul(x,constant("fp16","0.044715")),x));
            // (1 + tanh(t))/2 = 1/(1 + exp(-2t)). On M1 these
            // decompositions use different nonlinear approximations.
            Str t = mul(mul(x,constant("fp16",logistic ? "-1.5957691216057308" : "0.7978845608028654")),p);
            if (logistic) {
                Str sum = shift(op(shape,"exp(x="+t+")"));
                return mul(x,op(shape,"inverse(x="+sum+",epsilon=fp16(0.0))"));
            }
            Str u = op(shape,"tanh(x="+t+")");
            return mul(mul(x,constant("fp16","0.5")),shift(u));
        }
        return op({1,channels,1,width},"gelu(x="+x+",mode="+constant("string","\"EXACT\"")+")");
    }
    Str norm(Str x, const Str & key) {
        Shape full{1,d,1,S}, row{1,1,1,S};
        const Str reduce = "reduce_mean(axes="+ints({1})+",keep_dims="+constant("bool","true")+",x=";
        Str mean = op(row,reduce+x+")");
        x = op(full,"sub(x="+x+",y="+mean+")");
        Str sq = op(full,"mul(x="+x+",y="+x+")");
        Str var = op(row,reduce+sq+")");
        var = op(row,"add(x="+var+",y="+constant("fp16","0x1.5p-17")+")");
        Str inv = op(row,"rsqrt(x="+var+",epsilon=fp16(0.0))");
        x = op(full,"mul(x="+x+",y="+inv+")");
        x = op(full,"mul(x="+x+",y="+weight(key+".weight",{1,d,1,1})+")");
        return op(full,"add(x="+x+",y="+weight(key+".bias",{1,d,1,1})+")");
    }
    using Parts = std::vector<Str>;
    Parts split(const Str & x, const Shape & shape, int axis, int count) {
        Parts result;
        Str outputs;
        for (int i=0;i<count;++i) {
            result.push_back(name());
            outputs += (i ? "," : "")+type(shape)+" "+result.back();
        }
        Str args = "x="+x+",axis="+constant("int32",to_string(axis));
        args += ",num_splits="+constant("int32",to_string(count));
        text += outputs+" = split("+args+")[name=string(\""+name()+"\")];\n";
        return result;
    }
    Str join(const Parts & xs, const Shape & shape, int axis) {
        Str args;
        for (const auto & x : xs) args += (args.empty() ? "" : ",")+x;
        return op(shape,"concat(values=("+args+"),axis="+constant("int32",to_string(axis))+
                        ",interleave="+constant("bool","false")+")");
    }
    Str transpose(const Str & x, const Shape & perm, const Shape & target) {
        return op(target,"transpose(x="+x+",perm="+ints(perm)+")");
    }
    Str reshape(const Str & x, const Shape & target) {
        return op(target,"reshape(x="+x+",shape="+ints(target)+")");
    }
    Str matmul(const Str & x, const Str & y, int m, int n) {
        return op({1,m,n},"matmul(x="+x+",y="+y+",transpose_x=bool(false),transpose_y=bool(false))");
    }
    Str attention(const Str & x, const Str & key, bool output_bias=true) {
        constexpr int tiles = 3, T = S/tiles;
        // Scale V before P @ V and compensate only the output matrix.
        // Small FP16 output weights can lose precision in this step.
        const float scale = selective ? 64.f : 1.f;
        auto heads = [&](const Str & projection, bool bias, float factor=1) {
            return split(conv(x,key+projection,d,d,S,1,1,bias,factor,factor),{1,H,1,S},1,d/H);
        };
        auto q = heads("query",true);
        auto k = heads("key",false);
        auto v = heads("value",true,scale);
        Parts merged;
        for (int h=0;h<d/H;++h) {
            Str kt = reshape(transpose(k[h],{0,2,1,3},{1,1,H,S}),{1,H,S});
            Str vt = reshape(transpose(v[h],{0,2,3,1},{1,1,S,H}),{1,S,H});
            Parts chunks;
            for (const Str & part : split(q[h],{1,H,1,T},3,tiles)) {
                Str qt = reshape(transpose(part,{0,2,3,1},{1,1,T,H}),{1,T,H});
                Str scores = matmul(qt,kt,T,S);
                scores = transpose(reshape(scores,{1,1,T,S}),{0,3,1,2},{1,S,1,T});
                scores = op({1,S,1,T},"mul(x="+scores+",y="+constant("fp16","0x1p-3")+")");
                scores = op({1,S,1,T},"softmax(x="+scores+",axis="+constant("int32","1")+")");
                Str prob = reshape(transpose(scores,{0,2,3,1},{1,1,T,S}),{1,T,S});
                Str values = matmul(prob,vt,T,H);
                chunks.push_back(transpose(reshape(values,{1,1,T,H}),{0,3,1,2},{1,H,1,T}));
            }
            merged.push_back(join(chunks,{1,H,1,S},3));
        }
        return conv(join(merged,{1,d,1,S},1),key+"out",d,d,S,1,1,output_bias,1.f/scale);
    }
    void finish(const Str & output, unsigned count) {
        text += "} -> ("+output+");\n}\n";
        check(records == count);
        const uint32_t header[] = {records,2};
        std::memcpy(blob.data(),header,sizeof(header));
    }
    whisper_segment * segment(const Str & key, bool ffn) {
        text = "program(1.3) {\n func main<ios18>(tensor<fp16,[1,1,1500,"+to_string(d)+"]> x) {\n";
        Str z = transpose("x",{0,3,1,2},{1,d,1,S});
        if (ffn) {
            z = gelu(conv(z,key+"mlp.0",d,4*d),4*d,S,true,true);
            z = conv(z,key+"mlp.2",4*d,d,S,1,1,false);
        } else {
            z = attention(z,key+"attn.",false);
        }
        finish(transpose(z,{0,2,3,1},{1,1,S,d}),ffn ? 3 : 6);
        return whisper_segment_bind(d,text.data(),text.size(),blob.data(),blob.size());
    }
    whisper_graph * build(int layers, const uint16_t * positions) {
        Shape full{1,d,1,S};
        Str x = gelu(conv("mel","conv1",80,d,2*S,3),d,2*S);
        x = gelu(conv(x,"conv2",d,d,S,3,2),d);
        x = op(full,"add(x="+x+",y=pos)");
        for (int i=0;i<layers;++i) {
            const Str key = "blocks."+to_string(i)+".";
            auto a = attention(norm(x,key+"attn_ln"),key+"attn.");
            x = op(full,"add(x="+x+",y="+a+")");
            auto hidden = gelu(conv(norm(x,key+"mlp_ln"),key+"mlp.0",d,4*d),4*d,S,i<3);
            auto ff = conv(hidden,key+"mlp.2",4*d,d);
            x = op(full,"add(x="+x+",y="+ff+")");
        }
        x = transpose(reshape(norm(x,"ln_post"),{d,S}),{1,0},{S,d});
        finish(x,6u+15u*layers);
        return whisper_graph_bind(d,text.data(),text.size(),blob.data(),blob.size(),positions);
    }
};
}

whisper_graph * whisper_graph_build(const char * dir, int d, int layers, const uint16_t * positions, bool selective) {
    Model m(dir,d,layers);
    return EncoderMIL(m,d,selective).build(layers,positions);
}
