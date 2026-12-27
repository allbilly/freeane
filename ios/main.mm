#import <Foundation/Foundation.h>
#if TARGET_OS_IOS
#import <UIKit/UIKit.h>
#endif
#include <CommonCrypto/CommonDigest.h>
#include "freeane.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

extern "C" uint64_t freeane_ios_calls();
#if FREEANE_IR
extern "C" void freeane_profile_report();
#endif
extern "C" void freeane_ios_enable(bool);
extern "C" const char * freeane_ios_incompatibility();
#ifdef FREEANE_COREML_PROBE
NSString *baseline(NSURL *, bool);
extern "C" bool freeane_probe_ffn() {
    return [NSProcessInfo.processInfo.arguments containsObject:@"--h12-ffn"];
}
#endif

// Reuse one projection shape for both smoke tests. Distinct rows and
// alternating output channels detect swapped operands and bad strides.
static bool smoke(bool graph) {
    constexpr int k = 576, n = 576, m = 32;
    std::vector<uint16_t> w(n*k);
    std::vector<float> x(m*k), y(m*n);
    for (int i = 0; i < n; ++i) w[i*k+i%2] = 0x3800;
    for (int i = 0; i < m; ++i) { x[i*k] = i+1; x[i*k+1] = -i-1; }
    bool ok = false;
    auto before = freeane_ios_calls();
    if (!graph) {
        auto d = freeane_open();
        if (!d) return false;
        ok = freeane_matmul(d, m, n, k, x.data(), w.data(), y.data());
        freeane_close(d);
    } else {
        auto backend = ggml_backend_init_by_name("FreeANE", nullptr);
        if (!backend) return false;
        auto ctx = ggml_init({2<<20, nullptr, true});
        auto a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, n);
        ggml_set_name(a, "blk.0.smoke");
        auto b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
        auto c = ggml_mul_mat(ctx, a, b);
        auto g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, c);
        auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (buf && ggml_backend_supports_op(backend, c)) {
            ggml_backend_tensor_set(a, w.data(), 0, ggml_nbytes(a));
            ggml_backend_tensor_set(b, x.data(), 0, ggml_nbytes(b));
            ok = ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS;
            if (ok) ggml_backend_tensor_get(c, y.data(), 0, ggml_nbytes(c));
        }
        if (buf) ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(backend);
    }
    float worst = 0;
    for (int i = 0; i < m*n; ++i) {
        float expected = (i/n+1)*(i%2 ? -0.5f : 0.5f);
        float tolerance = 0;
#ifdef FREEANE_COREML_PROBE
        // The A13 convolution path can round an exact product by one FP16 ULP.
        tolerance = std::ldexp(1.f, std::ilogb(std::fabs(expected))-10);
#endif
        float error = std::fabs(y[i]-expected);
        worst = std::max(worst, error);
        if (!(error <= tolerance)) {
            fprintf(stderr, "Mismatch at %d,%d: got %g expected %g; first: %g %g %g %g\n",
                    i/n, i%n, y[i], expected, y[0], y[1], y[n], y[n+1]);
            return false;
        }
    }
    fprintf(stderr, "%d values, max absolute error %g\n", m*n, worst);
    return ok && freeane_ios_calls() > before;
}

static bool verify(NSString *path) {
    FILE *f = fopen(path.fileSystemRepresentation, "rb");
    if (!f) return false;
    CC_SHA256_CTX sha;
    CC_SHA256_Init(&sha);
    std::vector<unsigned char> block(1<<20);
    while (auto len = fread(block.data(), 1, block.size(), f))
        CC_SHA256_Update(&sha, block.data(), (CC_LONG)len);
    bool ok = !ferror(f);
    fclose(f);
    unsigned char hash[32];
    CC_SHA256_Final(hash, &sha);
    NSMutableString *hex = [NSMutableString string];
    for (auto byte : hash) [hex appendFormat:@"%02x", byte];
    return ok && [hex isEqualToString:@"5157ca60744d21631818364854ac8e4452e1b8022d2ab4c8a2f9cda2344afb30"];
}

static bool generate(NSString *path, bool ane, std::vector<llama_token> &tokens, NSMutableString *rates = nil) {
    std::vector<double> pp, tg;
#ifdef FREEANE_COREML_PROBE
    bool decode = freeane_probe_ffn() || [NSProcessInfo.processInfo.arguments containsObject:@"--h12-decode"];
    if ([NSProcessInfo.processInfo.arguments containsObject:@"--prefill-only"]) decode = false;
    setenv("FREEANE_FORCE_MATMUL", decode ? "1" : "0", 1);
#endif
    freeane_ios_enable(ane);
    auto before = freeane_ios_calls();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0; // GGML ACCEL devices participate on CPU layers
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(path.fileSystemRepresentation, mp), llama_model_free);
    if (!model) return false;
    auto cp = llama_context_default_params();
    int width = 128;
#if FREEANE_IR && !TARGET_OS_IOS
    if ([NSProcessInfo.processInfo.arguments containsObject:@"--throughput"]) width = IR_ROWS;
#endif
    cp.n_ctx = width+128;
    cp.n_batch = cp.n_ubatch = width;
    cp.n_threads = cp.n_threads_batch = 2;
    int generated = 8;
#if FREEANE_IR
#if !TARGET_OS_IOS
    cp.n_threads = 4;
    cp.n_threads_batch = 6;
#endif
    if (rates || [NSProcessInfo.processInfo.arguments containsObject:@"--throughput"]) {
        generated = 65;
        int threads = [NSProcessInfo.processInfo.environment[@"FREEANE_THREADS"] intValue];
        if (threads >= 1 && threads <= 8) cp.n_threads = cp.n_threads_batch = threads;
        int batchThreads = [NSProcessInfo.processInfo.environment[@"FREEANE_BATCH_THREADS"] intValue];
        if (batchThreads >= 1 && batchThreads <= 8) cp.n_threads_batch = batchThreads;
        fprintf(stderr, "Throughput: %d batch threads, %d decode threads, %d decode steps\n",
                cp.n_threads_batch, cp.n_threads, generated-1);
    }
#endif
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) return false;
    auto vocab = llama_model_get_vocab(model.get());
#if FREEANE_IR && !TARGET_OS_IOS
    NSString *wiki = NSProcessInfo.processInfo.environment[@"FREEANE_WIKI"];
    if (wiki && width == 512) {
        NSData *data = [NSData dataWithContentsOfFile:wiki];
        std::vector<llama_token> words(data.length+8);
        if (!data || llama_tokenize(vocab, (const char *)data.bytes, data.length,
                                    words.data(), words.size(), true, true) < 2048) return false;
        double loss = 0;
        int nv = llama_vocab_n_tokens(vocab);
        for (int c=0; c<4; ++c) {
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            auto p = words.data()+512*c;
            if (llama_vocab_get_add_bos(vocab)) p[0] = llama_vocab_bos(vocab);
            auto b = llama_batch_get_one(p, 512);
            int8_t flags[512] = {};
            std::fill(flags+256, flags+511, 1);
            b.logits = flags;
            if (llama_decode(ctx.get(), b)) return false;
            float *all = llama_get_logits(ctx.get());
            if (!all) return false;
            for (int i=256; i<511; ++i) {
                auto a = all+(i-256)*nv;
                double peak = *std::max_element(a,a+nv), sum = 0;
                for (int j=0; j<nv; ++j) sum += std::exp(a[j]-peak);
                loss += peak+std::log(sum)-a[p[i+1]];
            }
        }
        double ppl = std::exp(loss/1020);
        fprintf(stderr,"%s PPL %.6f calls %llu\n",ane?"Hybrid":"CPU",ppl,freeane_ios_calls()-before);
        return std::isfinite(ppl) && freeane_ios_calls()-before == (ane ? 840 : 0);
    }
#endif
    int passes = 1;
#ifdef FREEANE_COREML_PROBE
    if ([NSProcessInfo.processInfo.arguments containsObject:@"--h12-timing"]) passes = 9;
    if (generated > 8) passes = 4;
#endif
    for (int pass = 0; pass < passes; ++pass) {
    if (pass) llama_memory_clear(llama_get_memory(ctx.get()), true);
    before = freeane_ios_calls();
    const char prompt[] = "The history of the printing press begins with movable type in East Asia.";
    llama_token ids[512];
    int count = llama_tokenize(vocab, prompt, sizeof(prompt)-1, ids, width, true, true);
    if (count < 2 || count > width) return false;
    if (pass >= 5 || generated > 8) {
        for (int j = count; j < width; ++j) ids[j] = ids[j%count];
        count = width;
    }
    int rows = count;
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) return false;
    llama_pos pos = 0;
    double prefill = 0, decodeTime = 0;
    for (int i = 0; i < generated; ++i) {
        llama_batch_ext_clear(batch.get());
        for (int j = 0; j < count; ++j, ++pos) {
            int idx = llama_batch_ext_add_token(batch.get(), 0, ids[j]);
            if (idx < 0) return false;
            llama_batch_ext_set_pos(batch.get(), idx, &pos);
        }
        llama_batch_ext_set_output_logits(batch.get(), count-1, true);
        double start = NSProcessInfo.processInfo.systemUptime;
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) return false;
        float *logits = llama_get_logits_ith(ctx.get(), -1);
        double elapsed = NSProcessInfo.processInfo.systemUptime-start;
        if (i == 0) prefill = count/elapsed;
        else decodeTime += elapsed;
        if (!logits) return false;
        ids[0] = static_cast<llama_token>(std::max_element(logits, logits+llama_vocab_n_tokens(vocab))-logits);
        tokens.push_back(ids[0]);
        count = 1;
    }
    fprintf(stderr, "%s pass %d rows %d prefill %.2f decode %.2f tok/s\n", ane ? "Hybrid" : "CPU", pass, rows, prefill, (generated-1)/decodeTime);
    if (rates && pass) {
        pp.push_back(prefill);
        tg.push_back((generated-1)/decodeTime);
    }
#ifdef FREEANE_COREML_PROBE
#if FREEANE_IR
    fprintf(stderr, "IR requests %llu\n", freeane_ios_calls()-before);
    const int tiles = (rows+IR_ROWS-1)/IR_ROWS;
    freeane_profile_report();
    const int expected = decode ? 210*(tiles+generated-1) : 207*tiles;
    if (freeane_ios_calls()-before != (ane ? expected : 0)) return false;
#else
    if (freeane_ios_calls() != before+(ane ? (freeane_probe_ffn() ? 10 : 7)*(decode ? 8 : 1) : 0)) return false;
#endif
#else
    // The final layer can prune to one row, which stays on CPU.
    return ane ? freeane_ios_calls() >= before+29*7 : freeane_ios_calls() == before;
#endif
    }
    if (rates && pp.size() == 3) {
        std::sort(pp.begin(), pp.end());
        std::sort(tg.begin(), tg.end());
        [rates appendFormat:@"\n%s: %.1f prefill / %.1f decode tok/s", ane ? "Hybrid" : "CPU", pp[1], tg[1]];
    }
    return true;
}

static NSString *test(NSInteger index) {
#ifdef FREEANE_COREML_PROBE
    if (index == 3) {
        NSString *name = [NSProcessInfo.processInfo.arguments containsObject:@"--wide"] ? @"wide" : @"projection";
        return baseline([NSBundle.mainBundle URLForResource:name withExtension:@"mlmodelc"], false);
    }
    if (index == 4) return baseline([NSBundle.mainBundle URLForResource:@"fixed" withExtension:@"mlmodelc"], true);
#endif
    freeane_ios_enable(true);
    if (index < 2) return smoke(index == 1) ? @"PASS: FP16 projection" : @"FAIL: projection or runtime unavailable";
    NSString *path = [NSHomeDirectory() stringByAppendingPathComponent:@"Documents/SmolLM2-135M-Instruct-F16.gguf"];
    if (!verify(path)) return @"Missing or incorrect SmolLM2-135M-Instruct-F16.gguf in Documents";
    std::vector<llama_token> cpu, ane;
    NSMutableString *rates = nil;
#if TARGET_OS_IOS && FREEANE_TEST_MIL
    rates = [NSMutableString string];
#endif
    if (!generate(path, false, cpu, rates)) return @"FAIL: CPU reference";
#if TARGET_OS_IOS && FREEANE_TEST_MIL
    if (freeane_ios_incompatibility() || [NSProcessInfo.processInfo.arguments containsObject:@"--cpu-only"])
        return [NSString stringWithFormat:@"CPU only: %zu token positions generated%@", cpu.size(), rates];
#endif
    if (!generate(path, true, ane, rates)) return @"FAIL: inference or unexpected projection count";
    NSMutableString *text = [NSMutableString stringWithString:cpu == ane ? @"PASS" : @"FAIL: token mismatch"];
    if (cpu.size() > 8) return [text stringByAppendingFormat:@": %zu token positions checked%@", cpu.size(), rates ?: @""];
    [text appendString:@"\nCPU:"];
    for (auto id : cpu) [text appendFormat:@" %d", id];
    [text appendString:@"\nHybrid:"];
    for (auto id : ane) [text appendFormat:@" %d", id];
    return text;
}

#if !TARGET_OS_IOS
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) return 2;
        NSString *path = @(argv[1]);
        if (!verify(path)) return 2;
        llama_backend_init();
        if ([NSProcessInfo.processInfo.arguments containsObject:@"--fp16"]) return !smoke(false);
        std::vector<llama_token> cpu, hybrid;
        if (!generate(path, false, cpu) || !generate(path, true, hybrid)) return 1;
        if (cpu.empty()) return 0; // Perplexity mode scores logits directly.
        fprintf(stderr, "%zu tokens, match=%d\n", cpu.size(), cpu == hybrid);
        return cpu != hybrid;
    }
}
#else
@interface Phone : UIViewController
@end
@implementation Phone {
    UILabel *_status;
    UIStackView *_stack;
}
- (void)viewDidLoad {
    [super viewDidLoad];
    self.view.backgroundColor = UIColor.systemBackgroundColor;
    _stack = [UIStackView new];
    _stack.axis = UILayoutConstraintAxisVertical;
    _stack.spacing = 16;
    _stack.translatesAutoresizingMaskIntoConstraints = NO;
    [self.view addSubview:_stack];
    [NSLayoutConstraint activateConstraints:@[
        [_stack.centerYAnchor constraintEqualToAnchor:self.view.centerYAnchor],
        [_stack.leadingAnchor constraintEqualToAnchor:self.view.leadingAnchor constant:20],
        [_stack.trailingAnchor constraintEqualToAnchor:self.view.trailingAnchor constant:-20]]];
    NSArray *titles = @[@"1. FP16 matmul", @"2. GGML MUL_MAT", @"3. SmolLM2 CPU vs ANE"];
#ifdef FREEANE_COREML_PROBE
#if FREEANE_IR
    titles = @[@"1. Dynamic FP16 matmul", @"2. GGML dynamic MUL_MAT", @"3. SmolLM2 (30 blocks)"];
#else
    titles = @[@"1. Fixed FP16 matmul", @"2. GGML fixed MUL_MAT", @"3. SmolLM2 CPU vs hybrid (block 0)"];
#endif
    titles = [titles arrayByAddingObject:@"Core ML baseline (public API)"];
    titles = [titles arrayByAddingObject:@"Core ML fixed projection"];
#endif
    for (NSString *title in titles) {
        UIButton *button = [UIButton buttonWithType:UIButtonTypeSystem];
        button.tag = _stack.arrangedSubviews.count;
        [button setTitle:title forState:UIControlStateNormal];
        [button addTarget:self action:@selector(run:) forControlEvents:UIControlEventTouchUpInside];
        [_stack addArrangedSubview:button];
    }
    _status = [UILabel new];
    _status.numberOfLines = 0;
    _status.text = @"FreeANE research • private API\nRun in order. Stop on failure.";
    [_stack addArrangedSubview:_status];
#if FREEANE_TEST_MIL
    for (UIButton *button in _stack.arrangedSubviews)
        if ([button isKindOfClass:UIButton.class]) button.hidden = button.tag != 2;
    UIButton *bench = (UIButton *)_stack.arrangedSubviews[2];
    bool cpuOnly = freeane_ios_incompatibility() || [NSProcessInfo.processInfo.arguments containsObject:@"--cpu-only"];
    [bench setTitle:cpuOnly ? @"Run SmolLM2 on CPU" : @"Run SmolLM2 CPU vs ANE" forState:UIControlStateNormal];
    _status.text = cpuOnly ? @"CPU only • 128 prompt + 64 decode" : @"A16 MIL • ANE prefill, CPU decode";
    if ([NSProcessInfo.processInfo.arguments containsObject:@"--throughput"] ||
        [NSProcessInfo.processInfo.arguments containsObject:@"--cpu-only"]) [self run:bench];
    return;
#endif
    if (const char *reason = freeane_ios_incompatibility()) {
        for (UIView *item in _stack.arrangedSubviews)
            if ([item isKindOfClass:UIButton.class] && item.tag < 3) ((UIButton *)item).enabled = NO;
        _status.text = [NSString stringWithUTF8String:reason];
        fprintf(stderr, "FreeANE: %s Skipping private MIL requests.\n", reason);
    }
#ifdef FREEANE_COREML_PROBE
    _status.text = freeane_probe_ffn() ? @"Block 0 + block 1 FFN" :
        [NSProcessInfo.processInfo.arguments containsObject:@"--h12-decode"] ?
        @"Block 0 including decode" : @"Block 0 prefill only. CPU decode.";
    NSArray *flags = @[@"--fp16", @"--ggml", @"--coreml-smollm", @"--coreml-matmul", @"--coreml-fixed"];
#if FREEANE_IR
    _status.text = @"ANECIR • dynamic weights, 30 blocks";
#endif
    if (freeane_probe_ffn() || [NSProcessInfo.processInfo.arguments containsObject:@"--h12-decode"])
        [self run:(UIButton *)_stack.arrangedSubviews[2]];
    else for (NSUInteger i = 0; i < flags.count; ++i) {
        if ([NSProcessInfo.processInfo.arguments containsObject:flags[i]]) {
            [self run:(UIButton *)_stack.arrangedSubviews[i]];
            break;
        }
    }
#endif
}
- (void)run:(UIButton *)sender {
    NSInteger index = sender.tag;
    _stack.userInteractionEnabled = NO;
    _status.text = @"Running… Keep the app open.";
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool {
            uint64_t before = freeane_ios_calls();
            NSString *result = test(index);
#ifdef FREEANE_COREML_PROBE
            NSString *text = index >= 3 ? result : [NSString stringWithFormat:@"%@\nProjection calls: %llu", result, freeane_ios_calls()-before];
#else
            NSString *text = [NSString stringWithFormat:@"%@\nANE submissions: %llu", result, freeane_ios_calls()-before];
#endif
            NSLog(@"FreeANE: %@", text);
            fprintf(stderr, "FreeANE result: %s\n", text.UTF8String);
            dispatch_async(dispatch_get_main_queue(), ^{
                self->_status.text = text;
                self->_stack.userInteractionEnabled = YES;
            });
        }
    });
}
@end

@interface App : UIResponder <UIApplicationDelegate>
@end
@implementation App
- (BOOL)application:(UIApplication *)app didFinishLaunchingWithOptions:(NSDictionary *)options {
    llama_backend_init();
    return YES;
}
@end
@interface PhoneScene : UIResponder <UIWindowSceneDelegate>
@property(nonatomic,strong) UIWindow *window;
@end
@implementation PhoneScene
- (void)scene:(UIScene *)scene willConnectToSession:(UISceneSession *)session options:(UISceneConnectionOptions *)options {
    self.window = [[UIWindow alloc] initWithWindowScene:(UIWindowScene *)scene];
    self.window.rootViewController = [Phone new];
    [self.window makeKeyAndVisible];
}
@end
int main(int argc, char **argv) {
    @autoreleasepool { return UIApplicationMain(argc, argv, nil, NSStringFromClass(App.class)); }
}
#endif
