// Offline HWX export of a staged MIL program using Apple's ANECompiler.
// Unlike _ANEInMemoryModel (in-memory, no HWX bytes exposed), ANECCompile
// writes model.hwx. Input directory must contain model.mil and, when the
// MIL references @model_path/weights.bin, weights.bin.
//
// Build:
//   clang++ -std=c++17 -fobjc-arc -O2 scripts/anecompiler_hwx_dump.mm \
//       -framework Foundation -framework CoreFoundation -lobjc \
//       -o .ci/anecompiler_hwx_dump
// Usage:
//   .ci/anecompiler_hwx_dump INPUT_DIR OUTPUT_DIR [target]
// Target defaults to h13g (the M1 H13G arch used by ANECIR tests); pass
// h13 for the plain H13 arch. Diagnostic only: this does not change
// FreeANE execution, which still uses the in-memory compiler path.
#import <Foundation/Foundation.h>
#import <dlfcn.h>
#include <stdio.h>

typedef int (*CompileFn)(NSDictionary *, NSDictionary *, void (^)(unsigned int, NSDictionary *));
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 3 && argc != 4) { printf("usage: %s INPUT_DIR OUTPUT_DIR [target]\n", argv[0]); return 2; }
    NSString *input = @(argv[1]), *output = @(argv[2]);
    NSFileManager *fm = NSFileManager.defaultManager;
    [fm createDirectoryAtPath:output withIntermediateDirectories:YES attributes:nil error:nil];
    if (![fm fileExistsAtPath:[input stringByAppendingPathComponent:@"model.mil"]]) {
      NSLog(@"missing model.mil in %@", input); return 2;
    }
    void *library = dlopen("/System/Library/PrivateFrameworks/ANECompiler.framework/ANECompiler", RTLD_NOW);
    CompileFn compile = library ? (CompileFn)dlsym(library, "ANECCompile") : NULL;
    if (!compile) { NSLog(@"ANECCompile symbol not found"); return 1; }
    NSDictionary *options = @{@"InputNetworks": @[@{@"NetworkSourceFileName": @"model.mil",
        @"NetworkSourcePath": [input stringByAppendingString:@"/"]}],
      @"OutputFilePath": [output stringByAppendingString:@"/"], @"OutputFileName": @"model.hwx"};
    NSDictionary *flags = @{@"TargetArchitecture": argc == 4 ? @(argv[3]) : @"h13g",
      @"DumpStatusDictionaryToFile": @YES};
    __block unsigned int status = 0;
    int result = compile(options, flags, ^(unsigned int s, NSDictionary *info) {
      status = s;
      if (s) NSLog(@"Compile status %u: %@", s, info);
    });
    if (result || status || ![fm fileExistsAtPath:[output stringByAppendingPathComponent:@"model.hwx"]]) {
      NSLog(@"ANECCompile failed: result=%d status=%u", result, status); return 1;
    }
    printf("anecompiler_hwx_dump: wrote %s\n", [[output stringByAppendingPathComponent:@"model.hwx"] UTF8String]);
    return 0;
  }
}
