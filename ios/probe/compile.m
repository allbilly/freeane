// Offline only. Adapted from the compiler invocation in allbilly/ane,
// gpt2/training/dump_hwx.m. This tool never loads or submits a HWX.
#import <Foundation/Foundation.h>
#include <dlfcn.h>

typedef int (*Compiler)(NSDictionary *, NSDictionary *, void (^)(unsigned, NSDictionary *));

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 4) return 2;
        NSString *file = @(argv[1]), *target = @(argv[2]), *out = @(argv[3]);
        void *lib = dlopen("/System/Library/PrivateFrameworks/ANECompiler.framework/ANECompiler", RTLD_NOW);
        Compiler compile = lib ? (Compiler)dlsym(lib, "ANECCompile") : NULL;
        if (!compile) return 2;
        BOOL legacy = [file.pathExtension isEqualToString:@"plist"];
        NSDictionary *input = @{
            (legacy ? @"NetworkPlistName" : @"NetworkSourceFileName"): file.lastPathComponent,
            (legacy ? @"NetworkPlistPath" : @"NetworkSourcePath"): [file.stringByDeletingLastPathComponent stringByAppendingString:@"/"],
        };
        NSDictionary *options = @{
            @"InputNetworks": @[input], @"OutputFilePath": [out stringByAppendingString:@"/"],
            @"OutputFileName": @"model.hwx",
        };
        __block unsigned status = 0;
        int rc = compile(options, @{@"TargetArchitecture":target}, ^(unsigned code, NSDictionary *info) {
            if (code) { status = code; NSLog(@"status %u: %@", code, info); }
        });
        NSLog(@"compiler return %d, status %u", rc, status);
        return rc || status ? 1 : 0;
    }
}
