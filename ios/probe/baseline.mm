// Public Core ML only. The generated model has float32 I/O; Espresso
// converts it to FP16 internally on the tested Mac.
#import <CoreML/CoreML.h>

NSString *baseline(NSURL *url, bool fixed) {
    if (!url) return @"FAIL: missing bundled Core ML model";
    NSError *error = nil;
    MLModelConfiguration *config = [MLModelConfiguration new];
    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    MLModel *model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
    if (!model) return error.localizedDescription;
    NSNumber *rows = [NSProcessInfo.processInfo.arguments containsObject:@"--wide"] ? @128 : @32;
    MLMultiArray *lhs = [[MLMultiArray alloc] initWithShape:fixed ? @[@1,@576,@1,@128] : @[@1,@1,rows,@576]
        dataType:MLMultiArrayDataTypeFloat32 error:&error];
    MLMultiArray *rhs = [[MLMultiArray alloc] initWithShape:@[@1,@1,@576,@576]
        dataType:MLMultiArrayDataTypeFloat32 error:&error];
    if (!lhs || !rhs) return error.localizedDescription;
    for (int i = 0; i < lhs.count; ++i) lhs[i] = @((i%13-6)*0.125f);
    for (int i = 0; i < rhs.count; ++i) rhs[i] = @(i%576 == (i/576*7)%576 ? 0.5f : 0.f);
    auto inputs = [[MLDictionaryFeatureProvider alloc] initWithDictionary:fixed ? @{@"lhs":lhs} : @{@"lhs":lhs, @"rhs":rhs}
                                                                   error:&error];
    if (!inputs) return error.localizedDescription;
    auto prediction = [model predictionFromFeatures:inputs error:&error];
    if (!prediction) return error.localizedDescription;
    MLMultiArray *y = [prediction featureValueForName:@"product"].multiArrayValue;
    if (![y.shape isEqualToArray:lhs.shape]) return @"FAIL: unexpected result shape";
    if (fixed) {
        MLModelConfiguration *cpu = [MLModelConfiguration new];
        cpu.computeUnits = MLComputeUnitsCPUOnly;
        auto reference = [MLModel modelWithContentsOfURL:url configuration:cpu error:&error];
        auto expected = [[reference predictionFromFeatures:inputs error:&error] featureValueForName:@"product"].multiArrayValue;
        if (!expected) return @"FAIL: missing CPU reference";
        for (int i = 0; i < y.count; ++i)
            if (!(fabs(y[i].floatValue-expected[i].floatValue) < 0.05)) return @"FAIL: convolution mismatch";
    } else {
        for (int i = 0; i < y.count; ++i) {
            int col = (i%576*7)%576;
            if (y[i].floatValue != lhs[i/576*576+col].floatValue*0.5f) return @"FAIL: projection mismatch";
        }
    }
    // This function runs on the app's background worker.
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block NSString *device = @"unknown";
    [MLComputePlan loadContentsOfURL:url configuration:config completionHandler:^(MLComputePlan *plan, NSError *err) {
        auto layer = plan.modelStructure.neuralNetwork.layers.firstObject;
        if (layer) {
            id preferred = [plan computeDeviceUsageForNeuralNetworkLayer:layer].preferredComputeDevice;
            if (preferred) device = NSStringFromClass([preferred class]);
        }
        dispatch_semaphore_signal(done);
    }];
    if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 15*NSEC_PER_SEC)))
        return @"PASS: Core ML projection. Plan timed out.";
    return [NSString stringWithFormat:@"PASS: Core ML projection\nPlan preference: %@", device];
}
