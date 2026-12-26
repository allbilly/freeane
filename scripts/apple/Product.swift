import CoreAI
import CoreML
import Foundation

private enum Failure: Error { case badOutput }

// The C caller serializes invocations and keeps all pointers alive until return.
private final class Product: @unchecked Sendable {
    let lhsShape, rhsShape, shape: [Int]
    var ml: MLModel?
    var ai: InferenceFunction?
    var rhsML: MLMultiArray?
    var rhsAI: NDArray?
    var ok = false

    init(_ m: Int, _ n: Int, _ k: Int) {
        lhsShape = [1, 1, m, k]
        rhsShape = [1, 1, n, k]
        shape = [1, 1, m, n]
    }

    func load(_ path: URL) async throws {
        if path.pathExtension == "aimodel" {
            let model = try await AIModel(contentsOf: path,
                options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine))
            ai = try model.loadFunction(named: "main")
            guard ai != nil else { throw Failure.badOutput }
        } else {
            let config = MLModelConfiguration()
            config.computeUnits = .cpuAndNeuralEngine
            let compiled = try await MLModel.compileModel(at: path)
            defer { try? FileManager.default.removeItem(at: compiled) }
            let plan = try await MLComputePlan.load(contentsOf: compiled, configuration: config)
            if case let .program(program) = plan.modelStructure,
               let main = program.functions["main"] {
                for op in main.block.operations where op.operatorName != "const" {
                    if let usage = plan.deviceUsage(for: op) {
                        let device: String
                        switch usage.preferred {
                        case .cpu: device = "CPU"
                        case .neuralEngine: device = "ANE"
                        case .gpu: device = "GPU"
                        @unknown default: device = "unknown"
                        }
                        fputs("CoreML plan \(path.lastPathComponent) \(op.operatorName): \(device)\n", stderr)
                    }
                }
            }
            ml = try await MLModel.load(contentsOf: compiled, configuration: config)
        }
    }

    func predict(_ x: UnsafePointer<Float16>, _ w: UnsafePointer<Float16>,
                 _ y: UnsafeMutablePointer<Float16>) async throws {
        let count = shape[2] * shape[3]
        if let ai {
            func tensor(_ p: UnsafePointer<Float16>, _ dims: [Int]) -> NDArray {
                var a = NDArray(shape: dims, scalarType: .float16)
                let view = a.mutableView(as: Float16.self)
                var span = view.contiguousElements!
                span.withUnsafeMutableBufferPointer { $0.baseAddress!.update(from: p, count: $0.count) }
                return a
            }
            if rhsAI == nil { rhsAI = tensor(w, rhsShape) }
            var outputs = try await ai.run(inputs: ["lhs": tensor(x, lhsShape), "rhs": rhsAI!])
            guard let a = outputs.remove("product")?.ndArray, a.shape == shape,
                  let span = a.view(as: Float16.self).contiguousElements else { throw Failure.badOutput }
            span.withUnsafeBufferPointer { y.update(from: $0.baseAddress!, count: count) }
        } else if let ml {
            func array(_ p: UnsafePointer<Float16>, _ dims: [Int]) throws -> MLMultiArray {
                let a = try MLMultiArray(shape: dims.map(NSNumber.init(value:)), dataType: .float16)
                a.dataPointer.copyMemory(from: p, byteCount: 2*dims[2]*dims[3])
                return a
            }
            if rhsML == nil { rhsML = try array(w, rhsShape) }
            let inputs = try MLDictionaryFeatureProvider(dictionary: ["lhs": array(x, lhsShape), "rhs": rhsML!])
            let out = try await ml.prediction(from: inputs)
            guard let a = out.featureValue(for: "product")?.multiArrayValue,
                  a.dataType == .float16, a.shape.map(\.intValue) == shape,
                  a.strides[3].intValue == 1, a.strides[2].intValue == shape[3] else { throw Failure.badOutput }
            UnsafeMutableRawPointer(y).copyMemory(from: a.dataPointer, byteCount: 2*count)
        } else { throw Failure.badOutput }
    }
}

// Share specialized functions, but retain a separate RHS per weight plan.
private var models: [String: Product] = [:]

@_cdecl("apple_run")
public func appleRun(_ slot: UnsafeMutablePointer<UnsafeMutableRawPointer?>,
              _ m: Int, _ n: Int, _ k: Int, _ x: UnsafeRawPointer,
              _ w: UnsafeRawPointer, _ y: UnsafeMutableRawPointer) -> Bool {
    if slot.pointee == nil {
        slot.pointee = Unmanaged.passRetained(Product(m,n,k)).toOpaque()
    }
    let p = Unmanaged<Product>.fromOpaque(slot.pointee!).takeUnretainedValue()
    let done = DispatchSemaphore(value: 0)
    Task.detached {
        defer { done.signal() }
        do {
            if p.ml == nil && p.ai == nil {
                let env = ProcessInfo.processInfo.environment
                let ext = env["APPLE_API"] == "CoreAI" ? "aimodel" : "mlpackage"
                let path = "\(env["APPLE_ASSETS"]!)/\(m)-\(n)-\(k).\(ext)"
                if models[path] == nil {
                    let model = Product(m,n,k)
                    try await model.load(URL(fileURLWithPath: path))
                    models[path] = model
                }
                p.ml = models[path]?.ml
                p.ai = models[path]?.ai
            }
            try await p.predict(x.assumingMemoryBound(to: Float16.self),
                                w.assumingMemoryBound(to: Float16.self),
                                y.assumingMemoryBound(to: Float16.self))
            p.ok = true
        } catch {
            fputs("Apple matmul \(m)x\(n)x\(k): \(error)\n", stderr)
            p.ok = false
        }
    }
    done.wait()
    return p.ok
}

@_cdecl("apple_free")
public func appleFree(_ p: UnsafeMutableRawPointer?) {
    if let p { Unmanaged<Product>.fromOpaque(p).release() }
}
