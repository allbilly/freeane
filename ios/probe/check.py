"""Run on macOS. No iPhone, signing, simulator or downloaded model needed."""
import ast
import plistlib
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.models.compute_plan import MLComputePlan
from coremltools.models import datatypes
from coremltools.models.neural_network import NeuralNetworkBuilder

here = Path(__file__).resolve().parent
root = here.parents[1]
out = root / ".ci" / "probe"
out.mkdir(parents=True, exist_ok=True)
run = Path(tempfile.mkdtemp(dir=out))
print(run, flush=True)
subprocess.run(["xcrun", "clang", "-fobjc-arc", "-framework", "Foundation",
                here / "compile.m", "-o", run / "compile"], check=True)
rng = np.random.default_rng(42)
failures = []


def offline(source, name, required=()):
    for target, subtype in (("h12", 3), ("h13", 4)):
        dest = run / f"{name}-{target}"
        dest.mkdir()
        with (dest / "compiler.log").open("w") as log:
            result = subprocess.run([run / "compile", source, target, dest], stdout=log,
                                    stderr=subprocess.STDOUT, timeout=60)
        hwx = dest / "model.hwx"
        size = hwx.stat().st_size if hwx.exists() else 0
        if result.returncode == 0 and size >= 32:
            with hwx.open("rb") as f:
                header = struct.unpack("<III", f.read(12))
            if header != (0xbeefface, 0x80, subtype):
                raise RuntimeError(f"{hwx}: unexpected header {header}")
            print(f"{name} {target}: HWX subtype {subtype}, {size} bytes", flush=True)
        else:
            details = (dest / "compiler.log").read_text(errors="replace")
            error = re.search(r"ErrorList =\s*\(\s*([^\n]+)", details)
            message = error[1].split("\\n")[0] if error else f"exit {result.returncode}"
            print(f"{name} {target}: {message}", flush=True)
            if target in required or not error:
                failures.append(f"{name}/{target}")


# Use the actual Objective-C string literal rather than a second MIL generator.
src = (root / "src/macos.mm").read_text().split("NSString * mil = [NSString stringWithFormat:", 1)[1]
fmt = "".join(ast.literal_eval(s) for s in re.findall(r'"(?:\\.|[^"\\])*"', src.split(", cap,k,k,n,cap,n];", 1)[0]))
mil = run / "model.mil"
mil.write_text(fmt % (32, 576, 576, 576, 32, 576))
offline(mil, "freeane", ("h13",))
older = run / "earlier"
older.mkdir()
(older / "model.mil").write_text(mil.read_text().replace("main<ios18>", "main<ios16>"))
offline(older / "model.mil", "ios16", ("h13",))


def legacy(m, n, k, fixed=False):
    name = f"{'conv' if fixed else 'dynamic'}-{m}-{n}-{k}"
    x = rng.integers(-3, 4, (m, k)).astype(np.float32) / 8
    w = rng.integers(-3, 4, (n, k)).astype(np.float32) / 8
    expected = x @ w.T
    shape = (1, k, 1, m) if fixed else (1, 1, m, k)
    inputs = [("lhs", datatypes.Array(*shape))]
    data = {"lhs": np.ascontiguousarray((x.T if fixed else x).reshape(shape))}
    if not fixed:
        inputs.append(("rhs", datatypes.Array(1, 1, n, k)))
        data["rhs"] = w.reshape(1, 1, n, k)
    b = NeuralNetworkBuilder(inputs, [("product", None)], disable_rank5_shape_mapping=True,
                             use_float_arraytype=True)
    if fixed:
        b.add_convolution("projection", k, n, 1, 1, 1, 1, "valid", 1,
                          w.T.reshape(1, 1, k, n), None, False, input_name="lhs", output_name="product")
        spec = b.spec
        weights = spec.neuralNetwork.layers[0].convolution.weights
        weights.float16Value = np.asarray(weights.floatValue, dtype="<f2").tobytes()
        weights.ClearField("floatValue")
        if m == 128:
            # Bundle only protobuf framing. The phone inserts GGUF weights.
            assert weights.float16Value == w.astype("<f2").tobytes()
            prefix, suffix = spec.SerializeToString().split(weights.float16Value)
            (run / f"conv-{n}-{k}.head").write_bytes(prefix)
            (run / f"conv-{n}-{k}.tail").write_bytes(suffix)
    else:
        b.add_batched_mat_mul("projection", ["lhs", "rhs"], "product", transpose_b=True)
        spec = b.spec
    path = run / f"{name}.mlmodel"
    ct.utils.save_spec(spec, str(path))
    subprocess.run(["xcrun", "coremlcompiler", "compile", path, run, "--platform", "iOS",
                    "--deployment-target", "18.0", "--add-mlprogram-if-eligible", "disable"],
                   check=True, stdout=subprocess.DEVNULL)
    package = path.with_suffix(".mlmodelc")
    plan = MLComputePlan.load_from_path(str(package), compute_units=ct.ComputeUnit.CPU_AND_NE)
    for layer in plan.model_structure.neuralnetwork.layers:
        usage = plan.get_compute_device_usage_for_neuralnetwork_layer(layer)
        print(name, "Mac plan:", type(usage.preferred_compute_device).__name__ if usage else "unknown")
    for units in (ct.ComputeUnit.CPU_ONLY, ct.ComputeUnit.CPU_AND_NE):
        model = ct.models.CompiledMLModel(str(package), compute_units=units)
        y = model.predict(data)["product"]
        actual = y.reshape(n, m).T if fixed else y.reshape(m, n)
        print(name, units.name, "max error", np.abs(actual-expected).max(), flush=True)
        np.testing.assert_allclose(actual, expected, atol=0.03125, rtol=0.01)
    ir = run / f"{name}-ir"
    ir.mkdir()
    subprocess.run([sys.executable, here / "espresso.py", next(package.glob("*.espresso.net")), ir],
                   check=True, timeout=60)
    graph = plistlib.loads((ir / "net.plist").read_bytes())["net"]
    if not fixed:
        if (len(graph["Inputs"]) != 2 or
                any(graph[i]["InputType"] != "Float16" for i in graph["Inputs"]) or
                not any(graph[i]["Type"] == "MatrixMultiplication" for i in graph["Units"])):
            raise RuntimeError("Expected two FP16 inputs and a matrix multiplication")
    offline(ir / "net.plist", name, ("h13",) if fixed and m != 128 else ("h12", "h13"))


for n, k in ((576, 576), (192, 576), (1536, 576), (576, 1536)):
    legacy(32, n, k)
    legacy(128, n, k, fixed=True)
legacy(32, 576, 576, fixed=True)
if "--h12" in sys.argv:
    for rows in (64, 96, 160, 256):
        legacy(rows, 576, 576, fixed=True)
    for n, k in ((576, 576), (192, 576), (1536, 576), (576, 1536)):
        legacy(128, n, k)
if failures:
    raise SystemExit(f"Compiler checks failed: {failures}")
print(f"Optional phone build: PROBE_DIR={run} bash ios/build.sh")
