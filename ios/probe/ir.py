"""Package the four weight-free Espresso graphs for the ANECIR probe."""
import plistlib
import os
from pathlib import Path
import shutil
import sys

root, dest, arch, rows = sys.argv[1:]
if arch in ("h12", "h15"):
    dest = Path(os.environ["TARGET_BUILD_DIR"]) / os.environ["WRAPPER_NAME"]
for n, k in ((576, 576), (192, 576), (1536, 576), (576, 1536)):
    m = int(rows)
    wide = arch == "h13" and rows in ("256", "512")
    src = Path(root) / f"dynamic-{128 if wide else rows}-{n}-{k}-ir"
    out = Path(dest) / f"ir-p-{rows}-{n}-{k}"
    out.mkdir(parents=True, exist_ok=True)
    graph = plistlib.loads((src / "net.plist").read_bytes())
    net = graph["net"]
    # Eliminate per-call input, weight, and output transposes: feed [C=M,H=1,W=K]
    # and pre-transposed weights [C=K,H=1,W=N] directly to MatrixMultiplication.
    net["Units"] = ["productmatmult"]
    for unit in ("product_transposed_x", "product_transposed_y", "product"):
        net.pop(unit, None)
    net["lhs"].update(InputChannels=m, InputHeight=1, InputWidth=k,
                      InputRowStride=k*2, InputPlaneStride=k*2)
    net["rhs"].update(InputChannels=k, InputHeight=1, InputWidth=n,
                      InputRowStride=n*2, InputPlaneStride=n*2)
    net["productmatmult"]["Bottom"] = ["lhs", "rhs"]
    net["productmatmult"]["UnescapedBottom"] = ["lhs", "rhs"]
    net["productmatmult"]["OutputChannels"] = m
    net["product@output"]["Bottom"] = "productmatmult"
    net["product@output"]["OutputRowStride"] = n*2
    net["product@output"]["OutputPlaneStride"] = n*2
    for i, name in enumerate(net["Weights"]):
        path = src / name
        shutil.copyfile(path, out / path.name)
        net["Weights"][i] = path.name
    (out / "net.plist").write_bytes(plistlib.dumps(graph))
    options = {arch: dict(SpatialSplitMode="GenericDAG", TargetArchitecture=arch)}
    (out / "compiler_options_net.plist").write_bytes(plistlib.dumps(options))
