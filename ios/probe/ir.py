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
    wide = arch == "h13" and rows in ("256", "512")
    src = Path(root) / f"dynamic-{128 if wide else rows}-{n}-{k}-ir"
    out = Path(dest) / f"ir-{rows}-{n}-{k}"
    out.mkdir(parents=True, exist_ok=True)
    graph = plistlib.loads((src / "net.plist").read_bytes())
    if wide:
        net = graph["net"]
        net["lhs"]["InputHeight"] = net["productmatmult"]["OutputChannels"] = int(rows)
        net["lhs"]["InputPlaneStride"] *= int(rows)//128
        net["product@output"]["OutputPlaneStride"] *= int(rows)//128
    for i, name in enumerate(graph["net"]["Weights"]):
        path = src / name
        shutil.copyfile(path, out / path.name)
        graph["net"]["Weights"][i] = path.name
    (out / "net.plist").write_bytes(plistlib.dumps(graph))
    options = {arch: dict(SpatialSplitMode="GenericDAG", TargetArchitecture=arch)}
    (out / "compiler_options_net.plist").write_bytes(plistlib.dumps(options))
