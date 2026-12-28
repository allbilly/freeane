import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from h13g_decode import REGS, decode, registers

kernel = subprocess.check_output([sys.argv[1], "kernel"])
chain = subprocess.check_output([sys.argv[1], "chain", "2"])
task, = decode(kernel)
assert set(task["registers"]) == set(map(hex, REGS))
assert len(REGS) == 140
assert task["header"][8]["fields"]["read0"] == 5
assert task["header"][9]["fields"]["kernel0"] == 3
reg = {v["name"]: v for v in task["registers"].values()}
assert reg["NE.MAC"]["fields"]["binary_point"] == 14
assert reg["NE.MAC"]["unknown"] == 1 << 20
assert reg["SrcDMA.Format"]["fields"]["mem_fmt"] == 2
assert reg["SrcDMA.Pad2"]["raw"] == 0x8880
assert reg["Common.Conv"]["fields"]["ocg_size"] == 5
assert reg["KDMA.Size[15]"]["fields"]["units_64B"] * 64 == 24*384*2
assert registers({0xc804: 0x121c10})["0xc804"]["fields"]["nonlinear"] == 2
tasks = list(decode(chain))
assert len(tasks) == 8
for i, t in enumerate(tasks):
    assert t["header"][0]["fields"]["tid"] == i
    assert all(v["name"] != "Unmapped" for v in t["registers"].values())
    if i % 4 == 1:
        assert t["header"][10]["fields"]["tid"] == i-1
for bad in [kernel[:-4], chain[:28]+bytes([1, 0, 0, 0])+chain[32:], b""]:
    try:
        list(decode(bad))
    except ValueError:
        continue
    raise AssertionError("accepted malformed command")
