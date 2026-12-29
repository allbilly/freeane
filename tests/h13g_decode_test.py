import subprocess
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from h13g_decode import REGS, decode, nonlinear_tables, registers

kernel = subprocess.check_output([sys.argv[1], "kernel"])
chain = subprocess.check_output([sys.argv[1], "chain", "2"])
task, = decode(kernel)
assert set(task["registers"]) == set(map(hex, REGS))
assert len(REGS) == 140
assert task["header"][8]["fields"]["read0"] == 5
assert task["header"][9]["fields"]["kernel0"] == 3
reg = {v["name"]: v for v in task["registers"].values()}
assert reg["NE.MAC"]["fields"]["binary_point"] == 14
assert reg["NE.MAC"]["fields"]["arg_output"] == 1
assert reg["NE.MAC"]["unknown"] == 0
assert reg["SrcDMA.Format"]["fields"]["mem_fmt"] == 2
assert reg["SrcDMA.SecondConfig"]["raw"] == 0x8880
assert reg["SrcDMA.SecondConfig"]["inferred"]
assert reg["SrcDMA.SecondConfig"]["fields"]["reuse"] == 8
# M1 add([1,64,3,65], [1,64,3,65]) and broadcast sub([1,64,1,65], [1,64,1,1]).
second = registers({0x13820: 192, 0x13824: 576, 0x13828: 36864,
                    0x4820: 16, 0x4824: 1024})
assert all(item["inferred"] for item in second.values())
assert second["0x13824"]["fields"]["units_64B"] == 9
assert second["0x4820"]["fields"]["units_16B"] == 1
assert second["0x4824"]["fields"]["units_16B"] == 64
assert reg["Common.Conv"]["fields"]["ocg_size"] == 5
assert reg["KDMA.Size[15]"]["fields"]["units_64B"] * 64 == 24*384*2
assert registers({0xc804: 0x121c10})["0xc804"]["fields"]["nonlinear"] == 2
header = [0]*9 + [0x27]
mapping = {0xc804: 0x121c10, 0x1f808: 1, 0x1f848: 64, 0x1f888: 128}
for kind, fn in (("exp2", lambda i: 2**(i/32)), ("reciprocal", lambda i: 64/(32+i))):
    data = bytes(72) + struct.pack("<33e", *(fn(i) for i in range(33))) + bytes(54)
    assert not nonlinear_tables(header, mapping, 3, data)
    assert nonlinear_tables(header, mapping, 7, data)[0]["kind"] == kind
    try:
        nonlinear_tables(header, mapping, 7, data[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError("accepted truncated coefficient segment")
tasks = list(decode(chain))
assert len(tasks) == 8
assert not task["inherited"] and not tasks[0]["inherited"]
# Bias omits the previous matrix task's KDMA sizes but disables the lanes.
assert tasks[2]["inherited"]["0x1f888"] == tasks[1]["registers"]["0x1f888"]
assert not tasks[2]["registers"]["0x1f808"]["fields"]["enable"]
assert not tasks[5]["inherited"]
for i, t in enumerate(tasks):
    assert t["header"][0]["fields"]["tid"] == i
    assert t["registers"].keys().isdisjoint(t["inherited"])
    assert all(v["name"] != "Unmapped" for v in t["registers"].values())
    if i % 4 == 1:
        assert t["header"][10]["fields"]["tid"] == i-1
for bad in [kernel[:-4], chain[:28]+bytes([1, 0, 0, 0])+chain[32:], b""]:
    try:
        list(decode(bad))
    except ValueError:
        continue
    raise AssertionError("accepted malformed command")
