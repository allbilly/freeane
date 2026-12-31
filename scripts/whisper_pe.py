"""Offline Tiny.en compiler-template binding checks. Never opens a device."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import zlib

import numpy as np

from h13_common_decode import task_values, u32

W, C = 1500, 384
SIZE = W*C*2


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def isolate(root, bindings=None):
    meta = json.loads((root/"meta.json").read_text())
    data = zlib.decompress((root/"commands.template.zlib").read_bytes())
    check(hashlib.sha256(data).hexdigest() ==
          "7fe713868522c2333e6b99b58e338e8ab6dffce44becd1437d20b92e47021769", "unknown commands")
    ops = json.loads(zlib.decompress((root/"packing.json.zlib").read_bytes()))["coefficients"]["operations"]
    scratch = next(b["size"] for b in meta["layout"]["buffers"] if b["replay_bank"] == 3)
    tasks = []
    pos = 0
    for i in range(1783):
        end = u32(data, pos+28)
        packet = bytearray(data[pos:end or len(data)])
        packet[28:32] = bytes(4)
        regs, _ = task_values(packet, 0)
        tasks.append((pos, u32(packet, 32), u32(packet, 36), regs))
        pos = end
    for layer in range(4):
        tiles = {}
        shift = 436*layer
        qkv = ((38,"v_proj"), (39,"q_proj"), (43,"k_proj")) if layer == 3 else (
            (38,"k_proj"), (42,"q_proj"), (46,"v_proj"))
        for index, name in (*qkv,
                            (425,"out_proj"), (448,"fc1"), (449,"fc1"), (450,"fc2"), (451,"fc2")):
            pos, ports, kernel, r = tasks[index+shift]
            check(kernel == 0x21, "coefficient bank")
            prefix = f"model.encoder.layers.{layer}." + ("self_attn." if "_proj" in name else "")
            count = 0
            for engine in range(16):
                start = r[0x1f848+4*engine]
                end = start+r[0x1f888+4*engine]
                for op in ops:
                    if start <= op["offset"] < end:
                        check(op["tensor"].startswith(prefix+name+".") and
                              op["offset"]+op["bytes"] <= end, f"task {index+shift} {op} {start}:{end}")
                        if op["tensor"].endswith(".weight"):
                            count += op["bytes"]
                            tiles.setdefault(index+shift, []).append((op["first"], op["count"]))
            check(count == 2*r[12]*r[16], f"weight size task {index+shift}: {count}")
            yield layer, index+shift, hex(pos), name, "coefficients:1", count
        for index in (426, 452):
            i = index+shift
            pos, ports, _, r = tasks[i]
            src = 0 if index == 426 else SIZE
            check(r[0] == r[20] == 65536+W and r[12] == r[16] == C and
                  r[48] == 0 and r[0x8800] == 0x80000, "unexpected add")
            check(ports & 63 == 35 and r[0x13808] == src and r[0x13810] == 16*W and
                  src+SIZE <= scratch, "residual binding")
            last = i == 1760
            if last:
                check((ports>>6)&63 == 35 and r[0x1381c] == 0 and
                      r[0x13824] == 16*W and (ports>>12)&63 == 0, "last add")
            else:
                check((ports>>6)&63 == 0 and (ports>>12)&63 == 35 and
                      r[0x17804] == SIZE-src and r[0x1780c] == 16*W and
                      r[0x481c] == 0 and r[0x4820] == 3008, "L2 add")
            channels = 0
            for j in range(i-1, i-(2 if index == 426 else 3), -1):
                _, binding, _, producer = tasks[j]
                if last:
                    check((binding>>12)&63 == 35 and producer[0x17804] == channels*W*2
                          and producer[0x1780c] == 16*W, "scratch producer")
                else:
                    check((binding>>12)&63 == 0 and producer[0x4834] == channels*3008
                          and producer[0x4838] == 3008, "L2 producer")
                channels += producer[16]
            check(channels == C, "incomplete projection")
            if bindings is not None:
                bindings[i] = (r, [(tasks[j][3], tiles[j]) for j in
                                    range(i-1, i-(2 if index == 426 else 3), -1)])
            yield layer, i, hex(pos), "add", f"3:{src}+"+("3:0" if last else "L2:0"), SIZE


def reference(last):
    """Independent coordinate oracle vs packed scratch and L2 reads."""
    c, x = np.indices((C, W))
    a, b = (c*17+x*3)%509, (c*23+x*7)%997
    def scratch(t):
        buf = t.reshape(C//8, 8, W).transpose(0, 2, 1).astype("<f2").flatten()
        return buf[(c//8*W+x)*8+c%8]
    l2 = np.full((C, 1504), np.nan, dtype="<f2")
    l2[:, :W] = b
    got = scratch(a)+(scratch(b) if last else l2[:, :W])
    check(np.array_equal(got, a+b), "reference mismatch")
    return got.size


def signatures(shape=(4,)*4):
    """Synthetic C,D,H,W operands, with contiguous transposed source views."""
    check(len(shape) == 4 and min(shape) >= 2 and np.prod(shape) <= 256, "unsafe shape")
    tags = np.arange(np.prod(shape)).reshape(shape)
    a, b = tags.astype("<f2"), ((tags*13+7)%257).astype("<f2")
    results = {}
    for bit in range(-1, 11):
        left, right = a, b
        if 0 <= bit < 8:
            axis = 3-bit%4
            if bit < 4:
                left = a.take([0], axis=axis)
            else:
                right = b.take([0], axis=axis)
        elif bit == 8:
            left = a.reshape(shape[-1], *shape[1:3], shape[0]).swapaxes(0, 3)
        elif bit == 9:
            right = b.reshape(shape[-1], *shape[1:3], shape[0]).swapaxes(0, 3)
        result = left+right
        if bit == 10:
            result = result.swapaxes(0, 3)
        check(result.size == tags.size and result.nbytes == 2*tags.size, "unexpected span")
        results[bit] = result
    check(len({v.tobytes() for v in results.values()}) == 12, "ambiguous signatures")
    return results


if __name__ == "__main__":
    rows = list(isolate(Path(sys.argv[1])))
    for row in rows:
        if row[3] == "add":
            check(reference(row[1] == 1760) == SIZE//2, "short result")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("layer","task","offset","operation","input","bytes_per_weight_matrix_or_operand"))
    writer.writerows(rows)
