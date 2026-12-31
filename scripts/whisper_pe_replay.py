"""Offline add replay: compiler tile map versus a dense Tiny.en oracle."""
from pathlib import Path
import sys
import numpy as np
from whisper_pe import C, W, SIZE, check, isolate
from whisper_residual import encode, frontend, pcm, load


def replay(binding, residual, inputs, matrix, bias, last):
    regs, producers = binding
    # Fixed FP16 boundaries; use double accumulation to isolate addressing.
    a, w, b = [v.astype("<f2").astype("d") for v in (inputs, matrix, bias)]
    residual = residual.astype("<f2")
    expected = residual + (a @ w.T + b).astype("<f2")
    scratch = np.full(SIZE, np.nan, "<f2")
    l2 = np.full(384*1504, np.nan, "<f2")

    def pack(values, start):
        data = values.reshape(W, -1, 8).transpose(1, 0, 2).flatten()
        check(start % 2 == 0 and start+data.nbytes <= scratch.nbytes, "scratch overflow")
        scratch[start//2:start//2+data.size] = data

    pack(residual, SIZE if last or len(producers) == 2 else 0)
    covered = []
    for producer, tiles in producers:
        base = producer[0x17804 if last else 0x4834]
        pitch = 2*W if last else producer[0x4838]
        columns = sorted(j for first, count in tiles for j in range(first, first+count))
        check(columns == list(range(base//pitch, base//pitch+producer[16])), "tile destination")
        covered.extend(columns)
        for first, count in tiles:
            s = slice(first, first+count)
            values = (a @ w[s].T+b[s]).astype("<f2")
            if last:
                pack(values, base+(first-columns[0])*pitch)
            else:
                for k in range(count):
                    offset = (base+(first-columns[0]+k)*pitch)//2
                    l2[offset:offset+W] = values[:, k]
    check(covered == list(range(C)), "missing channels")
    t, c = np.ogrid[:W, :C]

    def read(buf, base, pitch, group):
        address = base+(c//group)*pitch+2*(t*group+c%group)
        check(address.min() >= 0 and address.max()+2 <= buf.nbytes and
              not np.any(address % 2), "read out of bounds")
        return buf[address//2]

    left = read(scratch, regs[0x13808], regs[0x13810], 8)
    right = (read(scratch, regs[0x1381c], regs[0x13824], 8) if last else
             read(l2, regs[0x481c], regs[0x4820], 1))
    got = left+right
    check(np.isfinite(got).all() and np.array_equal(expected, got), "dense mismatch")
    wrong = np.count_nonzero(left+np.roll(right, 1, axis=1) != expected)
    check(wrong > 0, "insensitive control")
    return got.size, wrong


def main(root, bundle, clip):
    bindings = {}
    list(isolate(root, bindings))
    weights = load(bundle, ("",))
    filters = np.fromfile(bundle/"model.bin", "<f4", 80*201, offset=56).reshape(80, 201)
    x = frontend(pcm(clip), filters, weights)
    print("task,projection,matched,one_channel_shift_mismatches")

    def observe(layer, key, residual, inputs):
        task = 436*layer+(426 if key == "attn.out" else 452)
        name = f"blocks.{layer}.{key}"
        result = replay(bindings.pop(task), residual, inputs,
                        weights[name+".weight"].reshape(C, -1), weights[name+".bias"], task == 1760)
        print(task, name, *result, sep=",")

    encode(x, weights, "half", observe=observe)
    check(not bindings, "missing residuals")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
