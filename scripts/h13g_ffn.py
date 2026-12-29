"""Offline H13G Whisper FFN generator. Inputs: prepare_native index and GGML."""
import argparse
from pathlib import Path
import struct

import numpy as np

from scripts.h13g_regs import COMMON, DST_DMA, HALF_ONE, KDMA, KDMA_BIAS_TAIL, L2, NE, PE, SRC_DMA


def packet(address, words):
    return [(len(words)-1) << 26 | address, *words]


def table(knots):
    # Observed H13G GELU mode fields bracketing the 33 programmable samples.
    values = np.asarray(knots, dtype="<f2")
    if values.shape != (33,) or not np.isfinite(values).all():
        raise ValueError("expected 33 finite FP16 knots on [-4,4]")
    return (struct.pack("<4H", 0xc466, 0x7c00, 0, 0x7c00) + values.tobytes()
            + struct.pack("<6H42x", 0, 0, 0x3c00, 0, 2, 1))


def coefficients(matrix, bias, lut):
    # One contiguous stream per engine, with bias before each output group.
    n, k = matrix.shape
    lanes = [lut]*16
    for start in range(0, n, 256):
        weights = matrix[start:start+256].reshape(16, -1, k).transpose(0, 2, 1)
        if bias is not None:
            biases = bias[start:start+256].reshape(16, 1, -1)
            weights = np.concatenate((biases, weights), axis=1)
        for i, lane in enumerate(weights):
            lanes[i] += lane.astype("<f2", copy=False).tobytes()
    return b"".join(lane.ljust((len(lane)+63)//64*64, b"\0") for lane in lanes)


def kernel_dma(offset, size, engines=16):
    cache, minimum = 2 << 6, 64
    tail = [cache]*4 + [0]*4 + [minimum]*4
    if not size:
        return packet(KDMA, [0, 0]+[cache]*16) + packet(KDMA_BIAS_TAIL, tail)
    stride = size//engines
    bases = [offset + i*stride for i in range(engines)] + [0]*(16-engines)
    config = [cache | int(i < engines) for i in range(16)]
    sizes = [stride]*engines + [minimum]*(16-engines)
    return packet(KDMA, [minimum, 0]+config+bases+sizes+tail)


def generate(up, bias, down, knots):
    d, hidden = down.shape
    if d not in (384, 512) or hidden != 4*d or up.shape != (hidden, d) or bias.shape != (hidden,):
        raise ValueError("expected tiny or base FFN matrices")
    return projections(d, (up, bias, down, table(knots)), None)


def projections(d, ffn, qkv):
    """Transpose the host rows once, then reuse the input across projections."""
    frames, pitch, l2_pitch = 1500, 3008, 3024
    single = frames*d*2
    scratch = single*4 if ffn else 0
    # Descending up-projection slices reuse the transposed input in L2.
    slices = (256, 1280) if d == 384 else (512, 768, 768)
    tasks = [("transpose", 0, frames, 16 if d == 384 else 22)]
    if ffn:
        up, bias, down, lut = ffn
        hidden = 4*d
        end = hidden
        for n in slices:
            end -= n
            tasks.append(("up", end, n, {256:25, 512:67, 768:100, 1280:125}[n]))
        tasks += [("down", 0, 256, 100 if d == 384 else 134),
                  ("down", 256, d-256, 78 if d == 384 else 134)]
    else:
        tasks += [("qkv", j*d, d, 37 if d == 384 else 67) for j in (2, 1, 0)]
    commands, weights = bytearray(), bytearray()
    for i, (stage, start, n, cycles) in enumerate(tasks):
        first, last = i == 0, i == len(tasks)-1
        expand = stage in ("up", "qkv")
        width = d if first else frames
        cin = frames if first else d if expand else hidden
        dims = (1 << 16) | width
        group_log = 0 if first else 3 if n == 128 else 4
        conv = 1 | 1 << 5 | group_log << 10 | 1 << 13 | 1 << 15 | 1 << 28 | 1 << 30
        config = 1 | 4 << 19
        if not expand:
            config |= 1 << 28
        if n == 128:
            config |= 1 << 8 | 1 << 16
        common = [dims, 1, 0x22, cin, n, dims, 1, conv, 0x2041,
                  1 | 1 << 16 | first << 14, 1, 0, 0, config, 1 << 20, 0]
        src = [0]*28
        src[1], src[16] = 0x8880, 1 << 8
        l2 = [0]*18
        scale = HALF_ONE  # float16(1.0)
        ne = [0x82, 1 << 20 | 14 << 9, 0, 0, scale]
        read, write = 3, 3
        if first:
            read = 4
            data = b""
            src[:7] = [0x33881, src[1], 0, single, 2*d, single, single]
            src[14] = 0x1002031
            l2[1:7] = [0x500172, d*l2_pitch, 256, frames*256, frames*256, frames*256]
            l2[12:17] = [0x500170, 0, l2_pitch, d*l2_pitch, d*l2_pitch]
            ne[1] |= 12
            dst = [0xc0, scratch, pitch, pitch, d*pitch, d*pitch, 0x1302031]
            control = 1 << 28 | 0xd8 << 8
        elif expand:
            if ffn:
                data = coefficients(up[start:start+n], bias[start:start+n], lut)
            else:
                matrix, add = qkv[start//d]
                data = coefficients(matrix, add, b"")
            if i == 1:
                src[:7] = [0x48880, src[1], scratch, pitch, pitch, d*pitch, d*pitch]
                src[14] = 0x1002031
            else:
                read = 0
                src[0], src[14] = 0x8880, 1 << 24
            l2[1:6] = [0x160 if read else 0x100, 0, l2_pitch, d*l2_pitch, d*l2_pitch]
            l2[12:14] = [0x84a if ffn else 0x14a, d*l2_pitch]
            if ffn:
                ne[1] |= 2 << 16 | 16
                dst = [0x40003c1, start*frames*2, frames*16, frames*16, scratch, scratch, 0x8302031]
            else:
                write = 5
                ne[1] |= 16 if add is not None else 0
                dst = [0x40000c1, start*pitch, pitch, pitch, 3*d*pitch, 3*d*pitch, 0x1302031]
            control = 1 << 29 | (0x28 if read else 0 if start else 0x90) << 8
        else:
            write = 5
            data = coefficients(down[start:start+n], None, b"")
            src[:7] = [0x13901 if last else 0x7bb81, src[1], 0, frames*16, frames*16, scratch, scratch]
            src[14] = 0x8002031
            l2[1:7] = [0x842 if last else 0x872, 0, 256, *([hidden*256]*3)]
            l2[12:14] = [0x14a if last else 0x17a, hidden*256]
            dst = [0x40000c1, start*2, single, d*2, single, single, 0x1302031]
            control = 3 << 28 | (0x90 if last else 8) << 8
        binding = ((read | 32 if read else 0) | (write | 32) << 12 |
                   (not last) << 23 | 5 << 24)
        header = [i | (not first) << 24 | last << 25, cycles | (0 if last else 156 << 16),
                  0x408 if first else 0x422 if last else 0x400, 0,
                  0x68 if first else 0xfff86a if last else 0xfff800, 0, control,
                  0 if last else len(commands)+(512 if first else 768), binding, 33 if data else 0]
        words = header + kernel_dma(len(weights), len(data))
        for base, values in ((COMMON, common), (SRC_DMA, src), (L2, l2),
                             (PE, [0]*4), (NE, ne), (DST_DMA, dst)):
            words.extend(packet(base, values))
        commands.extend(struct.pack(f"<{len(words)}I", *words))
        if not last:
            commands.extend(bytes(-len(commands) % 256))
        weights.extend(data)
    return bytes(commands), bytes(weights)


def model_layer(index, layer):
    lines = (index/"encoder.idx").read_text().splitlines()
    version, width, count, size = lines[0].split()
    d = int(width)
    if version != "FREEANE_V1" or not 0 <= layer < int(count) or d not in (384, 512):
        raise ValueError("unsupported index or layer")
    entries = dict((name, (int(o), int(n), int(f))) for name, o, n, f in map(str.split, lines[1:]))
    model = index/"model.bin"
    if model.stat().st_size != int(size):
        raise ValueError("wrong checkpoint size")

    def tensor(name, shape):
        offset, n, fmt = entries[f"blocks.{layer}.{name}"]
        if offset < 0 or n != np.prod(shape) or fmt not in (0, 1):
            raise ValueError("bad tensor index")
        return np.fromfile(model, "<f2" if fmt else "<f4", n, offset=offset).reshape(shape)

    return d, tensor


def model_ffn(index, layer, knots):
    d, tensor = model_layer(index, layer)
    return generate(tensor("mlp.0.weight", (4*d, d)), tensor("mlp.0.bias", (4*d,)),
                    tensor("mlp.2.weight", (d, 4*d)), knots)


def model_qkv(index, layer, gain=1):
    d, tensor = model_layer(index, layer)
    matrices = []
    for name in ("query", "key", "value"):
        matrix = tensor(f"attn.{name}.weight", (d, d))
        bias = None if name == "key" else tensor(f"attn.{name}.bias", (d,))
        if name == "value":
            matrix, bias = matrix*gain, bias*gain
        matrices.append((matrix, bias))
    return projections(d, None, matrices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("layer", type=int)
    parser.add_argument("knots", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cmd, coeff = model_ffn(args.index, args.layer, np.load(args.knots, allow_pickle=False))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"commands.bin").write_bytes(cmd)
    (args.out/"coefficients.bin").write_bytes(coeff)
