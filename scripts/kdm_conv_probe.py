#!/usr/bin/env python3
"""Python KDM conv probe: ports h13g::kernel + ensure_kdm repack + pack.

Synthetic weights/input, host oracle, single submission, dump preserved.
Geometry mirrors conv1: K pitch 96, N 384, rows 32 (one chunk).
"""
import ctypes, fcntl, mmap, os, struct, sys
import numpy as np

K, N, ROWS = 256, 384, 512
ENGINES = 16
E_CH = N // ENGINES  # 24
SE = 32
KDM_DESC, KDM_PAYLOAD = 628, 640
Y_BYTES = 16384 * 32 * 2

def fp16(x):
    return np.float16(x)

def compute_row_scale(row, limit):
    peak = float(np.max(np.abs(row))) if len(row) else 0.0
    shift = 0
    if peak:
        shift = int(np.floor(np.log2(limit))) - int(np.floor(np.log2(peak)))
        if np.ldexp(peak, shift) > limit:
            shift -= 1
    return shift, np.ldexp(1.0, shift), np.ldexp(1.0, -shift)

def kernel(slice_n, k, width, total_e_ch, blk_off, dst_off=0):
    t = [0] * 157
    dram_stride = (width * 2 + 63) & ~63
    l2_stride = (width * 2 + 15) & ~15
    slice_bytes = (slice_n // ENGINES) * k * 2
    eng_stride = total_e_ch * k * 2
    blk_bytes = blk_off * k * 2
    t[0] = (1 << 25) | (0x40 << 16)
    t[2] = 0x422
    t[4] = 0xfff86a
    t[6] = (1 << 28) | (1 << 29) | (1 << 15) | (1 << 12) | (1 << 11)
    t[8] = (5 << 24) | ((1 << 5 | 4) << 12) | (1 << 5 | 5)
    t[9] = 1 << 5 | 3
    cursor = 10
    def packet(address, count):
        nonlocal cursor
        t[cursor] = ((count - 1) << 26) | address
        base = cursor + 1
        cursor += 1 + count
        return base
    c = packet(0x1f800, 62)
    t[c + 0] = 64
    for i in range(ENGINES):
        t[c + 2 + i] = (2 << 6) | 1
        t[c + 18 + i] = i * eng_stride + blk_bytes
        t[c + 34 + i] = slice_bytes
    for i in range(4):
        t[c + 50 + i] = 2 << 6
    r = packet(0, 16)
    t[r + 0] = t[r + 5] = (1 << 16) | width
    t[r + 1] = t[r + 6] = 1
    t[r + 2] = 2 | (2 << 4)
    t[r + 3] = k
    t[r + 4] = slice_n
    t[r + 7] = 1 | (1 << 5) | (5 << 10) | (1 << 13) | (1 << 15) | (1 << 28) | (1 << 30)
    t[r + 8] = 0x2041
    t[r + 9] = 1 | (1 << 16)
    t[r + 10] = 1
    t[r + 13] = 1 | (1 << 2) | (4 << 8) | (4 << 12) | (4 << 16) | (4 << 19)
    t[r + 14] = 1 << 20
    s = packet(0x13800, 28)
    t[s + 0] = 1 | (8 << 4) | (8 << 8) | (3 << 12) | (3 << 16)
    t[s + 1] = (8 << 4) | (8 << 8) | (8 << 12)
    t[s + 3] = t[s + 4] = dram_stride
    t[s + 5] = k * dram_stride
    t[s + 14] = (1 << 24) | (1 | (3 << 4) | (2 << 12))
    t[s + 16] = 1 << 8
    l = packet(0x4800, 18)
    t[l + 1] = t[l + 12] = (1 << 8) | (1 << 6) | (1 << 4) | (1 << 5) | 2 | (1 << 20) | (1 << 22)
    t[l + 3] = t[l + 14] = l2_stride
    t[l + 4] = t[l + 13] = k * l2_stride + 48
    t[l + 5] = t[l + 6] = k * l2_stride
    t[l + 15] = slice_n * l2_stride + 32
    t[l + 16] = t[l + 17] = slice_n * l2_stride
    packet(0x8800, 4)
    ne = packet(0xc800, 5)
    t[ne + 0] = (8 << 4) | 2
    t[ne + 1] = (1 << 20) | (14 << 9)
    t[ne + 4] = 0x3c00
    d = packet(0x17800, 7)
    t[d + 0] = (12 << 4) | 1
    t[d + 1] = dst_off
    t[d + 2] = t[d + 3] = dram_stride
    t[d + 4] = slice_n * dram_stride
    t[d + 6] = (1 << 24) | (3 << 20) | (1 | (3 << 4) | (2 << 12))
    assert cursor == 157, cursor
    return t

def repack(weights):
    # weights: (K, src_N) FP16 row-major; dst per engine e
    dst = np.zeros((K, N), dtype=np.float16)  # placeholder layout, filled below
    out = bytearray(K * N * 2)
    src = weights.tobytes()
    for e in range(ENGINES):
        base = e * K * E_CH
        pos = 0
        blk = 0
        while blk < E_CH:
            length = min(32, SE - blk % SE, E_CH - blk)
            col0 = blk * ENGINES + e * length
            for j in range(K):
                chunk = src[(j * N + col0) * 2:(j * N + col0 + length) * 2]
                out[(base + pos) * 2:(base + pos + length) * 2] = chunk
                pos += length
            blk += length
    return bytes(out)

def pack_input(x, limit):
    # x: (rows, K) float32; packed column-major dst[c*rh + r], rh = dram_stride/2
    dram_stride = (x.shape[0] * 2 + 63) & ~63
    rh = dram_stride // 2
    dst = bytearray(K * rh * 2)
    scales = []
    for r in range(ROWS):
        shift, factor, inv = compute_row_scale(x[r], limit)
        scales.append((shift, factor, inv))
        for c in range(K):
            v = np.float16(x[r, c] * factor)
            struct.pack_into("<e", dst, (c * rh + r) * 2, v)
    return bytes(dst), scales

def submit_chunk(fd, task, w_handle, out_handle, in_handle, boot_handle, KDM_DESC, KDM_PAYLOAD):
    class Submit(ctypes.Structure):
        _fields_ = [("tsk_size", ctypes.c_uint64), ("td_count", ctypes.c_uint32),
                    ("td_size", ctypes.c_uint32),
                    ("handles", ctypes.c_uint32 * 32),
                    ("btsp_handle", ctypes.c_uint32), ("pad", ctypes.c_uint32)]
    handles = [0, 0, 0, w_handle, out_handle, in_handle] + [0] * 26
    handles[0] = submit_chunk.cmd_handle
    req = Submit(KDM_PAYLOAD, 1, KDM_DESC, (ctypes.c_uint32 * 32)(*handles), boot_handle, 0)
    def _IOWR(nr, size):
        return (3 << 30) | (0x64 << 8) | (size << 16) | nr
    fcntl.ioctl(fd, _IOWR(0x43, ctypes.sizeof(Submit)), req)

def main():
    fd = os.open("/dev/accel/accel0", os.O_RDWR)
    BO = ctypes.Structure
    class BoInit(ctypes.Structure):
        _fields_ = [("handle", ctypes.c_uint32), ("pad", ctypes.c_uint32),
                    ("size", ctypes.c_uint64), ("offset", ctypes.c_uint64)]
    def allocate(size):
        req = BoInit(0, 0, size, 0)
        fcntl.ioctl(fd, 0xc0416441, req)
        buf = mmap.mmap(fd, size, offset=req.offset)
        return req.handle, buf
    if "--real" in sys.argv:
        # conv1.weight: 384 x 240 FP16 at encoder.idx offset, pad k to K
        entries = {}
        for line in open(".ci/native-bundle/encoder.idx"):
            parts = line.split()
            if len(parts) >= 3:
                entries[parts[0]] = (int(parts[1]), int(parts[2]))
        off, _ = entries["conv1.weight"]
        with open(".ci/whisper-ci-mnt/models/ggml-tiny.en.bin", "rb") as f:
            f.seek(off)
            w = np.frombuffer(f.read(384 * 240 * 2), dtype=np.float16).reshape(384, 240).copy()
        w_full = np.zeros((N, K), dtype=np.float16)
        w_full[:, :240] = w
        w = w_full
    else:
        w = np.zeros((N, K), dtype=np.float16)
        for n in range(N):
            for k in range(K):
                w[n, k] = np.float16(((n * 7 + k * 13) % 17 - 8) * 0.25)
    # src layout for repack: src[j*src_N + col], j = k index, src_N = N
    src = w.T.copy()  # (K, N)
    limit = 32736.0 / max(1.0, max(float(np.sum(np.abs(w[n, :].astype(np.float64)))) for n in range(N)))
    M = 1024
    x_all = np.zeros((M, K), dtype=np.float32)
    x_all[:, :240] = 0.5
    w_handle, wbuf = allocate(K * N * 2)
    wbuf[:K * N * 2] = repack(src)
    in_handle, inbuf = allocate(2 << 20)
    out_handle, outbuf = allocate(Y_BYTES * 2)  # dbl slots
    class Submit(ctypes.Structure):
        _fields_ = [("tsk_size", ctypes.c_uint64), ("td_count", ctypes.c_uint32),
                    ("td_size", ctypes.c_uint32),
                    ("handles", ctypes.c_uint32 * 32),
                    ("btsp_handle", ctypes.c_uint32), ("pad", ctypes.c_uint32)]
    def _IOWR(nr, size):
        return (3 << 30) | (0x64 << 8) | (size << 16) | nr
    got = np.zeros((M, N), dtype=np.float32)
    for step, start in enumerate(range(0, M, ROWS)):
        chunk = x_all[start:start + ROWS]
        packed, scales = pack_input(chunk, limit)
        task = kernel(N, K, ROWS, E_CH, 0, Y_BYTES if step & 1 else 0)
        cmd_handle, cmd = allocate(KDM_PAYLOAD)
        cmd[:KDM_DESC] = struct.pack("<157I", *task)
        boot_handle, boot = allocate(KDM_PAYLOAD)
        boot[:KDM_DESC] = struct.pack("<157I", *task)
        inbuf[:len(packed)] = packed
        handles = [cmd_handle, 0, 0, w_handle, out_handle, in_handle] + [0] * 26
        req = Submit(KDM_PAYLOAD, 1, KDM_DESC, (ctypes.c_uint32 * 32)(*handles), boot_handle, 0)
        fcntl.ioctl(fd, _IOWR(0x43, ctypes.sizeof(Submit)), req)
        rh = ((ROWs := ROWS) * 2 + 63) & ~63
        rh //= 2
        slot = Y_BYTES if step & 1 else 0
        for r in range(ROWs):
            for oc in range(N):
                got[start + r, oc] = float(np.frombuffer(outbuf[slot + oc * rh * 2 + r * 2:slot + oc * rh * 2 + r * 2 + 2], dtype=np.float16)[0]) * scales[r][2]
    want = x_all.astype(np.float64) @ w.T.astype(np.float64)
    bad = int(np.sum(np.abs(got - want) > 1e-6 * np.maximum(1.0, np.abs(want))))
    print(f"KDM probe: {bad} bad of {M*N}, max abs diff {np.max(np.abs(got-want)):.6g}")
    print("first row got :", got[0, :6])
    print("first row want:", want[0, :6])
    os.close(fd)
    return 0 if bad == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
