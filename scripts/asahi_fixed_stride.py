"""Offline discriminator using the exact-dot producer. No device access."""
import hashlib
import struct
import subprocess
import sys
from itertools import combinations

from h13_common_decode import decode_l2_4824, task_values, u32

ROWS, WIDTH = 32, 576
ROW = 2 * WIDTH
START = ROW  # row zero follows the bias vector
END = START + ROWS * ROW
CENTER = START + 15 * ROW
BASE_SHA = "16c66abf130fc13747e0a07566a82402a2e5c68906a7597aa22feed2a47abfc7"
L2_BUDGET = 2 << 20  # conservative working-set bound, docs/m1-boundaries.md


def minimum_span(word, rows, width_bytes):
    """Smallest contiguous region covering both interpretations, no wrap."""
    require(rows >= 2 and width_bytes > 0, "need two rows and a positive width")
    require(0x100000 <= word <= 0x1ffff0 and word % 16 == 0, "expected negative field")
    signed = decode_l2_4824({0x4824: word})["stride_bytes"]
    return (rows-1)*(word-signed)+width_bytes


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def cases(program, *, positive_only=False):
    pos = 0
    tasks = []
    for i in range(4):
        require(u32(program, pos) & 0xffff == i, "unexpected task ID")
        tasks.append(task_values(program, pos))
        if i < 3:
            pos = u32(program, pos + 28)
    matrix, bias, out = (tasks[i][0] for i in (1, 2, 3))
    require(not u32(program, pos + 28), "single pass required")
    require((matrix[0x4834], matrix[0x4838], matrix[0x483c]) ==
            (START, ROW, ROW*ROWS), "unexpected matrix producer")
    require(bias[0x4834] == 0 and bias[0x483c] == ROW, "bias overlap")
    require(out[0] == out[0x14] == (ROWS << 16 | WIDTH) and
            out[0x4808] == START and out[0x4810] == ROW and out[0x4834] == END and
            out[0x30] == 0x20 and out[0x8800] == 2 << 18 and
            out[0x17808] == ROW and out[0x1780c] == ROWS*ROW, "unexpected consumer")
    offsets = tasks[-1][1]
    variants = {}
    for step in ((0, 288) if positive_only else (0, 288, -288)):
        # Disable Src2 H broadcast for every case. Both operands read the
        # same immutable dot-product region, with no intervening DMA load.
        changes = {0x30: 0, 0x481c: START if positive_only else CENTER, 0x4824: step & 0x1ffff0}
        data = bytearray(program)
        for addr, value in changes.items():
            struct.pack_into("<I", data, offsets[addr], value)
        regs, locations = task_values(data, pos)
        require(data[:pos] == program[:pos] and locations == offsets and
                regs == {**out, **changes}, "unexpected packet changes")
        require(decode_l2_4824(regs)["stride_bytes"] == step, "stride encoding")
        variants[step] = (bytes(data), oracle(regs))
    return variants


def bounds(data):
    """Half-open byte ranges, without assuming hardware wraps L2 addresses."""
    regs, _ = task_values(data, 1792)
    word = regs[0x4824]
    require(not word & ~0x1ffff0, "unknown stride bits")
    steps = {"src1": regs[0x4810], "signed": decode_l2_4824(regs)["stride_bytes"],
             "unsigned": word, "ignored-repeat": 0, "ignored-natural": ROW}
    ranges = {}
    for name, step in steps.items():
        base = regs[0x4808 if name == "src1" else 0x481c]
        last = base + (ROWS-1)*step
        lo, hi = min(base, last), max(base, last)+ROW
        ranges[name] = (lo, hi, lo % 16 == 0 and START <= lo and hi <= END)
    return ranges


def guarded_pair(program):
    """Allow only the pinned producer and two nonnegative consumer variants."""
    require(hashlib.sha256(program).hexdigest() == BASE_SHA, "unknown producer")
    variants = cases(program, positive_only=True)
    for data, _ in variants.values():
        for name, (_, _, safe) in bounds(data).items():
            require(safe, f"out of bounds under {name}")
    control, changed = variants[0][0], variants[288][0]
    _, offsets = task_values(control, 1792)
    require([i for i in range(0, len(control), 4) if control[i:i+4] != changed[i:i+4]]
            == [offsets[0x4824]], "not a one-word comparison")
    return variants


def broadcast_pair(program, flag=32):
    require(flag in (2, 32), "unsupported flag")
    pair = guarded_pair(program)
    control = pair[288][0]
    regs, offsets = task_values(control, 1792)
    changed = bytearray(control)
    struct.pack_into("<I", changed, offsets[0x30], flag)
    require(task_values(changed, 1792)[0] == {**regs, 0x30: flag}, "flag mutation")
    require(bounds(changed) == bounds(control), "changed geometry")
    expected = pair[0][1]
    if flag == 2:
        expected = struct.pack("<18432e", *(576+2*((x+144*y)//WIDTH)
                                           for y in range(ROWS) for x in range(WIDTH)))
    return {0: pair[288], flag: (bytes(changed), expected)}


def compare_pair(program, gate, capture, broadcast=False):
    """Fail closed on a gate, capture, guard, size or exact output failure.

    capture returns (raw FP16 output, guard_ok) or raises on device fault.
    No retries. This comparator has no driver binding.
    """
    variants = broadcast_pair(program, broadcast) if broadcast else guarded_pair(program)
    for step in variants:
        data, expected = variants[step]
        require(gate() is True, "baseline failed")
        actual, intact = capture(data)
        require(intact is True, "guard failure")
        require(len(actual) == ROWS*ROW, "wrong output size")
        require(actual == expected, f"incorrect result for step {step}")
    if broadcast:
        return f"flag {broadcast:#x} repeated Src{1 if broadcast == 2 else 2} row zero at +288: both outputs exact"
    return "positive stride distinguished; sign unresolved"


def oracle(regs):
    # Independent producer: 576 weights of 0.5, first 8*r inputs 1.5,
    # remaining inputs 1.0, matching chain_probe. Never populate via Src2.
    memory = bytearray([0xa5]) * (END + ROW)
    for r in range(ROWS):
        struct.pack_into("<576e", memory, START+r*ROW, *([288+2*r]*WIDTH))
    stride = decode_l2_4824(regs)["stride_bytes"]
    result = bytearray()
    for y in range(ROWS):
        a = regs[0x4808]+y*regs[0x4810]
        b = regs[0x481c]+y*stride
        for address in (a, b):
            require(address % 16 == 0 and START <= address <= END-ROW,
                    "read outside fixed producer")
        for x in range(WIDTH):
            left = struct.unpack_from("<e", memory, a+2*x)[0]
            right = struct.unpack_from("<e", memory, b+2*x)[0]
            result.extend(struct.pack("<e", left+right))
    return bytes(result)


def classify(outputs, observed):
    # A fixed ignored stride would return the same buffer for all three.
    require(set(outputs) == set(observed) == {0, 288, -288}, "missing case")
    require(all(len(b) == ROW*ROWS for b in observed.values()), "short output")
    if len(set(observed.values())) == 1:
        return "invariant"
    if all(observed[s] == outputs[s][1] for s in outputs):
        return "signed"
    return "unexplained"


if __name__ == "__main__":
    for h, width in ((2, 2), (2, 288), (ROWS, ROW)):
        span = minimum_span(0x1ffee0, h, width)
        print(f"H={h} row={width}: minimum span={span}, over budget by {span-L2_BUDGET}")
    program = subprocess.check_output([sys.argv[1], "exact-dot"])
    variants = cases(program)
    for name, group in (("centered", variants), ("row-zero", guarded_pair(program))):
        for step, (data, _) in group.items():
            print(name, step, bounds(data))
    for a, b in combinations(variants, 2):
        x, y = variants[a], variants[b]
        words = sum(x[0][i:i+4] != y[0][i:i+4] for i in range(0, len(x[0]), 4))
        diff = sum(x[1][i:i+2] != y[1][i:i+2] for i in range(0, ROW*ROWS, 2))
        print(f"offline {a} vs {b}: {words} command word, {diff}/{WIDTH*ROWS} distinct outputs")
