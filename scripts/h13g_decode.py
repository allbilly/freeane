"""Decode T8103 command buffers (raw little-endian tasks, not an HWX container).

See docs/h13g-linear.md. Unknown bits are preserved, including on named words.
"""
import argparse
import json
import struct
from pathlib import Path


def word(name, fields=""):
    return name, fields


HEADER = [
    word("Identity", "tid:16 nid:8 lnid:1 eon:1"),
    word("Schedule", "cycles:16 next_size_minus_one:9"),
    *[word(n, "mask:24") for n in ("LogEvents", "Exceptions", "DebugLogEvents", "DebugExceptions")],
    word("Control", "_:8 disallow_abort:1 skip:1 kpc:1 spl:1 tsr:1 spc:1 dpc:1 tse:1 priority:6 _:2 tde:1 _:3 src_loc:1 dst_loc:1 _:1 tq_dis:1"),
    word("NextPointer", "bytes:32"),
    word("Bindings", "read0:5 re0:1 read1:5 re1:1 write:5 we:1 temp:5 te:1 ene:4"),
    word("KBindings", " ".join(f"kernel{i}:5 enabled{i}:1" for i in range(4))),
    word("Dependency", "tid:16"),
]
DIM = "width:15 _:1 height:15"
FMT = "mode:2 _:2 truncate:2 _:2 shift:1 _:3 mem_fmt:2 _:2 offset_ch:3 _:1 "
SRC_FMT = FMT + "_:4 interleave:4 cmp_vec:4"
DST_FMT = FMT + "zero_last:1 zero_first:1 cmp_fill:1 _:1 interleave:4 cmp_vec:4"
ALIAS = " alias_conv_src:1 alias_conv_result:1 dma_fmt:2 interleave:4 cmp_vec:4 offset_ch:3 _:1 alias_planar_src:1 _:1 alias_planar_result:1"


def strides(names, shift=6):
    return [word(n, f"_:{shift} units_{1 << shift}B:{32-shift}") for n in names.split()]


def reserved(start, count):
    return [word(f"Undocumented[{i}]") for i in range(start, start+count)]


BLOCKS = {
    0: ("Common", [
        word("InDim", DIM), word("Pad0"), word("Channels", "input:2 _:2 output:2"),
        word("Cin", "channels:17"), word("Cout", "channels:17"), word("OutDim", DIM),
        word("Pad1"), word("Conv", "kw:5 kh:5 ocg_size:3 sx:2 sy:2 px:5 py:5 _:1 ox:2 oy:2"),
        word("Pad2"), word("Groups", "count:13 _:1 unicast:1 elem_mult:1 unicast_cin:16"),
        word("Tile", "height:16"), *reserved(11, 2),
        word("Config", "_:2 small_src:1 _:5 sh_pref:3 _:1 sh_min:3 _:1 sh_max:3 active_ne:3 switch_in:1 _:1 switch_out:1 _:1 acc_double:1"),
        word("TaskInfo", "id:16 queue:4 nid:8"), word("DPE", "category:4"),
    ]),
    0x4800: ("L2", [
        word("Config", "input_relu:1 padding:2"),
        word("Source", "type:2 dependent:2" + ALIAS),
        *strides("SourceBase SourceChannelStride SourceRowStride", 4), *reserved(5, 7),
        word("Result", "type:2 buffer_mode:2" + ALIAS),
        *strides("ResultBase ResultChannelStride ResultRowStride", 4), *reserved(16, 2),
    ]),
    0x8800: ("PE", [
        word("Config", "_:1 enable:1 op:3 relu:1 condition:1 _:9 first_src:1 _:1 second_src:2"),
        word("BiasScale", "bias:16 scale:16"), word("PreScale", "scale:16"),
        word("FinalScale", "bits:32"),
    ]),
    0xc800: ("NE", [
        word("Kernel", "format:2 palette:1 _:1 palette_bits:4 sparse:1 _:1 group_reuse:1"),
        word("MAC", "op:4 kernel_mode:1 bias_mode:1 _:1 matrix_bias:1 _:1 binary_point:4 _:1 post_scale_mode:1 _:1 nonlinear:2"),
        word("MatrixVectorBias", "bias:16"), word("AccBias", "bias:16 shift:5"),
        word("PostScale", "scale:16 right_shift:5"),
    ]),
    0x13800: ("SrcDMA", [
        word("Config", "enable:1 _:3 cache:4 reuse:4 no_reuse:4 dependency:4"),
        word("Pad2"), *strides("Base Row Plane Depth Group"), *reserved(7, 7),
        word("Format", SRC_FMT), *reserved(15, 5),
        *[word(f"PixelOffset[{i}]", "offset:16") for i in range(4)], *reserved(24, 4),
    ]),
    0x17800: ("DstDMA", [
        word("Config", "enable:1 _:3 cache:4 _:16 l2_buffer:1 bypass_eow:1"),
        *strides("Base Row Plane Depth Group"), word("Format", DST_FMT),
    ]),
    0x1f800: ("KDMA", [
        *reserved(0, 2),
        *[word(f"Config[{i}]", "enable:1 _:3 crh:2 cache:4 _:17 prefetch:1") for i in range(16)],
        *strides(" ".join(f"{n}[{i}]" for n in ("Base", "Size") for i in range(16))),
        *reserved(50, 12),
    ]),
}
REGS = {base+4*i: (block+"."+name, spec)
        for base, (block, words) in BLOCKS.items() for i, (name, spec) in enumerate(words)}


def unpack(desc, value):
    name, spec = desc
    fields = {}
    shift = known = 0
    for item in spec.split():
        key, width = item.split(":")
        width = int(width)
        mask = (1 << width)-1
        if key != "_":
            fields[key] = (value >> shift) & mask
            known |= mask << shift
        shift += width
    assert shift <= 32
    return dict(name=name, raw=value, fields=fields, unknown=value & ~known)


def registers(mapping):
    return {hex(a): unpack(REGS.get(a, ("Unmapped", "")), v) for a, v in mapping.items()}


def decode(data):
    if len(data) % 4:
        raise ValueError("unaligned command")
    words = struct.unpack(f"<{len(data)//4}I", data)
    start, size = 0, None
    while True:
        if start+10 > len(words):
            raise ValueError("truncated header")
        h = words[start:start+10]
        count = 10 + ((h[6] >> 24) & 1)
        nxt = h[7]
        if nxt and (nxt % 4 or not 4*start < nxt < len(data)):
            raise ValueError("invalid link")
        limit = nxt//4 if nxt else len(words)
        end = start+size if size else limit
        pos = start+count
        if end > limit or pos > end:
            raise ValueError("invalid task size")
        regs = {}
        while pos < end:
            if size is None and not any(words[pos:end]):
                break
            packet = words[pos]
            address, length = packet & 0x3ffffff, (packet >> 26)+1
            pos += 1
            if address % 4 or pos+length > end:
                raise ValueError("invalid register packet")
            for i in range(length):
                a = address+4*i
                if a in regs:
                    raise ValueError("duplicate register write")
                regs[a] = words[pos+i]
            pos += length
        if not regs or any(words[pos:limit]):
            raise ValueError("missing registers or nonzero padding")
        yield dict(offset=4*start, header=[unpack(HEADER[i], words[start+i]) for i in range(count)],
                   registers=registers(regs))
        if not nxt:
            break
        start, size = nxt//4, ((h[1] >> 16) & 511)+1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", type=Path)
    args = parser.parse_args()
    print(json.dumps(list(decode(args.command.read_bytes())), indent=2))
