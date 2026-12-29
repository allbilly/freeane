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
READ_CONFIG = "enable:1 _:3 cache:4 reuse:4 no_reuse:4 dependency:4"


def strides(names, shift=6):
    return [word(n, f"_:{shift} units_{1 << shift}B:{32-shift}") for n in names.split()]

def signed_strides(names, shift=6):
    return [word(n, f"_:{shift} signed_units_{1 << shift}B:{32-shift}") for n in names.split()]

def l2_strides(names):
    return [word(n, "_:4 units_16B:17 _:11") for n in names.split()]

def signed_l2_strides(names):
    return [word(n, "_:4 signed_units_16B:17 _:11") for n in names.split()]


def reserved(start, count):
    return [word(f"Undocumented[{i}]") for i in range(start, start+count)]


BLOCKS = {
    0: ("Common", [
        word("InDim", DIM), word("Din", "din:15 _:17"), word("Channels", "input:2 _:2 output:2"),
        word("Cin", "channels:17"), word("Cout", "channels:17"), word("OutDim", DIM),
        word("Dout", "dout:15 _:17"), word("Conv", "kw:5 kh:5 ocg_size:3 sx:2 sy:2 px:5 py:5 _:1 ox:2 oy:2"),
        word("Conv3d", "kd:5 _:1 sz:2 pz:4 _:1 oz:2 _:17"), word("Groups", "count:13 _:1 unicast:1 elem_mult:1 unicast_cin:16"),
        word("Tile", "height:15 _:1 overlap:5 pad_top:5 pad_bottom:5 _:1"),
        word("PatchExp", "patch_w_exp:4 patch_h_exp:4 _:24"),
        word("PEFlags", "src1_bcast_w:1 src1_bcast_h:1 src1_bcast_d:1 src1_bcast_c:1 src2_bcast_w:1 src2_bcast_h:1 src2_bcast_d:1 src2_bcast_c:1 src1_transpose:1 src2_transpose:1 out_c_to_w:1 _:21"),
        word("Config", "_:2 small_src:1 _:1 task_type:2 _:2 sh_pref:3 _:1 sh_min:3 _:1 sh_max:3 active_ne:3 switch_in:1 _:1 switch_out:1 _:1 acc_double:1"),
        word("TaskInfo", "id:16 queue:4 nid:8"), word("DPE", "category:4"),
    ]),
    0x4800: ("L2", [
        word("Config", "input_relu:1 padding:2"),
        word("Source", "type:2 dependent:2" + ALIAS),
        *signed_l2_strides("SourceBase SourceChannelStride SourceRowStride"),
        *signed_l2_strides("SourceSpanA SourceSpanB SecondBase SecondChannelStride SecondRowStride SecondSpanA SecondSpanB"),
        word("Result", "type:2 buffer_mode:2" + ALIAS),
        *l2_strides("ResultBase ResultChannelStride ResultRowStride ResultSpanA ResultSpanB"),
    ]),
    0x8800: ("PE", [
        word("Config", "_:1 enable:1 op:3 relu:1 condition:1 _:9 first_src:1 _:1 second_src:2"),
        word("BiasScale", "bias:16 scale:16"), word("PreScale", "epsilon:16 prescale:16"),
        word("FinalScale", "bits:32"),
    ]),
    0xc800: ("NE", [
        word("Kernel", "format:2 palette:1 _:1 palette_bits:4 sparse:1 _:1 group_reuse:1 _:5 alignment:1 _:15"),
        word("MAC", "op:4 kernel_mode:1 bias_mode:1 _:1 matrix_bias:1 _:1 binary_point:4 _:1 post_scale_mode:1 _:1 nonlinear:2 _:2 arg_output:3 _:9"),
        word("MatrixVectorBias", "bias:16"), word("AccBias", "bias:16 shift:5"),
        word("PostScale", "scale:16 right_shift:5"),
    ]),
    0x13800: ("SrcDMA", [
        word("Config", READ_CONFIG), word("SecondConfig", READ_CONFIG),
        *signed_strides("Base Row Plane Depth Group SecondBase SecondRow SecondPlane SecondDepth SecondGroup"),
        *reserved(12, 2), word("Format", SRC_FMT), word("SecondFormat", SRC_FMT),
        word("Src1Compressed", "present:1 _:7 comp_info:6 _:2 no_metadata:1 _:15"), *reserved(17, 3),
        *[word(f"PixelOffset[{i}]", "offset:16") for i in range(4)], *reserved(24, 4),
    ]),
    0x17800: ("DstDMA", [
        word("Config", "enable:1 _:3 _:2 cache_hint:4 _:14 l2_buffer:1 bypass_eow:1 fifo:1 _:5"),
        *signed_strides("Base Row Plane Depth Group"), word("Format", DST_FMT),
    ]),
    0x1f800: ("KDMA", [
        word("Pad0", "_:4 group_reuse:1 sparse:1 lane0_enable:1 _:25"), *reserved(1, 1),
        *[word(f"Config[{i}]", "enable:1 _:3 crh:2 cache:4 _:17 prefetch:1") for i in range(16)],
        *strides(" ".join(f"{n}[{i}]" for n in ("Base", "Size") for i in range(16))),
        word("BiasEnable", "enable:1 _:31"), word("PostScaleEnable", "enable:1 _:31"),
        word("PaletteEnable", "enable:1 _:31"), word("NonlinearEnable", "enable:1 _:31"),
        *reserved(54, 4),
        word("BiasOffset", "_:6 offset:26"), word("PostScaleOffset", "_:6 offset:26"),
        word("PaletteOffset", "_:6 offset:26"), word("NonlinearOffset", "_:6 offset:26"),
    ]),
}
REGS = {base+4*i: (block+"."+name, spec)
        for base, (block, words) in BLOCKS.items() for i, (name, spec) in enumerate(words)}

# Derived from controlled shape changes, not a specification. In particular
# span A/B are observed byte counts, not proven depth/group selectors.
INFERRED = {0x13804, 0x1383c, *range(0x1381c, 0x13830, 4),
            *range(0x4814, 0x4830, 4), 0x4840, 0x4844}


def unpack(desc, value):
    name, spec = desc
    fields = {}
    shift = known = 0
    for item in spec.split():
        key, width = item.split(":")
        width = int(width)
        mask = (1 << width)-1
        if key != "_":
            field = (value >> shift) & mask
            if key.startswith("signed_"):
                if field & (1 << (width - 1)):
                    field -= 1 << width
                key = key[len("signed_"):]
            fields[key] = field
            known |= mask << shift
        shift += width
    assert shift <= 32
    return dict(name=name, raw=value, fields=fields, unknown=value & ~known)


def registers(mapping):
    result = {}
    for a, v in mapping.items():
        entry = unpack(REGS.get(a, ("Unmapped", "")), v)
        if a in INFERRED:
            entry["inferred"] = True
        result[hex(a)] = entry
    return result


def nonlinear_tables(header, mapping, coefficient_bank, payload):
    """Inspect NE mode 2 tables for one verified, zero-offset coefficient BAR.

    Pass the original (unrelocated) task header, register writes and matching
    __KERN segment. Never resolve scratch or activation BARs as coefficients.
    """
    if len(header) < 10:
        raise ValueError("truncated header")
    binding = unpack(HEADER[9], header[9])["fields"]
    if not binding["enabled0"] or binding["kernel0"] != coefficient_bank:
        return []
    regs = {r["name"]: r for r in registers(mapping).values()}
    if regs.get("NE.MAC", {}).get("fields", {}).get("nonlinear") != 2:
        return []
    exp2 = struct.pack("<33e", *(2**(i/32) for i in range(33)))
    reciprocal = struct.pack("<33e", *(2/(1+i/32) for i in range(33)))
    result = []
    for i in range(16):
        config = regs.get(f"KDMA.Config[{i}]")
        if not config or not config["fields"]["enable"]:
            continue
        base = regs.get(f"KDMA.Base[{i}]")
        size = regs.get(f"KDMA.Size[{i}]")
        if not base or not size or base["unknown"] or size["unknown"]:
            raise ValueError("missing or misaligned coefficient range")
        start, length = base["raw"], size["raw"]
        if length < 128 or start+length > len(payload):
            raise ValueError("coefficient range exceeds segment or lacks table")
        table = payload[start+8:start+74]
        kind = "exp2" if table == exp2 else "reciprocal" if table == reciprocal else "unclassified"
        result.append(dict(engine=i, offset=start, kind=kind,
                           knots=struct.unpack("<33e", table)))
    return result


def decode(data):
    if len(data) % 4:
        raise ValueError("unaligned command")
    words = struct.unpack(f"<{len(data)//4}I", data)
    start, size = 0, None
    state = {}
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
        # Only carry observed writes, never assume reset values. An inherited
        # address is not evidence that the current task enables that engine.
        inherited = {a: v for a, v in state.items() if a not in regs}
        state.update(regs)
        yield dict(offset=4*start, header=[unpack(HEADER[i], words[start+i]) for i in range(count)],
                   registers=registers(regs), inherited=registers(inherited))
        if not nxt:
            break
        start, size = nxt//4, ((h[1] >> 16) & 511)+1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", type=Path)
    args = parser.parse_args()
    print(json.dumps(list(decode(args.command.read_bytes())), indent=2))
