"""Generate an offline Whisper attention tile: 500 queries, 1500 keys, 64 channels."""
import struct

import numpy as np

from scripts.h13g_ffn import kernel_dma, packet
from scripts.h13g_regs import COMMON, DST_DMA, HALF_ONE, FLOAT_ONE, L2, NE, PE, SRC_DMA


def softmax_tables():
    def record(bounds, values, mode, flags):
        return (struct.pack("<4H", *bounds) + values.astype("<f2").tobytes()
                + struct.pack("<8xHH42x", mode, flags))
    grid = np.arange(33)/32
    exp = record((0xce40, 0x4c00, 0, 0x7c00), 2**grid, 5, 10)
    reciprocal = record((0, 0x7c00, 0x7c00, 0), 2/(1+grid), 6, 103)
    return exp + bytes(15*128) + reciprocal


def generate():
    # BAR 2 zero padding, 3 dynamic coefficients/scratch, 4 V, 5 K, 6 Q,
    # 7 result. BAR 1 is synthesized by the driver for the static tables.
    frames, queries, channels, padded = 1500, 500, 64, 1504
    row, pitch, tile = 1008, 3008, 256
    score = row*padded
    values = frames*channels*2
    key_span = padded*144
    qbase = score+row
    exp_span = frames*tile
    tasks = []

    def emit(width, cin, cout, config, src, l2, control, cycles, engines=0,
             read=0, write=0, dst=None, mac=12, scale=HALF_ONE, planar=None,
             unicast=0, kernel=0, offset=0, stride=0, dependency=None,
             second=0, category=0, event=0xfff800):
        i = len(tasks)
        dim = 1 << 16 | width
        conv = 0x5000a021 | (3 << 10 if dependency is not None else 0)
        groups = 1 | (unicast or 1) << 16 | bool(unicast) << 14
        common = [dim, 1, 0x22, cin, cout, dim, 1, conv, 0x2041, groups, 1,
                  0, 0, config, 1 << 20, category]
        pe = [0]*4
        ne = [0x82 | (int(dependency is not None) << 16), 1 << 20 | 14 << 9 | mac, 0, 0, scale]
        if planar:
            op, flags, mode, factor = planar
            common[11:13], common[14] = [op, flags], 0
            if flags:
                common[2] |= 8
            pe = [mode, factor << 16, HALF_ONE << 16, FLOAT_ONE]
            ne = [0x80, 1 << 20, 0, 0, 0]
        source = [0]*28
        source[0], source[1], source[14], source[16] = 0x8880, 0x8880, 1 << 24, 256
        if src:
            mode, base, step, span, fmt = src
            source[0], source[14] = mode, fmt
            if second:
                source[1], source[15] = 0x13900, 0x2030
            j = 7 if second else 2
            source[j:j+5] = [base, step, step, span, span]
        memory = [0]*18
        for pos, fields in l2.items():
            memory[pos:pos+len(fields)] = fields
        dest = dst or [0xc0, 0, 0, 0, 0, 0, 1 << 24]
        dma = kernel_dma(offset, stride*engines, engines)
        if kernel == 1 and engines > 1:
            dma[19:35] = [offset]*16  # shared exponential table
        body = ([] if dependency is None else [dependency]) + dma
        for address, block in ((COMMON, common), (SRC_DMA, source), (L2, memory),
                               (PE, pe), (NE, ne), (DST_DMA, dest)):
            body += packet(address, block)
        def port(bank):
            return 32 | bank if bank else 0
        bindings = (port(read) | port(second) << 6 | port(write) << 12 |
                    (i != 22) << 23 | engines.bit_length() << 24)
        tasks.append(([i | bool(i) << 24, cycles, 0x400, 0, event, 0, control,
                       0, bindings, port(kernel)], body))

    # Pad four keys for the eight-channel KDMA interleave, transpose K,
    # and stage V as dynamic coefficients before reusing the scratch range.
    identity = (9, 0, 0, HALF_ONE)
    linear = 0x1002031
    interleaved = 0x8302031
    emit(64, 4, 4, 0x21, (0x33881, 0, 512, 512, 0x4002031),
         {1:[0x500472, qbase+channels*row, 128, 512, 512, 512],
          12:[0x500170, frames*144, 144, key_span, key_span]},
         0x10000800, 0, read=2, planar=(6, *identity[1:]), event=0xfff868)
    matrix = (0x33881, 0, pitch, pitch*channels, linear)
    emit(frames, 64, 64, 0x10200001, matrix,
         {1:[0x142, key_span, tile, *([tile*64]*3)], 12:[0x140, 0, 144, key_span, key_span]},
         1 << 28, 2, 16, read=5, unicast=1, event=0)
    emit(64, padded, padded, 0x200001, None,
         {1:[0x400120, 0, 144, key_span, key_span], 12:[0x84a, key_span]},
         0x20009000, 2, 16, write=3, unicast=1, event=0,
         dst=[0x40003c1, values, 1024, 1024, pitch*64, pitch*64, interleaved])
    emit(frames, 64, 64, 0x21, matrix,
         {1:[0x172, 0, 1024, *([65536]*3)], 12:[0x87a, 65536]},
         0x30000800, 5, read=4, write=3, planar=identity,
         dst=[0x40003c1, 0, frames*16, frames*16, values, values, interleaved])
    end = padded
    for n in (32, 64, *([128]*11)):
        first = end == padded
        end -= n
        engines = n//8
        emit(queries, channels, n, 1 | (engines.bit_length()-1) << 19,
             (0x33881, 0, 1024, 65536, linear) if first else None,
             {1:[0x141 if first else 0x100, qbase, row, *([row*64]*(3 if first else 2))],
              12:[0x140, row*(end+1), row, score, score]},
             1 << 24 | first << 28, int(first), engines, read=6 if first else 0,
             mac=0, scale=0x3000, kernel=3, offset=values+end*128, stride=1024, dependency=2)
    # max, subtract and convert to log2, exp2, reciprocal sum, multiply.
    scores = [0x120, row, row, score, score]
    reduction = [0x140, 0, row, row, row]
    emit(queries, frames, 1, 1, None, {0:[4, *scores], 12:reduction},
         0, 8, 1, mac=11, unicast=frames)
    emit(queries, frames, frames, 0x31, None,
         {1:scores, 8:[row]*3, 12:[0x143, qbase, tile, *([exp_span]*3)]},
         256, 21, planar=(7, 128, 3 << 18, 0x3dc5))
    emit(queries, frames, frames, 0x200001, None,
         {1:[0x103, qbase, tile, *([exp_span]*3)], 12:[0x84a, qbase+exp_span]},
         2 << 28, 0, 16, write=3, kernel=1, stride=128, mac=2 << 16 | 12, unicast=1,
         dst=[0x48803c1, values, 8000, 8000, 1504000, 1504000, interleaved])
    emit(queries, frames, 1, 1, (0x7bb81, values, 8000, 1504000, 0x8002031),
         {1:[0x842, row, tile, *([exp_span]*3)], 12:reduction},
         1 << 28, 21, 1, read=3, kernel=1, offset=2048, stride=128,
         mac=2 << 16 | 8, category=1, event=0xffd800)
    probs = frames*row
    emit(queries, frames, frames, 0x32, (0x8881, values, 8000, 1504000, 0x8000001),
         {1:[0x1000870, 0, row, row, row], 7:[probs+row, tile, *([exp_span]*3)],
          12:[0x140, row, row, probs, probs]},
         1 << 28, 21, second=3, planar=(7, 8, 2 << 18 | 4, HALF_ONE))
    emit(queries, frames, channels, 0x180001, None,
         {1:[0x108, row, row, probs, probs], 12:[0x14a, probs+row+exp_span]},
         0x21009000, 32, 8, write=7, kernel=3, stride=frames*16, dependency=3, mac=0,
         dst=[0x40000c1, 0, 1024, 1024, 65536, 65536, 0x1302031])
    tasks[0][0][2] |= 8
    tasks[-1][0][0] |= 1 << 25
    tasks[-1][0][2:5] = [0x422, 0, 0xfff86a]
    commands = bytearray()
    for i, (header, body) in enumerate(tasks):
        if i+1 < len(tasks):
            header[1] |= (9+len(tasks[i+1][1])) << 16
            header[7] = len(commands)+((40+4*len(body)+255)//256)*256
        commands.extend(struct.pack(f"<{10+len(body)}I", *header, *body))
        if header[7]:
            commands.extend(bytes(-len(commands) % 256))
    return bytes(commands), softmax_tables()
