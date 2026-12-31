#!/usr/bin/env python3
"""
H13 (Apple M1 ANE) Chapter 8 Numerical & Activation LUT Probe (Offline Builder + Oracle)

Ports the column-packed numerical corner cases from:
  751K/Apple-Neural-Engine-Microarchitecture-Study-M6 (final_report/zh.md, Ch. 8)
into an offline FP16 test-vector generator, host oracle, and raw-dump classifier
for guarded single-task FreeANE H13 experiments.

Safety:
  - Offline only: never touches /dev/accel/accel0.
  - Before any hardware submission, run the baseline gate:
      FREEANE_CHAIN_SUBMIT_CONFIRM=1 build/chain_probe 1 --submit
    and verify `output: 0 bad of 18432`.
  - Stop on the first fault; never retry a failed submission.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Reference arithmetic helpers
# ---------------------------------------------------------------------------

def fp16_exact_gelu(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    y = 0.5 * x64 * (1.0 + np.vectorize(math.erf)(x64 / math.sqrt(2.0)))
    return y.astype(np.float16)


def fp16_tanh_gelu(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    c = math.sqrt(2.0 / math.pi)
    y = 0.5 * x64 * (1.0 + np.tanh(c * (x64 + 0.044715 * (x64 ** 3))))
    return y.astype(np.float16)


def pwl_gelu_025_model(x: np.ndarray, fitted_knot_025: float = 0.1436) -> np.ndarray:
    """
    33-point piecewise-linear GELU model with 0.25 spacing on [-4.0, +4.0],
    matching Ch. 8 Section 8.5 (including the reported fitted knot at x=0.25 -> 0.1436
    vs exact 0.1497; other knots use exact GELU as a baseline until measured on M1).
    """
    knots_x = np.linspace(-4.0, 4.0, 33, dtype=np.float64)
    knots_y = np.array(
        [0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0))) for v in knots_x],
        dtype=np.float64,
    )
    knots_y[17] = fitted_knot_025  # x = 0.25
    x64 = np.clip(x.astype(np.float64), -4.0, 4.0)
    y = np.interp(x64, knots_x, knots_y)
    raw = x.astype(np.float64)
    y = np.where(raw < -4.0, 0.0, np.where(raw > 4.0, raw, y))
    return y.astype(np.float16)


def _fp16_unbiased_exp(val: np.float16) -> int:
    bits = int(np.frombuffer(np.float16(val).tobytes(), dtype=np.uint16)[0])
    exp_bits = (bits >> 10) & 0x1F
    if exp_bits == 0:
        return -14  # Ch. 8 Table 8-2: denormals treated as exp = -14
    return exp_bits - 15


def _round_half_away_from_zero_q15_16(val: float) -> int:
    scaled = val * 65536.0
    if scaled >= 0:
        return int(math.floor(scaled + 0.5))
    return int(math.ceil(scaled - 0.5))


def _q15_16_to_fp16_rhaz(acc_int: int) -> np.float16:
    """Convert Q15.16 integer to FP16 using round-half-away-from-zero."""
    val = acc_int / 65536.0
    if val == 0.0:
        return np.float16(0.0)
    sign = -1.0 if val < 0 else 1.0
    av = abs(val)
    if av >= 65504.0:
        return np.float16(sign * np.inf)
    exp = int(math.floor(math.log2(av)))
    if exp < -14:
        step = 2.0 ** -24
        q = int(math.floor(av / step + 0.5))
        return np.float16(sign * q * step)
    step = 2.0 ** (exp - 10)
    q = int(math.floor(av / step + 0.5))
    return np.float16(sign * q * step)


def simulate_mac_dot(
    xs: List[float],
    ws: List[float],
    bias: float = 0.0,
    mode: str = "m6_q15_16",
) -> np.float16:
    """
    Simulate a single 1x1 conv MAC dot product under:
      - 'exact_fp32': FP32 host reference rounded to FP16
      - 'm6_q15_16':  Ch. 8 M4/M6 model (Q15.16, irrevocable inf at |sum|>=32768,
                      exp(x)+exp(w)<=-17 drop, bias as initial Q15.16 value, RHAZ)
      - 'm1_sat':     Candidate M1/H13 model (clamps/saturates at +/-32768 instead
                      of latching inf, flushes denormals in accumulation)
    """
    if mode == "exact_fp32":
        total = float(np.float16(bias))
        for x, w in zip(xs, ws):
            total += float(np.float16(x)) * float(np.float16(w))
        return np.float16(total)

    LIMIT = 32768 * 65536  # 2^31
    acc = _round_half_away_from_zero_q15_16(float(np.float16(bias)))
    latched_inf = 0

    for x_raw, w_raw in zip(xs, ws):
        xh = np.float16(x_raw)
        wh = np.float16(w_raw)
        if xh == 0.0 or wh == 0.0:
            continue
        if mode == "m1_sat":
            if abs(float(xh)) < 2.0 ** -14 or abs(float(wh)) < 2.0 ** -14:
                continue
        if _fp16_unbiased_exp(xh) + _fp16_unbiased_exp(wh) <= -17:
            continue
        prod = float(xh) * float(wh)
        acc += _round_half_away_from_zero_q15_16(prod)
        if abs(acc) >= LIMIT:
            if mode == "m6_q15_16":
                latched_inf = 1 if acc > 0 else -1
            else:
                acc = (LIMIT - 1) if acc > 0 else -(LIMIT - 1)

    if latched_inf != 0:
        return np.float16(latched_inf * np.inf)
    if mode == "m1_sat" and abs(acc) >= LIMIT - 1:
        return np.float16(32768.0 if acc > 0 else -32768.0)
    return _q15_16_to_fp16_rhaz(acc)


# ---------------------------------------------------------------------------
# Column-packed Ch. 8 test suite (K=8 input channels, W padded to multiple of 8)
# ---------------------------------------------------------------------------

@dataclass
class NumericsCase:
    col: int
    group: str
    name: str
    xs: List[float]
    ws: List[float]
    bias: float
    expected_fp32: np.float16
    expected_m6: np.float16
    expected_m1_sat: np.float16


def build_mac_probe_cases(k_channels: int = 8) -> Tuple[List[NumericsCase], np.ndarray, np.ndarray, np.ndarray]:
    """
    Build column-packed 1x1 conv MAC probe cases (Ch. 8 Tables 8-1, 8-2, 8-3).
    Returns: cases, X_mat (K, W_aligned), W_mat (K, W_aligned), bias_vec (W_aligned,).
    W_aligned is rounded up to a multiple of 8 (16-byte H13 NE/L2 width unit).
    """
    raw_specs: List[Tuple[str, str, List[float], List[float], float]] = [
        # Group A: Overflow vs M1 saturation at +/-32768
        ("overflow", "3x16384_49152_vs_32768_inf", [16384, 16384, 16384, 0, 0, 0, 0, 0],       [1]*8, 0.0),
        ("overflow", "16384+16384-16384-16384+1",  [16384, 16384, -16384, -16384, 1, 0, 0, 0], [1]*8, 0.0),
        ("overflow", "16384+16376_boundary",       [16384, 16376, 0, 0, 0, 0, 0, 0],           [1]*8, 0.0),
        ("overflow", "16384+16384_exact_32768",    [16384, 16384, 0, 0, 0, 0, 0, 0],           [1]*8, 0.0),
        ("overflow", "neg_-16384-16384+16384",     [-16384, -16384, 16384, 0, 0, 0, 0, 0],     [1]*8, 0.0),
        # Group B: Bias as initial Q15.16 accumulator value
        ("bias",     "bias_-16384_plus_32768",     [16384, 16384, 0, 0, 0, 0, 0, 0],           [1]*8, -16384.0),
        ("bias",     "bias_+32_plus_32736",        [16368, 16368, 0, 0, 0, 0, 0, 0],           [1]*8, 32.0),
        ("bias",     "bias_2^-20_trunc",           [0]*8,                                      [1]*8, 2.0**-20),
        ("bias",     "bias_2^-16_lsb",             [0]*8,                                      [1]*8, 2.0**-16),
        # Group C: Exponent-sum truncation exp(x)+exp(w) <= -17
        ("exp_drop", "exp_sum_-15_kept",           [2.0**-7]*8,                                [2.0**-8]*8,  0.0),
        ("exp_drop", "exp_sum_-16_kept",           [2.0**-8]*8,                                [2.0**-8]*8,  0.0),
        ("exp_drop", "exp_sum_-17_dropped",        [2.0**-8]*8,                                [2.0**-9]*8,  0.0),
        ("exp_drop", "exp_sum_-17_1.98lsb",        [1.98 * (2.0**-8)]*8,                       [2.0**-9]*8,  0.0),
        ("exp_drop", "exp_sum_-18_dropped",        [2.0**-9]*8,                                [2.0**-9]*8,  0.0),
        ("exp_drop", "denorm_x_times_1",           [2.0**-15]*8,                               [1.0]*8,      0.0),
        ("exp_drop", "denorm_x_times_2^-2",        [2.0**-15]*8,                               [2.0**-2]*8,  0.0),
        ("exp_drop", "denorm_x_times_2^-3_drop",   [2.0**-15]*8,                               [2.0**-3]*8,  0.0),
        # Group D: Rounding (round-half-away-from-zero vs RNE)
        ("round",    "2048+1_tie_pos",             [2048.0, 1.0, 0, 0, 0, 0, 0, 0],            [1]*8, 0.0),
        ("round",    "-2048-1_tie_neg",            [-2048.0, -1.0, 0, 0, 0, 0, 0, 0],          [1]*8, 0.0),
        ("round",    "2048+3_tie_odd",             [2048.0, 3.0, 0, 0, 0, 0, 0, 0],            [1]*8, 0.0),
        ("round",    "4096+2_tie_pos",             [4096.0, 2.0, 0, 0, 0, 0, 0, 0],            [1]*8, 0.0),
    ]

    w_aligned = ((len(raw_specs) + 7) // 8) * 8
    x_mat = np.zeros((k_channels, w_aligned), dtype=np.float16)
    w_mat = np.ones((k_channels, w_aligned), dtype=np.float16)
    b_vec = np.zeros((w_aligned,), dtype=np.float16)
    cases: List[NumericsCase] = []

    for col, (grp, name, xs, ws, bias) in enumerate(raw_specs):
        assert len(xs) == k_channels and len(ws) == k_channels
        x_mat[:, col] = np.array(xs, dtype=np.float16)
        w_mat[:, col] = np.array(ws, dtype=np.float16)
        b_vec[col] = np.float16(bias)
        cases.append(
            NumericsCase(
                col=col,
                group=grp,
                name=name,
                xs=xs,
                ws=ws,
                bias=bias,
                expected_fp32=simulate_mac_dot(xs, ws, bias, "exact_fp32"),
                expected_m6=simulate_mac_dot(xs, ws, bias, "m6_q15_16"),
                expected_m1_sat=simulate_mac_dot(xs, ws, bias, "m1_sat"),
            )
        )

    return cases, x_mat, w_mat, b_vec


def build_gelu_grid() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    64-point (8x8 aligned) GELU probe grid covering [-4.0, +3.875] at 0.125 step
    (hits every 0.25 LUT knot AND every midpoint between knots).
    """
    xs = np.linspace(-4.0, 3.875, 64, dtype=np.float16)
    return xs, fp16_exact_gelu(xs), fp16_tanh_gelu(xs), pwl_gelu_025_model(xs)


def nrmse_pct(actual: np.ndarray, ref: np.ndarray) -> float:
    a = actual.astype(np.float64)
    r = ref.astype(np.float64)
    denom = math.sqrt(float(np.mean(r * r)))
    if denom == 0.0:
        return 0.0
    return 100.0 * math.sqrt(float(np.mean((a - r) ** 2))) / denom


def classify_mac_dump(dump: np.ndarray, cases: List[NumericsCase]) -> Dict[str, int]:
    """Compare a 1D FP16 hardware dump against exact_fp32, m6_q15_16, and m1_sat."""
    matches = {"exact_fp32": 0, "m6_q15_16": 0, "m1_sat": 0}
    print(f"{'Col':>3} {'Group':<9} {'Case':<26} {'Dump':>10} {'FP32':>10} {'M6_Q15.16':>10} {'M1_Sat':>10}")
    for c in cases:
        got = np.float16(dump[c.col])
        for key, ref in [
            ("exact_fp32", c.expected_fp32),
            ("m6_q15_16", c.expected_m6),
            ("m1_sat", c.expected_m1_sat),
        ]:
            if (np.isinf(got) and np.isinf(ref) and np.sign(got) == np.sign(ref)) or (got == ref):
                matches[key] += 1
        print(
            f"{c.col:3d} {c.group:<9} {c.name:<26} "
            f"{float(got):10.5g} {float(c.expected_fp32):10.5g} "
            f"{float(c.expected_m6):10.5g} {float(c.expected_m1_sat):10.5g}"
        )
    return matches


def run_selftest() -> None:
    cases, x_mat, w_mat, b_vec = build_mac_probe_cases()
    assert x_mat.shape[1] % 8 == 0, "Width must be 8-column (16-byte) aligned"
    assert len(cases) == 21

    # Case 0 separates all 3 models simultaneously: FP32=49152, M1_sat=32768, M6=inf
    assert float(cases[0].expected_fp32) == 49152.0
    assert float(cases[0].expected_m1_sat) == 32768.0
    assert np.isinf(cases[0].expected_m6)

    # Case 1 separates latching inf (M6) from non-latching saturation (M1)
    assert np.isinf(cases[1].expected_m6) and float(cases[1].expected_m1_sat) == 1.0

    # Case 11 tests exp(x)+exp(w) == -17 product drop
    assert float(cases[11].expected_m6) == 0.0 and float(cases[11].expected_fp32) > 0.0

    # Case 17 tests round-half-away-from-zero (2048 + 1 -> 2050 vs 2048)
    assert float(cases[17].expected_m6) == 2050.0 and float(cases[17].expected_fp32) == 2048.0

    dump_m6 = np.array([c.expected_m6 for c in cases] + [np.float16(0)] * (x_mat.shape[1] - len(cases)), dtype=np.float16)
    dump_m1 = np.array([c.expected_m1_sat for c in cases] + [np.float16(0)] * (x_mat.shape[1] - len(cases)), dtype=np.float16)

    m6_scores = classify_mac_dump(dump_m6, cases)
    assert m6_scores["m6_q15_16"] == len(cases) and m6_scores["m1_sat"] < len(cases)

    m1_scores = classify_mac_dump(dump_m1, cases)
    assert m1_scores["m1_sat"] == len(cases) and m1_scores["m6_q15_16"] < len(cases)

    xs, g_exact, g_tanh, g_lut = build_gelu_grid()
    assert xs.shape == (64,)
    idx_025 = int(np.argmin(np.abs(xs.astype(np.float64) - 0.25)))
    assert abs(float(g_lut[idx_025]) - 0.1436) < 2e-4
    print(f"\nGELU 64-pt grid NRMSE (LUT vs exact): {nrmse_pct(g_lut, g_exact):.4f}%")
    print(f"GELU 64-pt grid NRMSE (tanh vs exact): {nrmse_pct(g_tanh, g_exact):.4f}%")
    print("SELFTEST PASS: h13_ch8_numerics_probe.py")


def main() -> None:
    parser = argparse.ArgumentParser(description="H13 Ch. 8 Numerical & GELU LUT Probe (Offline)")
    parser.add_argument("--selftest", action="store_true", help="Run offline self-test")
    parser.add_argument("--export-npz", type=str, default="", help="Export probe tensors & oracles to .npz")
    parser.add_argument("--analyze-mac-dump", type=str, default="", help="Analyze raw FP16 binary MAC dump")
    parser.add_argument("--analyze-gelu-dump", type=str, default="", help="Analyze raw FP16 binary 64-pt GELU dump")
    args = parser.parse_args()

    if args.selftest:
        run_selftest()
        return

    cases, x_mat, w_mat, b_vec = build_mac_probe_cases()
    xs, g_exact, g_tanh, g_lut = build_gelu_grid()

    if args.export_npz:
        np.savez(
            args.export_npz,
            mac_x=x_mat,
            mac_w=w_mat,
            mac_bias=b_vec,
            mac_oracle_fp32=np.array([c.expected_fp32 for c in cases], dtype=np.float16),
            mac_oracle_m6=np.array([c.expected_m6 for c in cases], dtype=np.float16),
            mac_oracle_m1_sat=np.array([c.expected_m1_sat for c in cases], dtype=np.float16),
            gelu_x=xs,
            gelu_exact=g_exact,
            gelu_tanh=g_tanh,
            gelu_lut025=g_lut,
        )
        print(f"Exported probe vectors & oracles to {args.export_npz}")

    if args.analyze_mac_dump:
        raw = np.fromfile(args.analyze_mac_dump, dtype=np.float16)
        scores = classify_mac_dump(raw, cases)
        print("Match summary:", scores)

    if args.analyze_gelu_dump:
        raw = np.fromfile(args.analyze_gelu_dump, dtype=np.float16)[:64]
        print(f"GELU dump vs exact FP16 NRMSE: {nrmse_pct(raw, g_exact):.4f}%")
        print(f"GELU dump vs tanh  FP16 NRMSE: {nrmse_pct(raw, g_tanh):.4f}%")
        print(f"GELU dump vs 33-pt LUT  NRMSE: {nrmse_pct(raw, g_lut):.4f}%")
        idx_025 = int(np.argmin(np.abs(xs.astype(np.float64) - 0.25)))
        print(f"At x=0.25: dump={float(raw[idx_025]):.6f}, exact={float(g_exact[idx_025]):.6f}, Ch8_LUT=0.143600")


if __name__ == "__main__":
    main()
