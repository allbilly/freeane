"""Offline GELU interpolation experiments (NumPy + SciPy). Inputs: pre-GELU .npy arrays.

The first array trains the fits. Supply an optional 33-element Apple .npy
table for comparison. This does not encode HWX or measure device latency.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.special import ndtr


def half(x):
    return np.asarray(x, dtype=np.float16).astype(np.float64)


def gelu(x):
    return x * ndtr(x)


def ggml_gelu(x):
    # Approximate the CPU table using numpy's FP32 tanh. The linked ggml
    # implementation remains authoritative for decoder qualification.
    a = half(np.clip(x, -10, 10)).astype(np.float32)
    b = np.float32(0.7978845608028654)*a*(1 + np.float32(0.044715)*a*a)
    return np.where(x >= 10, x, np.where(x <= -10, 0., half(.5*a*(1 + np.tanh(b)))))


def coordinates(x, kind):
    if kind == "even":
        return abs(x), x / 2
    if kind == "residual":
        return abs(x), np.maximum(x, 0)
    return x, 0


def target(x, kind, reference):
    return reference(x) - coordinates(x, kind)[1]


def fit(samples, grid, kind, reference):
    """Piecewise linear least squares with a small uniform-domain prior."""
    x = coordinates(samples, kind)[0]
    x = x[(x >= grid[0]) & (x <= grid[-1])]
    x = np.concatenate([x, np.linspace(grid[0], grid[-1], 4097)])
    idx = np.searchsorted(grid, x, side="right").clip(1, len(grid)-1) - 1
    frac = (x - grid[idx]) / (grid[idx+1] - grid[idx])
    y = target(x, kind, reference)

    def sums(weights):
        return np.bincount(idx, weights, minlength=len(grid)-1)

    diag = np.r_[sums((1-frac)**2), 0] + np.r_[0, sums(frac**2)]
    off = sums(frac*(1-frac))
    rhs = np.r_[sums(y*(1-frac)), 0] + np.r_[0, sums(y*frac)]
    return half(np.linalg.solve(np.diag(diag) + np.diag(off, 1) + np.diag(off, -1), rhs))


def minimax(grid, reference):
    x = np.linspace(grid[0], grid[-1], 4097)
    basis = np.array([np.interp(x, grid, row) for row in np.eye(len(grid))]).T
    result = linprog(np.r_[np.zeros(len(grid)), 1],
                     np.c_[np.vstack([basis, -basis]), -np.ones(2*len(x))],
                     np.r_[reference(x), -reference(x)], bounds=(None, None))
    if not result.success:
        raise RuntimeError(result.message)
    return half(result.x[:-1])


def evaluate(x, grid, knots, kind, tails=None):
    z, correction = coordinates(x, kind)
    values = np.interp(z, grid, knots)
    if tails is not None:
        for mask, (slope, bias) in zip((z < grid[0], z > grid[-1]), tails):
            values[mask] = slope*z[mask]+bias
    else:
        outside = (z < grid[0]) | (z > grid[-1])
        values[outside] = np.maximum(x[outside], 0) - np.broadcast_to(correction, x.shape)[outside]
    return half(half(values) + correction)


def candidates(training, apple, reference=gelu):
    grid = np.linspace(-4, 4, 33)
    if apple is not None:
        if apple.shape != (33,) or not np.isfinite(apple).all():
            raise ValueError("expected 33 finite Apple knots")
        yield "apple", grid, half(apple), "direct", None
    yield "reference-samples", grid, half(reference(grid)), "direct", None
    yield "minimax", grid, minimax(grid, reference), "direct", None
    for radius in (4, 3, 2, 1):
        grid = np.linspace(-radius, radius, 33)
        knots = fit(training, grid, "direct", reference)
        yield f"fit-{radius}", grid, knots, "direct", None
        tails = []
        for mask, endpoint, fallback in ((training < -radius, 0, 0), (training > radius, -1, 1)):
            x = training[mask]
            # Anchor each line at its quantized endpoint. Independent regressions
            # introduce jumps, especially on sparsely sampled positive tails.
            dx = x - grid[endpoint]
            slope = half(np.dot(dx, reference(x)-knots[endpoint])/np.dot(dx, dx)
                         if len(x) else fallback).item()
            tails.append(half([slope, knots[endpoint]-slope*grid[endpoint]]))
        yield f"tails-{radius}", grid, knots, "direct", tails
    for kind in ("even", "residual"):
        for count in (33, 65):
            # 65 distinct points = two 33-point tables sharing one endpoint.
            grid = np.linspace(0, 4, count)
            yield f"{kind}-{count}", grid, fit(training, grid, kind, reference), kind, None
    grid = np.r_[np.linspace(0, 1, 33), np.linspace(1, 3, 33)[1:]]
    yield "residual-dense", grid, fit(training, grid, "residual", reference), "residual", None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--apple", type=Path)
    parser.add_argument("--reference", choices=("ggml", "erf"), default="ggml")
    parser.add_argument("--export", type=Path, help="save fixed-domain 33-knot fit as FP16 .npy")
    args = parser.parse_args()
    arrays = [half(np.load(path)).ravel() for path in args.inputs]
    reference = ggml_gelu if args.reference == "ggml" else gelu
    refs = [reference(x) for x in arrays]
    if any(not np.isfinite(y).all() or not np.any(y) for y in refs):
        parser.error("need nonzero finite reference activations")
    sweep = np.linspace(-8, 8, 8193)
    print("relative L2 (%)", *(p.stem for p in args.inputs), "max_abs_on_sweep")
    for name, *spec in candidates(arrays[0], np.load(args.apple) if args.apple else None, reference):
        if name == "fit-4" and args.export:
            np.save(args.export, spec[1].astype("<f2"))
        errors = [100*np.linalg.norm(evaluate(x, *spec)-y)/np.linalg.norm(y)
                  for x, y in zip(arrays, refs)]
        print(name, *(f"{e:.5f}" for e in errors),
              f"{np.max(abs(evaluate(sweep, *spec)-reference(sweep))):.6f}")


if __name__ == "__main__":
    main()
