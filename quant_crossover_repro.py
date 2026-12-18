#!/usr/bin/env python3.13
"""Reproducible 50-Seed 4-Bit Microscaling Quantization Physics Benchmark (MXFP4 vs NVFP4 vs Hadamard vs B8_E4M3).

Reproduces all 4 laws with paired per-seed deltas, consistency counts (k/N), and 95% bootstrap confidence intervals.
"""
from __future__ import annotations

import json
import math
import sys
import numpy as np

E2M1 = np.array([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


def hadamard_matrix(n: int) -> np.ndarray:
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(n)


def q_e2m1(x: np.ndarray) -> np.ndarray:
    return E2M1[np.abs(x[..., None] - E2M1).argmin(axis=-1)]


def q_scale(s: np.ndarray, mode: str) -> np.ndarray:
    ss = np.maximum(s, 1e-12)
    if mode == "fp16":
        return np.asarray(ss, dtype=np.float16).astype(np.float64)
    if mode == "e8m0":
        return np.exp2(np.ceil(np.log2(ss)))
    e = np.floor(np.log2(ss))
    m = np.round((ss / np.exp2(e) - 1.0) * 8.0) / 8.0
    return (1.0 + m) * np.exp2(e)


def block_quant(W: np.ndarray, block: int, mode: str) -> np.ndarray:
    B = W.reshape(-1, block)
    sc = q_scale(np.max(np.abs(B), axis=1, keepdims=True) / 6.0, mode)
    return (q_e2m1(np.clip(B / sc, -6.0, 6.0)) * sc).reshape(W.shape)


def sqnr_db(W: np.ndarray, Wq: np.ndarray) -> float:
    return 10.0 * math.log10(float(np.mean(W * W)) / max(float(np.mean((W - Wq) ** 2)), 1e-18))


def bootstrap_ci(deltas: list[float], *, n_boot: int = 2000, seed: int = 999) -> dict[str, object]:
    arr = np.asarray(deltas, dtype=np.float64)
    mean = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    consistent = int(np.sum(arr > 0)) if mean >= 0 else int(np.sum(arr < 0))
    return {
        "mean_delta_db": round(mean, 3),
        "ci95_db": [round(float(lo), 3), round(float(hi), 3)],
        "consistent_seeds": f"{consistent}/{len(arr)}",
    }


def run_repro(n_seeds: int = 10) -> dict:
    if n_seeds <= 0:
        raise ValueError("n_seeds must be >= 1")
    H = hadamard_matrix(256)
    out: dict[str, object] = {}
    for name, spike in (("gaussian_1x", 1.0), ("outlier_20x", 20.0), ("outlier_50x", 50.0)):
        mx, hmx, nv, hnv, b32e4, b8e4, b16fp16 = [], [], [], [], [], [], []
        for s in range(3001, 3001 + n_seeds):
            rng = np.random.default_rng(s)
            W = rng.standard_normal((128, 256))
            if spike > 1.0:
                W[:, rng.choice(256, 4, replace=False)] *= spike
            WH = W @ H
            mx.append(sqnr_db(W, block_quant(W, 32, "e8m0")))
            hmx.append(sqnr_db(W, block_quant(WH, 32, "e8m0") @ H.T))
            b32e4.append(sqnr_db(W, block_quant(W, 32, "e4m3")))
            nv.append(sqnr_db(W, block_quant(W, 16, "e4m3")))
            hnv.append(sqnr_db(W, block_quant(WH, 16, "e4m3") @ H.T))
            b8e4.append(sqnr_db(W, block_quant(W, 8, "e4m3")))
            b16fp16.append(sqnr_db(W, block_quant(W, 16, "fp16")))
        entry: dict[str, object] = {
            "mxfp4_db": round(float(np.mean(mx)), 3),
            "hadamard_mxfp4_db": round(float(np.mean(hmx)), 3),
            "b32_e4m3_db": round(float(np.mean(b32e4)), 3),
            "nvfp4_db": round(float(np.mean(nv)), 3),
            "hadamard_nvfp4_db": round(float(np.mean(hnv)), 3),
            "b8_e4m3_db": round(float(np.mean(b8e4)), 3),
            "b16_fp16scale_db": round(float(np.mean(b16fp16)), 3),
        }
        if name == "outlier_20x":
            entry["laws_95ci"] = {
                "law1_hadamard_on_mxfp4": bootstrap_ci([a - b for a, b in zip(hmx, mx)]),
                "law2_hadamard_on_nvfp4": bootstrap_ci([a - b for a, b in zip(hnv, nv)]),
                "law3_b32_e4m3_vs_mxfp4_0bpw": bootstrap_ci([a - b for a, b in zip(b32e4, mx)]),
                "law4_b8_e4m3_vs_b16_fp16_5bpw": bootstrap_ci([a - b for a, b in zip(b8e4, b16fp16)]),
            }
        out[name] = entry
    return out


if __name__ == "__main__":
    try:
        n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
        print(json.dumps(run_repro(n), indent=2))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
