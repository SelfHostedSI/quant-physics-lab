# quant-physics-lab

Reproducible NumPy study demonstrating four 50-seed bootstrap-certified 4-bit microscaling laws (all `50/50` seeds consistent, 95 % CI):

![quant-physics-lab Obsidian & Sapphire Overview](./docs/preview.png)

> **Want this on your own data?** Free hardware check: https://www.stevenkramp.de/check/?src=gh

| Law | Comparison (20× Channel Outliers) | Mean Delta (50 Seeds) | 95 % Bootstrap CI |
|---|---|---:|---|
| 1 | Walsh-Hadamard on MXFP4 (`B32/E8M0`) | **`+3.973 dB`** | `[+3.899, +4.047]` |
| 2 | Walsh-Hadamard on NVFP4 (`B16/E4M3`) | **`-0.855 dB`** | `[-0.895, -0.815]` |
| 3 | `B32_E4M3` vs `MXFP4` at identical `4.250 bpw` (`+0.000 bpw`) | **`+3.240 dB`** | `[+3.194, +3.289]` |
| 4 | `B8_E4M3` vs `B16_FP16Scale` at identical `5.000 bpw` | **`+2.140 dB`** | `[+2.097, +2.177]` |

- **Interactive web explorer:** [4-Bit Quantization & Walsh-Hadamard Explorer](https://www.stevenkramp.de/lab/quantization-explorer/)
- **3-Seed Phase-Scale NVFP4 report:** [Phase-Scale NVFP4 on Qwen 3.5 & Qwen 3.8](https://www.stevenkramp.de/lab/nvfp4-hybrid-phase-scale-3seed-2026/)

## Reproduce All 4 Laws & 95 % Bootstrap CIs

```bash
python3 quant_crossover_repro.py 50
```

## Run Tests

```bash
python3 -B -W error -m unittest discover -s tests -v
```

- **Dependencies:** `numpy`
- **License:** MIT
