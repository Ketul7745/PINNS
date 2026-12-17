# pinnbench

[![CI](https://github.com/Ketul7745/PINNS/actions/workflows/ci.yml/badge.svg)](https://github.com/Ketul7745/PINNS/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **A library that takes landmark physics-informed deep learning papers, reproduces their published numbers as a pass/fail test suite, and accelerates them through systems engineering — so any researcher can verify, in minutes, whether a new PINN variant actually works.**

## Positioning & Scope

Established libraries like [DeepXDE](https://github.com/lululxvi/deepxde) already provide mature support for classical MLP-based PINNs. `pinnbench` focuses on closing the gap for **transformer-based PINNs (PINNsFormer)** under a unified `Trainer`/`Evaluator` API, while using DeepXDE, classical numerical solvers, and authors' official reference implementations as independent verification baselines.

> *A vanilla forward PINN rarely beats a good classical solver on a single fixed PDE — PINNs shine in inverse problems, parametric families, or complex geometries.* `pinnbench` treats forward reproductions as falsifiable baselines and measures the real accuracy/speed trade-offs honestly.

## Installation

```bash
git clone https://github.com/Ketul7745/PINNS.git
cd PINNS
pip install -e ".[dev]"
```

Optional dependency groups:
- `.[dev]` — `pytest`, `pytest-cov`, `ruff`
- `.[viz]` — `matplotlib`, `pandas`
- `.[baselines]` — `deepxde`, `scikit-learn`

## Quickstart

```bash
# List registered benchmark experiments
pinnbench list

# Reproduce 1D Burgers' equation (Raissi et al., 2019)
pinnbench reproduce burgers --output-csv outputs/burgers_runs.csv

# Run fast CI smoke & unit tests
pytest -m "not slow"
```

## Verification Standards

Every benchmark in `pinnbench` is built around independent verification rather than training-loss curves alone:

- **Method of Manufactured Solutions (MMS)** & **finite-difference autograd checks** before trusting any PDE residual.
- **Held-out relative $L_2$ and $L_\infty$ error** against reference solutions, alongside ablation baselines ($\lambda_{\text{PDE}} = 0$) and classical solvers.
- **Multi-seed reporting** (mean ± std across fixed seeds) with per-term gradient-norm logging.
- **Separate fast vs. slow test suites** so unit/sanity checks run on every push while full reproductions run as pass/fail verification targets.

## Benchmark Table

| Experiment | Paper / Reference Metric | Reproduced Metric | Speedup | Release |
|---|---|---|---|---|
| 1D Burgers' (MLP-PINN) | $L_2 = 6.7 \times 10^{-4}$ (Raissi et al., 2019); DeepXDE (PyTorch, seed 42): $5.86 \times 10^{-4}$ (167.6 s) | $L_2 = (2.13 \pm 1.60) \times 10^{-3}$ (best $9.17 \times 10^{-4}$, 5 seeds) | 235.5 ± 1.7 s (T4, FP64 L-BFGS) | `v0.2.0` |
| 1D Convection (PINNsFormer) | $\text{rRMSE} = 0.027$ (ICLR 2024) | — | — | `v0.3` |
| 1D Reaction (PINNsFormer) | $\text{rRMSE} = 0.030$ (ICLR 2024) | — | — | `v0.3` |
| 2D Navier–Stokes (PINNsFormer) | $\text{rMAE} = 0.384$ (ICLR 2024) | — | — | `v0.3` |
| Collocation sampling (C++ / pybind11) | Python baseline | — | — | `v0.4` |
| Multi-GPU scaling & FBPINN | Moseley et al. (2023) | — | — | `v0.5` |
| Inverse Burgers' ($\nu$ recovery) | DeepXDE reference | — | — | `v0.6` |
| Black–Scholes PDE (European option) | Analytical / Crank–Nicolson | — | — | `v0.6` |

## Known Limitations

Observed empirical limitations as benchmarks are reproduced:

- **1D Burgers' (MLP-PINN, `v0.2.0`):**
  - **Seed sensitivity:** Across 5 fixed seeds (`0..4`), held-out relative $L_2$ spans `9.17e-4` to `4.82e-3` (~5× variation), closely tracking final L-BFGS residual loss (`1.98e-6` to `8.07e-6`). Single-seed reporting hides this variance.
  - **Worst-case shock error:** Pointwise $L_\infty$ error (`(1.86 ± 1.32) × 10⁻²`) is ~9× larger than global relative $L_2$, concentrated around the sharp internal layer developing at $x = 0, t > 0.4$.
  - **Comparison vs. DeepXDE (`5.86e-4` in 167.6 s vs. our `(2.13 ± 1.60)e-3` in 235.5 s on T4):** Two concrete causes explain both the accuracy and wall-clock gap:
    1. **FP64 vs. FP32 on Turing (T4) GPUs:** `pinnbench` casts L-BFGS to `float64` by default, which runs at 1/32th FP32 throughput on T4 (~1.4× slower per run than DeepXDE's FP32 L-BFGS).
    2. **Effective L-BFGS iteration budget:** DeepXDE ran 4,803 full L-BFGS steps (reaching `1.37e-6` loss), whereas PyTorch's `LBFGS(max_iter=5000)` defaults to `max_eval=6250` closure evaluations across line searches, stopping earlier at `(3.77 ± 2.65)e-6` loss. Matching DeepXDE's FP32 L-BFGS budget is tracked for a follow-up precision ablation.

## License

MIT License — see [LICENSE](LICENSE).
