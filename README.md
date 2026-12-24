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

# Reproduce 1D Convection (beta = 50) with PINNsFormer vs. parameter-matched MLP-PINN
pinnbench reproduce convection --output-csv outputs/convection_pinnsformer.csv
pinnbench reproduce convection --config configs/convection_mlp.yaml --output-csv outputs/convection_mlp.csv

# Run fast CI smoke & unit tests
pytest -m "not slow"
```

## Lab Notebooks

Executed, visual reproduction notebooks (with embedded T4 GPU figures and ablation analyses):
- [01_burgers_pinn_reproduction.ipynb](notebooks/01_burgers_pinn_reproduction.ipynb) — P1 (`v0.2.0`): 1D Burgers' MMS verification, `ReLU` vs. `Tanh`, physics ablation, and DeepXDE cross-check.
- [02_convection_pinnsformer_reproduction.ipynb](notebooks/02_convection_pinnsformer_reproduction.ipynb) — P2 (`v0.3.0`): 1D Convection ($\beta = 50$) PINNsFormer vs. capacity-matched `4×512` MLP, attention Jacobian FD verification, and controlled `DomainScaler` / Adam-warmup ablations.

## Verification Standards

Every benchmark in `pinnbench` is built around independent verification rather than training-loss curves alone:

- **Method of Manufactured Solutions (MMS)** & **finite-difference autograd checks** before trusting any PDE residual.
- **Held-out relative $L_2$, $L_\infty$, rRMSE, and rMAE** against reference solutions, alongside ablation baselines ($\lambda_{\text{PDE}} = 0$) and parameter-matched MLP/classical baselines.
- **Multi-seed & per-seed reporting** (mean ± std across fixed seeds) backed by reproducible CSV logs in `outputs/`.
- **Separate fast vs. slow test suites** so unit/sanity checks run on every push while full reproductions run as pass/fail verification targets.

## Benchmark Table

| Experiment | Paper / Reference Metric | Reproduced Metric | Compute / Overhead (NVIDIA T4) | Release |
|---|---|---|---|---|
| 1D Burgers' (MLP-PINN) | $L_2 = 6.7 \times 10^{-4}$ (Raissi et al., 2019); DeepXDE (PyTorch, seed 42): $5.86 \times 10^{-4}$ (167.6 s) | $L_2 = (2.13 \pm 1.60) \times 10^{-3}$ (best $9.17 \times 10^{-4}$, 5 seeds) | 235.5 ± 1.7 s (FP64 L-BFGS) | `v0.2.0` |
| 1D Convection, $\beta = 50$ (PINNsFormer) | $\text{rRMSE} = 0.027$ (ICLR 2024); paper MLP: $0.840$ | Converged seeds 0–1: $\text{rRMSE} = 0.0183,\; 0.0070$ (beats `0.027`); 3-seed mean: $0.1967 \pm 0.3188$ (seed 2 early exit: `0.5647`) | 347.9 ± 92.8 s, 1,316 MB VRAM (**2.18×** time, **3.02×** VRAM vs. `4×512` MLP; paper: 2.92× / 2.15×) | `v0.3.0` |
| 1D Convection, $\beta = 50$ (`4×512` MLP baseline) | $\text{rRMSE} = 0.840$ (ICLR 2024, unscaled) | **No Scaler:** $0.8533 \pm 0.0152$ (3/3 failed); **With `DomainScaler`:** $0.0447 \pm 0.0355$ (best `0.0083`, 3/3 converged) | 159.9 ± 24.0 s, 435 MB VRAM (FP32 L-BFGS) | `v0.3.0` |
| 1D Reaction (PINNsFormer) | $\text{rRMSE} = 0.030$ (ICLR 2024) | — | — | `v0.3.x` |
| 2D Navier–Stokes (PINNsFormer) | $\text{rMAE} = 0.384$ (ICLR 2024) | — | — | `v0.3.x` |
| Collocation sampling (C++ / pybind11) | Python baseline | — | — | `v0.4` |
| Multi-GPU scaling & FBPINN | Moseley et al. (2023) | — | — | `v0.5` |
| Inverse Burgers' ($\nu$ recovery) | DeepXDE reference | — | — | `v0.6` |
| Black–Scholes PDE (European option) | Analytical / Crank–Nicolson | — | — | `v0.6` |

## Known Limitations & Empirical Findings

Observed empirical limitations and reproducibility findings as benchmarks are built:

- **1D Burgers' (MLP-PINN, `v0.2.0`):**
  - **Seed sensitivity:** Across 5 fixed seeds (`0..4`), held-out relative $L_2$ spans `9.17e-4` to `4.82e-3` (~5× variation), closely tracking final L-BFGS residual loss (`1.98e-6` to `8.07e-6`). Single-seed reporting hides this variance.
  - **Worst-case shock error:** Pointwise $L_\infty$ error (`(1.86 ± 1.32) × 10⁻²`) is ~9× larger than global relative $L_2$, concentrated around the sharp internal layer developing at $x = 0, t > 0.4$.
  - **Comparison vs. DeepXDE (`5.86e-4` in 167.6 s vs. our `(2.13 ± 1.60)e-3` in 235.5 s on T4):** Two concrete causes explain both the accuracy and wall-clock gap:
    1. **FP64 vs. FP32 on Turing (T4) GPUs:** `pinnbench` casts L-BFGS to `float64` by default, which runs at 1/32th FP32 throughput on T4 (~1.4× slower per run than DeepXDE's FP32 L-BFGS).
    2. **Effective L-BFGS iteration budget:** DeepXDE ran 4,803 full L-BFGS steps (reaching `1.37e-6` loss), whereas PyTorch's `LBFGS(max_iter=5000)` defaults to `max_eval=6250` closure evaluations across line searches, stopping earlier at `(3.77 ± 2.65)e-6` loss.

- **1D Convection, $\beta = 50$ (PINNsFormer vs. MLP-PINN, `v0.3.0`, [notebook](notebooks/02_convection_pinnsformer_reproduction.ipynb)):**
  - **Numerical hygiene rescues the capacity-matched MLP baseline:** Without input scaling, `4×512` MLP (`790k` params) reproduces the ICLR 2024 failure mode on 3/3 seeds (`rRMSE = 0.8533 ± 0.0152`, because raw $x \in [0, 2\pi]$ saturates `tanh` neurons). Enabling `DomainScaler` (`[-1, 1]`) under identical pure L-BFGS (`8,000` iters) drops `4×512` MLP by **19×** to `0.0447 ± 0.0355` (3/3 seeds converged, `159.9 s`, `435 MB`). A narrower `4×50` MLP (`7.8k` params) still fails (`0.761 ± 0.065`) even with `DomainScaler`, showing both width and input non-dimensionalization are required.
  - **Adam warmup trap on stiff convection:** Running `500` Adam steps before L-BFGS collapsed `PINNsFormer` to `rRMSE = 0.8357` (the $u \equiv 0$ trivial basin); switching to pure L-BFGS from step 0 unlocked convergence (`0.0183` / `0.0070`).
  - **L-BFGS `strong_wolfe` early-exit sensitivity:** On 2 of 3 seeds (`0, 1`), `PINNsFormer` (`454k` params) beat the ICLR 2024 target (`0.0183` and `0.0070` vs. `0.027`). On Seed 2, PyTorch's single-call `LBFGS(max_iter=8000, line_search_fn="strong_wolfe")` in `float32` exited ~150 s early (`251.5 s`, `rRMSE = 0.5647`) on a zero-step line-search termination. Outer-loop L-BFGS restarts are tracked for `v0.3.x`.
  - **Practitioner takeaway:** On 1D linear convection, a properly scaled `4×512` MLP-PINN is currently more reliable (3/3 seeds), 2.18× faster, and 3.02× cheaper in VRAM than `PINNsFormer` — while `PINNsFormer` achieves tighter peak accuracy on converged seeds with 42% fewer parameters, and nonlinear/coupled PDEs (1D Reaction, 2D Navier–Stokes) remain the decisive test.

## License

MIT License — see [LICENSE](LICENSE).
