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
| 1D Burgers' (MLP-PINN) | $L_2 = 6.7 \times 10^{-4}$ (Raissi et al., 2019) | — | — | `v0.2` |
| 1D Convection (PINNsFormer) | $\text{rRMSE} = 0.027$ (ICLR 2024) | — | — | `v0.3` |
| 1D Reaction (PINNsFormer) | $\text{rRMSE} = 0.030$ (ICLR 2024) | — | — | `v0.3` |
| 2D Navier–Stokes (PINNsFormer) | $\text{rMAE} = 0.384$ (ICLR 2024) | — | — | `v0.3` |
| Collocation sampling (C++ / pybind11) | Python baseline | — | — | `v0.4` |
| Multi-GPU scaling & FBPINN | Moseley et al. (2023) | — | — | `v0.5` |
| Inverse Burgers' ($\nu$ recovery) | DeepXDE reference | — | — | `v0.6` |
| Black–Scholes PDE (European option) | Analytical / Crank–Nicolson | — | — | `v0.6` |

## Known Limitations

This section will document observed failure regimes (e.g., long-time integration drift, spectral bias on sharp shocks, sensitivity to boundary-condition noise) as each benchmark is reproduced.

## License

MIT License — see [LICENSE](LICENSE).
