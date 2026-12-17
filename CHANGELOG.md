# Changelog

All notable changes to `pinnbench` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-17

### Added
- Reproducibility utility (`pinnbench.utils.set_seed`) covering Python, NumPy, and PyTorch (CPU/CUDA).
- Evaluation metrics (`pinnbench.eval`: `relative_l2`, `l_inf`, `rrmse`, `rmae`, `compute_all_metrics`) with strict shape and zero-norm guards.
- Coordinate non-dimensionalization (`pinnbench.physics.DomainScaler`) as an `nn.Module` with registered buffers and exact chain-rule `grad_scale`.
- Autograd differentiation helper (`grad`) and central finite-difference cross-check utility (`finite_difference_grad`).
- `PDE` abstract base interface and `Burgers1D` residual verified via Method of Manufactured Solutions (MMS), exact analytical traveling-wave solution, and finite-difference cross-checks (`tests/test_mms.py`).
- Collocation samplers (`uniform`, `lhs`, `sobol`) and 1D IC/BC sampler (`pinnbench.data.sampling`), plus `BurgersDataset` / `load_burgers_mat` / `ensure_burgers_mat` with non-leaking temporal splits.
- `PINNMLP` backbone matching Raissi et al. (2019) Appendix A.1 (8×20 `tanh`, 3,021 parameters, Xavier uniform init, smooth-activation guard).
- Two-stage `PINNTrainer` (Adam warmup → `float64` L-BFGS polish), `TrainConfig` YAML loader, and `TrainResult` logging.
- End-to-end 1D Burgers' reproduction (`configs/burgers_mlp.yaml`, `pinnbench reproduce burgers`, `tests/test_burgers_reproduction.py`).

### Benchmarks
- **1D Burgers' (Raissi et al., 2019):** 5-seed held-out relative $L_2 = (2.13 \pm 1.60) \times 10^{-3}$ (best `9.17e-4`), $L_\infty = (1.86 \pm 1.32) \times 10^{-2}$, rMAE $= (8.88 \pm 6.10) \times 10^{-4}$ across 25,600 reference grid points (NVIDIA T4, `235.5 ± 1.7 s`).

## [0.1.0] - 2026-12-12

### Added
- Initial `pinnbench` package layout (`src/pinnbench/{data,eval,models,physics,train}`).
- `pyproject.toml` with minimal core dependencies (`torch`, `numpy`, `scipy`, `pyyaml`) and optional groups (`dev`, `viz`, `baselines`).
- `pinnbench` CLI skeleton (`--version`, `list`, `reproduce`) and initial smoke tests.
- GitHub Actions CI workflow running `ruff` linting and fast `pytest` suite with CPU-only PyTorch.
- MIT license, `.gitignore`, and project `README.md` with benchmark table stub.
