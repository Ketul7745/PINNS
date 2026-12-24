# Changelog

All notable changes to `pinnbench` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-24

### Added
- 1D Linear Convection PDE (`pinnbench.physics.Convection1D`, $\beta = 50$) supporting both 2D `(N, 2)` and 3D `(N, k, 2)` coordinate tensors via ellipsis slicing, verified via exact solution (`0.000e+00`), MMS (`7.11e-15`), and central finite differences (`tests/test_convection.py`).
- Vectorized, autograd-preserving pseudo-sequence generator (`pinnbench.data.make_pseudo_sequence`, `tests/test_sequences.py`).
- From-scratch **PINNsFormer** backbone (`pinnbench.models.PINNsFormer`, `WaveletAct`) with explicit higher-order-autograd-safe multi-head attention, Encoder–Decoder stack, `LayerNorm` + residual skips, no `Dropout`/`BatchNorm`, and embedded `DomainScaler` (`tests/test_pinnsformer.py`, including per-step coupled attention Jacobian FD cross-check at `7.20e-10`).
- Extended `PINNTrainer` (`src/pinnbench/train/trainer.py`) with backwards-compatible periodic BC support (`bc_right_coords`) and 3D pseudo-sequence IC slicing (`u_ic[:, 0, :]`).
- End-to-end 1D Convection benchmark runner (`pinnbench.benchmarks.run_convection_reproduction`), CLI wiring (`pinnbench reproduce convection`), YAML configs (`configs/convection_pinnsformer.yaml`, `configs/convection_mlp.yaml`), and fast/slow test suite (`tests/test_convection_reproduction.py`).
- Executed visual lab notebooks (`notebooks/01_burgers_pinn_reproduction.ipynb`, `notebooks/02_convection_pinnsformer_reproduction.ipynb`) and 3-seed head-to-head CSV (`outputs/convection_head_to_head_3seeds.csv`).

### Benchmarks
- **1D Convection, $\beta = 50$ (`PINNsFormer`, ICLR 2024 target `rRMSE = 0.027`):** Converged seeds 0 & 1 reach `rRMSE = 0.0183` and `0.0070` (beating the paper); 3-seed mean `0.1967 ± 0.3188` due to Seed 2 `float32` `strong_wolfe` early exit at `251.5 s` (`0.5647`); `347.9 ± 92.8 s`, `1,316 MB` peak VRAM on NVIDIA T4.
- **1D Convection, $\beta = 50$ (`4×512` MLP baseline, ICLR 2024 unscaled target `0.840`):** Without `DomainScaler`, reproduces paper failure on 3/3 seeds (`0.8533 ± 0.0152`); with `DomainScaler` + pure L-BFGS (`8,000` iters), drops 19× to `0.0447 ± 0.0355` (best `0.0083`, 3/3 converged) in `159.9 ± 24.0 s` and `435 MB` peak VRAM (`2.18×` faster and `3.02×` less VRAM than `PINNsFormer`).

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
