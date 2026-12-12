# Changelog

All notable changes to `pinnbench` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-12

### Added
- Initial `pinnbench` package layout (`src/pinnbench/{data,eval,models,physics,train}`).
- `pyproject.toml` with minimal core dependencies (`torch`, `numpy`, `scipy`, `pyyaml`) and optional groups (`dev`, `viz`, `baselines`).
- `pinnbench` CLI skeleton (`--version`, `list`, `reproduce`) and initial smoke tests.
- GitHub Actions CI workflow running `ruff` linting and fast `pytest` suite with CPU-only PyTorch.
- MIT license, `.gitignore`, and project `README.md` with benchmark table stub.
