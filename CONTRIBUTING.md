# Contributing to `pinnbench`

Thank you for your interest in contributing to `pinnbench`! Contributions — including bug reports, benchmark reproductions, performance improvements, and documentation updates — are welcome.

## Development Setup

```bash
git clone https://github.com/Ketul7745/PINNS.git
cd PINNS
conda create -n pinnbench python=3.11 -y
conda activate pinnbench
pip install -e ".[dev,viz]"
```

## Running Checks Locally

Before opening a pull request, please run the same checks enforced by CI:

```bash
ruff check .
ruff format --check .
pytest -m "not slow"
```

To run the full paper-reproduction suite (including slow training tests):

```bash
pytest
```

## Standards for New PDEs, Models, or Benchmarks

Because `pinnbench` is a verification-first library, PRs that add a new PDE residual, model backbone, or benchmark reproduction should include:

1. **Correctness checks:** Method of Manufactured Solutions (MMS) and/or finite-difference cross-checks validating autograd derivatives before training.
2. **Fast smoke test:** A short CI-safe test (not marked `@pytest.mark.slow`) asserting finite loss and decreasing objective over a few steps.
3. **Reproducible config:** A YAML configuration file in `configs/` with fixed seeds and explicit hyperparameters.
4. **Honest metrics:** Held-out relative $L_2$ and $L_\infty$ errors reported against a documented reference baseline.

## Pull Request Workflow

1. Fork the repository and create a feature branch from `main`.
2. Keep commits small, focused, and clearly described.
3. Ensure CI passes (`ruff` and `pytest -m "not slow"`).
4. Open a pull request describing what changed and how it was verified.

## Reporting Issues

Please open a GitHub issue with a minimal reproducible example, your Python/PyTorch versions, and whether you are running on CPU or GPU.
