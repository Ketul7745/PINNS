"""Basic smoke tests for package installation, imports, and CLI."""

import pinnbench
from pinnbench.cli import main


def test_package_imports_and_has_version() -> None:
    assert isinstance(pinnbench.__version__, str)
    assert len(pinnbench.__version__) > 0


def test_cli_list_succeeds() -> None:
    assert main(["list"]) == 0


def test_cli_reproduce_unimplemented_returns_nonzero() -> None:
    assert main(["reproduce", "convection"]) == 1
