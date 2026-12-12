"""Basic smoke tests for package installation and imports."""

import pinnbench


def test_package_imports_and_has_version() -> None:
    assert isinstance(pinnbench.__version__, str)
    assert len(pinnbench.__version__) > 0
