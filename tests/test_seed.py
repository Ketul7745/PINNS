"""Unit tests for reproducibility and random seeding utilities."""

from __future__ import annotations

import os
import random

import numpy as np
import torch

from pinnbench.utils import set_seed


def test_set_seed_reproduces_identical_sequences() -> None:
    """Calling set_seed with the same seed reproduces identical Python/NumPy/Torch draws."""
    set_seed(42)
    py_a = [random.random() for _ in range(5)]
    np_a = np.random.rand(5)
    torch_a = torch.rand(5)

    set_seed(42)
    py_b = [random.random() for _ in range(5)]
    np_b = np.random.rand(5)
    torch_b = torch.rand(5)

    assert py_a == py_b
    assert np.array_equal(np_a, np_b)
    assert torch.equal(torch_a, torch_b)


def test_set_seed_different_seeds_differ() -> None:
    """Distinct seeds must actually produce different RNG streams across all libraries."""
    set_seed(42)
    py_a = random.random()
    np_a = np.random.rand(5)
    torch_a = torch.rand(5)

    set_seed(123)
    py_b = random.random()
    np_b = np.random.rand(5)
    torch_b = torch.rand(5)

    assert py_a != py_b
    assert not np.array_equal(np_a, np_b)
    assert not torch.equal(torch_a, torch_b)


def test_set_seed_sets_pythonhashseed() -> None:
    """set_seed updates PYTHONHASHSEED for deterministic hash-dependent operations."""
    set_seed(7)
    assert os.environ["PYTHONHASHSEED"] == "7"


def test_set_seed_deterministic_flag_configures_cudnn() -> None:
    """deterministic=True toggles global cuDNN flags; finally restores them for test isolation."""
    # Snapshot process-wide globals so this test never leaks cuDNN settings to later tests
    prev_deterministic = torch.backends.cudnn.deterministic
    prev_benchmark = torch.backends.cudnn.benchmark
    try:
        set_seed(42, deterministic=True)
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cudnn.benchmark is False
    finally:
        # Runs even if an assertion fails above
        torch.backends.cudnn.deterministic = prev_deterministic
        torch.backends.cudnn.benchmark = prev_benchmark
