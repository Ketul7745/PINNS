"""Standard held-out accuracy metrics for PINN benchmark verification.

All metrics run under ``@torch.no_grad()`` so evaluating model predictions
never builds an autograd graph or retains intermediate tensors.
"""

import torch


@torch.no_grad()
def relative_l2(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute relative L2 error: ||pred - target||_2 / ||target||_2.

    Headline metric in Raissi et al. (2019) (e.g. 6.7e-4 on 1D Burgers').

    Args:
        pred: Predicted field tensor (must match ``target.shape``).
        target: Ground-truth reference tensor with non-zero L2 norm.

    Returns:
        Scalar relative L2 error as a Python float.
    """
    _validate_inputs(pred, target, require_nonzero_target=True)

    num = torch.linalg.vector_norm(pred - target)
    den = torch.linalg.vector_norm(target)
    return (num / den).item()


@torch.no_grad()
def l_inf(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute worst-case pointwise error: max_i |pred_i - target_i|.

    Unlike relative metrics, L_inf does not divide by ||target||, so it is
    well-defined on zero targets (e.g. checking a PDE residual against 0) and
    exposes localized failures such as sharp shocks.

    Args:
        pred: Predicted field tensor (must match ``target.shape``).
        target: Ground-truth reference tensor.

    Returns:
        Maximum absolute pointwise error as a Python float.
    """
    _validate_inputs(pred, target)

    return torch.max(torch.abs(pred - target)).item()


@torch.no_grad()
def rrmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute relative root-mean-square error (used in PINNsFormer).

    Mathematically identical to ``relative_l2`` (the 1/sqrt(N) factors cancel),
    provided as a separate named metric for direct paper comparisons.

    Args:
        pred: Predicted field tensor (must match ``target.shape``).
        target: Ground-truth reference tensor with non-zero norm.

    Returns:
        Scalar rRMSE as a Python float.
    """
    _validate_inputs(pred, target, require_nonzero_target=True)

    return (
        torch.sqrt(torch.mean((pred - target) ** 2)) / (torch.sqrt(torch.mean(target**2)))
    ).item()


@torch.no_grad()
def rmae(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute relative mean absolute error: ||pred - target||_1 / ||target||_1.

    Used in PINNsFormer (ICLR 2024) for 2D Navier-Stokes evaluation.

    Args:
        pred: Predicted field tensor (must match ``target.shape``).
        target: Ground-truth reference tensor with non-zero norm.

    Returns:
        Scalar rMAE as a Python float.
    """
    _validate_inputs(pred, target, require_nonzero_target=True)

    return (torch.mean(torch.abs(pred - target)) / (torch.mean(torch.abs(target)))).item()


def _validate_inputs(
    pred: torch.Tensor, target: torch.Tensor, *, require_nonzero_target: bool = False
) -> None:
    """Validate tensor shapes, non-emptiness, and optional non-zero target norm.

    Guards against silent PyTorch broadcasting (e.g. (N, 1) - (N,) -> (N, N))
    and division-by-zero NaNs/infs on zero-norm targets.
    """
    if pred.shape != target.shape:
        raise ValueError(
            f"Shape mismatch: pred shape {pred.shape} target shape {target.shape} must be the same."
        )

    if pred.numel() == 0 or target.numel() == 0:
        raise ValueError("Input tensors must not be empty.")

    if require_nonzero_target and torch.linalg.vector_norm(target) == 0:
        raise ValueError("Target tensor has zero norm, cannot compute relative metrics.")


def compute_all_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """Compute all four standard benchmark metrics in a single dictionary.

    Args:
        pred: Predicted field tensor (must match ``target.shape``).
        target: Ground-truth reference tensor with non-zero norm.

    Returns:
        Dict with keys ``relative_l2``, ``l_inf``, ``rrmse``, and ``rmae``.
    """
    metrics = {
        "relative_l2": relative_l2(pred, target),
        "l_inf": l_inf(pred, target),
        "rrmse": rrmse(pred, target),
        "rmae": rmae(pred, target),
    }

    return metrics
