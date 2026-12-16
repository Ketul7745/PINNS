
import torch

@torch.no_grad()
def _relative_l2(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    num = torch.linalg.vector_norm(pred - target)
    den = torch.linalg.vector_norm(target)
    return (num / (den)).item()


@torch.no_grad()
def _l_inf(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Computes the L-infinity norm (maximum absolute error) between predictions and targets.

    Args:
        pred: The predicted tensor.
        target: The ground truth tensor."""

    return torch.max(torch.abs(pred - target)).item()


@torch.no_grad()
def _rrmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Computes the relative root mean square error (RRMSE) between predictions and targets.

    Args:
        pred: The predicted tensor.
        target: The ground truth tensor."""

    return (torch.sqrt(torch.mean((pred - target) ** 2)) / (torch.sqrt(torch.mean(target ** 2)))).item()


@torch.no_grad()
def _rmae(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Computes the relative mean absolute error (RMAE) between predictions and targets.

    Args:
        pred: The predicted tensor.
        target: The ground truth tensor."""

    return (torch.mean(torch.abs(pred - target)) / (torch.mean(torch.abs(target)))).item()

def _validate_inputs(pred: torch.Tensor, target: torch.Tensor, * , require_nonzero_target: bool = False) -> None:
    if pred.shape != target.shape:
              raise ValueError(f"Shape mismatch: pred shape {pred.shape} and target shape {target.shape} must be the same.")
      
    if pred.numel() == 0 or target.numel() == 0:
              raise ValueError("Input tensors must not be empty.")
      
    if require_nonzero_target and torch.linalg.vector_norm(target) == 0:
              raise ValueError("Target tensor has zero norm, cannot compute relative metrics.")

      
def compute_all_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """
    Computes all evaluation metrics between predictions and targets.

    Args:
        pred: The predicted tensor.
        target: The ground truth tensor.

    Returns:
        A dictionary containing all computed metrics.
    """

    _validate_inputs(pred, target)

    
    metrics = {
        'relative_l2': _relative_l2(pred, target),
        'l_inf' : _l_inf(pred, target),
        'rrmse' : _rrmse(pred, target),
        'rmae' : _rmae(pred, target)
    }

    return metrics


def relative_l2(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Computes the relative L2 norm between predictions and targets."""

    _validate_inputs(pred, target, require_nonzero_target=True)

    if torch.linalg.vector_norm(target) == 0:
        raise ValueError("Target tensor has zero norm, cannot compute relative metrics.")

    return _relative_l2(pred, target)

def l_inf(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Computes the L-infinity norm (maximum absolute error) between predictions and targets.

    Args:
        pred: The predicted tensor.
        target: The ground truth tensor."""

    _validate_inputs(pred, target)

    return _l_inf(pred, target)


def rrmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Computes the relative root mean square error (RRMSE) between predictions and targets.

    Args:
        pred: The predicted tensor.
        target: The ground truth tensor."""

    _validate_inputs(pred, target, require_nonzero_target=True)

    return _rrmse(pred, target)


def rmae(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Computes the relative mean absolute error (RMAE) between predictions and targets.

    Args:
        pred: The predicted tensor.
        target: The ground truth tensor."""

    _validate_inputs(pred, target, require_nonzero_target=True)

    return _rmae(pred, target)
