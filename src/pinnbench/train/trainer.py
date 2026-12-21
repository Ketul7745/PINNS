"""Two-stage PINN training loop (Adam warmup -> L-BFGS polish) and config schema."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from torch import nn

from pinnbench.physics.base import PDE


@dataclass
class TrainConfig:
    """Hyperparameters for two-stage PINN optimization.

    Attributes:
        adam_steps: Number of first-order Adam warmup steps (0 skips Adam).
        adam_lr: Learning rate for Adam.
        lbfgs_max_iter: Max quasi-Newton weight updates for L-BFGS (0 skips L-BFGS).
        w_pde: Weight on PDE residual MSE (set to 0.0 for supervised IC/BC ablation).
        w_ic: Weight on initial-condition MSE.
        w_bc: Weight on boundary-condition MSE.
        lbfgs_float64: Cast model and tensors to float64 before L-BFGS to avoid
            the float32 strong-Wolfe precision floor (~3e-6 loss).
        log_every: Logging interval in Adam steps / L-BFGS closure evaluations.
        seed: Random seed recorded for reproducibility.
        verbose: If True, print live loss progress with ``flush=True``.
    """

    adam_steps: int = 1000
    adam_lr: float = 1e-3
    lbfgs_max_iter: int = 5000
    w_pde: float = 1.0
    w_ic: float = 1.0
    w_bc: float = 1.0
    lbfgs_float64: bool = True
    log_every: int = 100
    seed: int = 42
    verbose: bool = False

    def __post_init__(self) -> None:
        if self.adam_steps < 0:
            raise ValueError("adam_steps must be non-negative.")

        if self.adam_lr <= 0:
            raise ValueError("adam_lr must be strictly positive.")

        if self.lbfgs_max_iter < 0:
            raise ValueError("lbfgs_max_iter must be non-negative.")

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        """Load a ``TrainConfig`` from a flat YAML file."""
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"The specified file does not exist: {path}")

        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)

        return cls(**data)


@dataclass
class TrainResult:
    """Summary returned by ``PINNTrainer.fit``.

    Attributes:
        history: Logged dicts of plain Python floats (never raw tensors, which
            would retain computation graphs and leak memory).
        adam_final_loss: Final total loss after Stage 1 (Adam).
        lbfgs_final_loss: Final total loss after Stage 2 (L-BFGS), logged
            separately so the Adam -> L-BFGS drop is directly observable.
        wall_time_s: Total training wall-clock time in seconds.
    """

    history: list[dict[str, float]]
    adam_final_loss: float
    lbfgs_final_loss: float
    wall_time_s: float


class PINNTrainer:
    """Shared PDE- and backbone-agnostic trainer implementing Adam -> L-BFGS.

    Optimizes only ``model.parameters()`` (weights/biases); input coordinates
    remain fixed probe locations where autograd evaluates PDE derivatives.
    """

    def __init__(self, model: nn.Module, pde: PDE, config: TrainConfig | None = None) -> None:
        self.model = model
        self.pde = pde
        self.config = config if config is not None else TrainConfig()

    def _compute_losses(
        self,
        collocation_coords: torch.Tensor,
        ic_coords: torch.Tensor,
        ic_targets: torch.Tensor,
        bc_coords: torch.Tensor,
        bc_targets: torch.Tensor | None = None,
        *,
        bc_right_coords: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute weighted total loss and its three separate MSE components."""
        # IC loss: for 3D PINNsFormer outputs (N, k, out_dim), only step 0 sits at t = 0.
        u_ic = self.model(ic_coords)
        if u_ic.ndim == 3 and ic_targets.ndim == 2:
            u_ic = u_ic[:, 0, :]
        loss_ic = ((u_ic - ic_targets) ** 2).mean()

        # BC loss: periodic pairs left/right walls at matching timestamps (u_left == u_right);
        # Dirichlet compares boundary predictions directly to prescribed target values.
        if bc_right_coords is not None:
            loss_bc = ((self.model(bc_coords) - self.model(bc_right_coords)) ** 2).mean()
        else:
            loss_bc = ((self.model(bc_coords) - bc_targets) ** 2).mean()

        # Skip expensive 2nd-order autograd completely when w_pde == 0 (ablation mode)
        if self.config.w_pde > 0.0:
            loss_pde = (self.pde.residual(self.model, collocation_coords) ** 2).mean()
        else:
            loss_pde = torch.zeros((), dtype=loss_ic.dtype, device=loss_ic.device)

        loss_total = (
            self.config.w_pde * loss_pde + self.config.w_ic * loss_ic + self.config.w_bc * loss_bc
        )
        return loss_total, loss_pde, loss_ic, loss_bc

    def fit(
        self,
        collocation_coords: torch.Tensor,
        ic_coords: torch.Tensor,
        ic_targets: torch.Tensor,
        bc_coords: torch.Tensor,
        bc_targets: torch.Tensor | None = None,
        *,
        bc_right_coords: torch.Tensor | None = None,
    ) -> TrainResult:
        """Train ``self.model`` via Stage 1 (Adam warmup) -> Stage 2 (L-BFGS polish).

        Args:
            collocation_coords: Interior PDE collocation coordinates.
            ic_coords: Initial-condition coordinates (at t = t_min).
            ic_targets: Ground-truth initial-condition values.
            bc_coords: Boundary coordinates (all walls for Dirichlet, or left wall
                for periodic BCs when ``bc_right_coords`` is provided).
            bc_targets: Dirichlet boundary targets (mutually exclusive with
                ``bc_right_coords``).
            bc_right_coords: Right-wall coordinates for periodic BCs.

        Returns:
            ``TrainResult`` with loss history, per-stage final losses, and wall time.
        """
        # Enforce mutually exclusive BC mode so callers never silently mix Dirichlet & periodic.
        if (bc_targets is None) == (bc_right_coords is None):
            raise ValueError("Exactly one of bc_targets or bc_right_coords must be provided.")

        start = time.perf_counter()
        history: list[dict[str, float]] = []
        adam_final_loss = float("nan")
        last_step = 0

        # Stage 1: Adam (1st-order) navigates rough early landscape into the right basin
        if self.config.adam_steps > 0:
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.adam_lr)
            for step in range(self.config.adam_steps):
                optimizer.zero_grad()
                loss_total, loss_pde, loss_ic, loss_bc = self._compute_losses(
                    collocation_coords,
                    ic_coords,
                    ic_targets,
                    bc_coords,
                    bc_targets,
                    bc_right_coords=bc_right_coords,
                )
                loss_total.backward()
                optimizer.step()
                adam_final_loss = loss_total.item()
                last_step = step

                if (
                    step == 0
                    or (step + 1) % self.config.log_every == 0
                    or step == self.config.adam_steps - 1
                ):
                    # Always use .item() so history stores plain floats, not autograd graphs
                    history.append(
                        {
                            "step": float(step),
                            "loss_total": loss_total.item(),
                            "loss_pde": loss_pde.item(),
                            "loss_ic": loss_ic.item(),
                            "loss_bc": loss_bc.item(),
                        }
                    )
                    if self.config.verbose:
                        print(
                            f"[Adam {step + 1:>5}/{self.config.adam_steps}] "
                            f"total={loss_total.item():.3e} "
                            f"pde={loss_pde.item():.3e} "
                            f"ic={loss_ic.item():.3e} "
                            f"bc={loss_bc.item():.3e}",
                            flush=True,
                        )

        # Stage 2: L-BFGS (quasi-2nd-order) uses curvature to polish down narrow valleys
        if self.config.lbfgs_max_iter > 0:
            if self.config.lbfgs_float64:
                # Cast BOTH model (weights + DomainScaler buffers) AND all data tensors
                self.model.to(torch.float64)
                collocation_coords = collocation_coords.to(torch.float64)
                ic_coords = ic_coords.to(torch.float64)
                ic_targets = ic_targets.to(torch.float64)
                bc_coords = bc_coords.to(torch.float64)
                if bc_targets is not None:
                    bc_targets = bc_targets.to(torch.float64)
                if bc_right_coords is not None:
                    bc_right_coords = bc_right_coords.to(torch.float64)

            # Tightened tolerances prevent PyTorch's default tolerance_change=1e-9 from
            # terminating early while loss is still dropping toward ~1e-6
            lbfgs = torch.optim.LBFGS(
                self.model.parameters(),
                max_iter=self.config.lbfgs_max_iter,
                history_size=50,
                tolerance_grad=1e-9,
                tolerance_change=0.0,
                line_search_fn="strong_wolfe",
            )

            lbfgs_evals = 0

            def closure() -> torch.Tensor:
                # L-BFGS strong_wolfe line search re-evaluates loss & grads multiple times/step
                nonlocal lbfgs_evals
                lbfgs.zero_grad()
                loss_total, loss_pde, loss_ic, loss_bc = self._compute_losses(
                    collocation_coords,
                    ic_coords,
                    ic_targets,
                    bc_coords,
                    bc_targets,
                    bc_right_coords=bc_right_coords,
                )
                loss_total.backward()
                lbfgs_evals += 1
                if self.config.verbose and (
                    lbfgs_evals == 1 or lbfgs_evals % self.config.log_every == 0
                ):
                    print(
                        f"[L-BFGS eval {lbfgs_evals:>5}] "
                        f"total={loss_total.item():.3e} "
                        f"pde={loss_pde.item():.3e} "
                        f"ic={loss_ic.item():.3e} "
                        f"bc={loss_bc.item():.3e}",
                        flush=True,
                    )
                return loss_total

            lbfgs.step(closure)
            loss_total, loss_pde, loss_ic, loss_bc = self._compute_losses(
                collocation_coords,
                ic_coords,
                ic_targets,
                bc_coords,
                bc_targets,
                bc_right_coords=bc_right_coords,
            )
            lbfgs_final_loss = loss_total.item()
            history.append(
                {
                    "step": float(last_step + 1),
                    "loss_total": loss_total.item(),
                    "loss_pde": loss_pde.item(),
                    "loss_ic": loss_ic.item(),
                    "loss_bc": loss_bc.item(),
                }
            )
        else:
            lbfgs_final_loss = adam_final_loss

        wall_time_s = time.perf_counter() - start
        return TrainResult(
            history=history,
            adam_final_loss=adam_final_loss,
            lbfgs_final_loss=lbfgs_final_loss,
            wall_time_s=wall_time_s,
        )
