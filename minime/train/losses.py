"""Multi-Objective Loss Functions for C3 Per-User LoRA & C6 Windowed Consolidation.

Implements the exact C3 objective from Page 8 & Page 10 of the MiniMe proposal:
    L_u = L_act(~x) + lambda_1 * L_act(x^{exp}) + lambda_2 * L_prin + lambda_3 * L_replay
with default weights:
    lambda_1 = 0.3, lambda_2 = 0.1, lambda_3 = 0.2
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class MultiObjectiveLossOutput:
    """Structured loss breakdown preserving PyTorch autograd tensor on `total_loss`."""

    total_loss: Any
    loss_vague_act: float
    loss_explicit_act: float
    loss_principle: float
    loss_replay: float
    lambda_1: float
    lambda_2: float
    lambda_3: float
    sample_weight: float = 1.0

    def to_metrics_dict(self) -> dict[str, float]:
        total_scalar = (
            float(self.total_loss.detach().cpu().item())
            if hasattr(self.total_loss, "detach")
            else float(self.total_loss)
        )
        return {
            "total_loss": round(total_scalar, 6),
            "loss_vague_act": round(self.loss_vague_act, 6),
            "loss_explicit_act": round(self.loss_explicit_act, 6),
            "loss_principle": round(self.loss_principle, 6),
            "loss_replay": round(self.loss_replay, 6),
            "lambda_1": self.lambda_1,
            "lambda_2": self.lambda_2,
            "lambda_3": self.lambda_3,
            "sample_weight": self.sample_weight,
        }


class MultiObjectiveUserLoRALoss:
    """Computes `L_u = L_act(~x) + lambda_1 L_act(x^{exp}) + lambda_2 L_prin + lambda_3 L_replay`.

    Supports both `torch.Tensor` inputs (for real GPU gradient backpropagation) and
    Python `float` inputs (for fast deterministic unit verification).
    """

    def __init__(
        self,
        lambda_1: float = 0.3,
        lambda_2: float = 0.1,
        lambda_3: float = 0.2,
    ) -> None:
        if lambda_1 < 0.0 or lambda_2 < 0.0 or lambda_3 < 0.0:
            raise ValueError(
                f"Loss weights must be non-negative, got ({lambda_1}, {lambda_2}, {lambda_3})"
            )
        self.lambda_1 = float(lambda_1)
        self.lambda_2 = float(lambda_2)
        self.lambda_3 = float(lambda_3)

    def __call__(
        self,
        loss_vague_act: Any,
        loss_explicit_act: Any | None = None,
        loss_principle: Any | None = None,
        loss_replay: Any | None = None,
        sample_weight: float = 1.0,
    ) -> MultiObjectiveLossOutput:
        if sample_weight <= 0.0:
            raise ValueError(f"sample_weight must be > 0, got {sample_weight}")

        total = loss_vague_act * sample_weight
        vague_val = _to_float(loss_vague_act)
        exp_val = 0.0
        prin_val = 0.0
        rep_val = 0.0

        if loss_explicit_act is not None and self.lambda_1 > 0.0:
            total = total + (self.lambda_1 * sample_weight) * loss_explicit_act
            exp_val = _to_float(loss_explicit_act)

        if loss_principle is not None and self.lambda_2 > 0.0:
            total = total + (self.lambda_2 * sample_weight) * loss_principle
            prin_val = _to_float(loss_principle)

        if loss_replay is not None and self.lambda_3 > 0.0:
            total = total + (self.lambda_3 * sample_weight) * loss_replay
            rep_val = _to_float(loss_replay)

        return MultiObjectiveLossOutput(
            total_loss=total,
            loss_vague_act=vague_val,
            loss_explicit_act=exp_val,
            loss_principle=prin_val,
            loss_replay=rep_val,
            lambda_1=self.lambda_1,
            lambda_2=self.lambda_2,
            lambda_3=self.lambda_3,
            sample_weight=sample_weight,
        )


def _to_float(val: Any) -> float:
    if hasattr(val, "detach"):
        return float(val.detach().cpu().item())
    return float(val)
