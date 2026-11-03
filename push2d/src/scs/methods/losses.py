"""Loss terms (SPEC Sections 1.3, 6.2). Pure functions of tensors; action chunks are [B, K, 2]."""

from __future__ import annotations

import torch


def bc_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """MSE on normalized action chunks. With ``mask`` [B, K], padded chunk entries are excluded."""
    err = (pred - target).pow(2)
    if mask is None:
        return err.mean()
    m = mask.to(err.dtype).unsqueeze(-1).expand_as(err)
    return (err * m).sum() / m.sum().clamp_min(1.0)


def inv_loss(f0: torch.Tensor, fn: torch.Tensor) -> torch.Tensor:
    """Mean over the batch of ||f0 - fn||^2."""
    return (f0 - fn).pow(2).sum(-1).mean()


def resp_loss(
    pred0: torch.Tensor, predp: torch.Tensor, act0: torch.Tensor, actp: torch.Tensor
) -> torch.Tensor:
    """Squared error of the response (predp - pred0) vs. (actp - act0), with the same per-element
    mean (batch, chunk steps, action dims) as ``bc_loss``, so lambda_resp is on the BC scale."""
    return ((predp - pred0) - (actp - act0)).pow(2).mean()
