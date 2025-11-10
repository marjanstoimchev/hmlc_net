"""
Hierarchically weighted binary cross-entropy loss.
Implements Eq. (1) and (2) from the paper with w_c = w0^{depth(c)}
"""

import torch
import torch.nn.functional as F
from typing import Union, Sequence


def hierarchical_weighted_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    depths: Union[Sequence[int], torch.Tensor],
    w0: float = 0.75,
    reduction: str = "mean",
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    Hierarchically weighted BCE (Eq. (1) with w_c = w0^{depth(c)} from Eq. (2)).

    Args:
        logits: [B, C] non-normalized scores.
        targets: [B, C] binary multi-label targets (0/1 for both leaf & intermediate).
        depths: length-C iterable of non-negative integers; depth(root)=0.
        w0: root-level weight in (0, 1]; smaller w0 downweights deeper nodes more.
            Common values: 0.5, 0.75, 1.0
        reduction: 'mean' (default), 'sum', or 'none'. With 'mean' we follow the paper
                   and average over classes (1/C) and batch.
        eps: numerical stability.

    Returns:
        Scalar loss (or [B, C] if reduction='none').
    """
    if not torch.is_tensor(depths):
        depths = torch.tensor(depths, device=logits.device, dtype=logits.dtype)
    else:
        depths = depths.to(device=logits.device, dtype=logits.dtype)

    # class weights w_c = w0 ** depth(c)  (broadcast to [B, C])
    class_weights = (w0 ** depths).clamp_min(eps)  # [C]
    weight = class_weights.unsqueeze(0).expand_as(logits)  # [B, C]

    # elementwise BCE-with-logits
    bce = F.binary_cross_entropy_with_logits(
        logits, targets, weight=weight, reduction="none"
    )  # [B, C]

    # Divide by C as in Eq. (1); then reduce over batch
    bce = bce / logits.shape[1]

    if reduction == "mean":
        return bce.mean()
    elif reduction == "sum":
        return bce.sum()
    else:
        return bce  # [B, C]
