from __future__ import annotations

import torch
from torch import Tensor


def compute_loss(scores: Tensor, targets: Tensor, regularization_loss: Tensor | None = None) -> Tensor:
    """
    Numerically stable multi-class negative log-likelihood loss.
    """
    # Scores of the positive (target) entities
    pos_scores = scores.gather(dim=1, index=targets.view(-1, 1)).squeeze()

    # Modern numerically stable cross-entropy equivalent for custom subgraph scoring
    loss = torch.sum(torch.logsumexp(scores, dim=1) - pos_scores)

    if regularization_loss is not None:
        loss = loss + regularization_loss.squeeze()

    return loss
