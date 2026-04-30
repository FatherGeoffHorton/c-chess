"""
loss.py — Combined policy + value loss.

  policy_loss: cross-entropy against target move distribution
  value_loss:  MSE against game outcome (1.0 / -1.0 / 0.0)
  total_loss:  policy_loss + value_weight * value_loss
"""
import torch
import torch.nn.functional as F


def chess_loss(
    policy_logits: torch.Tensor,   # (B, 4096)
    value_pred:    torch.Tensor,   # (B, 1)
    policy_target: torch.Tensor,   # (B, 4096)  soft labels from search/teacher
    value_target:  torch.Tensor,   # (B, 1)
    value_weight:  float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (total, policy_loss, value_loss)."""
    # Policy: KL divergence or cross-entropy against soft targets
    log_prob     = F.log_softmax(policy_logits, dim=-1)
    policy_loss  = -(policy_target * log_prob).sum(dim=-1).mean()

    value_loss   = F.mse_loss(value_pred.squeeze(-1), value_target.squeeze(-1))
    total        = policy_loss + value_weight * value_loss
    return total, policy_loss, value_loss
