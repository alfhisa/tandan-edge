"""Class-balanced focal loss for the classification branch."""

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_effective_number_weights(
    class_counts: List[int],
    beta: float = 0.999,
    normalize_to_num_classes: bool = True,
) -> torch.Tensor:
    counts = torch.tensor(class_counts, dtype=torch.float64)
    eff_num = (1.0 - torch.pow(beta, counts)) / (1.0 - beta)
    weights = (1.0 - beta) / (1.0 - torch.pow(beta, counts))
    if normalize_to_num_classes:
        weights = weights / weights.sum() * len(class_counts)
    return weights.to(torch.float32)


class ClassBalancedFocalLoss(nn.Module):
    def __init__(self, class_weights: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("class_weights", class_weights.view(1, 1, -1))
        self.gamma = gamma

    def forward(self, pred_logits: torch.Tensor, target_scores: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            pred_logits, target_scores, reduction="none"
        )
        p = torch.sigmoid(pred_logits)
        p_t = p * target_scores + (1.0 - p) * (1.0 - target_scores)
        focal_mod = torch.pow(1.0 - p_t, self.gamma)

        cw = self.class_weights.to(pred_logits.dtype)

        return cw * focal_mod * bce


if __name__ == "__main__":
    counts = [231, 89958, 431, 26644, 1473]
    names = ["dead", "healthy", "mismanaged", "smallish", "yellowish"]

    print("Effective Number weights (Cui 2019, beta=0.999):")
    w = compute_effective_number_weights(counts, beta=0.999)
    for name, wi in zip(names, w.tolist()):
        print(f"  {name:12s}: {wi:.4f}")
    print(f"  ratio max/min: {w.max().item()/w.min().item():.1f}")

    print("\nTesting ClassBalancedFocalLoss...")
    torch.manual_seed(0)
    bs, anchors, nc = 2, 100, 5
    pred = torch.randn(bs, anchors, nc, requires_grad=True)
    target = torch.zeros(bs, anchors, nc)
    target[0, 5, 1] = 0.85
    target[0, 12, 0] = 0.90
    target[1, 8, 2] = 0.70

    loss_fn = ClassBalancedFocalLoss(w, gamma=2.0)
    loss = loss_fn(pred, target)
    print(f"  output shape: {tuple(loss.shape)} (expect (2,100,5))")
    assert loss.shape == (bs, anchors, nc)

    loss.sum().backward()
    assert pred.grad is not None
    print("  gradient flow: OK")

    bce = nn.BCEWithLogitsLoss(reduction="none")(pred, target)
    print(f"  CB-Focal total: {loss.sum().item():.4f}")
    print(f"  plain BCE total: {bce.sum().item():.4f}")
    print("\nAll tests passed.")
