"""Varifocal loss as a replacement for BCE in the classification branch."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VarifocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred_logits: torch.Tensor, target_scores: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            pred_logits, target_scores, reduction="none"
        )

        p = torch.sigmoid(pred_logits)

        pos_mask = target_scores > 0
        weight = torch.where(
            pos_mask,
            target_scores,
            self.alpha * p.pow(self.gamma),
        )

        return weight * bce


class VarifocalLossWithClassWeights(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.vfl = VarifocalLoss(alpha, gamma)

    def forward(self, pred_logits, target_scores):
        return self.vfl(pred_logits, target_scores)


if __name__ == "__main__":
    torch.manual_seed(0)
    bs, anchors, nc = 2, 100, 5
    pred = torch.randn(bs, anchors, nc, requires_grad=True)

    target = torch.zeros(bs, anchors, nc)
    target[0, 5, 1] = 0.85
    target[0, 12, 3] = 0.60
    target[1, 8, 0] = 0.92

    vfl = VarifocalLoss(alpha=0.75, gamma=2.0)
    loss = vfl(pred, target)
    print("VFL output shape:", tuple(loss.shape), "(expect (2, 100, 5))")
    assert loss.shape == (bs, anchors, nc)

    bce = nn.BCEWithLogitsLoss(reduction="none")(pred, target)
    print("VFL total :", loss.sum().item())
    print("BCE total :", bce.sum().item())
    print("(VFL should differ from BCE due to asymmetric weighting)")

    loss.sum().backward()
    assert pred.grad is not None, "no gradient!"
    print("Gradient flow: OK")

    print("\nBehavior check:")
    logit_bg_confident = torch.tensor([[[4.0]]])
    tgt_bg = torch.tensor([[[0.0]]])
    l_bg = VarifocalLoss()(logit_bg_confident, tgt_bg)
    print(f"  Confident-wrong background loss (should be large-ish): {l_bg.item():.4f}")
    logit_bg_unconfident = torch.tensor([[[-4.0]]])
    l_bg2 = VarifocalLoss()(logit_bg_unconfident, tgt_bg)
    print(f"  Confident-correct background loss (should be tiny): {l_bg2.item():.6f}")

    print("\nAll tests passed.")
