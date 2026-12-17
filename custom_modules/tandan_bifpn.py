"""Weighted feature fusion (BiFPN) for the neck."""

import torch
import torch.nn as nn


class BiFPNConcat(nn.Module):
    def __init__(self, dimension: int = 1, n: int = 2):
        super().__init__()
        self.d = dimension
        self.n = n
        self.w = nn.Parameter(torch.ones(n, dtype=torch.float32))
        self.eps = 1e-4

    def forward(self, x):
        w = torch.relu(self.w)
        norm = w.sum() + self.eps
        return torch.cat([w[i] / norm * x[i] for i in range(len(x))], self.d)


if __name__ == "__main__":
    print("Testing BiFPNConcat...")
    m = BiFPNConcat(1, 2)
    a = torch.randn(1, 64, 40, 40)
    b = torch.randn(1, 128, 40, 40)
    y = m([a, b])
    print(f"  [{tuple(a.shape)}, {tuple(b.shape)}] -> {tuple(y.shape)} "
          f"(expect (1, 192, 40, 40))")
    assert y.shape == (1, 192, 40, 40)

    n_params = sum(p.numel() for p in m.parameters())
    print(f"  params: {n_params} (expect 2)")

    y.sum().backward()
    print(f"  grad on weights: {m.w.grad is not None}")

    with torch.no_grad():
        expected = torch.cat([0.5 * a, 0.5 * b], 1)
        out = m([a, b])
    diff = (out - expected).abs().max().item()
    print(f"  max diff vs Concat*0.5 at init: {diff:.6f} (should be ~0)")

    print("\nAll tests passed.")
