"""Space-to-depth convolution (SPD-Conv)."""

from typing import Optional

import torch
import torch.nn as nn

try:
    from ultralytics.nn.modules.conv import Conv
except Exception:
    Conv = None


class SpaceToDepth(nn.Module):
    def __init__(self, scale: int = 2):
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.scale
        return torch.cat(
            [x[..., i::s, j::s] for i in range(s) for j in range(s)],
            dim=1,
        )


class SPDConv(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 3, scale: int = 2):
        super().__init__()
        if Conv is None:
            raise ImportError(
                "ultralytics Conv not available. Install ultralytics or run "
                "via the registration script."
            )
        self.scale = scale
        self.spd = SpaceToDepth(scale)
        c_spd = c1 * (scale ** 2)
        self.conv = Conv(c_spd, c2, k, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.spd(x))


if __name__ == "__main__":
    print("Testing SpaceToDepth...")
    sd = SpaceToDepth(scale=2)
    x = torch.randn(1, 64, 80, 80)
    y = sd(x)
    print(f"  Input : {tuple(x.shape)}")
    print(f"  Output: {tuple(y.shape)}  (expect [1, 256, 40, 40])")
    assert y.shape == (1, 256, 40, 40), "SpaceToDepth shape mismatch"

    assert x.numel() == y.numel(), "Element count changed -- info lost!"
    print("  Element count preserved: OK (no spatial info lost)")

    if Conv is not None:
        print("\nTesting SPDConv (full block)...")
        block = SPDConv(c1=64, c2=128, k=3, scale=2)
        out = block(x)
        print(f"  Input : {tuple(x.shape)}")
        print(f"  Output: {tuple(out.shape)}  (expect [1, 128, 40, 40])")
        assert out.shape == (1, 128, 40, 40), "SPDConv shape mismatch"
        n_params = sum(p.numel() for p in block.parameters())
        print(f"  Params: {n_params:,}")
        print("  SPDConv block: OK")
    else:
        print("\nUltralytics not available -- skipping SPDConv block test.")

    print("\nAll tests passed.")
