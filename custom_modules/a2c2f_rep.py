"""A2C2f with the area-attention block replaced by a re-parameterizable conv block."""

import torch
import torch.nn as nn

try:
    from ultralytics.nn.modules.conv import Conv, RepConv
except Exception:
    Conv = None
    RepConv = None


class RepBlock(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 2.0):
        super().__init__()
        if RepConv is None:
            raise ImportError("ultralytics RepConv not available.")
        self.rep = RepConv(dim, dim, k=3, s=1, p=1, act=True)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            Conv(dim, mlp_hidden, 1),
            Conv(mlp_hidden, dim, 1, act=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.rep(x)
        return x + self.mlp(x)


class A2C2fRep(nn.Module):
    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        a2: bool = True,
        area: int = 1,
        residual: bool = False,
        mlp_ratio: float = 2.0,
        e: float = 0.5,
        g: int = 1,
        shortcut: bool = True,
    ):
        super().__init__()
        if Conv is None:
            raise ImportError("ultralytics Conv not available.")
        c_ = int(c2 * e)

        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv((1 + n) * c_, c2, 1)

        self.gamma = (
            nn.Parameter(0.01 * torch.ones(c2), requires_grad=True)
            if residual else None
        )

        self.m = nn.ModuleList(
            nn.Sequential(*(RepBlock(c_, mlp_ratio) for _ in range(2)))
            for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        y = self.cv2(torch.cat(y, 1))
        if self.gamma is not None:
            return x + self.gamma.view(-1, self.gamma.shape[0], 1, 1) * y
        return y


if __name__ == "__main__":
    if Conv is None:
        print("ultralytics not available -- run on server.")
    else:
        print("Testing A2C2fRep...")
        m = A2C2fRep(512, 512, n=4, a2=True, area=4)
        x = torch.randn(1, 512, 32, 32)
        y = m(x)
        print(f"  Input : {tuple(x.shape)}")
        print(f"  Output: {tuple(y.shape)}  (expect [1, 512, 32, 32])")
        assert y.shape == (1, 512, 32, 32), "shape mismatch"

        n_params = sum(p.numel() for p in m.parameters())
        print(f"  Params: {n_params:,}")

        y.sum().backward()
        print("  Gradient flow: OK")

        from ultralytics.nn.modules.conv import RepConv
        rep = None
        for mod in m.modules():
            if isinstance(mod, RepConv):
                rep = mod
                break
        if rep is not None and hasattr(rep, "fuse_convs"):
            print("  RepConv.fuse_convs available: OK (fuses at model.fuse())")

        print("\nAll tests passed.")
