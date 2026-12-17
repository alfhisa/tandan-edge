"""C3k2 with re-parameterizable bottlenecks."""

import torch
import torch.nn as nn

try:
    from ultralytics.nn.modules.block import C3k2, C3k, RepBottleneck
except Exception:
    C3k2 = object
    C3k = None
    RepBottleneck = None


class RepC3k2(C3k2):
    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
    ):
        super().__init__(c1, c2, n, c3k, e, attn, g, shortcut)
        if RepBottleneck is None:
            raise ImportError("RepBottleneck is not available in this Ultralytics version.")

        if not attn:
            self.m = nn.ModuleList(
                C3k(self.c, self.c, 2, shortcut, g)
                if c3k
                else RepBottleneck(self.c, self.c, shortcut, g)
                for _ in range(n)
            )


if __name__ == "__main__":
    if RepBottleneck is None:
        print("Ultralytics is not available -- run this on the training server.")
    else:
        print("Testing RepC3k2...")
        m = RepC3k2(64, 128, n=2, c3k=False, e=0.5)
        x = torch.randn(1, 64, 80, 80)
        y = m(x)
        print(f"  Input : {tuple(x.shape)}")
        print(f"  Output: {tuple(y.shape)}  (expect [1,128,80,80])")
        assert y.shape == (1, 128, 80, 80), "shape mismatch"

        n_params = sum(p.numel() for p in m.parameters())
        print(f"  Params: {n_params:,}")

        y.sum().backward()
        print("  Gradient flow: OK")

        from ultralytics.nn.modules.conv import RepConv
        reps = [mod for mod in m.modules() if isinstance(mod, RepConv)]
        print(f"  RepConv count: {len(reps)}")
        if reps and hasattr(reps[0], "fuse_convs"):
            print("  RepConv.fuse_convs available: OK (fuses at model.fuse())")

        print("\nAll tests passed.")
