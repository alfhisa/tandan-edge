"""Detection head with convolutions shared across scales."""

import math

import torch
import torch.nn as nn

try:
    from ultralytics.nn.modules.head import Detect
    from ultralytics.nn.modules.conv import Conv
except Exception:
    Detect = object
    Conv = None


class Scale(nn.Module):
    def __init__(self, value: float = 1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(value)))

    def forward(self, x):
        return x * self.scale


class TandanDetect(Detect):
    def __init__(self, nc: int = 80, reg_max: int = 16, end2end: bool = False, ch=()):
        super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
        hidc = ch[0]

        self.cv2 = nn.ModuleList(nn.Identity() for _ in ch)
        self.cv3 = nn.ModuleList(nn.Identity() for _ in ch)

        self.unify = nn.ModuleList(Conv(c, hidc, 1, 1) for c in ch)

        self.convA = nn.Conv2d(hidc, hidc, 3, 1, 1, bias=False)
        self.convB = nn.Conv2d(hidc, hidc, 3, 1, 1, bias=False)
        self.bnA = nn.ModuleList(nn.BatchNorm2d(hidc) for _ in ch)
        self.bnB = nn.ModuleList(nn.BatchNorm2d(hidc) for _ in ch)
        self.act = nn.SiLU()

        self.final_box = nn.Conv2d(hidc, 4 * self.reg_max, 1)
        self.final_cls = nn.Conv2d(hidc, self.nc, 1)
        self.scales = nn.ModuleList(Scale(1.0) for _ in ch)

    def forward(self, x):
        bs = x[0].shape[0]
        boxes_l, scores_l = [], []
        for i in range(self.nl):
            s = self.unify[i](x[i])
            s = self.act(self.bnA[i](self.convA(s)))
            s = self.act(self.bnB[i](self.convB(s)))
            box = self.scales[i](self.final_box(s))
            cls = self.final_cls(s)
            boxes_l.append(box.view(bs, 4 * self.reg_max, -1))
            scores_l.append(cls.view(bs, self.nc, -1))

        preds = dict(
            boxes=torch.cat(boxes_l, dim=-1),
            scores=torch.cat(scores_l, dim=-1),
            feats=x,
        )
        if self.training:
            return preds
        y = self._inference(preds)
        return y if self.export else (y, preds)

    def bias_init(self):
        self.final_box.bias.data[:] = 1.0
        self.final_cls.bias.data[: self.nc] = math.log(
            5 / self.nc / (640 / 16) ** 2
        )


if __name__ == "__main__":
    if Conv is None:
        print("Ultralytics is not available -- run this on the training server.")
    else:
        print("Testing TandanDetect (SCS-Head)...")
        ch = (64, 128, 256)
        head = TandanDetect(nc=5, ch=ch)
        head.stride = torch.tensor([8.0, 16.0, 32.0])
        head.bias_init()

        feats = [torch.randn(1, c, s, s) for c, s in zip(ch, (80, 40, 20))]
        n_anchors = 80 * 80 + 40 * 40 + 20 * 20

        head.train()
        out = head([f.clone() for f in feats])
        print("  train output keys:", sorted(out.keys()))
        print("  boxes :", tuple(out["boxes"].shape),
              f"(expect (1, {4*head.reg_max}, {n_anchors}))")
        print("  scores:", tuple(out["scores"].shape),
              f"(expect (1, 5, {n_anchors}))")
        assert out["boxes"].shape == (1, 4 * head.reg_max, n_anchors)
        assert out["scores"].shape == (1, 5, n_anchors)

        n_params = sum(p.numel() for p in head.parameters())
        print(f"  head params: {n_params/1e3:.1f} K  (baseline Detect ~430 K)")

        head.eval()
        with torch.no_grad():
            y = head([f.clone() for f in feats])
        pred = y[0] if isinstance(y, tuple) else y
        print("  eval output:", tuple(pred.shape),
              f"(expect (1, {4 + 5}, {n_anchors}))")
        assert pred.shape == (1, 4 + 5, n_anchors)
        print("All tests passed.")
