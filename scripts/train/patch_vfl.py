"""Use varifocal loss in v8DetectionLoss."""

import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_ROOT = _THIS_DIR.parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
import tandan_paths

_VFL_PATCHED = False


def patch_vfl(alpha: float = 0.75, gamma: float = 2.0, verbose: bool = True):
    global _VFL_PATCHED
    if _VFL_PATCHED:
        if verbose:
            print("  [VFL] already patched")
        return

    from custom_modules.varifocal_loss import VarifocalLoss
    import ultralytics.utils.loss as _loss_mod

    DetLoss = _loss_mod.v8DetectionLoss
    original_init = DetLoss.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        device = getattr(self, "device", None)
        vfl = VarifocalLoss(alpha=alpha, gamma=gamma)
        if device is not None:
            vfl = vfl.to(device)
        self.bce = vfl
        self._vfl_active = True
        self._vfl_alpha = alpha
        self._vfl_gamma = gamma

    DetLoss.__init__ = patched_init
    _VFL_PATCHED = True

    if verbose:
        print(f"  [VFL] v8DetectionLoss patched with Varifocal Loss "
              f"(alpha={alpha}, gamma={gamma})")


def verify_vfl(model, verbose: bool = True):
    try:
        crit = model.model.criterion if hasattr(model.model, "criterion") else None
        if crit is None:
            if verbose:
                print("  [VFL] criterion not yet initialized (build/train first)")
            return None
        active = getattr(crit, "_vfl_active", False)
        bce_type = type(crit.bce).__name__
        if verbose:
            print(f"  [VFL] criterion.bce type: {bce_type} | vfl_active={active}")
        return active
    except Exception as e:
        if verbose:
            print(f"  [VFL] verify failed: {e}")
        return None


if __name__ == "__main__":
    print("Testing VFL patch...")
    patch_vfl(alpha=0.75, gamma=2.0, verbose=True)

    print("\nBuilding YOLOv12n and initializing criterion...")
    try:
        from ultralytics import YOLO
        import torch

        model = YOLO("yolo12n.pt")
        import ultralytics.utils.loss as _loss_mod
        det_model = model.model
        det_model.args = det_model.args if hasattr(det_model, "args") else None
        try:
            crit = det_model.init_criterion()
            bce_type = type(crit.bce).__name__
            active = getattr(crit, "_vfl_active", False)
            print(f"  criterion.bce = {bce_type} | vfl_active = {active}")
            if bce_type == "VarifocalLoss":
                print("  [OK] VFL is active in the criterion")
            else:
                print("  [WARN] VFL not detected -- check patch")
        except Exception as e:
            print(f"  Could not force criterion init: {e}")
            print("  (This is fine -- criterion initializes at train time.)")
    except Exception as e:
        print(f"  Build test skipped/failed: {e}")
        import traceback
        traceback.print_exc()
