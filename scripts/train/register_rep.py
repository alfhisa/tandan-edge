"""Register A2C2fRep with Ultralytics."""

import builtins
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_ROOT = _THIS_DIR.parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
import tandan_paths

_PATCHED = False


def register_all(verbose: bool = True):
    global _PATCHED
    from custom_modules.a2c2f_rep import A2C2fRep, RepBlock

    import ultralytics.nn.modules as _modules
    import ultralytics.nn.tasks as _tasks

    _modules.A2C2fRep = A2C2fRep
    _modules.RepBlock = RepBlock
    setattr(_tasks, "A2C2fRep", A2C2fRep)
    setattr(_tasks, "RepBlock", RepBlock)

    if not _PATCHED:
        _patch_parse_model(_tasks, verbose=verbose)
        _PATCHED = True

    if verbose:
        print("  [register] A2C2fRep registered")
    return ["A2C2fRep"]


def _patch_parse_model(_tasks, verbose: bool = True):
    from custom_modules.a2c2f_rep import A2C2fRep
    from ultralytics.nn.modules import A2C2f

    original_parse_model = _tasks.parse_model
    orig_frozenset = builtins.frozenset

    def smart_frozenset(iterable=()):
        s = orig_frozenset(iterable)
        if A2C2f in s and A2C2fRep not in s:
            return orig_frozenset(set(s) | {A2C2fRep})
        return s

    def parse_model_patched(d, ch, verbose=True):
        builtins.frozenset = smart_frozenset
        try:
            return original_parse_model(d, ch, verbose=verbose)
        finally:
            builtins.frozenset = orig_frozenset

    _tasks.parse_model = parse_model_patched
    if verbose:
        print("  [register] parse_model patched (A2C2fRep -> base+repeat modules)")


if __name__ == "__main__":
    print("Registering A2C2fRep...")
    reg = register_all(verbose=True)
    print(f"\nRegistered: {reg}")

    print("\nSmoke test: building yolo12n-rep-e1.yaml...")
    try:
        from ultralytics import YOLO
        cfg = _ROOT / "model_configs" / "yolo12n-rep-e1.yaml"
        model = YOLO(str(cfg))
        print(f"  Model built OK from {cfg.name}")
        n_params = sum(p.numel() for p in model.model.parameters())
        print(f"  Total parameters: {n_params:,} ({n_params/1e6:.3f} M)")
        print(f"  (baseline YOLOv12n was 2.558 M)")

        try:
            model.model.info(imgsz=640)
        except Exception:
            pass

        print("\n  Testing model.fuse() (RepConv fusion for deployment)...")
        model.model.fuse()
        print("  model.fuse() OK -- RepConv blocks fused to single conv")
    except Exception as e:
        print(f"  Model build FAILED: {e}")
        import traceback
        traceback.print_exc()
