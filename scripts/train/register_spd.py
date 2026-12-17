"""Register SPD-Conv with Ultralytics."""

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
    registered = []

    from custom_modules.spd_conv import SPDConv, SpaceToDepth

    import ultralytics.nn.modules as _modules
    import ultralytics.nn.tasks as _tasks

    _modules.SPDConv = SPDConv
    _modules.SpaceToDepth = SpaceToDepth
    setattr(_tasks, "SPDConv", SPDConv)
    setattr(_tasks, "SpaceToDepth", SpaceToDepth)
    registered.append("SPDConv")

    if not _PATCHED:
        _patch_channel_injection(_tasks, verbose=verbose)
        _PATCHED = True

    if verbose:
        print(f"  [register] Custom modules registered: {', '.join(registered)}")
    return registered


def _patch_channel_injection(_tasks, verbose: bool = True):
    from custom_modules.spd_conv import SPDConv
    from ultralytics.nn.modules import Conv

    original_parse_model = _tasks.parse_model
    orig_frozenset = builtins.frozenset

    def smart_frozenset(iterable=()):
        s = orig_frozenset(iterable)
        if Conv in s and SPDConv not in s:
            return orig_frozenset(set(s) | {SPDConv})
        return s

    def parse_model_patched(d, ch, verbose=True):
        builtins.frozenset = smart_frozenset
        try:
            return original_parse_model(d, ch, verbose=verbose)
        finally:
            builtins.frozenset = orig_frozenset

    _tasks.parse_model = parse_model_patched
    if verbose:
        print("  [register] parse_model patched (SPDConv channel injection)")


if __name__ == "__main__":
    print("Registering custom modules...")
    reg = register_all(verbose=True)
    print(f"\nRegistered: {reg}")

    print("\nSmoke test: building yolo12n-spd.yaml...")
    try:
        from ultralytics import YOLO
        cfg = _ROOT / "model_configs" / "yolo12n-spd.yaml"
        model = YOLO(str(cfg))
        print(f"  Model built OK from {cfg.name}")
        n_params = sum(p.numel() for p in model.model.parameters())
        print(f"  Total parameters: {n_params:,} ({n_params/1e6:.3f} M)")
        print(f"  (baseline YOLOv12n was 2.558 M)")
    except Exception as e:
        print(f"  Model build FAILED: {e}")
        import traceback
        traceback.print_exc()
