"""Lift the NMS time limit in Ultralytics.

When NMS on a batch takes longer than 2.0 + 0.05 * batch seconds, Ultralytics stops and drops
the detections of the remaining images. During validation this lowers mAP by a random amount.
"""

import functools
import importlib
import inspect


def patch_nms(max_time_img=10.0):
    patched = []
    for name in ("ultralytics.utils.nms", "ultralytics.utils.ops"):
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        fn = getattr(mod, "non_max_suppression", None)
        if fn is None or getattr(fn, "_patched", False):
            continue
        params = inspect.signature(fn).parameters

        @functools.wraps(fn)
        def wrapper(*args, _fn=fn, _params=params, **kwargs):
            if "max_time_img" in _params:
                kwargs["max_time_img"] = max_time_img
            if "time_limit" in _params:
                kwargs["time_limit"] = 1e6
            return _fn(*args, **kwargs)

        wrapper._patched = True
        setattr(mod, "non_max_suppression", wrapper)
        patched.append(name)
    return patched
