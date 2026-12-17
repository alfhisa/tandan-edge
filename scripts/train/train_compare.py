#!/usr/bin/env python3
"""Train the additional detectors for the comparison (three seeds each)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import tandan_paths

RUNS = {
    "yolov9t_640": ("yolov9t.pt", 640, {}),
    "yolov10n_640": ("yolov10n.pt", 640, {}),
    "yolov8n_768": ("yolov8n.pt", 768, {}),
    "yolov8n_704": ("yolov8n.pt", 704, {}),
    "yolov8m_640": ("yolov8m.pt", 640, {}),
    "rtdetr-l_640": ("rtdetr-l.pt", 640, {"optimizer": "AdamW", "lr0": 0.0001, "batch": 8, "workers": 4}),
}
SEEDS = [42, 123, 456]


def train(name, seed):
    from ultralytics import RTDETR, YOLO

    weights, imgsz, extra = RUNS[name]
    run = f"{name}_seed{seed}"
    if (tandan_paths.RUNS_DIR / run / "weights" / "best.pt").exists():
        print(f"[skip] {run}", flush=True)
        return
    args = dict(data=str(tandan_paths.DATASET_YAML), epochs=150, patience=50, batch=16, imgsz=imgsz,
                seed=seed, deterministic=True, optimizer="auto", lr0=0.01, workers=8, amp=True, plots=True,
                project=str(tandan_paths.RUNS_DIR), name=run, exist_ok=False)
    args.update(extra)
    model = (RTDETR if weights.startswith("rtdetr") else YOLO)(str(tandan_paths.pretrained(weights)))
    print(f"[train] {run}", flush=True)
    model.train(**args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(RUNS), default=list(RUNS))
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    a = ap.parse_args()
    for name in a.only:
        for seed in a.seeds:
            train(name, seed)


if __name__ == "__main__":
    main()
