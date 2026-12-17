#!/usr/bin/env python3
"""Export the compared detectors (seed 42) to ONNX for the Jetson benchmark."""

import csv
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import tandan_paths

from ultralytics import RTDETR, YOLO

OUT = ROOT / "deploy" / "onnx" / "compare"
RUNS = tandan_paths.RUNS_DIR

JOBS = [
    ("yolov9t_640", "yolov9t_640_seed42", 640, {}),
    ("yolov10n_640", "yolov10n_640_seed42", 640, {}),
    ("yolov10n_640_noe2e", "yolov10n_640_seed42", 640, {"end2end": False}),
    ("yolov8m_640", "yolov8m_640_seed42", 640, {}),
    ("rtdetr-l_640", "rtdetr-l_640_seed42", 640, {}),
    ("yolov8n_640", "yolov8n_768_seed42", 640, {}),
    ("yolov8n_704", "yolov8n_768_seed42", 704, {}),
    ("yolov8n_768", "yolov8n_768_seed42", 768, {}),
]


def export(run, imgsz, extra):
    weights = str(RUNS / run / "weights" / "best.pt")
    is_detr = "rtdetr" in run
    for opset in (12, 16) if is_detr else (12,):
        try:
            model = RTDETR(weights) if is_detr else YOLO(weights)
            if extra.get("end2end") is False:
                head = model.model.model[-1]
                if hasattr(head, "end2end"):
                    head.end2end = False
            f = model.export(format="onnx", opset=opset, simplify=True, dynamic=False, imgsz=imgsz, batch=1, **extra)
            return f, opset, ""
        except Exception as e:
            err = f"opset {opset}: {type(e).__name__}: {e}"
            print(err, flush=True)
    return None, "", err


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, run, imgsz, extra in JOBS:
        f, opset, err = export(run, imgsz, extra)
        if f:
            shutil.move(str(f), OUT / f"{name}.onnx")
        rows.append(dict(name=name, run=run, imgsz=imgsz, status="ok" if f else "failed", opset=opset, error=err))
        print(f"{name}: {rows[-1]['status']} {('opset ' + str(opset)) if f else err}", flush=True)
    with open(OUT / "export_manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
