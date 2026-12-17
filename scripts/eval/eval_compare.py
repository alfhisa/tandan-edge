#!/usr/bin/env python3
"""Evaluate the compared detectors (FP32 and FP16) with the same protocol as reeval_all.py."""

import csv
import math
import os
import sys

import numpy as np
from scipy import stats

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)
import tandan_paths
from nms_fix import patch_nms

patch_nms()

from ultralytics import RTDETR, YOLO

DATA = str(tandan_paths.DATASET_YAML)
RUNS = str(tandan_paths.RUNS_DIR)
OUT = os.path.join(str(tandan_paths.RESULTS_DIR), "compare")
SEEDS = [42, 123, 456]
CLASSES = ["dead", "healthy", "mismanaged", "smallish", "yellowish"]

CONFIGS = {
    "yolo11n_640": ("yolo11n_seed{s}", 640, [640, 704, 768]),
    "yolo11n_704": ("R5_res704_seed{s}", 704, [640, 704, 768]),
    "yolo11n_768": ("R4_res768_seed{s}", 768, [640, 704, 768]),
    "yolov8n_640": ("yolov8n_seed{s}", 640, [640, 704, 768]),
    "yolov8n_704": ("yolov8n_704_seed{s}", 704, [640, 704, 768]),
    "yolov8n_768": ("yolov8n_768_seed{s}", 768, [640, 704, 768]),
    "yolo12n_640": ("yolo12n_seed{s}", 640, [640]),
    "yolo26n_640": ("yolo26n_seed{s}", 640, [640]),
    "yolov9t_640": ("yolov9t_640_seed{s}", 640, [640]),
    "yolov10n_640": ("yolov10n_640_seed{s}", 640, [640]),
    "yolov8m_640": ("yolov8m_640_seed{s}", 640, [640]),
    "rtdetr-l_640": ("rtdetr-l_640_seed{s}", 640, [640]),
}
REFERENCE = ("yolo11n_768", 768, 704, "fp32")

FIELDS = ["config", "seed", "train_imgsz", "infer_imgsz", "precision", "P", "R", "mAP50", "mAP50_95",
          *[f"AP50_95_{c}" for c in CLASSES], "bg_fp", "missed", "params_M", "gflops_640", "gflops_640_fused"]


def load(path):
    return RTDETR(path) if "rtdetr" in path else YOLO(path)


def profile(path):
    from ultralytics.utils.torch_utils import get_flops, get_num_params
    m = load(path)
    n_params, flops = get_num_params(m.model), get_flops(m.model, imgsz=640)
    m = load(path)
    m.fuse()
    return n_params / 1e6, flops, get_flops(m.model, imgsz=640)


def evaluate():
    os.makedirs(os.path.join(OUT, "cm"), exist_ok=True)
    runs_csv = os.path.join(OUT, "eval_runs.csv")
    done = set()
    if os.path.isfile(runs_csv):
        with open(runs_csv) as f:
            done = {(r["config"], r["seed"], r["infer_imgsz"], r["precision"]) for r in csv.DictReader(f)}
    new_file = not os.path.isfile(runs_csv)
    with open(runs_csv, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for cfg, (pattern, train_size, infer_sizes) in CONFIGS.items():
            for s in SEEDS:
                path = os.path.join(RUNS, pattern.format(s=s), "weights", "best.pt")
                if not os.path.isfile(path):
                    print(f"[missing] {path}", flush=True)
                    continue
                prof = None
                for size in infer_sizes:
                    for prec in ("fp32", "fp16"):
                        if (cfg, str(s), str(size), prec) in done:
                            continue
                        prof = prof or profile(path)
                        print(f"[val] {cfg} seed{s} {size} {prec}", flush=True)
                        r = load(path).val(data=DATA, split="val", imgsz=size, batch=16, conf=0.001, iou=0.7,
                                           half=prec == "fp16", device=0, plots=True, verbose=False,
                                           project=os.path.join(RUNS, "val_compare"),
                                           name=f"{cfg}_s{s}_{size}_{prec}", exist_ok=True)
                        nc = len(CLASSES)
                        cm = r.confusion_matrix.matrix
                        np.save(os.path.join(OUT, "cm", f"{cfg}_s{s}_{size}_{prec}.npy"), cm)
                        row = dict(config=cfg, seed=s, train_imgsz=train_size, infer_imgsz=size, precision=prec,
                                   P=r.box.mp, R=r.box.mr, mAP50=r.box.map50, mAP50_95=r.box.map,
                                   bg_fp=int(cm[:nc, nc].sum()), missed=int(cm[nc, :nc].sum()),
                                   params_M=prof[0], gflops_640=prof[1], gflops_640_fused=prof[2])
                        for i, c in enumerate(CLASSES):
                            row[f"AP50_95_{c}"] = r.box.maps[i]
                        w.writerow(row)
                        fh.flush()
    return runs_csv


def summarize(runs_csv):
    with open(runs_csv) as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        k = (r["config"], int(r["train_imgsz"]), int(r["infer_imgsz"]), r["precision"])
        groups.setdefault(k, []).append(r)
    ref = [float(x["mAP50_95"]) for x in groups.get(REFERENCE, [])]
    out = []
    for k, rs in sorted(groups.items()):
        v = [float(x["mAP50_95"]) for x in rs]
        p = ""
        if len(v) > 1 and len(ref) > 1 and k[0] != REFERENCE[0]:
            p = stats.ttest_ind(v, ref, equal_var=False).pvalue
        out.append(dict(config=k[0], train_imgsz=k[1], infer_imgsz=k[2], precision=k[3], n=len(v),
                        mAP50=np.mean([float(x["mAP50"]) for x in rs]),
                        mAP50_95_mean=np.mean(v), mAP50_95_sd=np.std(v, ddof=1) if len(v) > 1 else math.nan,
                        AP_mismanaged_mean=np.mean([float(x["AP50_95_mismanaged"]) for x in rs]),
                        bg_fp_mean=np.mean([int(x["bg_fp"]) for x in rs]),
                        params_M=float(rs[0]["params_M"]), gflops_640=float(rs[0]["gflops_640"]),
                        gflops_640_fused=float(rs[0]["gflops_640_fused"]), p_vs_proposed=p))
    with open(os.path.join(OUT, "eval_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for o in out:
        print(f"{o['config']:14s} {o['train_imgsz']}->{o['infer_imgsz']} {o['precision']}  "
              f"{o['mAP50_95_mean']:.4f} ± {o['mAP50_95_sd']:.4f}  mismanaged {o['AP_mismanaged_mean']:.4f}  "
              f"bgFP {o['bg_fp_mean']:.0f}  p={o['p_vs_proposed']}")


if __name__ == "__main__":
    summarize(evaluate())
