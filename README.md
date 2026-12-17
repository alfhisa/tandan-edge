# tandan-edge

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23913150.svg)](https://doi.org/10.5281/zenodo.23913150)

Training and deployment of lightweight oil palm condition detectors on a Jetson Nano.

![Overview](docs/graphical_abstract.png)

The detectors find five oil palm conditions (dead, healthy, mismanaged, smallish, yellowish) in UAV
image tiles from MOPAD Site 2. YOLO11n is trained at 768 px and run at 704 px, the largest input that
still reaches 15 FPS as a TensorRT FP16 engine on the Jetson Nano 4 GB.

| YOLO11n (MOPAD Site 2 val, 3 seeds) | mAP50-95 | Jetson Nano, TensorRT FP16 |
|---|---|---|
| train 640, run 640 | 0.9619 ± 0.0023 | 20.2 FPS |
| train 704, run 704 | 0.9648 ± 0.0003 | 17.0 FPS |
| train 768, run 768 | 0.9715 ± 0.0010 | 14.5 FPS |
| **train 768, run 704** | **0.9708 ± 0.0014** (FP32), 0.9685 ± 0.0029 (FP16) | **17.0 FPS**, stable for 30 min |

## Layout

```
tandan_paths.py      paths used by all scripts (TANDAN_DATA, TANDAN_RUNS)
data/                dataset template
model_configs/       YOLO11n and the modified architectures
custom_modules/      layers and losses of the modified models
scripts/data/        MOPAD COCO -> YOLO conversion
scripts/train/       training
scripts/eval/        evaluation
scripts/export/      ONNX export
scripts/report/      tables and figures from results/
jetson/              TensorRT, PyTorch and thermal benchmarks
results/             evaluation results, run records and Jetson logs
weights/             final model (.pt and 704 px .onnx)
```

## Setup

| | Training / evaluation | Jetson Nano 4 GB |
|---|---|---|
| Hardware | NVIDIA Quadro RTX 6000 24 GB | MAXN (10 W) |
| Software | Python 3.8.10, PyTorch 2.0.1+cu117, Ultralytics 8.4.48 | JetPack 4.6.6, CUDA 10.2, TensorRT 8.2.1, Ultralytics 8.3.152 |

```bash
git clone https://github.com/alfhisa/tandan-edge.git
cd tandan-edge
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117
pip install -r requirements.txt
```

Commands below run from the repository root.

## Data

Download MOPAD Site 2 from <https://github.com/rs-dl/MOPAD> and convert it:

```bash
python scripts/data/coco_to_yolo.py --src /path/to/MOPAD_site2 --out datasets/mopad_site2
```

This gives 1,803 training and 500 validation tiles (1024 × 1024 px). Class ids: 0 dead, 1 healthy,
2 mismanaged, 3 smallish, 4 yellowish. Set `TANDAN_DATA` to use another location.

## Inference

```python
from ultralytics import YOLO
model = YOLO("weights/tandan-edge_yolo11n_train768.pt")
model.predict("tile.jpg", imgsz=704, conf=0.25, save=True)
```

## Training

All runs: 150 epochs, patience 50, batch 16, optimizer `auto`, AMP, COCO-pretrained weights, seeds
42, 123 and 456. Runs are written to `runs/<name>/`.

```bash
# base detectors (YOLOv8n, YOLO11n, YOLO12n, YOLO26n at 640 px)
python scripts/train/train_base_models.py

# modifications
python scripts/train/train_spd.py --exp A1
python scripts/train/train_vfl.py
python scripts/train/train_rep.py
python scripts/train/train_cb_focal.py
python scripts/train/train_repc3k2.py
python scripts/train/train_tandan.py --config model_configs/tandan-r1-scshead.yaml --name R1_scshead
python scripts/train/train_tandan.py --config model_configs/tandan-r2-simam.yaml   --name R2_simam
python scripts/train/train_tandan.py --config model_configs/tandan-r3-bifpn.yaml   --name R3_bifpn
python scripts/train/train_tandan.py --config model_configs/yolo11n-base.yaml --name R6_adamw768 --imgsz 768 --optimizer AdamW --lr0 0.001

# training resolution
python scripts/train/train_tandan.py --config model_configs/yolo11n-base.yaml --name R5_res704 --imgsz 704 --seeds 42 123 456
python scripts/train/train_tandan.py --config model_configs/yolo11n-base.yaml --name R4_res768 --imgsz 768 --seeds 42 123 456

# other detectors (YOLOv9t, YOLOv10n, YOLOv8m, RT-DETR-l, YOLOv8n at 704 and 768 px)
python scripts/train/train_compare.py
```

`R4_res768_seed42` is the final model. `train_cb_focal.py` uses dead = 231 as in the recorded runs
(the verified count is 234).

## Evaluation

All accuracy values come from these scripts, not from the training logs. Every run is evaluated
with its `best.pt`, batch 16, conf 0.001, IoU 0.7.

```bash
python scripts/eval/reeval_all.py          # every run, FP32 -> results/reeval/
python scripts/eval/train_infer_matrix.py  # training x inference resolution, FP32 and FP16
python scripts/eval/eval_compare.py        # other detectors -> results/compare/
```

The scripts lift the NMS time limit of Ultralytics (`scripts/eval/nms_fix.py`). Without it,
Ultralytics can stop NMS on a slow batch and drop the detections of the remaining images, which
lowers mAP at random.

## Jetson Nano

```bash
python scripts/export/export_onnx.py           # deploy/onnx/best_{640,704,768}.onnx
python scripts/export/export_compare_onnx.py   # deploy/onnx/compare/*.onnx
```

Then on the Jetson see [`jetson/README.md`](jetson/README.md).

## Tables and figures

```bash
python scripts/report/make_tables.py           # results/tables/
python scripts/report/make_figures.py          # results/figures/
python scripts/report/fig_dataset_samples.py
```

The dataset table and figures need the dataset; the confusion matrix and qualitative figures also
need the final weights. Everything else reads only `results/`.

## Results

| | File |
|---|---|
| accuracy of every run | `results/reeval/reeval_runs.csv`, `reeval_summary.csv`, `cm/` |
| training x inference resolution | `results/reeval/train_infer_runs.csv`, `train_infer_summary.csv` |
| other detectors | `results/compare/eval_runs.csv`, `eval_summary.csv`, `cm/` |
| run arguments and training logs | `results/runs/<run>/args.yaml`, `results.csv` |
| Jetson speed, YOLO11n | `results/jetson/trt_resolution/`, `results/jetson/pytorch_benchmark.csv` |
| Jetson speed, base detectors | `results/jetson/base_models_640/` |
| Jetson speed, other detectors | `results/jetson/compare/summary.csv`, `logs/` |
| thermal tests | `results/jetson/thermal_30min/`, `thermal_5min/` |

Confusion matrices are stored as `matrix[pred, gt]` with background as the last index.
`reeval_runs.csv` also has a few rows that are not used: early single-seed runs (`exp01`–`exp04`),
a duplicate YOLO11n group (`T0_baseline`) and a sparsity run whose penalty was never applied
(`T4a_sparsity`).

The end-to-end export of YOLOv10n does not build with TensorRT 8.2 (unsupported `Mod` node, as for
YOLO26n), so it is also exported without its end-to-end head (`yolov10n_640_noe2e`). RT-DETR-l does
not build with TensorRT 8.2 at all.

## Changes

**1.0.1**
- NMS time limit lifted during evaluation; `results/reeval/` re-evaluated. Four groups changed
  (`yolov8n`, `T1_lossmod`, `E1`, `R6_adamw768`); all other values are unchanged.
- Added YOLOv9t, YOLOv10n, YOLOv8m, RT-DETR-l and YOLOv8n at 704/768 px, with Jetson benchmarks.
- Code cleanup; report scripts moved to `scripts/report/`.

**1.0.0** — first release.

## Citation

See [`CITATION.cff`](CITATION.cff). Dataset:

> Zheng, J., Fu, H., Li, W., Wu, W., Yu, L., Yuan, S., ... & Kanniah, K. D. (2021). Growing status
> observation for oil palm trees using Unmanned Aerial Vehicle (UAV) images. *ISPRS Journal of
> Photogrammetry and Remote Sensing*, 173, 95–121.

## License

[AGPL-3.0](LICENSE). The MOPAD dataset has its own terms.
