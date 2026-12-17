# Tables

## environment — Hardware and software environment

| Stage | Component | Specification |
|---|---|---|
| Training / evaluation | GPU | NVIDIA Quadro RTX 6000 (24 GB) |
| Training / evaluation | Driver / CUDA | 450.248 / CUDA 11.7 runtime (PyTorch wheel) |
| Training / evaluation | Python | 3.8.10 |
| Training / evaluation | PyTorch / torchvision | 2.0.1+cu117 / 0.15.2 |
| Training / evaluation | Ultralytics | 8.4.48 |
| Edge device | Board | NVIDIA Jetson Nano Developer Kit 4 GB (Maxwell GPU, 128 CUDA cores) |
| Edge device | OS / JetPack | L4T R32.7.6 / JetPack 4.6.6 |
| Edge device | CUDA / cuDNN | 10.2.460 / 8.2.1 |
| Edge device | TensorRT | 8.2.1 (trtexec) |
| Edge device | PyTorch / Ultralytics | 1.11.0 / 8.3.152 (Python 3.8) |
| Edge device | Power mode | nvpmodel 0 (MAXN, 10 W); jetson_clocks not enabled |

## dataset — MOPAD Site 2 dataset statistics

| Class | Train instances | Val instances | Total | Share of train | Box side px (mean ± SD) |
|---|---|---|---|---|---|
| Dead | 234 | 61 | 295 | 0.20% | 82.1 ± 10.3 |
| Healthy | 89,958 | 24,884 | 114,842 | 75.76% | 103.8 ± 11.8 |
| Mismanaged | 431 | 95 | 526 | 0.36% | 58.5 ± 22.7 |
| Smallish | 26,644 | 7,395 | 34,039 | 22.44% | 54.9 ± 15.5 |
| Yellowish | 1,473 | 411 | 1,884 | 1.24% | 86.0 ± 20.2 |
| Total | 118,740 | 32,846 | 151,586 | 100% |  |

_Images: 1803 train / 500 val; image size(s): 1024x1024. Imbalance (largest/smallest class, train) = 384:1. Box side = mean of width and height in pixels._

## settings — Training, evaluation, export and benchmark settings

| Stage | Setting | Value |
|---|---|---|
| Training | Epochs | 150 |
| Training | Early-stopping patience | 50 |
| Training | Batch size | 16 |
| Training | Training resolution (final model) | 768 |
| Training | Training resolutions studied | 640, 704, 768 |
| Training | Optimizer | auto |
| Training | Initial learning rate | 0.01 |
| Training | Final LR factor | 0.01 |
| Training | Momentum | 0.937 |
| Training | Weight decay | 0.0005 |
| Training | Warm-up epochs | 3.0 |
| Training | Cosine LR | false |
| Training | Mosaic probability | 1.0 |
| Training | Close mosaic (last epochs) | 10 |
| Training | Mixup | 0.0 |
| Training | HSV hue | 0.015 |
| Training | HSV saturation | 0.7 |
| Training | HSV value | 0.4 |
| Training | Rotation (deg) | 0.0 |
| Training | Translate | 0.1 |
| Training | Scale | 0.5 |
| Training | Horizontal flip | 0.5 |
| Training | Vertical flip | 0.0 |
| Training | Mixed precision (AMP) | true |
| Training | Pretrained weights | yolo11n.pt (COCO-pretrained, Ultralytics) |
| Training | Seeds | 42, 123, 456 |
| Evaluation | Weights | best.pt (highest validation fitness) |
| Evaluation | Batch / conf / IoU (NMS) | 16 / 0.001 / 0.7 |
| Evaluation | Confusion matrix thresholds | conf 0.25, IoU 0.45 |
| Evaluation | Precision | FP32 and FP16 (PyTorch half) |
| Export | ONNX | opset 12, simplified, static batch 1, input 1×3×S×S |
| Export | TensorRT build | trtexec --fp16 (also FP32, INT8 without calibration), workspace 2048 MB |
| Benchmark | trtexec timing | avgRuns 100, percentile 95; sustained test --duration 1800 s |
| Benchmark | Thermal logging | tegrastats, 1 s interval |

_Training values read from results/runs/R4_res768_seed42/args.yaml (identical for all runs except imgsz/seed)._

## base_models — Base-model screening at 640 px (3 seeds each)

| Model | mAP50-95 | p vs YOLO11n | mAP50 | AP50-95 mismanaged | Background FP | Params (M) | GFLOPs | Jetson FPS (TRT FP16) | TensorRT 8.2 build | ≥ 15 FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLOv8n | 0.9546 ± 0.0048 | 0.104 | 0.9945 | 0.8866 | 513 | 3.007 | 8.09 | 21.7 | yes | yes |
| YOLO11n | 0.9619 ± 0.0023 |  | 0.9942 | 0.9035 | 519 | 2.583 | 6.32 | 20.0 | yes | yes |
| YOLO12n | 0.9696 ± 0.0026 | 0.019 | 0.9947 | 0.9180 | 432 | 2.558 | 6.32 | 9.9 | yes | no |
| YOLO26n | 0.9394 ± 0.0074 | 0.026 | 0.9905 | 0.8487 | 701 | 2.376 | 5.19 | — | no (Mod op) | no |

_Accuracy: unified re-evaluation (Ultralytics 8.4.48, val Site 2). p: Welch t-test over seeds. Jetson FPS: trtexec FP16, 640 px, 27 Oct 2026 (June measurements within 1.5%)._

## modifications — Screening of architecture, loss and optimiser changes

| Change | Component | Base | Seeds | mAP50-95 | Δ vs base | p (Welch) | AP50-95 mismanaged | Background FP | GFLOPs | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| SPD-Conv downsampling | Backbone | YOLO12n | 3 | 0.9693 ± 0.0049 | -0.0003 | 0.916 | 0.9215 | 451 | 9.86 | Not adopted: no significant difference, +56% GFLOPs |
| Varifocal Loss | Loss | YOLO12n | 3 | 0.9738 ± 0.0020 | +0.0042 | 0.100 | 0.9314 | 1531 | 6.32 | Not adopted: no significant difference, background FP ×3.5 |
| A2C2f → A2C2fRep (attention removed) | Backbone | YOLO12n | 3 | 0.9592 ± 0.0027 | -0.0104 | 0.009 | 0.8924 | 539 | 6.79 | Not adopted: significant loss |
| Class-balanced focal loss | Loss | YOLO11n | 3 | 0.9597 ± 0.0021 | -0.0022 | 0.282 | 0.8887 | 1979 | 6.32 | Not adopted: no significant difference, background FP ×3.8 |
| RepC3k2 (re-parameterisation) | Backbone | YOLO11n | 1 | 0.9595 | -0.0024 |  | 0.8869 | 384 | 6.32 | Not adopted: accuracy loss (single seed) |
| SCS-Head | Head | YOLO11n | 1 | 0.9258 | -0.0361 |  | 0.8018 | 643 | 6.03 | Not adopted: accuracy loss (single seed) |
| SimAM attention | Backbone | YOLO11n | 1 | 0.9501 | -0.0118 |  | 0.8559 | 664 | 6.32 | Not adopted: accuracy loss (single seed) |
| BiFPN weighted fusion | Neck | YOLO11n | 1 | 0.9596 | -0.0023 |  | 0.8768 | 403 | 6.32 | Not adopted: within seed noise (single seed) |
| AdamW (lr0 0.001) instead of auto | Optimiser | YOLO11n @768 | 1 | 0.9650 | -0.0065 |  | 0.9054 | 489 | 9.1 | Not adopted: accuracy loss (single seed) |

_Base references (3 seeds, 640 px): YOLO11n 0.9619 ± 0.0023, YOLO12n 0.9696 ± 0.0026; R6 compared with YOLO11n trained at 768 px. p not available for single-seed runs._

## resolution — YOLO11n training × inference resolution (3 seeds each)

| Train px | Infer px | Note | mAP50-95 FP32 | mAP50-95 FP16 | Δ FP16 | AP50-95 mismanaged (FP32) | Jetson FPS (TRT FP16) | ≥ 15 FPS | p vs deployed (FP32) |
|---|---|---|---|---|---|---|---|---|---|
| 640 | 640 | train = infer | 0.9619 ± 0.0023 | 0.9592 ± 0.0003 | -0.0027 | 0.9035 | 20.2 | yes | 0.008 |
| 640 | 704 |  | 0.9575 ± 0.0016 | 0.9534 ± 0.0012 | -0.0041 | 0.8910 | 17.0 | yes | < 0.001 |
| 640 | 768 |  | 0.9522 ± 0.0064 | 0.9480 ± 0.0068 | -0.0042 | 0.8692 | 14.5 | no | 0.032 |
| 704 | 640 |  | 0.9646 ± 0.0020 | 0.9612 ± 0.0029 | -0.0034 | 0.9078 | 20.2 | yes | 0.015 |
| 704 | 704 | train = infer | 0.9648 ± 0.0003 | 0.9629 ± 0.0014 | -0.0018 | 0.9089 | 17.0 | yes | 0.014 |
| 704 | 768 |  | 0.9635 ± 0.0011 | 0.9601 ± 0.0023 | -0.0034 | 0.8998 | 14.5 | no | 0.002 |
| 768 | 640 |  | 0.9659 ± 0.0020 | 0.9632 ± 0.0011 | -0.0027 | 0.9059 | 20.2 | yes | 0.033 |
| 768 | 704 | deployed | 0.9708 ± 0.0014 | 0.9685 ± 0.0029 | -0.0023 | 0.9218 | 17.0 | yes |  |
| 768 | 768 | train = infer | 0.9715 ± 0.0010 | 0.9694 ± 0.0004 | -0.0022 | 0.9263 | 14.5 | no | 0.483 |

_FP16 accuracy measured with PyTorch half precision on the server. p: Welch t-test against train 768 / infer 704._

## jetson_speed — Inference speed on Jetson Nano 4 GB (YOLO11n, batch 1)

| Resolution | Runtime | Precision | Throughput (FPS) | GPU latency (ms) | End-to-end FPS | Engine (MB) | Build time (s) | Speed-up vs PyTorch FP32 |
|---|---|---|---|---|---|---|---|---|
| 640 | PyTorch | FP32 | 6.16 | 162.3 | 4.72 | — | — | 1.0× |
| 640 | PyTorch | FP16 | 5.71 | 175.1 | 4.47 | — | — | 0.9× |
| 640 | TensorRT | FP32 | 15.52 | 63.9 | — | 17 | 413 | 2.5× |
| 640 | TensorRT | FP16 | 20.18 | 49.0 | — | 10 | 830 | 3.3× |
| 640 | TensorRT | INT8* | 15.53 | 63.9 | — | 18 | 682 | 2.5× |
| 704 | PyTorch | FP32 | 5.10 | 196.1 | 4.04 | — | — | 1.0× |
| 704 | PyTorch | FP16 | 4.85 | 206.0 | 3.90 | — | — | 1.0× |
| 704 | TensorRT | FP32 | 13.14 | 75.4 | — | 19 | 434 | 2.6× |
| 704 | TensorRT | FP16 | 17.02 | 58.1 | — | 11 | 879 | 3.3× |
| 704 | TensorRT | INT8* | 13.17 | 75.3 | — | 20 | 748 | 2.6× |
| 768 | PyTorch | FP32 | 4.24 | 235.7 | 3.44 | — | — | 1.0× |
| 768 | PyTorch | FP16 | 4.10 | 244.1 | 3.39 | — | — | 1.0× |
| 768 | TensorRT | FP32 | 11.21 | 88.4 | — | 20 | 412 | 2.6× |
| 768 | TensorRT | FP16 | 14.52 | 68.1 | — | 12 | 846 | 3.4× |
| 768 | TensorRT | INT8* | 11.21 | 88.5 | — | 20 | 654 | 2.6× |

_PyTorch: fused model forward pass (model only) and YOLO.predict on a val image (end-to-end, incl. pre/post-processing). TensorRT: trtexec throughput and mean GPU compute time. *INT8 without calibration; no INT8 acceleration on Maxwell._

## thermal — Sustained inference on Jetson Nano (TensorRT FP16, 704 px)

| Test | Samples (1 s) | Idle GPU °C | GPU start → end °C | GPU mean °C | GPU max °C | CPU mean °C | CPU max °C | GPU util. mean % | Util. 1st / 2nd half % | Throughput (FPS) |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 min | 316 | 23.1 | 21.5 → 30.5 | 31.2 | 35.0 | 31.5 | 36.5 | 94 | 89 / 98 | 17.0025 |
| 30 min | 1813 | 26.9 | 28.0 → 34.5 | 34.9 | 36.0 | 35.9 | 39.0 | 98 | 97 / 99 | 16.9963 |

_Board power not measurable with tegrastats on the Jetson Nano developer kit (no on-board power sensor)._
