# Jetson Nano

| | |
|---|---|
| Board | Jetson Nano 4 GB developer kit, `nvpmodel -m 0` (MAXN, 10 W) |
| OS | L4T R32.7.6 (JetPack 4.6.6) |
| CUDA / cuDNN / TensorRT | 10.2.460 / 8.2.1 / 8.2.1 (`/usr/src/tensorrt/bin/trtexec`) |
| Python (PyTorch benchmark only) | 3.8, PyTorch 1.11.0, Ultralytics 8.3.152 |

The TensorRT benchmarks only use `trtexec`. Engines are built on the device and not stored.

```bash
# training machine
python scripts/export/export_onnx.py
python scripts/export/export_base_models_onnx.py
python scripts/export/export_compare_onnx.py
scp -r deploy/onnx <user>@<jetson>:~/tandan-edge/deploy/

# Jetson, from the repository root
sudo nvpmodel -m 0
nohup bash jetson/benchmark_trt.sh > trt_run.log 2>&1 &
nohup bash jetson/thermal_test.sh > thermal_run.log 2>&1 &
nohup bash jetson/benchmark_base_models.sh > base_run.log 2>&1 &
nohup bash jetson/benchmark_compare.sh > compare_run.log 2>&1 &
python3 -u jetson/bench_pytorch.py
```

| Script | Output |
|---|---|
| `benchmark_trt.sh` | `results/jetson/trt_resolution/` (YOLO11n, 640/704/768 px, FP32/FP16/INT8) |
| `thermal_test.sh` | `results/jetson/thermal_30min/` (`STRESS_DURATION=300 OUT_NAME=thermal_5min` for 5 min) |
| `benchmark_base_models.sh` | `results/jetson/base_models_640/` |
| `benchmark_compare.sh` | `results/jetson/compare/` |
| `bench_pytorch.py` | `results/jetson/pytorch_benchmark.csv` |

Run one benchmark at a time. `results/jetson/base_models_640_june/` is an earlier measurement of the
base detectors with an older script; it agrees with `base_models_640/` within 1.5 %.
