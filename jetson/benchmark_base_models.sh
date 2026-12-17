#!/bin/bash
# TensorRT FP16 speed of the four base detectors at 640 px.
# Usage (Jetson, MAXN): nohup bash jetson/benchmark_base_models.sh > base_models_run.log 2>&1 &

set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
TRTEXEC="/usr/src/tensorrt/bin/trtexec"
ONNX_DIR="$REPO/deploy/onnx"
ENGINE_DIR="$REPO/deploy/engines"
OUT_DIR="$REPO/results/jetson/base_models_640"
mkdir -p "$ENGINE_DIR" "$OUT_DIR"

for M in yolo11n yolo12n yolov8n yolo26n; do
    ONNX="$ONNX_DIR/${M}_640.onnx"
    if [ ! -f "$ONNX" ]; then
        echo "[SKIP] $ONNX not found"
        continue
    fi
    "$TRTEXEC" --onnx="$ONNX" --fp16 --workspace=1024 \
        --saveEngine="$ENGINE_DIR/${M}_640_fp16.engine" \
        --warmUp=2000 --duration=60 > "$OUT_DIR/${M}_trt.log" 2>&1
    QPS=$(grep -oP 'Throughput:\s*\K[0-9.]+' "$OUT_DIR/${M}_trt.log" | tail -1)
    echo "$M done $(date +%H:%M)  throughput=${QPS:-FAILED} qps" | tee -a "$OUT_DIR/trt_cmp.log"
done
