#!/bin/bash
# TensorRT FP16 speed of the compared detectors and of YOLO11n at 640/704/768 px.
# Usage (Jetson, MAXN): nohup bash jetson/benchmark_compare.sh > compare_run.log 2>&1 &

set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
TRTEXEC="/usr/src/tensorrt/bin/trtexec"
ONNX_DIR="$REPO/deploy/onnx"
OUT_DIR="$REPO/results/jetson/compare"
LOG_DIR="$OUT_DIR/logs"
SUMMARY="$OUT_DIR/summary.csv"
mkdir -p "$LOG_DIR"

bench() {
    local name=$1 onnx=$2 log="$LOG_DIR/$1_trt.log"
    echo "=== $(date +%H:%M:%S) $name"
    "$TRTEXEC" --onnx="$onnx" --fp16 --workspace=1024 --warmUp=2000 --duration=60 > "$log" 2>&1
    local fps gpu
    fps=$(grep -a "Throughput:" "$log" | tail -n1 | sed -E 's/.*Throughput: ([0-9.]+).*/\1/')
    gpu=$(grep -a "GPU Compute Time: min" "$log" | tail -n1 | sed -E 's/.* mean = ([0-9.]+) ms.*/\1/')
    if [ -n "$fps" ]; then
        echo "$name,ok,$fps,$gpu" >> "$SUMMARY"
    else
        echo "$name,failed,," >> "$SUMMARY"
    fi
    tail -n1 "$SUMMARY"
}

echo "model,status,fps,gpu_mean_ms" > "$SUMMARY"
for f in "$ONNX_DIR"/compare/*.onnx; do
    bench "$(basename "$f" .onnx)" "$f"
done
for S in 640 704 768; do
    [ -f "$ONNX_DIR/best_$S.onnx" ] && bench "yolo11n_$S" "$ONNX_DIR/best_$S.onnx"
done
