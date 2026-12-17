#!/bin/bash
# Build TensorRT engines (640/704/768 px; FP32, FP16, INT8) and measure their speed.
# Usage (Jetson, MAXN): nohup bash jetson/benchmark_trt.sh > trt_run.log 2>&1 &

set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
TRTEXEC="/usr/src/tensorrt/bin/trtexec"
ONNX_DIR="$REPO/deploy/onnx"
OUT_DIR="$REPO/results/jetson/trt_resolution"
ENGINE_DIR="$REPO/deploy/engines"
LOG_DIR="$OUT_DIR/logs"
SUMMARY_CSV="$OUT_DIR/benchmark_summary.csv"

RESOLUTIONS=(640 704 768)
PRECISIONS=("fp32" "fp16" "int8")
WORKSPACE_MB=2048
AVG_RUNS=100
PERCENTILE=95

mkdir -p "$ENGINE_DIR" "$LOG_DIR"

if [ ! -x "$TRTEXEC" ]; then
    echo "ERROR: trtexec not found at $TRTEXEC"
    exit 1
fi

echo "======================================================================"
echo "  JETSON NANO BENCHMARK — TensorRT ${RESOLUTIONS[*]} x ${PRECISIONS[*]}"
echo "======================================================================"
echo "  ONNX dir    : $ONNX_DIR"
echo "  Output dir  : $OUT_DIR"
echo "  Workspace   : ${WORKSPACE_MB} MB | avgRuns: $AVG_RUNS | percentile: $PERCENTILE"
echo ""

echo "resolution,precision,build_ok,engine_size_mb,build_time_s,throughput_qps,latency_mean_ms,latency_median_ms,latency_p${PERCENTILE}_ms,gpu_compute_mean_ms,gpu_compute_median_ms,gpu_compute_p${PERCENTILE}_ms" > "$SUMMARY_CSV"

for RES in "${RESOLUTIONS[@]}"; do
    ONNX_FILE="$ONNX_DIR/best_${RES}.onnx"

    if [ ! -f "$ONNX_FILE" ]; then
        echo "  [SKIP] ONNX not found: $ONNX_FILE"
        continue
    fi

    for PREC in "${PRECISIONS[@]}"; do
        TAG="r${RES}_${PREC}"
        ENGINE_FILE="$ENGINE_DIR/${TAG}.engine"
        LOG_FILE="$LOG_DIR/${TAG}.log"

        echo ""
        echo "----------------------------------------------------------------------"
        echo "  [$TAG] resolution=${RES}px  precision=${PREC}"
        echo "----------------------------------------------------------------------"

        PREC_FLAG=""
        case "$PREC" in
            fp32) PREC_FLAG="" ;;
            fp16) PREC_FLAG="--fp16" ;;
            int8) PREC_FLAG="--int8" ;;
        esac

        START=$(date +%s)
        $TRTEXEC \
            --onnx="$ONNX_FILE" \
            --saveEngine="$ENGINE_FILE" \
            --workspace=$WORKSPACE_MB \
            --avgRuns=$AVG_RUNS \
            --percentile=$PERCENTILE \
            $PREC_FLAG \
            > "$LOG_FILE" 2>&1
        RC=$?
        END=$(date +%s)
        BUILD_TIME=$((END - START))

        if [ $RC -ne 0 ] || [ ! -f "$ENGINE_FILE" ]; then
            echo "  [FAILED] $TAG -- see $LOG_FILE"
            tail -15 "$LOG_FILE" | sed 's/^/    /'
            echo "$RES,$PREC,FALSE,,,,,,,,,," >> "$SUMMARY_CSV"
            continue
        fi

        ENGINE_SIZE_MB=$(du -m "$ENGINE_FILE" | cut -f1)

        THROUGHPUT=$(grep -oP 'Throughput:\s*\K[0-9.]+' "$LOG_FILE" | tail -1)

        LAT_LINE=$(grep -oP 'GPU Compute Time:\s*\Kmin.*' "$LOG_FILE" | tail -1)
        GPU_MEAN=$(echo "$LAT_LINE" | grep -oP 'mean\s*=\s*\K[0-9.]+')
        GPU_MEDIAN=$(echo "$LAT_LINE" | grep -oP 'median\s*=\s*\K[0-9.]+')
        GPU_PCT=$(echo "$LAT_LINE" | grep -oP "percentile\(${PERCENTILE}%\)\s*=\s*\K[0-9.]+")

        LAT2_LINE=$(grep -oP '^\[I\] Latency:\s*\Kmin.*' "$LOG_FILE" | tail -1)
        LAT_MEAN=$(echo "$LAT2_LINE" | grep -oP 'mean\s*=\s*\K[0-9.]+')
        LAT_MEDIAN=$(echo "$LAT2_LINE" | grep -oP 'median\s*=\s*\K[0-9.]+')
        LAT_PCT=$(echo "$LAT2_LINE" | grep -oP "percentile\(${PERCENTILE}%\)\s*=\s*\K[0-9.]+")

        echo "  [OK] Throughput=${THROUGHPUT} qps | GPU mean=${GPU_MEAN}ms median=${GPU_MEDIAN}ms p${PERCENTILE}=${GPU_PCT}ms"
        echo "       Engine size=${ENGINE_SIZE_MB}MB | Build time=${BUILD_TIME}s"

        echo "$RES,$PREC,TRUE,$ENGINE_SIZE_MB,$BUILD_TIME,$THROUGHPUT,$LAT_MEAN,$LAT_MEDIAN,$LAT_PCT,$GPU_MEAN,$GPU_MEDIAN,$GPU_PCT" >> "$SUMMARY_CSV"
    done
done

echo ""
echo "======================================================================"
echo "  DONE"
echo "======================================================================"
echo "  Summary  : $SUMMARY_CSV"
echo "  Engines  : $ENGINE_DIR/"
echo "  Logs     : $LOG_DIR/"
echo ""
column -s, -t "$SUMMARY_CSV"
