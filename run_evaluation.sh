#!/bin/bash
set -euo pipefail

# ==============================================================================
# Portable AeroTrack Evaluation Script (x86_64 GPU / Jetson Nano / Jetson Thor)
# Usage:
#   ./run_evaluation.sh uavswarm
#   ./run_evaluation.sh dut
# ==============================================================================

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 {uavswarm|dut} [extra track.py args]" >&2
    exit 2
fi

DATASET_ARG="${1,,}"
shift || true

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
PYTHON_BIN="${PYTHON_BIN:-$SCRIPT_DIR/venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="$(command -v python3 || command -v python)"
fi

DUT_SEED="${DUT_SEED:-42}"
DUT_SEQUENCES="${DUT_SEQUENCES:-20}"
USE_SUDO="${USE_SUDO:-auto}"

if [[ "$USE_SUDO" == "auto" ]]; then
    if command -v tegrastats >/dev/null 2>&1 && [[ "$(id -u)" -ne 0 ]]; then
        SUDO_CMD="sudo"
    else
        SUDO_CMD=""
    fi
elif [[ "$USE_SUDO" == "1" || "$USE_SUDO" == "true" ]]; then
    SUDO_CMD="sudo"
else
    SUDO_CMD=""
fi

case "$DATASET_ARG" in
    uavswarm)
        DATASET_NAME="UAVSwarm (36 test sequences)"
        EXP_FILE="exps/aerotrack_proposed.py"
        ;;
    dut|dut-anti-uav|dut_anti_uav)
        DATASET_NAME="DUT Anti-UAV ($DUT_SEQUENCES sequences)"
        EXP_FILE="exps/dut_anti_uav.py"
        "$PYTHON_BIN" tools/format_dut_dataset.py \
            --seed "$DUT_SEED" \
            --num-sequences "$DUT_SEQUENCES"
        ;;
    *)
        echo "Unknown dataset: $DATASET_ARG" >&2
        echo "Usage: $0 {uavswarm|dut}" >&2
        exit 2
        ;;
esac

echo "========================================================================"
echo "AeroTrack Evaluation on $DATASET_NAME"
echo "Python: $PYTHON_BIN"
echo "========================================================================"

METRICS=("iou" "nwd")

# 1. Original exit-free single-engine baseline (28.24 GFLOPs) if built
if [[ -f "baseline_single_fp16.trt" ]]; then
    for METRIC in "${METRICS[@]}"; do
        echo "--- Running: Original Single-Engine Baseline (28.24 GFLOPs) | $METRIC ---"
        $SUDO_CMD "$PYTHON_BIN" tools/track.py \
            --fp16 --fuse --trt --trt_mode single_baseline -d 1 -b 1 \
            -f "$EXP_FILE" --distance "$METRIC" --monitor_energy "$@"
    done
fi

# 2. Dual-engine exit-disabled (36.04 GFLOPs) & early-exit enabled (AeroTrack)
EARLY_EXITS=("" "--early_exit")
for METRIC in "${METRICS[@]}"; do
    for EE_FLAG in "${EARLY_EXITS[@]}"; do
        MODE_DESC=$([[ -z "$EE_FLAG" ]] && echo "Exit-Disabled (36.04 GFLOPs)" || echo "AeroTrack Early-Exit Enabled")
        echo "--- Running: $MODE_DESC | $METRIC ---"
        $SUDO_CMD "$PYTHON_BIN" tools/track.py \
            --fp16 --fuse --trt --trt_mode dual -d 1 -b 1 \
            -f "$EXP_FILE" --distance "$METRIC" $EE_FLAG --monitor_energy "$@"
    done
done

echo "All evaluations completed!"
