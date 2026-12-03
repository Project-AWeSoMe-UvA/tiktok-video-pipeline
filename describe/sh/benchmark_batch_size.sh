#!/bin/bash
#
# benchmark_batch_size.sh — Time the description stage at several batch sizes.
#
#   cd describe
#   sbatch sh/benchmark_batch_size.sh
#   BATCH_SIZES="32 64 128" N_VIDEOS=512 sbatch sh/benchmark_batch_size.sh
#
# Each batch size describes the same N videos from TEST_ZIP (see ../config.sh).
# The script prints vid/s per batch; in our runs throughput levelled off at 256.
#

#SBATCH --job-name=videsc_bench
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=logs/videsc_bench_%j.out
#SBATCH --error=logs/videsc_bench_%j.err
#SBATCH --constraint=scratch-node

set -euo pipefail

STAGE_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f "${STAGE_DIR}/describe_video_hpc.py" ]; then
    echo "ERROR: submit this script from the describe/ folder." >&2
    exit 1
fi
# shellcheck source=../../config.sh
source "${STAGE_DIR}/../config.sh"
check_config
cd "$STAGE_DIR"

source .venv/bin/activate
setup_job_scratch

CONFIG_FILE="${CONFIG_FILE:-configs/hpc_v2.json}"
BATCH_SIZES="${BATCH_SIZES:-128 256 512}"
N_VIDEOS="${N_VIDEOS:-1024}"
ZIP=$(test_zip)
OUTPUT_DIR="${DESCRIPTIONS_DIR}/bench"
mkdir -p "$OUTPUT_DIR"

echo "=== Description batch size benchmark ==="
echo "Node:   $SLURMD_NODENAME"
echo "GPU:    $CUDA_VISIBLE_DEVICES"
echo "Config: $CONFIG_FILE"
echo "Zip:    $ZIP"
echo "Videos per run: $N_VIDEOS"
echo "Start:  $(date '+%H:%M:%S')"

TOTAL_START=$SECONDS

for BS in $BATCH_SIZES; do
    OUTPUT="${OUTPUT_DIR}/batch_size_${BS}.jsonl"
    # Remove the previous run so resumability doesn't skip videos
    rm -f "$OUTPUT"

    echo "========================================"
    echo "Benchmarking batch_size=$BS"
    echo "========================================"

    BS_START=$SECONDS

    python describe_video_hpc.py \
        --config "$CONFIG_FILE" \
        --zip-path "$ZIP" \
        --output "$OUTPUT" \
        --batch-size "$BS" \
        --max-videos "$N_VIDEOS"

    echo "Batch size $BS took $((SECONDS - BS_START)) seconds"
    echo ""
done

echo "=== SUMMARY ==="
echo "Total wall time: $((SECONDS - TOTAL_START))s"
for BS in $BATCH_SIZES; do
    FILE="${OUTPUT_DIR}/batch_size_${BS}.jsonl"
    COUNT=$(wc -l < "$FILE" 2>/dev/null || echo 0)
    echo "batch_size=$BS: $COUNT records in $FILE"
done
