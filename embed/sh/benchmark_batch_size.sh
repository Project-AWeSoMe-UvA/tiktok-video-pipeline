#!/bin/bash
#
# benchmark_batch_size.sh — Time the embedding stage at several batch sizes.
#
#   cd embed
#   sbatch sh/benchmark_batch_size.sh
#   BATCH_SIZES="64 128" N_VIDEOS=1024 sbatch sh/benchmark_batch_size.sh
#
# Each batch size embeds the same N videos from TEST_ZIP (see ../config.sh).
# Pick the fastest batch size that didn't run out of memory.
#

#SBATCH --job-name=embed_bench
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=180G
#SBATCH --time=03:00:00
#SBATCH --output=logs/embed_bench_%j.out
#SBATCH --error=logs/embed_bench_%j.err
#SBATCH --constraint=scratch-node

set -euo pipefail

STAGE_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f "${STAGE_DIR}/embed_video_hpc.py" ]; then
    echo "ERROR: submit this script from the embed/ folder." >&2
    exit 1
fi
# shellcheck source=../../config.sh
source "${STAGE_DIR}/../config.sh"
check_config
cd "$STAGE_DIR"

source .venv/bin/activate
setup_job_scratch

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

CONFIG_FILE="${CONFIG_FILE:-configs/embed_config.json}"
BATCH_SIZES="${BATCH_SIZES:-32 64 128 256 512}"
N_VIDEOS="${N_VIDEOS:-512}"
ZIP=$(test_zip)
OUTPUT_DIR="${EMBEDDINGS_DIR}/bench"
mkdir -p "$OUTPUT_DIR"

echo "=== Embedding batch size benchmark ==="
echo "Node:   $SLURMD_NODENAME"
echo "GPU:    $CUDA_VISIBLE_DEVICES"
echo "Config: $CONFIG_FILE"
echo "Zip:    $ZIP"
echo "Videos per run: $N_VIDEOS"
echo "Start:  $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

for BS in $BATCH_SIZES; do
    OUTPUT="${OUTPUT_DIR}/embed_bs${BS}.npz"
    rm -f "$OUTPUT"

    echo "--- Batch size: $BS ---"
    START=$SECONDS

    # Keep going if one batch size runs out of memory
    python embed_video_hpc.py \
        --config "$CONFIG_FILE" \
        --zip-path "$ZIP" \
        --output "$OUTPUT" \
        --max-videos "$N_VIDEOS" \
        --batch-size "$BS" \
        || echo "  batch_size=$BS failed (see the .err log)"

    ELAPSED=$((SECONDS - START))
    RECORDS=$(python -c "import sys, numpy as np; print(len(np.load(sys.argv[1])['video_ids']))" "$OUTPUT" 2>/dev/null || echo 0)

    if [ "$ELAPSED" -gt 0 ] && [ "$RECORDS" -gt 0 ]; then
        RATE=$(python -c "print(f'{${RECORDS} / ${ELAPSED}:.2f}')")
        echo "  -> batch_size=$BS: ${RECORDS} videos in ${ELAPSED}s = ${RATE} videos/s"
    else
        echo "  -> batch_size=$BS: ${RECORDS} videos in ${ELAPSED}s"
    fi
    echo ""
done

echo "=== Done at $(date '+%Y-%m-%d %H:%M:%S') ==="
