#!/bin/bash
#
# benchmark_batch_size.sh — Time the transcription stage at several batch sizes.
#
#   cd transcribe
#   sbatch sh/benchmark_batch_size.sh
#   BATCH_SIZES="256 512" N_VIDEOS=1024 sbatch sh/benchmark_batch_size.sh
#
# Each batch size transcribes the same N videos from TEST_ZIP (see ../config.sh).
#

#SBATCH --job-name=asr_bench
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=logs/asr_bench_%j.out
#SBATCH --error=logs/asr_bench_%j.err
#SBATCH --constraint=scratch-node

set -euo pipefail

STAGE_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f "${STAGE_DIR}/transcribe_audio_hpc.py" ]; then
    echo "ERROR: submit this script from the transcribe/ folder." >&2
    exit 1
fi
# shellcheck source=../../config.sh
source "${STAGE_DIR}/../config.sh"
check_config
cd "$STAGE_DIR"

load_ffmpeg
source .venv/bin/activate
setup_job_scratch

BATCH_SIZES="${BATCH_SIZES:-512 1024 1536 2048}"
N_VIDEOS="${N_VIDEOS:-2048}"
ZIP=$(test_zip)
OUTPUT_DIR="${TRANSCRIPTS_DIR}/bench"
mkdir -p "$OUTPUT_DIR"

echo "=== Transcription batch size benchmark ==="
echo "Node:   $SLURMD_NODENAME"
echo "GPU:    $CUDA_VISIBLE_DEVICES"
echo "Zip:    $ZIP"
echo "Videos in zip: $(python -c "import sys, zipfile; print(sum(n.lower().endswith('.mp4') for n in zipfile.ZipFile(sys.argv[1]).namelist()))" "$ZIP")"
echo "Videos per run: $N_VIDEOS"
echo "Start:  $(date '+%H:%M:%S')"
echo ""

TOTAL_START=$SECONDS

for BS in $BATCH_SIZES; do
    OUTPUT="${OUTPUT_DIR}/batch_size_${BS}.jsonl"
    # Remove the previous run so resumability doesn't skip videos
    rm -f "$OUTPUT"

    echo "========================================"
    echo "Benchmarking batch_size=$BS"
    echo "========================================"

    BS_START=$SECONDS

    python transcribe_audio_hpc.py \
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
