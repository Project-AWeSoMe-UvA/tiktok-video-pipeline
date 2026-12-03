#!/bin/bash
#
# test_transcribe.sh — Smoke test: transcribe the first N videos of one archive.
#
#   cd transcribe
#   sbatch sh/test_transcribe.sh                 # N = 256
#   N_VIDEOS=0 sbatch sh/test_transcribe.sh      # whole archive
#
# Uses TEST_ZIP from ../config.sh (or the first archive in ZIP_LIST).
#

#SBATCH --job-name=asr_test
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=180G
#SBATCH --time=00:30:00
#SBATCH --output=logs/asr_test_%j.out
#SBATCH --error=logs/asr_test_%j.err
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

N_VIDEOS="${N_VIDEOS:-256}"
ZIP=$(test_zip)
OUTPUT_DIR="${TRANSCRIPTS_DIR}/test"
OUTPUT="${OUTPUT_DIR}/asr_test.jsonl"
mkdir -p "$OUTPUT_DIR"
rm -f "$OUTPUT"

echo "=== ASR smoke test ==="
echo "Node:   $SLURMD_NODENAME"
echo "GPU:    $CUDA_VISIBLE_DEVICES"
echo "Zip:    $ZIP"
echo "Videos: ${N_VIDEOS} (0 = all)"
echo "Start:  $(date '+%H:%M:%S')"

START=$SECONDS

python transcribe_audio_hpc.py \
    --zip-path "$ZIP" \
    --output "$OUTPUT" \
    --model "Qwen/Qwen3-ASR-1.7B" \
    --batch-size 1024 \
    --gpu-memory-utilization 0.92 \
    --max-new-tokens 4096 \
    --max-videos "$N_VIDEOS"

ELAPSED=$((SECONDS - START))

echo ""
echo "=== Finished in ${ELAPSED}s (includes model load) ==="
echo "Records: $(wc -l < "$OUTPUT")"
echo "First 3 records:"
head -n 3 "$OUTPUT"
