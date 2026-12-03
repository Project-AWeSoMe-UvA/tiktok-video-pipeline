#!/bin/bash
#
# test_describe.sh — Smoke test: describe the first N videos of one archive.
#
#   cd describe
#   sbatch sh/test_describe.sh                   # N = 256
#   N_VIDEOS=0 sbatch sh/test_describe.sh        # whole archive
#   CONFIG_FILE=configs/my_prompt.json sbatch sh/test_describe.sh
#
# Uses TEST_ZIP from ../config.sh (or the first archive in ZIP_LIST).
#

#SBATCH --job-name=videsc_test
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=180G
#SBATCH --time=01:00:00
#SBATCH --output=logs/videsc_test_%j.out
#SBATCH --error=logs/videsc_test_%j.err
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
N_VIDEOS="${N_VIDEOS:-256}"
ZIP=$(test_zip)
OUTPUT_DIR="${DESCRIPTIONS_DIR}/test"
OUTPUT="${OUTPUT_DIR}/videsc_test.jsonl"
mkdir -p "$OUTPUT_DIR"
rm -f "$OUTPUT"

echo "=== Video description smoke test ==="
echo "Node:   $SLURMD_NODENAME"
echo "GPU:    $CUDA_VISIBLE_DEVICES"
echo "Config: $CONFIG_FILE"
echo "Zip:    $ZIP"
echo "Videos: ${N_VIDEOS} (0 = all)"
echo "Start:  $(date '+%H:%M:%S')"

START=$SECONDS

python describe_video_hpc.py \
    --config "$CONFIG_FILE" \
    --zip-path "$ZIP" \
    --output "$OUTPUT" \
    --max-videos "$N_VIDEOS"

ELAPSED=$((SECONDS - START))

echo ""
echo "=== Finished in ${ELAPSED}s (includes model load) ==="
echo "Records: $(wc -l < "$OUTPUT")"
echo "First 3 records:"
head -n 3 "$OUTPUT"
