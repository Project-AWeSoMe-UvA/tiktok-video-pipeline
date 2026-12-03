#!/bin/bash
#
# submit_describe.sh — Describe every archive in ZIP_LIST with Qwen3-VL-8B.
#
# One array task = one .zip archive on one GPU (SLURM packs 4 tasks per H100
# node). Submit from the describe/ folder:
#
#   cd describe
#   NUM_ZIPS=$(wc -l < ../zip_list.txt)
#   sbatch --array=0-$((NUM_ZIPS - 1))%32 sh/submit_describe.sh
#
# "%32" caps how many tasks run at once (32 GPUs = 8 full H100 nodes).
# Finished archives get a .done marker and are skipped when you resubmit;
# unfinished archives resume from the videos already in their .jsonl.
#
# Model, prompt and sampling settings come from CONFIG_FILE.
#

#SBATCH --job-name=videsc
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=180G
#SBATCH --time=01:00:00
#SBATCH --output=logs/videsc_%A_%a.out
#SBATCH --error=logs/videsc_%A_%a.err
#SBATCH --constraint=scratch-node
#SBATCH --signal=B:USR1@300

set -euo pipefail

# ---------------------------------------------------------------------------
# Shared settings and venv
# ---------------------------------------------------------------------------
STAGE_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f "${STAGE_DIR}/describe_video_hpc.py" ]; then
    echo "ERROR: submit this script from the describe/ folder." >&2
    exit 1
fi
# shellcheck source=../../config.sh
source "${STAGE_DIR}/../config.sh"
check_config
cd "$STAGE_DIR"

CONFIG_FILE="${CONFIG_FILE:-configs/hpc_v2.json}"

source .venv/bin/activate
setup_job_scratch
mkdir -p "$DESCRIPTIONS_DIR"

# ---------------------------------------------------------------------------
# Pick the archive for this array task
# ---------------------------------------------------------------------------
ZIP_FILE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$ZIP_LIST")

if [ -z "$ZIP_FILE" ]; then
    echo "ERROR: No zip found for SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"
    exit 1
fi

ZIP_NAME=$(basename "$ZIP_FILE" .zip)
OUTPUT_FILE="${DESCRIPTIONS_DIR}/${ZIP_NAME}.jsonl"
DONE_MARKER="${DESCRIPTIONS_DIR}/.done_${ZIP_NAME}"

if [ -f "$DONE_MARKER" ]; then
    echo "Already done: $ZIP_NAME"
    exit 0
fi

echo "=== Video description task ==="
echo "Task ID:  $SLURM_ARRAY_TASK_ID"
echo "Node:     $SLURMD_NODENAME"
echo "GPU:      $CUDA_VISIBLE_DEVICES"
echo "Config:   $CONFIG_FILE"
echo "Zip:      $ZIP_FILE"
echo "Output:   $OUTPUT_FILE"
echo "Start:    $(date '+%Y-%m-%d %H:%M:%S')"

START=$SECONDS

# Prevent CPU oversubscription (4 tasks share one node's cores)
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

# ---------------------------------------------------------------------------
# Run inference
# ---------------------------------------------------------------------------
python describe_video_hpc.py \
    --config "$CONFIG_FILE" \
    --zip-path "$ZIP_FILE" \
    --output "$OUTPUT_FILE"

touch "$DONE_MARKER"

ELAPSED=$((SECONDS - START))
RECORDS=$(wc -l < "$OUTPUT_FILE" 2>/dev/null || echo 0)
echo ""
echo "=== Finished ==="
echo "Zip:      $ZIP_NAME"
echo "Records:  $RECORDS"
echo "Time:     ${ELAPSED}s"
echo "End:      $(date '+%Y-%m-%d %H:%M:%S')"
