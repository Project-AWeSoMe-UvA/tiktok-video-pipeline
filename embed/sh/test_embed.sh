#!/bin/bash
#
# test_embed.sh — Smoke test: embed the first N videos of one archive and
# print the shape of the result.
#
#   cd embed
#   sbatch sh/test_embed.sh                      # N = 1024
#   N_VIDEOS=0 sbatch sh/test_embed.sh           # whole archive
#
# Uses TEST_ZIP from ../config.sh (or the first archive in ZIP_LIST).
#

#SBATCH --job-name=embed_test
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=180G
#SBATCH --time=00:30:00
#SBATCH --output=logs/embed_test_%j.out
#SBATCH --error=logs/embed_test_%j.err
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

CONFIG_FILE="${CONFIG_FILE:-configs/embed_config.json}"
N_VIDEOS="${N_VIDEOS:-1024}"
ZIP=$(test_zip)
OUTPUT_DIR="${EMBEDDINGS_DIR}/test"
OUTPUT="${OUTPUT_DIR}/embed_test.npz"
mkdir -p "$OUTPUT_DIR"
rm -f "$OUTPUT"

echo "=== Embedding smoke test ==="
echo "Node:   $SLURMD_NODENAME"
echo "GPU:    $CUDA_VISIBLE_DEVICES"
echo "Config: $CONFIG_FILE"
echo "Zip:    $ZIP"
echo "Videos: ${N_VIDEOS} (0 = all)"
echo "Start:  $(date '+%H:%M:%S')"

START=$SECONDS

python embed_video_hpc.py \
    --config "$CONFIG_FILE" \
    --zip-path "$ZIP" \
    --output "$OUTPUT" \
    --batch-size 256 \
    --max-videos "$N_VIDEOS"

ELAPSED=$((SECONDS - START))

echo ""
echo "=== Finished in ${ELAPSED}s (includes model load) ==="
python - "$OUTPUT" <<'EOF'
import sys
import numpy as np

d = np.load(sys.argv[1])
emb = d["embeddings"]
print(f"  video_ids:  {d['video_ids'].shape}")
print(f"  embeddings: {emb.shape}, dtype={emb.dtype}")
print(f"  first 5 IDs: {d['video_ids'][:5]}")
print(f"  norm of first vector (should be ~1.0): {np.linalg.norm(emb[0].astype(float)):.4f}")
EOF
