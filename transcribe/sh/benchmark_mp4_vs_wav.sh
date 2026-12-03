#!/bin/bash
#
# benchmark_mp4_vs_wav.sh — Compare transcribing .mp4 files directly with
# converting them to 16 kHz mono .wav first (speed and transcript output).
#
#   cd transcribe
#   sbatch sh/benchmark_mp4_vs_wav.sh
#
# Uses TEST_ZIP from ../config.sh (or the first archive in ZIP_LIST).
#

#SBATCH --job-name=asr_mp4_vs_wav
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=180G
#SBATCH --time=00:30:00
#SBATCH --output=logs/asr_mp4_vs_wav_%j.out
#SBATCH --error=logs/asr_mp4_vs_wav_%j.err
#SBATCH --constraint=scratch-node

set -euo pipefail

STAGE_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f "${STAGE_DIR}/benchmark_mp4_vs_wav.py" ]; then
    echo "ERROR: submit this script from the transcribe/ folder." >&2
    exit 1
fi
# shellcheck source=../../config.sh
source "${STAGE_DIR}/../config.sh"
cd "$STAGE_DIR"

load_ffmpeg
source .venv/bin/activate
setup_job_scratch

ZIP=$(test_zip)

python benchmark_mp4_vs_wav.py --zip-path "$ZIP"
