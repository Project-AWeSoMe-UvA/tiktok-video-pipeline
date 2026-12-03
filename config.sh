#!/bin/bash
# config.sh — Settings shared by every SLURM script in this repository.
#
# Edit the "Edit me" block once after cloning. Any variable can also be
# overridden for a single submission from the environment, e.g.
#
#     PROJECT_DIR=/projects/0123 sbatch sh/submit_describe.sh
#
# This file is sourced (not executed) by the scripts in */sh/ and tools/.

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------------------
# Edit me
# ---------------------------------------------------------------------------

# Root folder for pipeline outputs. Each stage writes to its own subfolder.
: "${PROJECT_DIR:=/projects/CHANGE_ME}"

# Text file listing the .zip archives to process, one absolute path per line.
# Create it with e.g.:   ls /scratch-shared/$USER/zips/*.zip > zip_list.txt
: "${ZIP_LIST:=${REPO_DIR}/zip_list.txt}"

# Archive used by the smoke tests and benchmarks.
# Leave empty to use the first archive in ZIP_LIST.
: "${TEST_ZIP:=}"

# Node-local scratch for each job (videos are unpacked here, then deleted).
# This is the Snellius path; it requires #SBATCH --constraint=scratch-node.
: "${JOB_SCRATCH:=/scratch-node/${USER}.${SLURM_JOB_ID:-nojob}}"

# Modules that provide ffmpeg (transcription only), loaded in this order.
# Values are for the Snellius 2024 software stack. Set to "" if ffmpeg is
# already on your PATH.
: "${FFMPEG_MODULES:=2024 FFmpeg/7.0.2-GCCcore-13.3.0}"

# ---------------------------------------------------------------------------
# Output folders (normally no need to change)
# ---------------------------------------------------------------------------
: "${TRANSCRIPTS_DIR:=${PROJECT_DIR}/transcriptions}"
: "${DESCRIPTIONS_DIR:=${PROJECT_DIR}/descriptions}"
: "${EMBEDDINGS_DIR:=${PROJECT_DIR}/embeddings}"

# ---------------------------------------------------------------------------
# Helpers used by the job scripts
# ---------------------------------------------------------------------------

# Stop early if PROJECT_DIR still has its placeholder value.
check_config() {
    if [[ "$PROJECT_DIR" == *CHANGE_ME* ]]; then
        echo "ERROR: set PROJECT_DIR in ${REPO_DIR}/config.sh first." >&2
        return 1
    fi
}

# Give each job its own temp folder and PyTorch/Triton/vLLM compile caches.
# Without this, jobs sharing a node write to the same cache directories and
# conflict with each other.
setup_job_scratch() {
    mkdir -p "$JOB_SCRATCH"
    export TMPDIR="$JOB_SCRATCH"
    export TRITON_CACHE_DIR="$TMPDIR/.triton"
    export TORCH_INDUCTOR_CACHE_DIR="$TMPDIR/.inductor"
    export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/.inductor"
    export VLLM_CACHE_ROOT="$TMPDIR/.vllm_cache"
}

# Load the modules in FFMPEG_MODULES and check that ffmpeg is available.
load_ffmpeg() {
    local m
    for m in $FFMPEG_MODULES; do
        module load "$m"
    done
    if ! command -v ffmpeg >/dev/null 2>&1; then
        echo "ERROR: ffmpeg not found. Adjust FFMPEG_MODULES in config.sh." >&2
        return 1
    fi
}

# Print the path of the archive used by smoke tests and benchmarks.
test_zip() {
    local zip="${TEST_ZIP:-}"
    if [ -z "$zip" ] && [ -f "$ZIP_LIST" ]; then
        zip="$(head -n 1 "$ZIP_LIST")"
    fi
    if [ -z "$zip" ] || [ ! -f "$zip" ]; then
        echo "ERROR: no test archive found. Set TEST_ZIP in config.sh or create ${ZIP_LIST}." >&2
        return 1
    fi
    echo "$zip"
}
