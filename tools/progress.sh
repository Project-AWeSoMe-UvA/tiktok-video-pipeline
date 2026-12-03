#!/bin/bash
#
# progress.sh — Live progress of a running array job, counted from .done markers.
#
# Only archives listed in ZIP_LIST are counted, so outputs from earlier batches
# don't inflate the numbers. Run on a login node from anywhere in the repo:
#
#   bash tools/progress.sh transcriptions
#   bash tools/progress.sh descriptions
#   bash tools/progress.sh embeddings
#
# Refreshes every 30 seconds; press Ctrl-C to stop.
#

# shellcheck source=../config.sh
source "$(dirname "${BASH_SOURCE[0]}")/../config.sh"

MODE="${1:-descriptions}"
case "$MODE" in
    transcriptions) OUTPUT_DIR="$TRANSCRIPTS_DIR";  TITLE="Transcription progress" ;;
    descriptions)   OUTPUT_DIR="$DESCRIPTIONS_DIR"; TITLE="Description progress" ;;
    embeddings)     OUTPUT_DIR="$EMBEDDINGS_DIR";   TITLE="Embedding progress" ;;
    *)
        echo "Usage: bash tools/progress.sh transcriptions|descriptions|embeddings" >&2
        exit 1
        ;;
esac

if [ ! -f "$ZIP_LIST" ]; then
    echo "ERROR: zip list not found: $ZIP_LIST" >&2
    exit 1
fi

TOTAL=$(wc -l < "$ZIP_LIST")
if [ "$TOTAL" -eq 0 ]; then
    echo "ERROR: zip list is empty: $ZIP_LIST" >&2
    exit 1
fi

while true; do
    clear

    # Count .done markers only for archives in the current list
    DONE=0
    while IFS= read -r zip_path; do
        zip_name=$(basename "$zip_path" .zip)
        if [ -f "${OUTPUT_DIR}/.done_${zip_name}" ]; then
            DONE=$((DONE + 1))
        fi
    done < "$ZIP_LIST"

    if [ "$MODE" = "embeddings" ]; then
        # Embeddings are written once per archive, at the end of the job
        RECORDS="$(find "$OUTPUT_DIR" -maxdepth 1 -name '*.npz' 2>/dev/null | wc -l) .npz files"
    else
        RECORDS="$(cat "$OUTPUT_DIR"/*.jsonl 2>/dev/null | wc -l) videos"
    fi
    RUNNING=$(squeue -u "$USER" -h -t R 2>/dev/null | wc -l)
    PENDING=$(squeue -u "$USER" -h -t PD 2>/dev/null | wc -l)

    PCT=$((DONE * 100 / TOTAL))
    BAR_LEN=40
    FILLED=$((PCT * BAR_LEN / 100))
    EMPTY=$((BAR_LEN - FILLED))
    BAR="$(printf '%*s' "$FILLED" '' | tr ' ' '#')$(printf '%*s' "$EMPTY" '' | tr ' ' '.')"

    echo "$TITLE"
    echo "Output: $OUTPUT_DIR"
    echo ""
    printf "  [%s] %3d%%\n" "$BAR" "$PCT"
    echo ""
    printf "  Archives: %d / %d done\n" "$DONE" "$TOTAL"
    printf "  Written:  %s\n" "$RECORDS"
    printf "  Jobs:     %d running, %d pending\n" "$RUNNING" "$PENDING"
    echo ""
    echo "  $(date '+%H:%M:%S')  (Ctrl-C to stop)"

    sleep 30
done
