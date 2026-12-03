#!/bin/bash
#
# move_logs.sh — Sort a stage's SLURM logs into one subfolder per job.
#
# Array tasks write flat files such as logs/videsc_123456_7.out. This moves
# each file into a folder named after everything before the last "_N", e.g.
# logs/videsc_123456/videsc_123456_7.out.
#
#   bash ../tools/move_logs.sh            # run inside transcribe/, describe/ or embed/
#   bash tools/move_logs.sh describe/logs # or point it at a logs folder
#

cd "${1:-logs}" || exit 1

for f in *.out *.err; do
    [ -e "$f" ] || continue
    # Remove the last _N.ext to get the subdir name
    subdir=$(echo "$f" | sed 's/_[^_]*\.[^.]*$//')
    mkdir -p "$subdir"
    mv "$f" "$subdir/"
done
