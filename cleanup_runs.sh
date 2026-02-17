#!/usr/bin/env bash

set -e

RUNS_DIR="runs"

for run_dir in "$RUNS_DIR"/*; do
    [ -d "$run_dir" ] || continue
    echo "Processing $run_dir"

    cd "$run_dir"

    # ----------------------------
    # Handle BEST_acc*.pt
    # ----------------------------
    best_file=$(ls BEST_acc*.pt 2>/dev/null | \
        sed -E 's/BEST_acc([0-9]+)\.pt/\1 \0/' | \
        sort -nr | head -n1 | awk '{print $2}')

    if [ -n "$best_file" ]; then
        echo "  Keeping BEST: $best_file"
        for f in BEST_acc*.pt; do
            [ "$f" = "$best_file" ] || rm -f "$f"
        done
    fi

    # ----------------------------
    # Handle ep*_acc*.pt
    # ----------------------------
    best_ep_file=$(ls ep*_acc*.pt 2>/dev/null | \
        sed -E 's/ep[0-9]+_acc([0-9]+)\.pt/\1 \0/' | \
        sort -nr | head -n1 | awk '{print $2}')

    if [ -n "$best_ep_file" ]; then
        echo "  Keeping epoch: $best_ep_file"
        for f in ep*_acc*.pt; do
            [ "$f" = "$best_ep_file" ] || rm -f "$f"
        done
    fi

    cd - > /dev/null
done

echo "Cleanup complete."

