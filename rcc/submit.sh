#!/bin/bash
# Run from repository root, after configuring environment and output path.
set -euo pipefail
: "${ATN_ACCOUNT:?Set ATN_ACCOUNT to your exact Slurm account (check sacctmgr)}"
: "${ATN_PYTHON:?Set ATN_PYTHON to your RCC Python executable}"
: "${ATN_RUN_DIR:?Set ATN_RUN_DIR to a new run directory under /project/npmitchell/dave2}"
test -f rcc/array.sbatch || { echo 'Run this command from the repository root.' >&2; exit 1; }
"$ATN_PYTHON" rcc/check_io.py "$ATN_RUN_DIR"
mkdir -p logs
# Freeze task parameters for this submission. Refuse to overwrite an existing manifest.
"$ATN_PYTHON" rcc/make_manifest.py --output "$ATN_RUN_DIR/manifest.jsonl"
git rev-parse HEAD > "$ATN_RUN_DIR/source_commit.txt"
# --test-only validates submission without starting tasks; users can also pass --array=0-0.
sbatch --account="$ATN_ACCOUNT" "$@" rcc/array.sbatch
