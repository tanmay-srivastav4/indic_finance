#!/usr/bin/env bash
# Push a Kaggle notebook folder: <dir>/<name>.py (jupytext "# %%" cells) -> <name>.ipynb -> kaggle kernels push.
# Usage: scripts/kpush.sh notebooks/kaggle/01_sft_smoke [timeout_seconds]
set -euo pipefail
dir="$1"; timeout="${2:-5400}"
cd "$dir"
for py in *.py; do python -m jupytext --quiet --to notebook "$py"; done
kaggle kernels push -p . --accelerator NvidiaTeslaT4 -t "$timeout"
