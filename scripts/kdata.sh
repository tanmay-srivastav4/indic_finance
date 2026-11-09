#!/usr/bin/env bash
# Refresh the private Kaggle dataset tanmay891/indicfin-code: src/ tarball + configs + selected data files.
# Usage: scripts/kdata.sh "message" [data files...]   (run from repo root)
set -euo pipefail
msg="$1"; shift
d="notebooks/kaggle/code_ds"
mkdir -p "$d"
rm -f "$d"/*.jsonl "$d"/*.tar.gz
tar -czf "$d/indicfin_src.tar.gz" --exclude=__pycache__ src configs
for f in "$@"; do cp "$f" "$d/"; done
echo '{"title": "indicfin-code", "id": "tanmay891/indicfin-code", "licenses": [{"name": "other"}]}' > "$d/dataset-metadata.json"
(cd "$d" && kaggle datasets version -p . -m "$msg" --dir-mode skip)
