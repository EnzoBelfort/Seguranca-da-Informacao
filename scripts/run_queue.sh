#!/usr/bin/env bash
# Fila de experimentos (Linux/Colab). Uso: bash scripts/run_queue.sh [config ...]
set -u
PY=${PY:-python}
CONFIGS=${@:-e1_rgb e1_ela e1_rgb_ela e1_rgb_ela_srm e4_shortcut_rgb_ela e1_srm e1_rgb_srm}
mkdir -p runs
for c in $CONFIGS; do
  echo "=== $c ==="
  $PY -m docforensics.train --config "configs/$c.yaml" ${MAX_MINUTES:+--max-minutes $MAX_MINUTES} 2>&1 | tee -a "runs/$c.log"
  if [ ! -f "runs/$c/eval/summary.csv" ] && [ -f "runs/$c/best.pt" ]; then
    $PY -m docforensics.evaluate --run "runs/$c" 2>&1 | tee -a "runs/$c.log"
  fi
done
$PY -m docforensics.make_tables --runs runs --out results
