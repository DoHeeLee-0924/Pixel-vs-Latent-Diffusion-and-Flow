#!/usr/bin/env bash
set -euo pipefail

SC_PY="${SC_PY:-/home/ldh3122/anaconda3/envs/이도희/bin/python}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/results/five_seed_test"

"$SC_PY" "$ROOT/scripts/conditional_pilot.py" --mode evaluator --epochs 30 --out "$OUT"
for seed in 0 1 2 3 4; do
  for model in flow diffusion; do
    for representation in genes2000 pca90; do
      "$SC_PY" "$ROOT/scripts/conditional_pilot.py" --mode pilot --model "$model" --representation "$representation" --seconds 20 --samples 500 --seed "$seed" --split test --out "$OUT"
    done
  done
done
"$SC_PY" "$ROOT/scripts/visualize_conditional_pilot.py" --out "$OUT" --split test --five-seed
"$SC_PY" "$ROOT/scripts/summarize_five_seed.py"
