#!/usr/bin/env bash
# The shallow-water extension of Appendix A.2 (Table A.1), from data to setting tables.
#
#   bash scripts/run_shallow_water_experiments.sh
#   SEEDS=42 KNNS=4 DEVICE=cpu bash scripts/run_shallow_water_experiments.sh
#
# Completed matching runs are skipped; interrupted training restarts from epoch 1.
# Use a fresh RUNS directory for different arguments or data.
set -euo pipefail
DATA=${DATA:-generated_data/shallow_water}
RUNS=${RUNS:-runs/shallow_water}
DEVICE=${DEVICE:-cuda}
SEEDS=${SEEDS:-"42 43 44"}
KNNS=${KNNS:-"4 6"}
MODELS="raw_no_cfl raw_abs_cfl geometry_no_cfl geometry_abs_cfl flux_no_cfl flux_abs_cfl mgn_style"

for seed in $SEEDS; do
  for knn in $KNNS; do
    setting="$DATA/seed$seed/data_swe_knn$knn"
    [ -f "$setting/metadata.json" ] || python -m hyperbolic_gnn.shallow_water.data --output-root "$DATA" --seed "$seed" --knn "$knn"
    for model in $MODELS; do
      run="$RUNS/seed$seed/swe_knn$knn/${model}_L4"
      python -m hyperbolic_gnn.shallow_water.train --skip-complete --data-dir "$setting" --output-dir "$run" \
        --model "$model" --seed "$seed" --device "$DEVICE"
      python -m hyperbolic_gnn.shallow_water.evaluate --skip-complete --data-dir "$setting" \
        --checkpoint "$run/best.pt" --device "$DEVICE"
    done
  done
done

python -m hyperbolic_gnn.analysis.collect "$RUNS" --output-dir outputs/shallow_water
python -m hyperbolic_gnn.analysis.graph_mean_audit "$RUNS" --system shallow_water --output-dir outputs/shallow_water
python -m hyperbolic_gnn.analysis.overshoot_audit "$RUNS" --output-dir outputs/shallow_water
