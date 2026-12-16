#!/usr/bin/env bash
# The complete scalar Burgers experiment matrix of the paper (Table 3), from data to setting tables.
#
#   bash scripts/run_scalar_experiments.sh            # all six settings, all depths
#   SEEDS=42 KNNS=4 DEVICE=cpu bash scripts/run_scalar_experiments.sh
#
# Completed matching runs are skipped; interrupted training restarts from epoch 1.
# Use a fresh RUNS directory for different arguments or data. On a cluster, split
# the loops into jobs. Training a model takes minutes on one GPU.
set -euo pipefail
DATA=${DATA:-generated_data}
RUNS=${RUNS:-runs/scalar_burgers}
DEVICE=${DEVICE:-cuda}
SEEDS=${SEEDS:-"42 43 44"}
KNNS=${KNNS:-"4 6"}
DEPTHS=${DEPTHS:-"1 2 4 6"}
models_at() { python -c "from hyperbolic_gnn.names import SCALAR_DEPTHS; print(' '.join(SCALAR_DEPTHS[$1]))"; }
main_models() { python -c "from hyperbolic_gnn.names import MAIN_MODELS; print(' '.join(MAIN_MODELS))"; }

for seed in $SEEDS; do
  for knn in $KNNS; do
    setting="$DATA/seed$seed/data_scalar_knn$knn"
    # Reference data (Section 2): 28 train, 4 validation, 8 probe, 8 larger-step evaluation trajectories.
    [ -f "$setting/metadata.json" ] || python -m hyperbolic_gnn.generate_data --output-root "$setting" --seed "$seed" --knn "$knn"
    # Snapshot-CFL sweep (Table 11): the same eight evaluation initial states at snapshot CFL 1.0 and 1.2.
    for cfl in 100 120; do
      [ -f "$setting/metadata_probe_ood_cfl_$cfl.json" ] || python -m hyperbolic_gnn.generate_data --output-root "$setting" --seed "$seed" \
        --knn "$knn" --splits probe_ood --evaluation-snapshot-cfl "${cfl:0:1}.${cfl:1:1}" --evaluation-split-name "probe_ood_cfl_$cfl"
    done
    for depth in $DEPTHS; do
      for model in $(models_at "$depth"); do
        run="$RUNS/seed$seed/scalar_knn$knn/${model}_L$depth"
        python -m hyperbolic_gnn.train --skip-complete --data-dir "$setting" --output-dir "$run" --model "$model" \
          --message-passing-steps "$depth" --seed "$seed" --device "$DEVICE"
        splits="probe,probe_ood"
        if [ "$depth" = 4 ] && [[ " $(main_models) " == *" $model "* ]]; then splits="$splits,probe_ood_cfl_100,probe_ood_cfl_120"; fi
        python -m hyperbolic_gnn.evaluate --skip-complete --data-dir "$setting" --splits "$splits" \
          --checkpoint "$run/best.pt" --device "$DEVICE"
      done
    done
  done
done

# Setting tables and the analyses behind Tables 5-11 and Appendix A.1.
python -m hyperbolic_gnn.analysis.collect "$RUNS" --output-dir outputs/scalar_burgers --stepwise
python -m hyperbolic_gnn.analysis.transport_stratified "$RUNS" --output-dir outputs/scalar_burgers
python -m hyperbolic_gnn.analysis.intervention --checkpoint-root "$RUNS" --data-root "$DATA" --output-dir outputs/scalar_burgers --device "$DEVICE"
python -m hyperbolic_gnn.analysis.graph_mean_audit "$RUNS" --system scalar --output-dir outputs/scalar_burgers
