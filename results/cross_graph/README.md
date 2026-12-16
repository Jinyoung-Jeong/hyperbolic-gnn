# Frozen-checkpoint cross-graph evaluation

Table A.2 uses Geometry-organized models trained on 1024 nodes. Their weights
are kept fixed while evaluating new periodic jittered point clouds with 576,
1024, and 2304 nodes. The original graph is included as a reproduction check.
Both models see the same eight OOD trajectories for each of the six graph/data
settings. There are 384 rollouts in total, without retraining or fine-tuning.

- `case_metrics.csv`: all trajectory-level measurements.
- `setting_metrics.csv`: eight trajectories averaged within each setting.
- `paired_settings.csv`: paired model comparisons within each setting.
- `cross_graph_summary.csv`: the Table A.2 summaries.

Run the following commands from the repository root. To recompute Table A.2
without running inference, copy the case-level measurements first. The
`summarize` command writes all three summary files in its input directory.

```bash
mkdir -p outputs/cross_graph_check
cp results/cross_graph/case_metrics.csv outputs/cross_graph_check/
python -m hyperbolic_gnn.analysis.cross_graph summarize outputs/cross_graph_check
```

To rerun inference after [extracting the release assets](../../docs/RELEASE_ASSETS.md),
use a separate output directory. This produces all four CSV files.

```bash
python -m hyperbolic_gnn.analysis.cross_graph evaluate --checkpoint-root checkpoints/scalar_burgers --data-root data/scalar_burgers --output-dir outputs/cross_graph_eval
```

For a quick check, replace `--output-dir outputs/cross_graph_eval` with
`--output-dir outputs/cross_graph_smoke --smoke`. This runs both models on
one trajectory and four graphs (eight rollouts), not the full Table A.2 evaluation.
The full protocol is in [configs/cross_graph.json](../../configs/cross_graph.json).

Relative gains are computed within each setting before averaging. If a no-CFL
metric is zero, its percentage reduction and the corresponding mean are
undefined (`nan`). Absolute measurements and other metrics are retained. The two
KNN choices share a data seed; graph sizes and individual trajectories are
not additional independent training runs.
