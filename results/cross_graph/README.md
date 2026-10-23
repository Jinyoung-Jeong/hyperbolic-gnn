# Frozen-checkpoint cross-graph evaluation

Table A2 uses Geometry-organized models trained on 1024 nodes. Their weights
are kept fixed while evaluating new periodic jittered point clouds with 576,
1024, and 2304 nodes. The original graph is included as a reproduction check.
Both models see the same eight OOD trajectories for each of the six graph/data
settings. There are 384 rollouts in total, without retraining or fine-tuning.

- `case_metrics.csv`: all trajectory-level measurements.
- `setting_metrics.csv`: eight trajectories averaged within each setting.
- `paired_settings.csv`: paired model comparisons within each setting.
- `cross_graph_summary.csv`: the Table A2 summaries.

`python scripts/check_cross_graph_results.py` recomputes all summary values
from the case-level measurements. `python scripts/evaluate_cross_graph.py`
reruns inference from the released scalar data and primary checkpoints.
The graph seeds, node counts, and rollout horizon are in `configs/cross_graph.json`.

Relative gains are computed within each setting before averaging. The two
KNN choices share a data seed; graph sizes and individual trajectories are
not additional independent training runs.
