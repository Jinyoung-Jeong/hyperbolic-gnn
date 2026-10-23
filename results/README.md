# Result summaries

- `key_results.csv` is the compact, manuscript-aligned evidence table generated
  and checked by `scripts/summarize_results.py`.
- `scalar_burgers/` contains the source tables used to assemble the scalar
  manuscript results, including the snapshot-CFL sweep, shock-region error,
  and evaluation-time intervention.
- `training_seed_robustness/` contains the independent training-seed comparison.
- `shallow_water/` contains the shock-dominated shallow-water summary and the
  overshoot/undershoot analysis used in Appendix A.
- `cross_graph/` contains all 384 frozen-checkpoint evaluations and the
  setting-level and graph-size summaries used in Table A2.

Some machine-generated CSV files preserve historical run identifiers. Use the
mapping in `docs/NAMING.md` when reading them; public commands and prose use the
paper terminology.
