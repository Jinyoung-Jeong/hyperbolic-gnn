"""Analyses behind the paper's tables, figures and appendix checks.

* :mod:`.collect`               per-trajectory and per-setting rollout metrics from saved states
* :mod:`.statistics`            paired comparisons and the exact Wilcoxon signed-rank test
* :mod:`.paper_numbers`         every reported table value and in-text number, from the setting tables
* :mod:`.transport_stratified`  Table 10
* :mod:`.intervention`          evaluation-time |CFL| intervention (Section 5.3)
* :mod:`.solver_checks`         nested-grid convergence, conservation and positivity of the reference solvers
* :mod:`.graph_mean_audit`      graph-mean (mass) drift of learned rollouts (Appendices A.1-A.2)
* :mod:`.overshoot_audit`       nodewise location of shallow-water excursions (Appendix A.2)
* :mod:`.runtime`               implementation-level wall-clock comparison (Appendix A.3)
* :mod:`.cross_graph`           evaluation of frozen checkpoints on unseen graphs (Appendix A.4)
"""
