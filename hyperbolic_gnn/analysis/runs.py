"""Locate checkpoints, rollouts and data in the run and data trees.

Run tree (``train`` and ``evaluate`` outputs, and the released checkpoints):

    RUN_ROOT/seed<S>/scalar_knn<K>/<model>_L<depth>/best.pt
    RUN_ROOT/seed<S>/scalar_knn<K>/<model>_L<depth>/rollout_<split>/<trajectory>/states.npz
    RUN_ROOT/seed<S>/swe_knn<K>/<model>_L<depth>/...

Data tree (``generate_data`` outputs, and the released data):

    DATA_ROOT/seed<S>/data_scalar_knn<K>/<split>/ScalarBurgers_traj<NNN>.pt
    DATA_ROOT/seed<S>/data_swe_knn<K>/<split>/traj_<NNN>.npz

Model folders may carry the paper names or the identifiers of the original
experiments; both are recognized.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..names import public_model_name

SEEDS = (42, 43, 44)
KNNS = (4, 6)
SETTINGS = tuple((seed, knn) for seed in SEEDS for knn in KNNS)
REPEATS = tuple((seed, knn, training_seed, model)
                for seed, knn in SETTINGS for training_seed in (101, 202, 303)
                for model in ("geometry_no_cfl", "geometry_abs_cfl"))
_FOLDER = re.compile(r"(?P<model>\w+?)_L(?P<depth>\d+)$")


def setting_folder(run_root: str | Path, seed: int, knn: int, system: str = "scalar") -> Path:
    prefix = "scalar" if system == "scalar" else "swe"
    return Path(run_root) / f"seed{seed}" / f"{prefix}_knn{knn}"


def find_run(run_root: str | Path, seed: int, knn: int, model: str, depth: int = 4, system: str = "scalar") -> Path:
    """Folder of one trained model, whichever naming convention it uses."""
    folder = setting_folder(run_root, seed, knn, system)
    for candidate in sorted(folder.glob(f"*_L{depth}")):
        match = _FOLDER.match(candidate.name)
        if match is None:
            continue
        try:
            if public_model_name(match["model"], system) == model:
                return candidate
        except ValueError:
            continue
    raise FileNotFoundError(f"No {model} run at depth {depth} in {folder}")


def data_folder(data_root: str | Path, seed: int, knn: int, split: str, system: str = "scalar") -> Path:
    prefix = "data_scalar" if system == "scalar" else "data_swe"
    return Path(data_root) / f"seed{seed}" / f"{prefix}_knn{knn}" / split
