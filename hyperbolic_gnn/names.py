"""Model, family and split names used in the paper, with the identifiers of earlier code.

This module has no dependency beyond the standard library, so the analysis
tools can read result tables on machines without PyTorch.
"""

from __future__ import annotations

FAMILY_LABELS = {
    "raw": "Raw-edge",
    "geometry": "Geometry-organized",
    "flux": "Flux-organized",
}
CHANNEL_LABELS = {
    "no_cfl": "no CFL",
    "signed_cfl": "+ CFL",
    "abs_cfl": "+ |CFL|",
    "shuffled_signed_cfl": "+ shuffled CFL",
    "shuffled_abs_cfl": "+ shuffled |CFL|",
    "noise_control": "+ random-noise control",
}

# Every scalar model of the experiment matrix (Tables 2-3), with its paper label.
SCALAR_MODELS = {
    f"{family}_{channel}": f"{FAMILY_LABELS[family]} {CHANNEL_LABELS[channel]}"
    for family in FAMILY_LABELS
    for channel in ("no_cfl", "signed_cfl", "abs_cfl", "shuffled_signed_cfl", "shuffled_abs_cfl")
}
SCALAR_MODELS["geometry_noise_control"] = f"{FAMILY_LABELS['geometry']} {CHANNEL_LABELS['noise_control']}"

# The six core models: the no-CFL parent and + |CFL| variant of each family (Tables 5-6, 9, 11).
PRIMARY_MODELS = ("raw_no_cfl", "raw_abs_cfl", "geometry_no_cfl", "geometry_abs_cfl", "flux_no_cfl", "flux_abs_cfl")

# Message-passing depths at which each scalar model was trained (Table 3).
MAIN_MODELS = tuple(f"{family}_{channel}" for family in FAMILY_LABELS for channel in ("no_cfl", "signed_cfl", "abs_cfl"))
SIGNED_SHUFFLE_CONTROLS = tuple(f"{family}_shuffled_signed_cfl" for family in FAMILY_LABELS)
ABS_SHUFFLE_CONTROLS = tuple(f"{family}_shuffled_abs_cfl" for family in FAMILY_LABELS)
SCALAR_DEPTHS = {
    1: MAIN_MODELS,
    2: MAIN_MODELS + SIGNED_SHUFFLE_CONTROLS + ("geometry_noise_control",),
    4: MAIN_MODELS + SIGNED_SHUFFLE_CONTROLS + ("geometry_noise_control",) + ABS_SHUFFLE_CONTROLS,
    6: MAIN_MODELS,
}

# Identifiers stored in the original checkpoints, run folders and result tables.
SCALAR_HISTORICAL_NAMES = {
    "field_only": "raw_no_cfl",
    "field_cfl": "raw_signed_cfl",
    "field_abs_cfl": "raw_abs_cfl",
    "field_shuffled_cfl": "raw_shuffled_signed_cfl",
    "field_abs_shuffled_cfl": "raw_shuffled_abs_cfl",
    "primitive_edge": "geometry_no_cfl",
    "primitive_cfl": "geometry_signed_cfl",
    "primitive_abs_cfl": "geometry_abs_cfl",
    "primitive_shuffled_cfl": "geometry_shuffled_signed_cfl",
    "primitive_abs_shuffled_cfl": "geometry_shuffled_abs_cfl",
    "primitive_random_noise_control": "geometry_noise_control",
    "flux_ingredient": "flux_no_cfl",
    "cfl_aware": "flux_signed_cfl",
    "flux_abs_cfl": "flux_abs_cfl",
    "shuffled_cfl": "flux_shuffled_signed_cfl",
    "flux_abs_shuffled_cfl": "flux_shuffled_abs_cfl",
}

# Shallow-water models (Appendix A.2, Table A.1).
SHALLOW_WATER_MODELS = {
    "raw_no_cfl": "Raw-edge (no CFL)",
    "raw_abs_cfl": "Raw-edge + |CFL|",
    "geometry_no_cfl": "Geometry-organized (no CFL)",
    "geometry_abs_cfl": "Geometry-organized + |CFL|",
    "flux_no_cfl": "Flux-organized (no CFL)",
    "flux_abs_cfl": "Flux-organized + |CFL|",
    "mgn_style": "Matched MeshGraphNet-style baseline",
}
SHALLOW_WATER_HISTORICAL_NAMES = {
    "field_only": "raw_no_cfl",
    "field_abscfl": "raw_abs_cfl",
    "geo_edge": "geometry_no_cfl",
    "geo_abscfl": "geometry_abs_cfl",
    "flux_diag": "flux_no_cfl",
    "flux_abscfl": "flux_abs_cfl",
}

# Evaluation splits and their snapshot CFL. Training and validation use 0.55.
SCALAR_SPLITS = {
    "probe": 0.55,                 # in-distribution probe
    "probe_ood": 0.85,             # larger-step evaluation reported in the paper
    "probe_ood_cfl_100": 1.0,      # snapshot-CFL sweep (Table 11)
    "probe_ood_cfl_120": 1.2,
}
SCALAR_HISTORICAL_SPLITS = {"probe_oodcfl10": "probe_ood_cfl_100", "probe_oodcfl12": "probe_ood_cfl_120"}
SHALLOW_WATER_SPLITS = {"probe": 0.55, "ood_cfl_085": 0.85, "ood_cfl_100": 1.0, "ood_cfl_120": 1.2}


def public_model_name(name: str, system: str = "scalar") -> str:
    """Return the paper identifier of a current or historical model name."""
    if system == "scalar":
        labels, historical = SCALAR_MODELS, SCALAR_HISTORICAL_NAMES
    elif system == "shallow_water":
        labels, historical = SHALLOW_WATER_MODELS, SHALLOW_WATER_HISTORICAL_NAMES
    else:
        raise ValueError(f"Unknown system {system!r}")
    name = historical.get(name, name)
    if name not in labels:
        raise ValueError(f"Unknown {system} model {name!r}; choose one of {sorted(labels)}")
    return name


def family_of(name: str) -> str:
    """Edge family (raw, geometry or flux) of a paper model name."""
    return name.split("_", 1)[0]


def parent_of(name: str) -> str:
    """The no-CFL parent with the same edge family."""
    return f"{family_of(name)}_no_cfl"


def public_split_name(name: str, system: str = "scalar") -> str:
    """Return the current name of an evaluation split."""
    if system == "scalar":
        name = SCALAR_HISTORICAL_SPLITS.get(name, name)
        known = SCALAR_SPLITS
    else:
        known = SHALLOW_WATER_SPLITS
    if name not in known:
        raise ValueError(f"Unknown {system} split {name!r}; choose one of {sorted(known)}")
    return name
