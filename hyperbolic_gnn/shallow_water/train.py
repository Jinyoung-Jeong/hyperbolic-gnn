"""Train one shallow-water model (Appendix A.2), with the scalar protocol.

    python -m hyperbolic_gnn.shallow_water.train --data-dir generated_data/shallow_water/seed42/data_swe_knn4 \
        --output-dir outputs/shallow_water_geometry_abs_cfl --model geometry_abs_cfl
"""

from __future__ import annotations

import argparse

from ..nn import ModelConfig
from ..workflow import add_training_arguments, seed_training, split_folders, train
from .model import MODEL_LABELS, ShallowWaterGNN
from .trajectories import load_split, predict


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_training_arguments(parser, MODEL_LABELS, "geometry_abs_cfl")
    arguments = parser.parse_args(argv)
    training_dir, validation_dir = split_folders(arguments)
    seed_training(arguments.seed)
    model = ShallowWaterGNN(arguments.model, ModelConfig(
        arguments.hidden_dim, arguments.message_passing_steps, arguments.mlp_layers, arguments.dropout,
        arguments.aggregation))
    train(model, predict, load_split(training_dir), load_split(validation_dir), arguments, "shallow_water")


if __name__ == "__main__":
    main()
