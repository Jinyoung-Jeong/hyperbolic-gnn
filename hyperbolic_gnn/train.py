"""Train one scalar Burgers model (Section 4.1).

    python -m hyperbolic_gnn.train --data-dir generated_data/seed42/data_scalar_knn4 \
        --output-dir outputs/scalar_geometry_abs_cfl --model geometry_abs_cfl
"""

from __future__ import annotations

import argparse

from .data import load_split, predict
from .model import MODEL_LABELS, EdgeLocalCFLGNN
from .nn import ModelConfig
from .workflow import add_training_arguments, seed_training, split_folders, train


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_training_arguments(parser, MODEL_LABELS, "geometry_abs_cfl")
    arguments = parser.parse_args(argv)
    training_dir, validation_dir = split_folders(arguments)
    seed_training(arguments.seed)
    model = EdgeLocalCFLGNN(arguments.model, ModelConfig(
        arguments.hidden_dim, arguments.message_passing_steps, arguments.mlp_layers, arguments.dropout,
        arguments.aggregation))
    train(model, predict, load_split(training_dir), load_split(validation_dir), arguments, "scalar_burgers")


if __name__ == "__main__":
    main()
