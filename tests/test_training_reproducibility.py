"""Regression checks for both from-scratch experiment entry points."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from hyperbolic_gnn import evaluate, train  # noqa: E402
from hyperbolic_gnn.shallow_water import evaluate as water_evaluate, train as water_train  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def small_cpu_batches():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def make_data(root: Path, water: bool):
    positions = torch.tensor([[0.1, 0.1], [0.2, 0.2], [0.3, 0.1], [0.4, 0.2]])
    edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
    field = 0.5 + torch.arange(72).reshape(6, 4, 3).float() / 64
    for split in ("train", "val", "probe", "ood_cfl_120" if water else "probe_ood_cfl_120"):
        folder = root / split
        folder.mkdir()
        if water:
            np.savez(folder / "traj_000.npz", pos=positions.numpy(), edge_index=edges.numpy(),
                     field=field.numpy(), dt=0.01, cfl=0.55)
        else:
            indices = [1, 3, 4] if split == "val" else list(range(5))
            torch.save(dict(pos=positions, edge_index=edges, field=field[:, :, :1], dt=0.01,
                            alpha=0.5, sample_indices=indices), folder / "traj_000.pt")


def arguments(root: Path, name: str):
    return ["--data-dir", str(root), "--output-dir", str(root / name), "--device", "cpu",
            "--hidden-dim", "8", "--message-passing-steps", "1", "--epochs", "2", "--seed", "73"]


@pytest.mark.parametrize("trainer", [train, water_train])
def test_training_seed_controls_initialization_and_updates(tmp_path, trainer):
    make_data(tmp_path, trainer is water_train)
    for name, prior_seed in [("first", 17), ("second", 99)]:
        torch.manual_seed(prior_seed)
        trainer.main(arguments(tmp_path, name))
    first, second = [torch.load(tmp_path / name / "last.pt", weights_only=True) for name in ("first", "second")]
    assert first["history"] == second["history"]
    for key, tensor in first["model_state"].items():
        assert torch.equal(tensor, second["model_state"][key])


@pytest.mark.parametrize("trainer,train_mse,selection", [
    (train, 0.0497814283, 0.1626403928),
    (water_train, 0.0093405733, 0.0380209405),
])
def test_two_epochs_match_original_training_protocol(tmp_path, trainer, train_mse, selection):
    # Measured with the original primitive_abs_cfl and geo_abscfl trainers.
    # This also catches reseeding after initialization or shuffling with the wrong RNG.
    make_data(tmp_path, trainer is water_train)
    trainer.main(arguments(tmp_path, "run"))
    row = json.loads((tmp_path / "run/history.json").read_text())[-1]
    assert row["training_one_step_mse"] == pytest.approx(train_mse, rel=2e-5)
    assert row["selection_metric"] == pytest.approx(selection, rel=2e-5)


@pytest.mark.parametrize("trainer", [train, water_train])
def test_skip_only_finished_training_not_early_best(tmp_path, trainer):
    make_data(tmp_path, trainer is water_train)
    # A zero learning rate keeps epoch 1 as the best even after training finishes.
    flags = ["--learning-rate", "0"]
    trainer.main(arguments(tmp_path, "done") + flags)
    done = tmp_path / "done"
    assert torch.load(done / "best.pt", weights_only=True)["epoch"] == 1
    os.utime(done / "last.pt", (1000, 1000))
    trainer.main(arguments(tmp_path, "done") + flags + ["--skip-complete"])
    assert (done / "last.pt").stat().st_mtime == 1000

    partial = tmp_path / "partial"
    partial.mkdir()
    shutil.copyfile(done / "best.pt", partial / "best.pt")
    trainer.main(arguments(tmp_path, "partial") + flags + ["--skip-complete"])
    assert torch.load(partial / "last.pt", weights_only=True)["epoch"] == 2
    assert len(json.loads((partial / "history.json").read_text())) == 2
    shutil.copyfile(partial / "best.pt", partial / "last.pt")
    trainer.main(arguments(tmp_path, "partial") + flags + ["--skip-complete"])
    assert torch.load(partial / "last.pt", weights_only=True)["epoch"] == 2


def test_existing_run_with_different_training_inputs_is_protected(tmp_path):
    make_data(tmp_path, False)
    args = arguments(tmp_path, "run")
    train.main(args)
    path = tmp_path / "run/best.pt"
    original = path.read_bytes()
    for flags in (["--seed", "74"], ["--epochs", "120"], ["--model", "raw_no_cfl"],
                  ["--message-passing-steps", "2"], ["--validation-dir", str(tmp_path / "probe")]):
        with pytest.raises(ValueError, match="different"):
            train.main(args + flags + ["--skip-complete"])
        assert path.read_bytes() == original


@pytest.mark.parametrize("water", [False, True])
def test_only_current_and_complete_rollout_splits_are_skipped(tmp_path, water):
    make_data(tmp_path, water)
    trainer, evaluator = (water_train, water_evaluate) if water else (train, evaluate)
    trainer.main(arguments(tmp_path, "run"))
    run = tmp_path / "run"
    split = "ood_cfl_120" if water else "probe_ood_cfl_120"
    args = ["--run-dir", str(run), "--data-dir", str(tmp_path), "--device", "cpu", "--steps", "3"]
    evaluator.main(args + ["--splits", "probe"])
    probe = run / "rollout_probe/summary.json"
    previous = probe.stat().st_mtime_ns
    args += ["--splits", "probe," + split, "--skip-complete"]
    evaluator.main(args)
    assert probe.stat().st_mtime_ns == previous
    incomplete = json.loads(probe.read_text())
    incomplete["trajectories"] = []
    probe.write_text(json.dumps(incomplete))
    evaluator.main(args)
    assert len(json.loads(probe.read_text())["trajectories"]) == 1
    states = run / f"rollout_{split}/traj_000/states.npz"
    assert states.is_file()
    states.write_bytes(b"invalid")
    evaluator.main(args)
    with np.load(states) as archive:
        assert archive["prediction"].shape[0] == 4
    checkpoint = torch.load(run / "best.pt", weights_only=True)
    checkpoint["model_state"]["decoder.net.4.bias"] += 1
    torch.save(checkpoint, run / "best.pt")
    old = json.loads(probe.read_text())
    evaluator.main(args)
    assert json.loads(probe.read_text())["final_step_mse"] != old["final_step_mse"]
    evaluator.main(args + ["--steps", "2"])
    assert json.loads(probe.read_text())["trajectories"][0]["steps"] == 2
