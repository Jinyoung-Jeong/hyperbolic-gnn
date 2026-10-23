"""Evaluate frozen Geometry checkpoints on new periodic point-cloud graphs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hyperbolic_gnn import generate_data as reference
from hyperbolic_gnn.evaluate import load_model
from check_cross_graph_results import aggregate, write_csv


def node_gradient_proxy(states, edges, position):
    source, destination = edges.astype(np.int64)
    displacement = position.astype(np.float64)[destination] - position.astype(np.float64)[source]
    displacement -= np.round(displacement)
    distance = np.clip(np.linalg.norm(displacement, axis=-1), 1e-8, None)
    values = states[..., 0]
    jumps = np.abs(values[:, destination] - values[:, source]) / distance[None, :]
    gradient = np.zeros(values.shape, dtype=np.float64)
    degree = np.zeros(values.shape[1], dtype=np.float64)
    np.add.at(degree, source, 1)
    np.add.at(degree, destination, 1)
    for step in range(len(values)):
        np.add.at(gradient[step], source, jumps[step])
        np.add.at(gradient[step], destination, jumps[step])
    return gradient / np.maximum(degree[None, :], 1)


def measure(prediction, truth, position, edges):
    keys = ('final_mse', 'mean_mse', 'shock_region_mse', 'overshoot', 'undershoot')
    if not np.isfinite(prediction).all():
        return dict.fromkeys(keys)
    error = (prediction.astype(np.float64) - truth.astype(np.float64)) ** 2
    gradient = node_gradient_proxy(truth[-1:], edges, position)[0]
    mask = gradient >= np.quantile(gradient, .9)
    return dict(final_mse=float(error[-1].mean()), mean_mse=float(error[1:].mean()),
                shock_region_mse=float(error[-1, mask].mean()),
                overshoot=float(max(0, prediction[-1].max() - truth[-1].max())),
                undershoot=float(max(0, truth[-1].min() - prediction[-1].min())))


@torch.inference_mode()
def predict(model, truth, position, edges, alpha, dt, device):
    position = torch.as_tensor(position, device=device)
    edges = torch.as_tensor(edges, dtype=torch.long, device=device)
    state = torch.as_tensor(truth[0], device=device).clone()
    predictions = [state.cpu().numpy().copy()]
    for _ in range(len(truth) - 1):
        state = state + model(position, edges, state, alpha, dt)
        predictions.append(state.cpu().numpy().copy())
        if not np.isfinite(predictions[-1]).all():
            predictions += [np.full_like(predictions[-1], np.nan)] * (len(truth) - len(predictions))
            break
    return np.stack(predictions)


def checksum(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--checkpoint-root', type=Path, default=ROOT / 'checkpoints')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/cross_graph')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/cross_graph.json')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--smoke', action='store_true', help='One setting and trajectory; not the full experiment.')
    args = parser.parse_args()
    protocol = json.loads(args.config.read_text(encoding='utf-8'))
    if args.smoke:
        protocol.update(data_seeds=[42], knn=[4], trajectory_indices=[40])
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError('Use a new or empty output directory; existing evaluations are preserved.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
    hashes, rows = {}, []
    for seed in protocol['data_seeds']:
        dense_cache = {}
        for knn in protocol['knn']:
            directory = args.data_root / f'seed{seed}/data_scalar_knn{knn}'
            metadata_path = directory / 'metadata.json'
            metadata = json.loads(metadata_path.read_text(encoding='utf-8-sig'))
            hashes[str(metadata_path.relative_to(args.data_root))] = checksum(metadata_path)
            for key, value in dict(nx=128, ny=128, num_nodes=1024, seed=seed, knn=knn,
                                   reference_solver='weno5_ssprk3', reference_internal_cfl=.25,
                                   ood_cfl=.85, alpha=.5, jitter=.35, split_mode='trajectory').items():
                if metadata.get(key) != value:
                    raise ValueError(f'Unexpected reference setting: {key}')
            models = {}
            for name in protocol['models']:
                path = args.checkpoint_root / f'seed{seed}/scalar_knn{knn}/{name}_L4/best.pt'
                models[name], checkpoint = load_model(path, device)
                hashes[str(path.relative_to(args.checkpoint_root))] = checksum(path)
                if models[name].model_name != name or int(checkpoint['args']['processor_steps']) != 4:
                    raise ValueError('Unexpected model checkpoint')
            for index in protocol['trajectory_indices']:
                path = directory / protocol['split'] / f'ScalarBurgers_traj{index:03d}.pt'
                case = torch.load(path, map_location='cpu', weights_only=True)
                hashes[str(path.relative_to(args.data_root))] = checksum(path)
                if case['trajectory_seed'] != seed + 1009 * index or case['cfl_reference'] != protocol['snapshot_cfl']:
                    raise ValueError('Unexpected OOD trajectory')
                if index not in dense_cache:
                    settings = dict(metadata, num_frames=protocol['rollout_steps'] + 1,
                                    amplitude=metadata['ood_amplitude'], cfl=metadata['ood_cfl'])
                    dense_cache[index] = reference.simulate_reference(SimpleNamespace(**settings), seed + 1009 * index)[:2]
                dense, dt = dense_cache[index]
                original = case['field'][:protocol['rollout_steps'] + 1].numpy()
                position = case['pos'].numpy()
                sampled = reference.bilinear_sample(dense, position)
                replay_error = float(np.max(np.abs(sampled - original)))
                if replay_error > protocol['reference_replay_atol'] or not np.isclose(dt, case['dt'], rtol=1e-12, atol=1e-15):
                    raise ValueError('Regenerated reference does not reproduce the released data')
                variants = [('original_1024', position, case['edge_index'].numpy(), original)]
                for nodes in protocol['target_nodes']:
                    pos = reference.jittered_point_cloud(nodes, seed + protocol['target_graph_seed_offset'], metadata['jitter'])
                    edges = reference.periodic_knn(pos, knn, symmetrize=True)
                    variants.append((f'unseen_{nodes}', pos, edges, reference.bilinear_sample(dense, pos)))
                for condition, pos, edges, truth in variants:
                    for name, model in models.items():
                        prediction = predict(model, truth, pos, edges, metadata['alpha'], dt, device)
                        row = dict(data_seed=seed, knn=knn, model=name, condition=condition,
                                   nodes=len(pos), trajectory_index=index, snapshot_interval=dt,
                                   rollout_steps=protocol['rollout_steps'], finite=bool(np.isfinite(prediction).all()),
                                   reference_replay_max_error=replay_error)
                        row.update(measure(prediction, truth, pos, edges))
                        rows.append(row)
                print(f'Completed seed={seed}, KNN={knn}, trajectory={index}; {len(rows)} rollouts', flush=True)
    settings, pairs, summary = aggregate(rows, protocol)
    for name, records in [('case_metrics.csv', rows), ('setting_metrics.csv', settings),
                           ('paired_settings.csv', pairs), ('cross_graph_summary.csv', summary)]:
        write_csv(args.output_dir / name, records)
    record = dict(protocol=protocol, smoke_test=args.smoke, input_sha256=hashes,
                  device=str(device), torch=str(torch.__version__), numpy=np.__version__)
    (args.output_dir / 'run_record.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(f'Complete: {len(rows)} rollouts; smoke_test={args.smoke}')


if __name__ == '__main__':
    main()
