"""Prepare, train with torchrun/DDP, and export held-out forecast trajectories."""
import argparse
import json
import os
from pathlib import Path
import random
import platform
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from .data import Windows, prepare, validate_splits
from .artifacts import artifact
from .calibration import ResidualCalibration, forecast_location_scale
from .model import PatchQuantile, pinball


def infer(model, loader, device):
    model.eval()
    predictions, truths, series, origins = [], [], [], []
    with torch.no_grad():
        for x, y, s, t in loader:
            predictions.append(model(x.to(device)).cpu().numpy())
            truths.append(y.numpy()); series.append(s.numpy()); origins.append(t.numpy())
    return dict(prediction=np.concatenate(predictions), truth=np.concatenate(truths),
                series=np.concatenate(series), origin=np.concatenate(origins))


def metrics(data, quantiles):
    p, y = data['prediction'], data['truth']
    mid = list(quantiles).index(0.5)
    error = y[..., None] - p
    interval = (y >= p[..., 0]) & (y <= p[..., -1])
    return {'mae': float(np.abs(y-p[..., mid]).mean()),
            'pinball': float(np.maximum(np.array(quantiles)*error, (np.array(quantiles)-1)*error).mean()),
            'coverage_by_quantile': (y[..., None] <= p).mean(axis=(0, 1, 2)).tolist(),
            'interval_coverage': float(interval.mean()),
            'interval_coverage_by_channel': interval.mean(axis=(0, 1)).tolist(),
            'interval_width': float((p[..., -1] - p[..., 0]).mean()),
            'mae_by_channel': np.abs(y-p[..., mid]).mean(axis=(0, 1)).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'train'])
    parser.add_argument('--data', default='data')
    parser.add_argument('--cache', default='results/prepared.npz')
    parser.add_argument('--config', default='configs/patchtst.json')
    parser.add_argument('--output', default='results/patchtst', help='Output filename prefix')
    parser.add_argument('--patch-lengths', type=int, nargs='+')
    parser.add_argument('--level-context', action='store_true',
                        help='Add past-window level, variability and latest value to patch features')
    parser.add_argument('--smoke', action='store_true', help='Small synthetic smoke run; not scientific results')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.data, args.cache)
        return
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    if args.patch_lengths:
        config['patch_lengths'] = args.patch_lengths
    if args.level_context:
        config['level_context'] = True
    if args.smoke:
        config.update(context=48, horizon=12, patch_lengths=[6, 12], d_model=16,
                      heads=2, layers=1, batch_size=8, epochs=1, train_stride=24, eval_stride=24)
    validate_splits(config)
    if 0.5 not in config['quantiles']:
        raise ValueError('Median quantile required')
    rank, world, local = (int(os.environ.get(k, default)) for k, default in
                          [('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0')])
    cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device(f'cuda:{local}' if cuda else 'cpu')
    if cuda:
        torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group('nccl' if cuda else 'gloo',
                                init_method=os.environ.get('DIST_INIT_METHOD', 'env://'),
                                rank=rank, world_size=world)
    try:
        random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
        torch.set_num_threads(max(1, int(os.environ.get('OMP_NUM_THREADS', '2'))))
        output = Path(args.output)
        checkpoint_path = artifact(output, 'best.pt')
        if checkpoint_path.exists():
            raise FileExistsError(f'{checkpoint_path} already exists; choose another prefix')
        if rank == 0:
            output.parent.mkdir(parents=True, exist_ok=True)
        if world > 1:
            dist.barrier()
        if args.smoke:
            # Deterministic, self-contained training/data-path check on every rank.
            cache = artifact(output, 'synthetic.npz')
            if rank == 0:
                payload = {}
                for year in sum([config[k] for k in ('train_years','val_years','test_years')], []):
                    rng = np.random.default_rng(year)
                    a = rng.uniform(0, 1, (240, 6)).astype('float32')
                    a[:, 4:] *= 100
                    payload[str(year)] = a
                np.savez_compressed(cache, **payload)
            if world > 1:
                dist.barrier()
        else:
            cache = Path(args.cache)
        datasets = {split: Windows(cache, config[f'{split}_years'], config['context'], config['horizon'],
                    stride=config['train_stride'] if split == 'train' else config['eval_stride'],
                    limit=32 if args.smoke else None) for split in ('train', 'val', 'test')}
        sampler = DistributedSampler(datasets['train'], shuffle=True, seed=config['seed']) if world > 1 else None
        train_loader = DataLoader(datasets['train'], batch_size=config['batch_size'], sampler=sampler,
                                  shuffle=sampler is None, num_workers=0, pin_memory=cuda)
        val_subset = Subset(datasets['val'], list(range(rank, len(datasets['val']), world)))
        val_loader = DataLoader(val_subset, batch_size=config['batch_size'])
        model = PatchQuantile(**config).to(device)
        network = DDP(model, device_ids=[local] if cuda else None) if world > 1 else model
        optimizer = torch.optim.AdamW(network.parameters(), lr=config['lr'])
        best, stale, history = float('inf'), 0, []
        for epoch in range(config['epochs']):
            if sampler is not None:
                sampler.set_epoch(epoch)
            network.train()
            total = torch.zeros(2, dtype=torch.float64, device=device)
            for x, y, _, _ in train_loader:
                optimizer.zero_grad(set_to_none=True)
                loss = pinball(network(x.to(device)), y.to(device), config['quantiles'])
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
                optimizer.step()
                total[0] += loss.detach().double() * len(x); total[1] += len(x)
            model.eval()
            validation = torch.zeros(2, dtype=torch.float64, device=device)
            with torch.no_grad():
                for x, y, _, _ in val_loader:
                    loss = pinball(model(x.to(device)), y.to(device), config['quantiles'])
                    validation[0] += loss.double() * len(x); validation[1] += len(x)
            if world > 1:
                dist.all_reduce(total); dist.all_reduce(validation)
            score = (validation[0] / validation[1]).item()
            row = {'epoch': epoch+1, 'train_pinball': (total[0]/total[1]).item(), 'val_pinball': score}
            history.append(row)
            if rank == 0:
                print(json.dumps(row), flush=True)
            if score < best:
                best, stale = score, 0
                if rank == 0:
                    torch.save({'model': model.state_dict(), 'config': config}, checkpoint_path)
            else:
                stale += 1
            if stale >= config['patience']:
                break
        if world > 1:
            dist.barrier()
        if rank == 0:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
            model.load_state_dict(checkpoint['model'])
            summary = {}
            calibrations = {}
            for split in ('val', 'test'):
                dataset = datasets[split]
                # Full contiguous test origins are needed by hourly rolling dispatch.
                if split == 'test' and not args.smoke:
                    dataset = Windows(cache, config['test_years'], config['context'], config['horizon'])
                data = infer(model, DataLoader(dataset, batch_size=config['batch_size']), device)
                # Seasonal persistence baseline: only past values, no fitted parameters.
                period = min(24, config['context'])
                offsets = np.arange(config['horizon']) % period - period
                baseline = np.empty_like(data['truth'])
                for series, array in enumerate(dataset.arrays):
                    mask = data['series'] == series
                    indices = data['origin'][mask, None] + offsets
                    baseline[mask] = array[indices, :4]
                data['persistence'] = baseline
                data['quantiles'] = np.array(config['quantiles'])
                data['years'] = np.array(config[f'{split}_years'])
                data['validation_stride'] = np.array(config['eval_stride'])
                data['validation_first_origin'] = np.array(config['context'])
                np.savez_compressed(artifact(output, f'{split}_forecasts.npz'), **data)
                summary[split] = metrics(data, config['quantiles'])
                summary[split]['persistence_mae'] = float(np.abs(data['truth']-baseline).mean())
                if split == 'val':
                    calibrations = {source: ResidualCalibration(data, source, config['quantiles'])
                                    for source in ('model', 'persistence')}
                else:
                    for source, calibration in calibrations.items():
                        location, scale = forecast_location_scale(data, source)
                        calibrated = calibration.marginal_values(location, scale, data['origin'])
                        summary[split][f'{source}_calibrated'] = metrics(
                            {**data, 'prediction': np.moveaxis(calibrated, 1, -1)}, config['quantiles'])
                    summary[split]['calibration_pooled_origin_hours'] = calibrations['model'].pooled_hours
            manifest = None
            if cache.is_dir():
                legacy_manifest = cache / 'manifest.json'
                if legacy_manifest.exists():
                    manifest = json.loads(legacy_manifest.read_text(encoding='utf-8'))
            else:
                with np.load(cache) as archive:
                    if 'manifest' in archive:
                        manifest = json.loads(archive['manifest'].item())
            payload = {'config': config, 'history': history, 'metrics': summary,
                       'parameters': sum(v.numel() for v in model.parameters()),
                       'world_size': world, 'torch': torch.__version__, 'python': platform.python_version(),
                       'smoke_only': args.smoke, 'source_manifest': manifest}
            artifact(output, 'results.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
