"""
train_run28.py
========================
Training script for run28: same as run25-27 (16x16 + 32x32 boxes + full GPM
swath) but with the 3-valued mask channel (+1 swath&system, -1 swath&~system,
0 no-swath) instead of a binary mask. See mcs_ml_dataset.py.

Requires swath_raw_128.npy (raw GPM swath footprint, ignoring sys_mask) in
addition to the existing pixel_labels_128.npy. Pass --build-swath-cache once
to generate it (one-time, ~same size as pixel_labels_128.npy).
"""

import os, sys, argparse, time, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)

from mcs_ml_model import (
    FractionCNNv11, N_SCALARS_V11, build_swath_raw_cache,
    META_PATH_V2, NPY_CACHE_PATH, PRECIP_CACHE_PATH,
    PIXEL_LABEL_PATH, SWATH_RAW_PATH, CHECKPOINT_DIR,
)
from mcs_ml_dataset import (
    NpyPatchDatasetV11, make_conv_weighted_sampler, train as train_model,
)


def parse_args():
    p = argparse.ArgumentParser(description='Train 3-valued-mask box+swath model (v11 / run28)')
    p.add_argument('--channels',        nargs='+', type=int,   default=[32, 64, 128, 256])
    p.add_argument('--lr',              type=float, default=3e-4)
    p.add_argument('--max-epochs',      type=int,   default=300)
    p.add_argument('--batch-size',      type=int,   default=256)
    p.add_argument('--patience',        type=int,   default=30)
    p.add_argument('--lr-patience',     type=int,   default=10)
    p.add_argument('--lr-factor',       type=float, default=0.5)
    p.add_argument('--dropout',         type=float, default=0.25)
    p.add_argument('--weight-decay',    type=float, default=1e-4)
    p.add_argument('--ema-alpha',       type=float, default=0.3)
    p.add_argument('--num-workers',     type=int,   default=4)
    p.add_argument('--run-name',        type=str,   default='run28')
    p.add_argument('--val-year',        type=int,   default=2019)
    p.add_argument('--obs-frac-min',    type=float, default=0.05)
    p.add_argument('--life-stage-filter-max', type=float, default=0.85)
    p.add_argument('--conv-weight-scale',     type=float, default=2.0)
    p.add_argument('--grad-clip',             type=float, default=1.0)
    p.add_argument('--life-stage-max',        type=float, default=1.0)
    p.add_argument('--precip-cache',    type=str,   default=PRECIP_CACHE_PATH)
    p.add_argument('--pixel-labels',    type=str,   default=PIXEL_LABEL_PATH)
    p.add_argument('--swath-raw-cache', type=str,   default=SWATH_RAW_PATH,
                   help='Path to swath_raw_128.npy (raw GPM swath footprint, '
                        'ignoring sys_mask) — new in v11.')
    p.add_argument('--build-swath-cache', action='store_true',
                   help='(Re)build swath_raw_128.npy before training (one-time).')
    # ── box / swath knobs ─────────────────────────────────────────────────────
    p.add_argument('--box-sizes',       nargs='+', type=int, default=[16, 32],
                   help='Box side lengths (square). E.g. --box-sizes 16 32')
    p.add_argument('--box-threshold',   type=float, default=0.80,
                   help='Unused for box acceptance in v11 (replaced by ">=1 '
                        '+1-pixel" rule) — kept for args.json compatibility.')
    p.add_argument('--max-retries',     type=int,   default=30)
    p.add_argument('--max-redraws',     type=int,   default=8,
                   help='If no valid box is found after max-retries, draw a '
                        'different random training sample, up to this many times.')
    p.add_argument('--full-swath-prob', type=float, default=0.333,
                   help='Probability of using the full GPM swath instead of a box. '
                        'Default 1/3 → equal weight across {16×16, 32×32, full swath}.')
    p.add_argument('--warm-start',      type=str,   default=None,
                   help='Path to a best_model.pt for warm start')
    p.add_argument('--meta',            type=str,   default=META_PATH_V2,
                   help='Path to patch_metadata_v2-style parquet (override to '
                        'train on a corrected/alternate metadata file)')
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device  : {device}')
    if device.type == 'cuda':
        print(f'GPU     : {torch.cuda.get_device_name(0)}')

    if args.build_swath_cache:
        print(f'Building swath_raw cache -> {args.swath_raw_cache}')
        build_swath_raw_cache(out_path=args.swath_raw_cache)

    run_dir = os.path.join(CHECKPOINT_DIR, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # ── metadata ──────────────────────────────────────────────────────────────
    print(f'Metadata: {args.meta}')
    meta = pd.read_parquet(args.meta)
    meta['year'] = meta['date'].str[:4].astype(int)
    train_meta = meta[meta['year'] <  args.val_year].reset_index(drop=True)
    val_meta   = meta[meta['year'] >= args.val_year].reset_index(drop=True)

    n0 = len(train_meta)
    train_meta = train_meta[train_meta['obs_frac'] >= args.obs_frac_min]
    print(f'obs_frac >= {args.obs_frac_min}: {n0:,} → {len(train_meta):,}')
    if args.life_stage_filter_max < 1.0:
        n0 = len(train_meta)
        train_meta = train_meta[train_meta['life_stage'] <= args.life_stage_filter_max]
        print(f'life_stage <= {args.life_stage_filter_max}: {n0:,} → {len(train_meta):,}')
    train_meta = train_meta.reset_index(drop=True)
    print(f'Train: {len(train_meta):,}   Val: {len(val_meta):,}')

    box_sizes = [(s, s) for s in args.box_sizes]
    print(f'Box sizes       : {box_sizes}  (acceptance: >=1 swath&system pixel in box)')
    print(f'Full-swath prob : {args.full_swath_prob:.2f}  '
          f'(each epoch ~{args.full_swath_prob*100:.0f}% of samples use full swath)')

    # ── datasets ──────────────────────────────────────────────────────────────
    ds_kwargs = dict(
        precip_cache_path = args.precip_cache,
        pixel_label_path  = args.pixel_labels,
        swath_raw_path    = args.swath_raw_cache,
        life_stage_max    = args.life_stage_max,
        box_sizes         = box_sizes,
        box_threshold     = args.box_threshold,
        max_retries       = args.max_retries,
        max_redraws       = args.max_redraws,
        full_swath_prob   = args.full_swath_prob,
    )
    train_ds = NpyPatchDatasetV11(train_meta, augment=True,  **ds_kwargs)
    val_ds   = NpyPatchDatasetV11(val_meta,   augment=False, **ds_kwargs)

    sampler = make_conv_weighted_sampler(train_meta, args.conv_weight_scale)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, pin_memory=(device.type == 'cuda'),
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == 'cuda'),
        persistent_workers=(args.num_workers > 0),
    )
    print(f'Train batches: {len(train_loader)}  Val batches: {len(val_loader)}')

    # ── model ─────────────────────────────────────────────────────────────────
    channels = tuple(args.channels)
    model    = FractionCNNv11(channels=channels, dropout=args.dropout,
                               n_scalars=N_SCALARS_V11, in_channels=7)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'FractionCNNv11{channels}  —  {n_params:,} params')

    if args.warm_start:
        ckpt = torch.load(args.warm_start, map_location='cpu')
        model.load_state_dict(ckpt['model_state_dict'])
        print(f'Warm-started from {args.warm_start}')

    # ── train ─────────────────────────────────────────────────────────────────
    t0 = time.time()
    history = train_model(
        model, train_loader, val_loader,
        device=device, lr=args.lr, weight_decay=args.weight_decay,
        max_epochs=args.max_epochs, patience=args.patience,
        lr_factor=args.lr_factor, lr_patience=args.lr_patience,
        ema_alpha=args.ema_alpha, checkpoint_dir=run_dir,
        grad_clip=args.grad_clip,
    )
    print(f'Total training time: {(time.time()-t0)/60:.1f} min')

    with open(os.path.join(run_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    # ── training curves ───────────────────────────────────────────────────────
    epochs  = range(1, len(history['train_loss']) + 1)
    best_ep = int(np.argmin(history['val_loss'])) + 1
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history['train_loss'], label='train')
    axes[0].plot(epochs, history['val_loss'],   label='val')
    axes[0].axvline(best_ep, color='k', lw=1, ls='--', alpha=0.5, label=f'best ep {best_ep}')
    axes[0].set(xlabel='Epoch', ylabel='Loss', title='Loss'); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, history['train_mae'], label='train')
    axes[1].plot(epochs, history['val_mae'],   label='val')
    axes[1].set(xlabel='Epoch', ylabel='MAE', title='MAE'); axes[1].legend(); axes[1].grid(alpha=0.3)
    plt.suptitle(f'{args.run_name}  boxes={args.box_sizes}  '
                 f'full_swath_prob={args.full_swath_prob:.2f}  (3-valued mask)', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, 'training_curves.png'), dpi=150)
    plt.close()
    print('Done.')


if __name__ == '__main__':
    main()
