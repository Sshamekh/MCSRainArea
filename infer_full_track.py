"""
infer_full_track.py
=========================
First validation pass for full-track inference (Run25 / FractionCNNv10).

For the first N_SAMPLES timesteps of year 2015 in `full_track_meta.parquet`:
  1. Run the model with mask = whole 128x128 patch ("full-patch" prediction).
     This is the mode used for the ~96% of timesteps with no GPM overpass.
  2. For the subset of those timesteps that ALSO appear in the GPM training
     metadata (patch_metadata_v2.parquet), additionally run the model with
     the real GPM swath mask ("in-distribution" prediction) and record the
     GPM-derived ground-truth fractions.

This lets us compare, for the same scenes:
  - ground truth (conv_obs, strat_obs, norain_obs)            — from GPM
  - in-distribution prediction (conv_pred_gpm, ...)           — GPM-mask input
  - full-patch prediction (conv_pred_full, ...)                — whole-patch input
                                                                   (the mode used
                                                                   everywhere else)

Output
------
  full_track_predictions_2015.parquet

Usage
-----
    python infer_full_track.py --n-samples 30000
    python infer_full_track.py --n-samples 30000 --run-name run25
"""

import os
import sys
import math
import argparse

import numpy as np
import pandas as pd
import torch

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)

from mcs_ml_model import (
    FractionCNNv10, N_SCALARS_V10,
    CHECKPOINT_DIR, META_PATH_V2, NPY_CACHE_PATH,
    PRECIP_CACHE_PATH, PIXEL_LABEL_PATH,
    TB_MIN, TB_MAX, _THRESH_COLD, _THRESH_MOD, _TB_MCS_THRESH,
)
from mcs_ml_model import DATA_DIR


# ─────────────────────────────────────────────────────────────────────────────
# Sample → (input, scalars, obs_frac)
# ─────────────────────────────────────────────────────────────────────────────

def build_sample(tb3, prec3, mask, row):
    """tb3, prec3: (3,128,128) float arrays.  mask: (128,128) {0,1}."""
    tb_norm   = np.clip((tb3   - TB_MIN) / (TB_MAX - TB_MIN), 0.0, 1.0).astype('float32')
    prec_norm = np.clip(prec3, 0.0, 1.0).astype('float32')
    mcs_fp    = tb_norm[1] < _TB_MCS_THRESH

    n_mask   = max(int(mask.sum()), 1)
    mcs_in   = int((mask.astype(bool) & mcs_fp).sum())
    obs_frac = mcs_in / n_mask

    inp = np.concatenate([tb_norm, prec_norm, mask[None].astype('float32')], axis=0)

    log_lt = math.log(float(row['total_lifetime_h']) + 1.0) / 5.0
    log_pk = math.log(max(float(row['peak_area_km2']), 1.0)) / 12.0
    rel_sz = float(row['A_km2']) / max(float(row['peak_area_km2']), 1.0)

    hour    = float(row['utc_hour_flag'])
    tod_sin = math.sin(2 * math.pi * hour / 24)
    tod_cos = math.cos(2 * math.pi * hour / 24)
    doy     = float(row['doy'])
    toy_sin = math.sin(2 * math.pi * doy / 365)
    toy_cos = math.cos(2 * math.pi * doy / 365)
    lat     = float(row['center_lat']) / 90.0
    lon_rad = float(row['center_lon']) * math.pi / 180.0
    lon_sin = math.sin(lon_rad)
    lon_cos = math.cos(lon_rad)
    is_land = float(row['is_land'])

    tb_t      = tb_norm[1]
    tb_mean   = float(tb_t.mean())
    tb_std    = float(tb_t.std())
    frac_cold = float((tb_t < _THRESH_COLD).mean())
    frac_mod  = float(((tb_t >= _THRESH_COLD) & (tb_t < _THRESH_MOD)).mean())
    frac_warm = float((tb_t >= _THRESH_MOD).mean())

    scalars = np.array([
        float(row['life_stage']), log_lt, log_pk, rel_sz, obs_frac,
        tod_sin, tod_cos, toy_sin, toy_cos,
        lat, lon_sin, lon_cos, is_land,
        tb_mean, tb_std, frac_cold, frac_mod, frac_warm,
    ], dtype='float32')

    return inp, scalars, obs_frac


def run_model(model, device, inputs, scalars, batch_size=256, verbose=True):
    """inputs: (N,7,128,128), scalars: (N,18) -> (N,2) [conv, strat]."""
    import time
    N = len(inputs)
    preds = []
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, N, batch_size):
            tb = torch.from_numpy(inputs[s:s + batch_size]).to(device)
            sc = torch.from_numpy(scalars[s:s + batch_size]).to(device)
            preds.append(model(tb, sc).cpu().numpy())
            done = min(s + batch_size, N)
            if verbose and ((s // batch_size) % 10 == 0 or done == N):
                rate = done / (time.time() - t0)
                print(f'    inference {done:,} / {N:,}  ({rate:.0f} samples/s)', flush=True)
    return np.concatenate(preds, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--year',       type=int, default=2015)
    p.add_argument('--n-samples',  type=int, default=30000)
    p.add_argument('--run-name',   type=str, default='run25')
    p.add_argument('--data-dir',   type=str, default=DATA_DIR)
    p.add_argument('--out',        type=str, default=None)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--meta',       type=str, default=META_PATH_V2,
                   help='Path to patch_metadata_v2-style parquet, used for the '
                        'GPM-overlap ground-truth (conv_obs/strat_obs/norain_obs) '
                        'columns — override to match a corrected metadata file.')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # ── load model ────────────────────────────────────────────────────────────
    import json
    run_dir = os.path.join(CHECKPOINT_DIR, args.run_name)
    with open(os.path.join(run_dir, 'args.json')) as f:
        run_args = json.load(f)
    channels       = tuple(run_args['channels'])
    dropout        = run_args.get('dropout', 0.25)
    life_stage_max = run_args.get('life_stage_max', 1.0)

    model = FractionCNNv10(channels=channels, dropout=dropout,
                            n_scalars=N_SCALARS_V10, in_channels=7)
    ckpt = torch.load(os.path.join(run_dir, 'best_model.pt'), map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()
    print(f'Loaded {args.run_name}  (epoch {ckpt.get("epoch", "?")}, '
          f'val_loss={ckpt.get("val_loss", float("nan")):.5f})')

    # ── full-track metadata + caches ─────────────────────────────────────────
    print('\nLoading full-track metadata …')
    full_meta = pd.read_parquet(os.path.join(args.data_dir, 'full_track_meta.parquet'))
    full_meta = full_meta[full_meta['year'] == args.year].sort_values('idx').reset_index(drop=True)
    full_meta = full_meta.head(args.n_samples).reset_index(drop=True)
    print(f'  {len(full_meta):,} samples from year {args.year}')

    tb_full   = np.load(os.path.join(args.data_dir, f'tb_patches_full_128_{args.year}.npy'),     mmap_mode='r')
    prec_full = np.load(os.path.join(args.data_dir, f'precip_patches_full_128_{args.year}.npy'), mmap_mode='r')

    # ── full-patch inference (mask = whole 128x128) ──────────────────────────
    print('\nRunning full-patch inference …')
    whole_mask = np.ones((128, 128), dtype='float32')

    N = len(full_meta)
    obs_frac_full = np.empty(N, dtype='float32')
    pred_chunks = []

    chunk_size = 2000
    import time
    t0 = time.time()
    for c0 in range(0, N, chunk_size):
        c1 = min(c0 + chunk_size, N)
        n  = c1 - c0
        inputs  = np.empty((n, 7, 128, 128), dtype='float32')
        scalars = np.empty((n, N_SCALARS_V10), dtype='float32')
        for j, row in enumerate(full_meta.iloc[c0:c1].itertuples()):
            idx = int(row.idx)
            tb3   = tb_full[idx].astype('float32')
            prec3 = prec_full[idx].astype('float32')
            inp, sc, of = build_sample(tb3, prec3, whole_mask, row._asdict())
            inputs[j]  = inp
            scalars[j] = sc
            obs_frac_full[c0 + j] = of
        pred_chunks.append(run_model(model, device, inputs, scalars, args.batch_size))
        rate = c1 / (time.time() - t0)
        print(f'  {c1:,} / {N:,}  ({rate:.0f} samples/s)', flush=True)

    pred_full = np.concatenate(pred_chunks, axis=0)
    full_meta['obs_frac_full']  = obs_frac_full
    full_meta['conv_pred_full']  = pred_full[:, 0]
    full_meta['strat_pred_full'] = pred_full[:, 1]
    full_meta['norain_pred_full'] = 1.0 - pred_full[:, 0] - pred_full[:, 1]
    print(f'  done. mean conv={pred_full[:,0].mean():.3f}  '
          f'strat={pred_full[:,1].mean():.3f}')

    # ── GPM-overlap subset: in-distribution prediction + ground truth ────────
    print('\nMatching against GPM training metadata …')
    print(f'Metadata: {args.meta}')
    gpm_meta = pd.read_parquet(args.meta)

    full_meta['_key_hour'] = full_meta['utc_hour_flag'].round(1)
    gpm_meta['_key_hour']  = gpm_meta['utc_hour_flag'].round(1)
    gpm_meta['_key_date']  = gpm_meta['date'].astype(str).str[:8]
    full_meta['_key_date'] = full_meta['date'].astype(str).str[:8]

    gpm_lookup = gpm_meta.set_index(['dcs_id', '_key_date', '_key_hour'])
    gpm_lookup = gpm_lookup[~gpm_lookup.index.duplicated(keep='first')]

    keys = list(zip(full_meta['dcs_id'], full_meta['_key_date'], full_meta['_key_hour']))
    has_gpm = np.array([k in gpm_lookup.index for k in keys])
    print(f'  {has_gpm.sum():,} / {len(full_meta):,} samples ({100*has_gpm.mean():.1f}%) '
          f'have a GPM-overlap match')

    full_meta['has_gpm']        = has_gpm
    full_meta['conv_obs']       = np.nan
    full_meta['strat_obs']      = np.nan
    full_meta['norain_obs']     = np.nan
    full_meta['obs_frac_gpm']   = np.nan
    full_meta['conv_pred_gpm']  = np.nan
    full_meta['strat_pred_gpm'] = np.nan
    full_meta['norain_pred_gpm'] = np.nan

    if has_gpm.any():
        tb_train   = np.load(NPY_CACHE_PATH,     mmap_mode='r')
        prec_train = np.load(PRECIP_CACHE_PATH,  mmap_mode='r')
        pix_train  = np.load(PIXEL_LABEL_PATH,   mmap_mode='r')

        gpm_idx_rows = np.where(has_gpm)[0]
        Ng = len(gpm_idx_rows)
        inputs_g  = np.empty((Ng, 7, 128, 128), dtype='float32')
        scalars_g = np.empty((Ng, N_SCALARS_V10), dtype='float32')
        obs_frac_g = np.empty(Ng, dtype='float32')

        for j, i in enumerate(gpm_idx_rows):
            row = full_meta.iloc[i]
            key = (row['dcs_id'], row['_key_date'], row['_key_hour'])
            gpm_row = gpm_lookup.loc[key]
            hi = int(gpm_row['idx'])

            tb3   = tb_train[hi].astype('float32')
            prec3 = np.array(prec_train[hi], dtype='float32')
            pix   = np.array(pix_train[hi],  dtype='int8')
            swath_mask = (pix > 0).astype('float32')

            inp, sc, of = build_sample(tb3, prec3, swath_mask, gpm_row)
            inputs_g[j]  = inp
            scalars_g[j] = sc
            obs_frac_g[j] = of

            full_meta.loc[i, 'conv_obs']   = float(gpm_row['conv_frac'])
            full_meta.loc[i, 'strat_obs']  = float(gpm_row['strat_frac'])
            full_meta.loc[i, 'norain_obs'] = 1.0 - float(gpm_row['conv_frac']) - float(gpm_row['strat_frac'])

            if (j + 1) % 1000 == 0:
                print(f'  built {j+1:,} / {Ng:,}', flush=True)

        pred_gpm = run_model(model, device, inputs_g, scalars_g, args.batch_size)
        full_meta.loc[gpm_idx_rows, 'obs_frac_gpm']    = obs_frac_g
        full_meta.loc[gpm_idx_rows, 'conv_pred_gpm']   = pred_gpm[:, 0]
        full_meta.loc[gpm_idx_rows, 'strat_pred_gpm']  = pred_gpm[:, 1]
        full_meta.loc[gpm_idx_rows, 'norain_pred_gpm'] = 1.0 - pred_gpm[:, 0] - pred_gpm[:, 1]

    full_meta = full_meta.drop(columns=['_key_hour', '_key_date'])

    # ── save ──────────────────────────────────────────────────────────────────
    out_path = args.out or os.path.join(args.data_dir, f'full_track_predictions_{args.year}.parquet')
    full_meta.to_parquet(out_path, index=False)
    print(f'\nSaved → {out_path}  ({len(full_meta):,} rows)')


if __name__ == '__main__':
    main()
