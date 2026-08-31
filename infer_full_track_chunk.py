"""
infer_full_track_chunk.py
==============================
Full-DATASET inference (run28 / FractionCNNv11, 3-valued mask) using the
tilt-aligned CHUNK method — the entire TOOCAN track, including the vast
majority of systems that have NO GPM/DPR overpass.

Off-overpass systems have no real swath of their own, so a swath is BORROWED
from a deck of real GPM swath footprints and laid over the system; the
un-observed remainder is split into a few contiguous, swath-parallel chunks
(see `chunk_remainder` in infer_overpass_compare.py) and each chunk is
inferred separately, then combined with the observed piece by pixel-count-
weighted averaging into one whole-system estimate.

System reference (--system)
---------------------------
The chunk remainder needs a system footprint. Two choices, run separately so the
paper can compare them:

  --system mcs_fp   (default) Tb<270K cold-shield proxy, computed on the fly —
                    available for every system. Remainder = mcs_fp ∖ (swath∩mcs_fp).
  --system sys_mask the TOOCAN tracking boundary. Step E (all systems) reads the
                    full-track cache sys_mask_full_128_{year}.npy (built by
                    build_full_track_cache.py --sys-mask-only); step T (overpass)
                    reads the H5 cache sys_mask_128.npy, which shares geometry with
                    tb_train / swath_raw_train. The 270K shield drags in a lot of
                    non-raining anvil, so sys_mask gives a tighter, more faithful
                    system — expect markedly higher agreement with GT.

Output base encodes the choice: full_track_chunk_predictions_{system}_{year}.parquet.

What is computed
----------------
For ALL systems (step E): K borrowed swaths are drawn from the deck; for each,
the borrowed-mask observed piece + chunked remainder are inferred and combined.
The K per-mask whole-system estimates give an ensemble — its MEAN is the
prediction and its STD is the sensitivity to which swath was borrowed. All K
per-mask predictions are also stored (conv_pred_chunk_k0 … k{K-1}).

For the GPM-overlap subset (step T) we additionally store the ground truth
(conv_obs / strat_obs) and the TRUE-mask chunk prediction (the system's own
real swath as the observed piece), so the K-mask spread can be validated
against truth.

Output
------
  full_track_chunk_predictions_{system}_{year}.parquet                    (single-shot)
  full_track_chunk_predictions_{system}_{year}_rowsSSSSSSS-EEEEEEE.parquet (sharded)

Sharding + resume as in infer_full_track.py (per-shard row range,
resumable `<out>.checkpoint.npz` written every --checkpoint-every chunks).

Usage
-----
    # run once per system reference to compare them in the paper
    python infer_full_track_chunk.py --year 2015 --n-samples 1000000 \
        --row-start 0 --row-end 100000 --K 10 --system mcs_fp
    python infer_full_track_chunk.py --year 2015 --n-samples 1000000 \
        --row-start 0 --row-end 100000 --K 10 --system sys_mask
"""

import os
import sys
import time
import argparse

import numpy as np
import pandas as pd
import torch

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)

from mcs_ml_model import (
    N_SCALARS_V11, META_PATH_V2, NPY_CACHE_PATH,
    PRECIP_CACHE_PATH, PIXEL_LABEL_PATH, SWATH_RAW_PATH,
    TB_MIN, TB_MAX, _TB_MCS_THRESH,
)
from mcs_ml_model import DATA_DIR

# Reuse the chunk machinery + run28 loader from the compare script verbatim.
from infer_overpass_compare import (
    load_model, batch_predict, fill_mask,
    chunk_remainder, combine_chunks, build_good_swath_library,
)

MODE = 'split'   # run28 = 3-valued mask


# ─────────────────────────────────────────────────────────────────────────────
# One candidate swath per system → observed piece + chunked remainder
# ─────────────────────────────────────────────────────────────────────────────

def chunk_predict_one_mask(model, device, tb3_list, prec3_list, sysfp_list,
                            cand_shapes, rows_dicts, batch_size,
                            max_chunks, close_iters, min_chunk_px):
    """cand_shapes[j]: bool swath footprint for system j (true or borrowed).
    sysfp_list[j]: the system footprint (mcs_fp). Returns (combined (n,2),
    n_chunks (n,))."""
    n = len(tb3_list)
    obs_masks = [fill_mask(cand_shapes[j], sysfp_list[j], MODE) for j in range(n)]
    obs_preds = batch_predict(model, device, MODE, tb3_list, prec3_list,
                               obs_masks, rows_dicts, batch_size)

    covered, chunks = [], []
    for j in range(n):
        cov, chs = chunk_remainder(cand_shapes[j], sysfp_list[j],
                                    max_chunks, close_iters, min_chunk_px)
        covered.append(cov)
        chunks.append(chs)
    n_chunks = np.array([len(c) for c in chunks], dtype='float32')

    combined = combine_chunks(obs_preds, covered, chunks, model, device, MODE,
                               tb3_list, prec3_list, sysfp_list, rows_dicts, batch_size)
    return combined, n_chunks


def mcs_fp_of(tb3):
    tb_norm = np.clip((tb3 - TB_MIN) / (TB_MAX - TB_MIN), 0.0, 1.0)
    return tb_norm[1] < _TB_MCS_THRESH


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--year',            type=int,   default=2015)
    p.add_argument('--n-samples',       type=int,   default=30000)
    p.add_argument('--run-name',        type=str,   default='run28')
    p.add_argument('--system',          type=str,   default='mcs_fp',
                   choices=['mcs_fp', 'sys_mask'],
                   help="System footprint for the chunk remainder. 'mcs_fp' = Tb<270K "
                        "proxy (available everywhere). 'sys_mask' = TOOCAN tracking "
                        "boundary (needs sys_mask_full_128_{year}.npy from "
                        "build_full_track_cache.py --sys-mask-only).")
    p.add_argument('--data-dir',        type=str,   default=DATA_DIR)
    p.add_argument('--out',             type=str,   default=None)
    p.add_argument('--batch-size',      type=int,   default=256)
    p.add_argument('--chunk-size',      type=int,   default=1000)
    p.add_argument('--K',               type=int,   default=10,
                   help='number of borrowed swaths per system (ensemble / sensitivity).')
    p.add_argument('--library-size',    type=int,   default=1000)
    p.add_argument('--good-swath-min',  type=float, default=0.30,
                   help='min obs_frac for a swath to enter the borrow deck.')
    p.add_argument('--max-chunks',      type=int,   default=4)
    p.add_argument('--close-iters',     type=int,   default=2)
    p.add_argument('--min-chunk-px',    type=int,   default=15)
    p.add_argument('--seed',            type=int,   default=42)
    p.add_argument('--row-start',       type=int,   default=0)
    p.add_argument('--row-end',         type=int,   default=None)
    p.add_argument('--checkpoint-every', type=int,  default=10)
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    model = load_model(args.run_name, device)

    # ── full-track metadata + caches ─────────────────────────────────────────
    print('\nLoading full-track metadata …')
    full_meta = pd.read_parquet(os.path.join(args.data_dir, 'full_track_meta.parquet'))
    full_meta = full_meta[full_meta['year'] == args.year].sort_values('idx').reset_index(drop=True)
    full_meta = full_meta.head(args.n_samples).reset_index(drop=True)
    print(f'  {len(full_meta):,} samples from year {args.year}')

    row_end = args.row_end if args.row_end is not None else len(full_meta)
    is_sharded = not (args.row_start == 0 and row_end == len(full_meta))
    full_meta = full_meta.iloc[args.row_start:row_end].reset_index(drop=True)
    print(f'  shard rows [{args.row_start:,}:{row_end:,})  -> {len(full_meta):,} rows '
          f'{"(sharded)" if is_sharded else "(full)"}')

    base = f'full_track_chunk_predictions_{args.system}_{args.year}'
    if args.out:
        out_path = args.out
    elif is_sharded:
        out_path = os.path.join(args.data_dir, f'{base}_rows{args.row_start:07d}-{row_end:07d}.parquet')
    else:
        out_path = os.path.join(args.data_dir, f'{base}.parquet')
    ckpt_path = out_path + '.checkpoint.npz'

    tb_full   = np.load(os.path.join(args.data_dir, f'tb_patches_full_128_{args.year}.npy'),     mmap_mode='r')
    prec_full = np.load(os.path.join(args.data_dir, f'precip_patches_full_128_{args.year}.npy'), mmap_mode='r')

    # ── GPM training caches + metadata (true-mask reference + borrow deck) ────
    print('\nLoading GPM training metadata + caches …')
    gpm_meta        = pd.read_parquet(META_PATH_V2)
    tb_train        = np.load(NPY_CACHE_PATH,    mmap_mode='r')
    prec_train      = np.load(PRECIP_CACHE_PATH, mmap_mode='r')
    pix_train       = np.load(PIXEL_LABEL_PATH,  mmap_mode='r')   # unused directly; kept for parity
    swath_raw_train = np.load(SWATH_RAW_PATH,    mmap_mode='r')

    # ── system-footprint caches (only when --system sys_mask) ────────────────
    sysmask_full = sysmask_h5 = None
    if args.system == 'sys_mask':
        # full-track geometry (step E) + H5 geometry (step T, matches tb_train/swath)
        sysmask_full = np.load(os.path.join(args.data_dir, f'sys_mask_full_128_{args.year}.npy'),
                               mmap_mode='r')
        sysmask_h5   = np.load(os.path.join(args.data_dir, 'sys_mask_128.npy'), mmap_mode='r')
        print(f'  system = sys_mask (TOOCAN tracking boundary): '
              f'full-track {sysmask_full.shape}, H5 {sysmask_h5.shape}')
    else:
        print('  system = mcs_fp (Tb<270K proxy)')

    print(f'\nBuilding borrow deck (obs_frac >= {args.good_swath_min}) …')
    good_shapes, good_widths, good_src_idx, good_src_obsfrac = build_good_swath_library(
        swath_raw_train, gpm_meta, args.library_size, args.good_swath_min, args.seed)
    print(f'  {len(good_shapes):,} swaths,  mean width={good_widths.mean():.1f}px')

    # ── GPM-overlap matching (same keys as v2) ───────────────────────────────
    print('\nMatching against GPM training metadata …')
    full_meta['_key_hour'] = full_meta['utc_hour_flag'].round(1)
    gpm_meta['_key_hour']  = gpm_meta['utc_hour_flag'].round(1)
    gpm_meta['_key_date']  = gpm_meta['date'].astype(str).str[:8]
    full_meta['_key_date'] = full_meta['date'].astype(str).str[:8]
    gpm_lookup = gpm_meta.set_index(['dcs_id', '_key_date', '_key_hour'])
    gpm_lookup = gpm_lookup[~gpm_lookup.index.duplicated(keep='first')]

    keys = list(zip(full_meta['dcs_id'], full_meta['_key_date'], full_meta['_key_hour']))
    has_gpm = np.array([k in gpm_lookup.index for k in keys])
    full_meta['has_gpm'] = has_gpm
    print(f'  {has_gpm.sum():,} / {len(full_meta):,} ({100*has_gpm.mean():.1f}%) have a GPM-overlap match')

    overlap_cols = ['conv_obs', 'strat_obs', 'norain_obs',
                    'conv_pred_chunk_true', 'strat_pred_chunk_true', 'norain_pred_chunk_true',
                    'n_chunks_true']
    for c in overlap_cols:
        full_meta[c] = np.nan

    # ──────────────────────────────────────────────────────────────────────────
    # Step T: GPM-overlap subset — ground truth + TRUE-mask chunk prediction
    # ──────────────────────────────────────────────────────────────────────────
    if has_gpm.any():
        print('\n[GPM subset] Step T: ground truth + true-mask chunk prediction …')
        gpm_idx_rows = np.where(has_gpm)[0]

        tb3_list, prec3_list, sysfp_list, true_shapes, rows_dicts = [], [], [], [], []
        for i in gpm_idx_rows:
            row = full_meta.iloc[i]
            key = (row['dcs_id'], row['_key_date'], row['_key_hour'])
            gpm_row = gpm_lookup.loc[key]
            hi = int(gpm_row['idx'])

            tb3   = tb_train[hi].astype('float32')
            tb3_list.append(tb3)
            prec3_list.append(np.array(prec_train[hi], dtype='float32'))
            # H5-geometry sys_mask aligns with tb_train[hi]/swath_raw_train[hi]
            sysfp = (np.array(sysmask_h5[hi]) > 0) if args.system == 'sys_mask' else mcs_fp_of(tb3)
            sysfp_list.append(sysfp)
            true_shapes.append(np.array(swath_raw_train[hi]) > 0)
            rows_dicts.append(row.to_dict())

            full_meta.loc[i, 'conv_obs']   = float(gpm_row['conv_frac'])
            full_meta.loc[i, 'strat_obs']  = float(gpm_row['strat_frac'])
            full_meta.loc[i, 'norain_obs'] = 1.0 - float(gpm_row['conv_frac']) - float(gpm_row['strat_frac'])

        combined, n_chunks = chunk_predict_one_mask(
            model, device, tb3_list, prec3_list, sysfp_list, true_shapes, rows_dicts,
            args.batch_size, args.max_chunks, args.close_iters, args.min_chunk_px)
        full_meta.loc[gpm_idx_rows, 'conv_pred_chunk_true']   = combined[:, 0]
        full_meta.loc[gpm_idx_rows, 'strat_pred_chunk_true']  = combined[:, 1]
        full_meta.loc[gpm_idx_rows, 'norain_pred_chunk_true'] = 1.0 - combined[:, 0] - combined[:, 1]
        full_meta.loc[gpm_idx_rows, 'n_chunks_true']          = n_chunks

    full_meta = full_meta.drop(columns=['_key_hour', '_key_date'])

    # ──────────────────────────────────────────────────────────────────────────
    # Step E: ALL systems — K borrowed swaths (chunk method) → ensemble
    # ──────────────────────────────────────────────────────────────────────────
    print(f'\n[All {args.year} systems] Step E: chunk ensemble (K={args.K} borrowed swaths) …')
    N = len(full_meta)
    K = args.K
    pred_all = np.full((N, K, 2), np.nan, dtype='float32')   # per-mask predictions
    nchunks_mean = np.full(N, np.nan, dtype='float32')

    c_done = 0
    if os.path.exists(ckpt_path):
        ck = np.load(ckpt_path)
        if int(ck['N']) == N and int(ck['K']) == K:
            c_done = int(ck['c1'])
            pred_all[:c_done]     = ck['pred_all'][:c_done]
            nchunks_mean[:c_done] = ck['nchunks_mean'][:c_done]
            print(f'  resuming from checkpoint {ckpt_path}  ({c_done:,} / {N:,} already done)')
        else:
            print(f'  ignoring stale checkpoint {ckpt_path} (N/K mismatch)')

    t0 = time.time()
    for chunk_i, c0 in enumerate(range(c_done, N, args.chunk_size)):
        c1 = min(c0 + args.chunk_size, N)
        n  = c1 - c0
        rows = full_meta.iloc[c0:c1]
        rows_dicts_c = rows.to_dict('records')

        tb3_list_c, prec3_list_c, sysfp_list_c = [], [], []
        for r in rows.itertuples():
            tb3 = tb_full[int(r.idx)].astype('float32')
            tb3_list_c.append(tb3)
            prec3_list_c.append(prec_full[int(r.idx)].astype('float32'))
            if args.system == 'sys_mask':
                sysfp_list_c.append(np.array(sysmask_full[int(r.idx)]) > 0)
            else:
                sysfp_list_c.append(mcs_fp_of(tb3))

        # per-chunk RNG so a re-done chunk reproduces the same K draws
        rng_chunk = np.random.default_rng(args.seed + 2 + c0)

        ens   = np.empty((K, n, 2), dtype='float32')
        nch_k = np.empty((K, n),    dtype='float32')
        for k in range(K):
            lib_idx   = rng_chunk.integers(0, len(good_shapes), size=n)
            cand_k    = [good_shapes[lib_idx[j]] for j in range(n)]
            ens[k], nch_k[k] = chunk_predict_one_mask(
                model, device, tb3_list_c, prec3_list_c, sysfp_list_c, cand_k,
                rows_dicts_c, args.batch_size,
                args.max_chunks, args.close_iters, args.min_chunk_px)

        pred_all[c0:c1]     = ens.transpose(1, 0, 2)   # (n, K, 2)
        nchunks_mean[c0:c1] = nch_k.mean(axis=0)

        rate = (c1 - c_done) / (time.time() - t0)
        print(f'  {c1:,} / {N:,}  ({rate:.1f} samples/s)', flush=True)

        if (chunk_i + 1) % args.checkpoint_every == 0 or c1 == N:
            tmp_path = ckpt_path + '.tmp.npz'
            np.savez(tmp_path, pred_all=pred_all, nchunks_mean=nchunks_mean,
                     c1=c1, N=N, K=K)
            os.replace(tmp_path, ckpt_path)
            print(f'  [checkpoint saved: {c1:,} / {N:,}]', flush=True)

    # ── ensemble summary + per-mask columns ──────────────────────────────────
    pred_mean = np.nanmean(pred_all, axis=1)   # (N, 2)
    pred_std  = np.nanstd(pred_all,  axis=1)
    full_meta['conv_pred_chunk_mean']   = pred_mean[:, 0]
    full_meta['strat_pred_chunk_mean']  = pred_mean[:, 1]
    full_meta['norain_pred_chunk_mean'] = 1.0 - pred_mean[:, 0] - pred_mean[:, 1]
    full_meta['conv_pred_chunk_std']    = pred_std[:, 0]
    full_meta['strat_pred_chunk_std']   = pred_std[:, 1]
    full_meta['n_chunks_mean']          = nchunks_mean
    for k in range(K):
        full_meta[f'conv_pred_chunk_k{k}']  = pred_all[:, k, 0]
        full_meta[f'strat_pred_chunk_k{k}'] = pred_all[:, k, 1]
    print(f'  done. mean conv={pred_mean[:,0].mean():.3f} (sens~{pred_std[:,0].mean():.3f})  '
          f'strat={pred_mean[:,1].mean():.3f} (sens~{pred_std[:,1].mean():.3f})')

    full_meta.to_parquet(out_path, index=False)
    print(f'\nSaved → {out_path}  ({len(full_meta):,} rows)')

    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
        print(f'Removed checkpoint {ckpt_path}')


if __name__ == '__main__':
    main()
