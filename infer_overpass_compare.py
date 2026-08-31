"""
infer_overpass_compare.py
==============================
NOTE (public release): only run28 (3-valued mask) is loaded, since that is the
model reported in the manuscript. See the `models` dict in main() to re-enable run27.

Batch inference comparing run27 (binary mask) and run28 (3-valued mask) on
every system with real GPM observation, using 4 inference methods, ALL
restricted/classified against the OFFICIAL tracking-algorithm system mask
(`sys_mask_patches` from the H5) rather than the Tb-based `mcs_fp` proxy:

  1. True mask inference   - the system's own real swath, single pass.
  2. Random mask           - a borrowed swath shape from a library of OTHER
                              systems with obs_frac >= --good-swath-min
                              (default 0.30, measured against sys_mask_patches,
                              same denominator as the metadata's own obs_frac
                              column), applied as-is to this target system.
  3. True mask, chunked    - inference on the system's OWN real observed piece
                              (= method 1's mask), then the un-observed remainder
                              of sys_mask_patches is split into a few contiguous,
                              swath-parallel chunks (connected components first,
                              then equal-area sub-bands sliced along the true
                              swath's cross-track axis) and each chunk is inferred
                              separately; observed piece + chunks are combined by
                              pixel-count-weighted averaging into a whole-system
                              estimate.
  4. Method-2 mask, chunked - same chunking, but the observed piece is the
                              BORROWED swath (from method 2, ~0.3 overlap) instead
                              of the system's own real swath, and the remainder is
                              sliced along the borrowed swath's axis.

Mask construction differs by model, matching EACH model's own training
convention - the only thing that changed from the previous version is the
reference region: it's now `sys_mask_patches` (the tracking algorithm's own
mask) everywhere, not `mcs_fp`:

  run27 (binary {0,1}): 1 where candidate shape & sys_mask_patches, 0
      elsewhere (both outside the shape, AND inside the shape but outside
      the tracked system).

  run28 (3-valued {-1,0,1}): +1 where shape & sys_mask_patches, -1 where
      shape & ~sys_mask_patches, 0 outside the shape entirely.

For method 1, this is exactly what `pixel_labels_128.npy` (`pix_lbl > 0`)
already encodes by construction, so no change is needed there - it's
already swath & sys_mask_patches. For methods 2-4 (synthetic/borrowed
shapes), this requires sys_mask_patches for the TARGET system, which isn't
in either existing cache (pixel_labels_128.npy only has swath & system;
swath_raw_128.npy only has the raw swath, regardless of system) - so this
script can build a new `sys_mask_128.npy` cache (--build-sys-mask-cache),
pulled straight from the H5's own `sys_mask_patches` field.

For methods 3 and 4, each remainder chunk is an interior region of
sys_mask_patches, so its mask is +1 over the chunk and 0 elsewhere (no -1):
the chunk is treated as a synthetic swath crossing that fell entirely inside
the system. The observed-piece prediction is reused from method 1 / method 2
(identical input mask), so the chunk methods only add the per-chunk passes.

Note: the `obs_frac` SCALAR feature fed to both models (a model input,
distinct from the mask CHANNEL built here) is intentionally left unchanged
- it's still computed from `mcs_fp` internally by build_sample_binary /
build_sample_v11, matching what each model was actually trained on. Only
the mask CHANNEL's reference region has moved to sys_mask_patches.

For every method, the fraction of sys_mask_patches covered by that
method's candidate region (or union, for the 3-shift methods) is also
saved, so coverage and accuracy can be related later.

Output: one parquet with, per system, ground truth + all method x model
combinations' predicted conv/strat (norain derived downstream) + coverage
fractions.

Usage
-----
    python infer_overpass_compare.py --build-sys-mask-cache \
        --out /path/to/infer_run27_run28_chunk_compare.parquet
"""

import os
import sys
import json
import math
import time
import argparse

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)

from mcs_ml_model import (
    FractionCNNv11, N_SCALARS_V11,
    CHECKPOINT_DIR, META_PATH_V2, NPY_CACHE_PATH,
    PRECIP_CACHE_PATH, PIXEL_LABEL_PATH, SWATH_RAW_PATH,
    TB_MIN, TB_MAX, _THRESH_COLD, _THRESH_MOD, _TB_MCS_THRESH,
)
from mcs_ml_model import DATA_DIR, H5_PATH
from infer_full_track import build_sample as build_sample_binary, run_model

SYS_MASK_PATH = os.path.join(DATA_DIR, 'sys_mask_128.npy')


# ─────────────────────────────────────────────────────────────────────────────
# sys_mask_patches cache (build once)
# ─────────────────────────────────────────────────────────────────────────────

def build_sys_mask_cache(h5_path=H5_PATH, out_path=SYS_MASK_PATH, chunk=512):
    """Build (N, 128, 128) int8 cache: the tracking algorithm's OWN system
    mask (sys_mask_patches), straight from the H5 - independent of swath."""
    import h5py
    with h5py.File(h5_path, 'r') as f:
        N = f['sys_mask_patches'].shape[0]

    print(f'Building sys_mask cache: {N:,} samples -> ({N}, 128, 128) int8')
    print(f'Output: {out_path}')
    out = np.lib.format.open_memmap(out_path, mode='w+', dtype='int8', shape=(N, 128, 128))
    with h5py.File(h5_path, 'r') as f:
        for start in range(0, N, chunk):
            end = min(start + chunk, N)
            out[start:end] = (f['sys_mask_patches'][start:end] > 0).astype('int8')
            print(f'  {end:,}/{N:,}', end='\r', flush=True)
    out.flush()
    print(f'\nDone -> {os.path.getsize(out_path)/1e9:.2f} GB -> {out_path}')
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# Mask construction (reference region = sys_mask_patches, not mcs_fp)
# ─────────────────────────────────────────────────────────────────────────────

def mask3_from(pix_lbl, swath_raw):
    """Exact 3-valued reconstruction for the system's OWN real swath: +1
    swath&system, -1 swath&~system, 0 no-swath. pix_lbl already encodes
    swath&system; swath_raw is the raw footprint regardless of system."""
    m3 = np.where(pix_lbl > 0, 1.0, np.where(swath_raw > 0, -1.0, 0.0))
    return m3.astype('float32')


def true_mask_for(pix_lbl, swath_raw, mode):
    """Method 1 - uses the system's own real data, already sys_mask-correct
    by construction (pix_lbl IS swath & sys_mask_patches)."""
    if mode == 'solid':
        return (pix_lbl > 0).astype('float32')
    return mask3_from(pix_lbl, swath_raw)


def fill_mask(shape_bool, sys_mask, mode):
    """Methods 2-4 (synthetic/borrowed shapes): classify a candidate
    boolean shape against the TARGET's sys_mask_patches, per model."""
    if mode == 'solid':
        return np.where(shape_bool & sys_mask, 1.0, 0.0).astype('float32')
    return np.where(shape_bool & sys_mask, 1.0,
                     np.where(shape_bool & ~sys_mask, -1.0, 0.0)).astype('float32')


def swath_width(shape_bool):
    cols = np.where(shape_bool.any(axis=0))[0]
    return int(cols[-1] - cols[0] + 1) if len(cols) > 1 else 55


# ─────────────────────────────────────────────────────────────────────────────
# Tilt-aligned remainder slicing (methods 3/4)
# ─────────────────────────────────────────────────────────────────────────────

def swath_orientation(shape_bool):
    """Cross-track unit vector (row, col) of a swath footprint = the minor
    principal axis of its pixel-coordinate covariance. Robust: the footprint
    is a long, clean band spanning the patch, so its principal axis is the
    satellite along-track direction and the minor axis is cross-track. (PCA on
    the irregular *remainder* would be meaningless — this is PCA on the swath.)"""
    ys, xs = np.nonzero(shape_bool)
    if len(ys) < 2:
        return np.array([0.0, 1.0])           # default: slice along columns
    pts = np.stack([ys - ys.mean(), xs - xs.mean()], axis=1).astype('float64')
    cov = (pts.T @ pts) / len(pts)
    evals, evecs = np.linalg.eigh(cov)
    return evecs[:, int(np.argmin(evals))]    # cross-track (slice along this)


def close_swath(shape_bool, iters):
    """Bridge the swath's internal speckle gaps so the remainder isn't polluted
    by hundreds of tiny holes. Closing only (no fill_holes) — it bridges speckle
    without absorbing genuine large concavities. Used ONLY to decide what counts
    as remainder; never fed to the model as data."""
    st = ndi.generate_binary_structure(2, 2)
    return ndi.binary_closing(shape_bool, structure=st, iterations=iters) | shape_bool


def chunk_remainder(candidate_shape, sys_mask, max_chunks, close_iters, min_chunk_px):
    """Split a system's un-observed remainder into a few contiguous, swath-parallel
    chunks. Returns (covered_bool, [chunk_bool, ...]).

    covered   = sys_mask ∩ closed-candidate (the observed piece).
    remainder = sys_mask ∖ covered, split into connected components FIRST (so a
                bisected, two-sided remainder yields separate chunks), then any
                component larger than the observed-piece area is sub-sliced into
                equal-pixel-count bands along the candidate's cross-track axis.
    Specks < min_chunk_px are dropped; total chunks capped at max_chunks (largest
    kept)."""
    swath_solid = close_swath(candidate_shape, close_iters)
    covered   = sys_mask & swath_solid
    remainder = sys_mask & ~covered
    if not remainder.any():
        return covered, []

    v = swath_orientation(candidate_shape)
    cov_area = max(int(covered.sum()), 1)

    chunks = []
    lbl, ncomp = ndi.label(remainder, structure=ndi.generate_binary_structure(2, 2))
    for ci in range(1, ncomp + 1):
        cys, cxs = np.nonzero(lbl == ci)
        carea = len(cys)
        if carea < min_chunk_px:
            continue
        n_sub = int(np.clip(round(carea / cov_area), 1, max_chunks))
        if n_sub == 1:
            ch = np.zeros(sys_mask.shape, dtype=bool)
            ch[cys, cxs] = True
            chunks.append(ch)
            continue
        proj  = cys * v[0] + cxs * v[1]
        order = np.argsort(proj, kind='stable')
        edges = np.linspace(0, carea, n_sub + 1).astype(int)
        for k in range(n_sub):
            sel = order[edges[k]:edges[k + 1]]
            if len(sel) < min_chunk_px:
                continue
            ch = np.zeros(sys_mask.shape, dtype=bool)
            ch[cys[sel], cxs[sel]] = True
            chunks.append(ch)

    if len(chunks) > max_chunks:                      # keep the largest few
        chunks.sort(key=lambda c: c.sum(), reverse=True)
        chunks = chunks[:max_chunks]
    return covered, chunks


# ─────────────────────────────────────────────────────────────────────────────
# build_sample (run28 / 3-valued) — mirrors build_sample_binary's interface.
# obs_frac SCALAR is unchanged: still computed from mcs_fp internally,
# matching what run28 was actually trained on.
# ─────────────────────────────────────────────────────────────────────────────

def build_sample_v11(tb3, prec3, mask3, row):
    tb_norm   = np.clip((tb3 - TB_MIN) / (TB_MAX - TB_MIN), 0.0, 1.0).astype('float32')
    prec_norm = np.clip(prec3, 0.0, 1.0).astype('float32')
    mcs_fp    = tb_norm[1] < _TB_MCS_THRESH

    pos      = mask3 > 0
    n_pos    = max(int(pos.sum()), 1)
    mcs_in   = int((pos & mcs_fp).sum())
    obs_frac = mcs_in / n_pos

    inp = np.concatenate([tb_norm, prec_norm, mask3[None].astype('float32')], axis=0)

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


def build_sample_for(mode, tb3, prec3, mask, row):
    if mode == 'solid':
        return build_sample_binary(tb3, prec3, mask, row)
    return build_sample_v11(tb3, prec3, mask, row)


# ─────────────────────────────────────────────────────────────────────────────
# Good-swath library (method 2/4 source shapes) — RAW physical footprint
# (swath_raw), selected by obs_frac (swath & sys_mask_patches / sys_mask_patches)
# ─────────────────────────────────────────────────────────────────────────────

def build_good_swath_library(swath_raw_train, gpm_meta, n_library, obs_frac_min, seed):
    rng = np.random.default_rng(seed)
    lib_meta = gpm_meta[gpm_meta['obs_frac'] >= obs_frac_min].reset_index(drop=True)
    n = min(n_library, len(lib_meta))
    sel = rng.choice(len(lib_meta), size=n, replace=False)

    shapes = np.empty((n, 128, 128), dtype=bool)
    widths = np.empty(n, dtype='int32')
    src_idx = np.empty(n, dtype='int64')
    src_obs_frac = np.empty(n, dtype='float32')
    for j, i in enumerate(sel):
        row = lib_meta.iloc[i]
        hi  = int(row['idx'])
        shp = np.array(swath_raw_train[hi]) > 0
        shapes[j] = shp
        widths[j] = swath_width(shp)
        src_idx[j] = hi
        src_obs_frac[j] = float(row['obs_frac'])
    return shapes, widths, src_idx, src_obs_frac


# ─────────────────────────────────────────────────────────────────────────────
# Combination helpers
# ─────────────────────────────────────────────────────────────────────────────

def combine_chunks(obs_preds, covered_list, chunks_list, model, device, mode,
                    tb3_list, prec3_list, sys_mask_list, rows_dicts, batch_size):
    """Whole-system estimate = pixel-count-weighted average of the observed-piece
    prediction (weight = closed-covered npix) and each remainder chunk's
    prediction (weight = chunk npix). Chunk passes for all systems are batched
    flat for efficiency, then combined per system.

    obs_preds: (n, 2) reused from method 1/2 (same observed-piece input mask)."""
    n = len(obs_preds)
    flat_tb, flat_prec, flat_mask, flat_rows, flat_owner, flat_w = [], [], [], [], [], []
    for j in range(n):
        for ch in chunks_list[j]:
            flat_mask.append(fill_mask(ch, sys_mask_list[j], mode))
            flat_tb.append(tb3_list[j])
            flat_prec.append(prec3_list[j])
            flat_rows.append(rows_dicts[j])
            flat_owner.append(j)
            flat_w.append(int(ch.sum()))

    if flat_mask:
        chunk_preds = batch_predict(model, device, mode, flat_tb, flat_prec,
                                     flat_mask, flat_rows, batch_size)
    else:
        chunk_preds = np.zeros((0, 2), dtype='float32')
    flat_owner = np.asarray(flat_owner, dtype='int64')
    flat_w     = np.asarray(flat_w, dtype='float64')

    out = np.empty((n, 2), dtype='float32')
    for j in range(n):
        w_obs = float(int(covered_list[j].sum()))
        num   = obs_preds[j].astype('float64') * w_obs
        den   = w_obs
        sel   = np.where(flat_owner == j)[0]
        if len(sel):
            num = num + (chunk_preds[sel].astype('float64') * flat_w[sel, None]).sum(axis=0)
            den = den + flat_w[sel].sum()
        out[j] = (num / den) if den > 0 else obs_preds[j]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Per-chunk pipeline
# ─────────────────────────────────────────────────────────────────────────────

def load_model(run_name, device):
    run_dir = os.path.join(CHECKPOINT_DIR, run_name)
    with open(os.path.join(run_dir, 'args.json')) as f:
        run_args = json.load(f)
    channels = tuple(run_args['channels'])
    dropout  = run_args.get('dropout', 0.25)
    model = FractionCNNv11(channels=channels, dropout=dropout,
                            n_scalars=N_SCALARS_V11, in_channels=7)
    ckpt = torch.load(os.path.join(run_dir, 'best_model.pt'), map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()
    print(f'Loaded {run_name}  (epoch {ckpt.get("epoch", "?")}, '
          f'val_loss={ckpt.get("val_loss", float("nan")):.5f})')
    return model


def batch_predict(model, device, mode, tb3_list, prec3_list, masks, rows_dicts, batch_size):
    n = len(tb3_list)
    inputs  = np.empty((n, 7, 128, 128), dtype='float32')
    scalars = np.empty((n, N_SCALARS_V11), dtype='float32')
    for j in range(n):
        inp, sc, _ = build_sample_for(mode, tb3_list[j], prec3_list[j], masks[j], rows_dicts[j])
        inputs[j], scalars[j] = inp, sc
    return run_model(model, device, inputs, scalars, batch_size, verbose=False)


def process_chunk(meta_chunk, tb_train, prec_train, pix_train, swath_raw_train, sys_mask_train,
                   good_shapes, good_widths, good_src_idx, good_src_obsfrac,
                   models, device, rng, batch_size, max_chunks, close_iters, min_chunk_px):
    """models: dict tag -> (model, mode).  Returns dict of result columns."""
    n = len(meta_chunk)

    tb3_list, prec3_list, pix_lbl_list, swath_raw_list, sys_mask_list, rows_dicts = \
        [], [], [], [], [], []
    for row in meta_chunk.itertuples():
        hi = int(row.idx)
        tb3_list.append(tb_train[hi].astype('float32'))
        prec3_list.append(np.array(prec_train[hi], dtype='float32'))
        pix_lbl_list.append(np.array(pix_train[hi]))
        swath_raw_list.append(np.array(swath_raw_train[hi]))
        sys_mask_list.append(np.array(sys_mask_train[hi]) > 0)
        rows_dicts.append(row._asdict())

    sys_mask_totals = np.array([max(int(sys_mask_list[j].sum()), 1) for j in range(n)], dtype='float32')

    results = {}

    # ── method 1: true mask inference ───────────────────────────────────────
    true_shapes = [swath_raw_list[j] > 0 for j in range(n)]   # raw physical footprint, own system
    cov_true = np.array([int((true_shapes[j] & sys_mask_list[j]).sum()) for j in range(n)],
                        dtype='float32') / sys_mask_totals
    results['coverage_true'] = cov_true

    obs_preds_true = {}
    for tag, (model, mode) in models.items():
        masks = [true_mask_for(pix_lbl_list[j], swath_raw_list[j], mode) for j in range(n)]
        preds = batch_predict(model, device, mode, tb3_list, prec3_list, masks, rows_dicts, batch_size)
        obs_preds_true[tag] = preds
        results[f'conv_pred_{tag}_true']  = preds[:, 0]
        results[f'strat_pred_{tag}_true'] = preds[:, 1]

    # ── method 2: random mask (borrowed "good" swath, applied as-is) ───────
    lib_idx = rng.integers(0, len(good_shapes), size=n)
    borrowed_shapes = good_shapes[lib_idx]
    borrowed_widths = good_widths[lib_idx]
    results['borrowed_swath_src_idx']     = good_src_idx[lib_idx]
    results['borrowed_swath_src_obsfrac'] = good_src_obsfrac[lib_idx]
    results['borrowed_swath_width']       = borrowed_widths

    cov_m2 = np.array([int((borrowed_shapes[j] & sys_mask_list[j]).sum()) for j in range(n)],
                       dtype='float32') / sys_mask_totals
    results['coverage_m2swath'] = cov_m2

    obs_preds_m2 = {}
    for tag, (model, mode) in models.items():
        masks = [fill_mask(borrowed_shapes[j], sys_mask_list[j], mode) for j in range(n)]
        preds = batch_predict(model, device, mode, tb3_list, prec3_list, masks, rows_dicts, batch_size)
        obs_preds_m2[tag] = preds
        results[f'conv_pred_{tag}_m2swath']  = preds[:, 0]
        results[f'strat_pred_{tag}_m2swath'] = preds[:, 1]

    # ── method 3: true mask, chunked remainder ──────────────────────────────
    # geometry is mode-independent → compute once, reuse for both models.
    covered_true, chunks_true = [], []
    for j in range(n):
        cov, chs = chunk_remainder(true_shapes[j], sys_mask_list[j],
                                    max_chunks, close_iters, min_chunk_px)
        covered_true.append(cov)
        chunks_true.append(chs)
    results['n_chunks_true'] = np.array([len(c) for c in chunks_true], dtype='float32')

    for tag, (model, mode) in models.items():
        combined = combine_chunks(obs_preds_true[tag], covered_true, chunks_true,
                                   model, device, mode, tb3_list, prec3_list,
                                   sys_mask_list, rows_dicts, batch_size)
        results[f'conv_pred_{tag}_chunk_true']  = combined[:, 0]
        results[f'strat_pred_{tag}_chunk_true'] = combined[:, 1]

    # ── method 4: borrowed mask, chunked remainder ──────────────────────────
    covered_m2, chunks_m2 = [], []
    for j in range(n):
        cov, chs = chunk_remainder(borrowed_shapes[j], sys_mask_list[j],
                                    max_chunks, close_iters, min_chunk_px)
        covered_m2.append(cov)
        chunks_m2.append(chs)
    results['n_chunks_m2swath'] = np.array([len(c) for c in chunks_m2], dtype='float32')

    for tag, (model, mode) in models.items():
        combined = combine_chunks(obs_preds_m2[tag], covered_m2, chunks_m2,
                                   model, device, mode, tb3_list, prec3_list,
                                   sys_mask_list, rows_dicts, batch_size)
        results[f'conv_pred_{tag}_chunk_m2swath']  = combined[:, 0]
        results[f'strat_pred_{tag}_chunk_m2swath'] = combined[:, 1]

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--meta',            type=str, default=META_PATH_V2)
    p.add_argument('--obs-frac-min',    type=float, default=0.05,
                   help='Minimum obs_frac for a system to be included at all.')
    p.add_argument('--good-swath-min',  type=float, default=0.30,
                   help='Minimum obs_frac for a system to contribute its swath '
                        'shape to the method-2/4 borrow library.')
    p.add_argument('--library-size',    type=int, default=1000)
    p.add_argument('--min-swath-overlap', type=float, default=0.03,
                   help='Deprecated/unused (was for the old 3-shift dropout); '
                        'kept so existing launch commands keep working.')
    p.add_argument('--max-chunks',      type=int, default=4,
                   help='Max remainder chunks per system for the chunk methods.')
    p.add_argument('--close-iters',     type=int, default=2,
                   help='binary_closing iterations to bridge swath speckle when '
                        'deciding the remainder.')
    p.add_argument('--min-chunk-px',    type=int, default=15,
                   help='Remainder chunks smaller than this (px) are dropped.')
    p.add_argument('--batch-size',      type=int, default=256)
    p.add_argument('--chunk-size',      type=int, default=500)
    p.add_argument('--checkpoint-every', type=int, default=5)
    p.add_argument('--seed',            type=int, default=42)
    p.add_argument('--row-start',       type=int, default=0)
    p.add_argument('--row-end',         type=int, default=None)
    p.add_argument('--sys-mask-cache',  type=str, default=SYS_MASK_PATH)
    p.add_argument('--build-sys-mask-cache', action='store_true',
                   help='(Re)build sys_mask_128.npy before running (one-time).')
    p.add_argument('--out', type=str, default=None)
    args = p.parse_args()

    if args.build_sys_mask_cache:
        print(f'Building sys_mask cache -> {args.sys_mask_cache}')
        build_sys_mask_cache(out_path=args.sys_mask_cache)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Only run28 (3-valued mask) is reported in the manuscript, so only it is loaded.
    # To reproduce the run27-vs-run28 comparison, restore the '27' entry below; the
    # 'solid' (binary-mask) code paths are still present throughout this file.
    #     '27': (load_model('run27', device), 'solid'),
    models = {
        '28': (load_model('run28', device), 'split'),
    }

    print(f'Metadata: {args.meta}')
    meta = pd.read_parquet(args.meta)
    if 'year' not in meta.columns:
        meta['year'] = meta['date'].str[:4].astype(int)
    n0 = len(meta)
    meta = meta[meta['obs_frac'] >= args.obs_frac_min].reset_index(drop=True)
    print(f'obs_frac >= {args.obs_frac_min}: {n0:,} -> {len(meta):,}')

    row_end = args.row_end if args.row_end is not None else len(meta)
    meta = meta.iloc[args.row_start:row_end].reset_index(drop=True)
    print(f'Processing rows [{args.row_start:,}:{row_end:,})  -> {len(meta):,} systems')

    out_path = args.out or os.path.join(DATA_DIR, 'infer_run27_run28_chunk_compare.parquet')
    ckpt_path = out_path + '.checkpoint.npz'
    print(f'Output: {out_path}')

    print('Loading caches …')
    tb_train   = np.load(NPY_CACHE_PATH,    mmap_mode='r')
    prec_train = np.load(PRECIP_CACHE_PATH, mmap_mode='r')
    pix_train  = np.load(PIXEL_LABEL_PATH,  mmap_mode='r')
    swath_raw_train = np.load(SWATH_RAW_PATH, mmap_mode='r')
    sys_mask_train  = np.load(args.sys_mask_cache, mmap_mode='r')

    print(f'Building good-swath library (obs_frac >= {args.good_swath_min}) …')
    good_shapes, good_widths, good_src_idx, good_src_obsfrac = build_good_swath_library(
        swath_raw_train, meta, args.library_size, args.good_swath_min, args.seed)
    print(f'  {len(good_shapes):,} shapes,  mean width={good_widths.mean():.1f}px')

    N = len(meta)
    out_cols = ['idx', 'dcs_id', 'date', 'utc_hour_flag', 'year', 'life_stage',
                'total_lifetime_h', 'A_km2', 'peak_area_km2', 'obs_frac',
                'center_lat', 'center_lon', 'is_land', 'doy', 'conv_frac', 'strat_frac']
    accum = {c: np.array(meta[c].values) for c in out_cols if c in meta.columns}

    pred_cols = []
    for tag in models:
        for method in ['true', 'm2swath', 'chunk_true', 'chunk_m2swath']:
            pred_cols += [f'conv_pred_{tag}_{method}', f'strat_pred_{tag}_{method}']
    extra_cols = ['borrowed_swath_src_idx', 'borrowed_swath_src_obsfrac', 'borrowed_swath_width',
                  'coverage_true', 'coverage_m2swath', 'n_chunks_true', 'n_chunks_m2swath']
    for c in pred_cols + extra_cols:
        accum[c] = np.full(N, np.nan, dtype='float32')

    c_done = 0
    if os.path.exists(ckpt_path):
        ck = np.load(ckpt_path)
        if int(ck['N']) == N:
            c_done = int(ck['c1'])
            for c in pred_cols + extra_cols:
                accum[c][:c_done] = ck[c][:c_done]
            print(f'Resuming from checkpoint {ckpt_path}  ({c_done:,} / {N:,} already done)')
        else:
            print(f'Ignoring stale checkpoint {ckpt_path} (N mismatch)')

    rng = np.random.default_rng(args.seed + 1)
    t0 = time.time()
    for chunk_i, c0 in enumerate(range(c_done, N, args.chunk_size)):
        c1 = min(c0 + args.chunk_size, N)
        meta_chunk = meta.iloc[c0:c1]

        results = process_chunk(
            meta_chunk, tb_train, prec_train, pix_train, swath_raw_train, sys_mask_train,
            good_shapes, good_widths, good_src_idx, good_src_obsfrac,
            models, device, rng, args.batch_size,
            args.max_chunks, args.close_iters, args.min_chunk_px)

        for c in pred_cols + extra_cols:
            accum[c][c0:c1] = results[c]

        rate = (c1 - c_done) / (time.time() - t0)
        print(f'  {c1:,} / {N:,}  ({rate:.1f} systems/s)', flush=True)

        if (chunk_i + 1) % args.checkpoint_every == 0 or c1 == N:
            tmp_path = ckpt_path + '.tmp.npz'
            save_kwargs = {c: accum[c] for c in pred_cols + extra_cols}
            np.savez(tmp_path, c1=c1, N=N, **save_kwargs)
            os.replace(tmp_path, ckpt_path)
            print(f'  [checkpoint saved: {c1:,} / {N:,}]', flush=True)

    out_df = pd.DataFrame(accum)
    out_df.to_parquet(out_path, index=False)
    print(f'Saved -> {out_path}  ({len(out_df):,} rows)')

    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
        print(f'Removed checkpoint {ckpt_path}')


if __name__ == '__main__':
    main()
