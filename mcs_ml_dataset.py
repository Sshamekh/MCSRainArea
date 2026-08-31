"""
mcs_ml_dataset.py — patch dataset and training loop for the published model ("run28").

Flattened companion to `mcs_ml_model.py`. In the working repository these classes were spread
across six module versions that subclassed one another; the classes are reproduced here
verbatim, in definition order, so the inheritance and every override behave exactly as they
did when the published checkpoint was trained.

    NpyPatchDatasetV2  -> V6 -> V8 -> V9 -> V10 -> V11

`NpyPatchDatasetV11` is the one used for run28: it draws either the full swath or a random
16x16 / 32x32 box, and writes the swath into the mask channel with three values
(+1 swath and system, -1 swath and not system, 0 no swath).

Reads the caches named in `mcs_ml_model.py`: `tb_cache_128.npy`, `precip_patches_128.npy`,
`pixel_labels_128.npy` and `swath_raw_128.npy`, plus the patch-metadata parquet.
"""
import os
import time
import copy
import math
import random
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from mcs_ml_model import (
    FractionCNN, N_SCALARS, build_swath_raw_cache,
    DATA_DIR, H5_PATH, CHECKPOINT_DIR, META_PATH_V2,
    NPY_CACHE_PATH, PRECIP_CACHE_PATH, PIXEL_LABEL_PATH, SWATH_RAW_PATH,
    TB_MIN, TB_MAX, _THRESH_COLD, _THRESH_MOD, _TB_MCS_THRESH, _CONV_VAL, _STRAT_VAL,
)

N_SCALARS_V2 = 13          # scalar count of the original V2 dataset (V6 onward extend it)

# back-compatible aliases, so the training entry point imports unchanged
FractionCNNv11 = FractionCNN
N_SCALARS_V11  = N_SCALARS


# ── loss / early stopping / augmentation ──────────────────────────────────────
def fraction_loss(pred, target, weights=None, eps=1e-8):
    """
    Cross-entropy over all three fractions; norain derived from stick-breaking.
    weights: per-sample tensor (e.g. obs_frac) for a proper weighted mean.
    Samples with few GPM pixels have noisy targets; weighting them down
    prevents the model from over-fitting to low-quality labels.
    """
    norain_pred = 1.0 - pred[:, 0] - pred[:, 1]
    norain_tgt  = 1.0 - target[:, 0] - target[:, 1]
    ce = -(
        target[:, 0] * torch.log(pred[:, 0]  + eps) +
        target[:, 1] * torch.log(pred[:, 1]  + eps) +
        norain_tgt   * torch.log(norain_pred + eps)
    )
    if weights is not None:
        w = weights.clamp(min=0.1)
        return (ce * w).sum() / w.sum()
    return ce.mean()


class EarlyStopping:
    def __init__(self, patience=10, min_delta=1e-5, ema_alpha=0.0):
        self.patience   = patience
        self.min_delta  = min_delta
        self.ema_alpha  = ema_alpha
        self._ema       = None
        self.counter    = 0
        self.best_loss  = float('inf')
        self.best_state = None
        self.stop       = False

    def __call__(self, val_loss, model):
        if self.ema_alpha > 0:
            self._ema = (val_loss if self._ema is None
                         else self.ema_alpha * val_loss + (1 - self.ema_alpha) * self._ema)
            metric = self._ema
        else:
            metric = val_loss

        if metric < self.best_loss - self.min_delta:
            self.best_loss  = metric
            self.best_state = {k: v.cpu().clone()
                               for k, v in model.state_dict().items()}
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True

    def restore_best(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def _random_augment_tb(tb):
    """Random rotation (0/90/180/270°) + optional horizontal flip for a batch."""
    k = torch.randint(0, 4, (1,)).item()
    if k:
        tb = torch.rot90(tb, k, dims=[-2, -1])
    if torch.rand(1).item() > 0.5:
        tb = torch.flip(tb, dims=[-1])
    return tb


# ── dataset (definition order = inheritance order) ────────────────────────────
class NpyPatchDatasetV2(Dataset):
    """
    Backed by the same numpy memmap cache as v1.
    Returns (tb, scalars_v2, target) with scalars of shape (N_SCALARS_V2,).
    Requires v2 metadata (patch_metadata_v2.parquet).
    """

    OBS_FRAC_IDX = 4  # index of obs_frac in the scalar vector (for loss weighting)

    def __init__(self, meta_df, cache_path=NPY_CACHE_PATH,
                 augment=False, life_stage_max=1.0):
        self.meta           = meta_df.reset_index(drop=True)
        self._cache         = np.load(cache_path, mmap_mode='r')
        self.augment        = augment
        self.life_stage_max = life_stage_max

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        row = self.meta.iloc[i]
        hi  = int(row['idx'])

        # ── Tb image ──────────────────────────────────────────────────────────
        tb_raw = self._cache[hi].astype('float32')
        tb     = np.clip((tb_raw - TB_MIN) / (TB_MAX - TB_MIN), 0.0, 1.0)

        if self.augment:
            if np.random.rand() > 0.5:
                tb = np.ascontiguousarray(tb[:, :, ::-1])
            if np.random.rand() > 0.5:
                tb = np.ascontiguousarray(tb[:, ::-1, :])
            k = np.random.randint(4)
            if k:
                tb = np.ascontiguousarray(np.rot90(tb, k, axes=(1, 2)))

        # ── Scalar features ───────────────────────────────────────────────────
        ls     = float(row['life_stage']) / self.life_stage_max
        log_lt = math.log(float(row['total_lifetime_h']) + 1.0) / 5.0
        log_pk = math.log(max(float(row['peak_area_km2']), 1.0)) / 12.0
        rel_sz = float(row['A_km2']) / max(float(row['peak_area_km2']), 1.0)
        obs    = float(row['obs_frac'])

        hour    = float(row['utc_hour_flag'])
        tod_sin = math.sin(2.0 * math.pi * hour / 24.0)
        tod_cos = math.cos(2.0 * math.pi * hour / 24.0)

        doy     = float(row['doy'])
        toy_sin = math.sin(2.0 * math.pi * doy / 365.0)
        toy_cos = math.cos(2.0 * math.pi * doy / 365.0)

        lat     = float(row['center_lat']) / 90.0
        lon_rad = float(row['center_lon']) * math.pi / 180.0
        lon_sin = math.sin(lon_rad)
        lon_cos = math.cos(lon_rad)

        is_land = float(row['is_land'])

        scalars = np.array([
            ls, log_lt, log_pk, rel_sz, obs,
            tod_sin, tod_cos,
            toy_sin, toy_cos,
            lat, lon_sin, lon_cos,
            is_land,
        ], dtype='float32')

        target = np.array([float(row['conv_frac']),
                           float(row['strat_frac'])], dtype='float32')

        return (torch.from_numpy(tb),
                torch.from_numpy(scalars),
                torch.from_numpy(target))


class NpyPatchDatasetV6(NpyPatchDatasetV2):
    """
    Returns (input_6ch, scalars, target).

    input_6ch : (6, 128, 128) float32  — [tb_tm1, tb_t, tb_tp1,
                                           prec_tm1, prec_t, prec_tp1]
    scalars   : (18,) float32          — identical v3 scalar vector
    target    : (2,)  float32          — [conv_frac, strat_frac]

    Augmentation (flip / rot90) is applied identically to Tb, precip, and
    the GPM mask so all channels remain spatially aligned.
    Precip values in the cache are already log1p-normalised to [0, 1].
    GPM mask is binary (1 = in-system AND GPM-observed, 0 = otherwise).
    """

    # Channel layout of the full 7-channel tensor:
    #   0-2 : Tb (t-1, t, t+1)
    #   3-5 : IMERG precip (t-1, t, t+1)
    #   6   : GPM observation mask
    CHANNEL_MODES = {
        'full':        [0, 1, 2, 3, 4, 5, 6],   # 7ch: Tb + IMERG + mask
        'tb_mask':     [0, 1, 2,          6],    # 4ch: Tb + mask only
        'precip_mask': [      3, 4, 5,    6],    # 4ch: IMERG + mask only
        'tb_only':     [0, 1, 2         ],       # 3ch: Tb only  (no mask)
        'precip_only': [      3, 4, 5   ],       # 3ch: IMERG only (no mask)
    }

    def __init__(self, meta_df, cache_path=NPY_CACHE_PATH,
                 precip_cache_path=PRECIP_CACHE_PATH,
                 pixel_label_path=PIXEL_LABEL_PATH,
                 augment=False, life_stage_max=1.0,
                 input_mode='full'):
        super().__init__(meta_df, cache_path, augment, life_stage_max)
        self._precip_cache = np.load(precip_cache_path, mmap_mode='r')
        self._pixel_cache  = np.load(pixel_label_path,  mmap_mode='r')
        assert input_mode in self.CHANNEL_MODES, \
            f'input_mode must be one of {list(self.CHANNEL_MODES)}'
        self.input_mode = input_mode

    def __getitem__(self, i):
        row = self.meta.iloc[i]
        hi  = int(row['idx'])

        # ── load raw arrays ───────────────────────────────────────────────────
        tb_raw   = self._cache[hi].astype('float32')           # (3, 128, 128)
        prec_raw = np.array(self._precip_cache[hi],
                            dtype='float32')                    # (3, 128, 128)
        pix_lbl  = np.array(self._pixel_cache[hi], dtype='int8')  # (128, 128)

        # ── synchronised augmentation ─────────────────────────────────────────
        if self.augment:
            if np.random.rand() > 0.5:
                tb_raw   = np.ascontiguousarray(tb_raw[:,   :, ::-1])
                prec_raw = np.ascontiguousarray(prec_raw[:,  :, ::-1])
                pix_lbl  = np.ascontiguousarray(pix_lbl[:,     ::-1])
            if np.random.rand() > 0.5:
                tb_raw   = np.ascontiguousarray(tb_raw[:,   ::-1, :])
                prec_raw = np.ascontiguousarray(prec_raw[:,  ::-1, :])
                pix_lbl  = np.ascontiguousarray(pix_lbl[::-1,     :])
            k = np.random.randint(4)
            if k:
                tb_raw   = np.ascontiguousarray(np.rot90(tb_raw,   k, axes=(1, 2)))
                prec_raw = np.ascontiguousarray(np.rot90(prec_raw,  k, axes=(1, 2)))
                pix_lbl  = np.ascontiguousarray(np.rot90(pix_lbl,   k, axes=(0, 1)))

        # ── normalise Tb ──────────────────────────────────────────────────────
        tb = np.clip((tb_raw - TB_MIN) / (TB_MAX - TB_MIN), 0.0, 1.0)

        # precip is already log1p-normalised in the cache
        prec = np.clip(prec_raw, 0.0, 1.0)

        # ── GPM observation mask  (binary: 1=observed, 0=not) ─────────────────
        gpm_mask = (pix_lbl > 0).astype('float32')[np.newaxis, :, :]  # (1, 128, 128)

        # ── assemble full 7-channel tensor then select subset ────────────────
        full_inp = np.concatenate([tb, prec, gpm_mask], axis=0)  # (7, 128, 128)
        ch       = self.CHANNEL_MODES[self.input_mode]
        inp      = torch.from_numpy(full_inp[ch])                 # (C, 128, 128)

        # ── scalar features (v3 layout, 18 elements) ──────────────────────────
        ls     = float(row['life_stage']) / self.life_stage_max
        log_lt = math.log(float(row['total_lifetime_h']) + 1.0) / 5.0
        log_pk = math.log(max(float(row['peak_area_km2']), 1.0)) / 12.0
        rel_sz = float(row['A_km2']) / max(float(row['peak_area_km2']), 1.0)
        obs    = float(row['obs_frac'])

        hour    = float(row['utc_hour_flag'])
        tod_sin = math.sin(2.0 * math.pi * hour / 24.0)
        tod_cos = math.cos(2.0 * math.pi * hour / 24.0)

        doy     = float(row['doy'])
        toy_sin = math.sin(2.0 * math.pi * doy / 365.0)
        toy_cos = math.cos(2.0 * math.pi * doy / 365.0)

        lat     = float(row['center_lat']) / 90.0
        lon_rad = float(row['center_lon']) * math.pi / 180.0
        lon_sin = math.sin(lon_rad)
        lon_cos = math.cos(lon_rad)
        is_land = float(row['is_land'])

        tb_curr   = tb[1]
        tb_mean   = float(tb_curr.mean())
        tb_std    = float(tb_curr.std())
        frac_cold = float((tb_curr < _THRESH_COLD).mean())
        frac_mod  = float(((tb_curr >= _THRESH_COLD) & (tb_curr < _THRESH_MOD)).mean())
        frac_warm = float((tb_curr >= _THRESH_MOD).mean())

        scalars = torch.tensor([
            ls, log_lt, log_pk, rel_sz, obs,
            tod_sin, tod_cos, toy_sin, toy_cos,
            lat, lon_sin, lon_cos, is_land,
            tb_mean, tb_std, frac_cold, frac_mod, frac_warm,
        ], dtype=torch.float32)

        target = torch.tensor([float(row['conv_frac']),
                               float(row['strat_frac'])], dtype=torch.float32)

        return inp, scalars, target


class NpyPatchDatasetV8(NpyPatchDatasetV6):
    """
    Same interface as NpyPatchDatasetV6 but replaces the full-swath
    mask with a randomly placed box inside the GPM-observed region.

    Parameters
    ----------
    box_h, box_w      : box dimensions (pixels); default 32×32
    box_threshold     : minimum fraction of box pixels that must be
                        GPM-observed (0–1); default 0.80
    max_retries       : anchor-based placement attempts before fallback
    """

    def __init__(self, meta_df,
                 cache_path=NPY_CACHE_PATH,
                 precip_cache_path=PRECIP_CACHE_PATH,
                 pixel_label_path=PIXEL_LABEL_PATH,
                 augment=False,
                 life_stage_max=1.0,
                 box_h=32,
                 box_w=32,
                 box_threshold=0.80,
                 max_retries=30):
        super().__init__(meta_df,
                         cache_path=cache_path,
                         precip_cache_path=precip_cache_path,
                         pixel_label_path=pixel_label_path,
                         augment=augment,
                         life_stage_max=life_stage_max,
                         input_mode='full')
        self.box_h         = box_h
        self.box_w         = box_w
        self.min_valid     = int(box_threshold * box_h * box_w)
        self.max_retries   = max_retries

    def __getitem__(self, i):
        row = self.meta.iloc[i]
        hi  = int(row['idx'])

        # ── raw arrays ────────────────────────────────────────────────────────
        tb_raw   = self._cache[hi].astype('float32')                   # (3,128,128)
        prec_raw = np.array(self._precip_cache[hi], dtype='float32')   # (3,128,128)
        pix_lbl  = np.array(self._pixel_cache[hi],  dtype='int8')      # (128,128)

        # ── synchronised augmentation ─────────────────────────────────────────
        if self.augment:
            if np.random.rand() > 0.5:
                tb_raw   = np.ascontiguousarray(tb_raw[:,   :, ::-1])
                prec_raw = np.ascontiguousarray(prec_raw[:,  :, ::-1])
                pix_lbl  = np.ascontiguousarray(pix_lbl[:,     ::-1])
            if np.random.rand() > 0.5:
                tb_raw   = np.ascontiguousarray(tb_raw[:,   ::-1, :])
                prec_raw = np.ascontiguousarray(prec_raw[:,  ::-1, :])
                pix_lbl  = np.ascontiguousarray(pix_lbl[::-1,     :])
            k = np.random.randint(4)
            if k:
                tb_raw   = np.ascontiguousarray(np.rot90(tb_raw,   k, axes=(1, 2)))
                prec_raw = np.ascontiguousarray(np.rot90(prec_raw,  k, axes=(1, 2)))
                pix_lbl  = np.ascontiguousarray(np.rot90(pix_lbl,   k, axes=(0, 1)))

        # ── normalise ─────────────────────────────────────────────────────────
        tb_norm   = np.clip((tb_raw - TB_MIN) / (TB_MAX - TB_MIN), 0.0, 1.0)
        prec_norm = np.clip(prec_raw, 0.0, 1.0)

        # ── anchor-based box placement ────────────────────────────────────────
        obs_yx  = np.argwhere(pix_lbl > 0)   # (N_obs, 2)
        box_mask   = None
        conv_frac  = float(row['conv_frac'])
        strat_frac = float(row['strat_frac'])
        obs_frac   = float(row['obs_frac'])

        if len(obs_yx) >= self.min_valid:
            for _ in range(self.max_retries):
                # random anchor inside the swath
                anc      = obs_yx[np.random.randint(len(obs_yx))]
                y_a, x_a = int(anc[0]), int(anc[1])

                # random offset so anchor lands anywhere within the box
                y_off = np.random.randint(0, self.box_h)
                x_off = np.random.randint(0, self.box_w)

                y_lo = int(np.clip(y_a - y_off, 0, 128 - self.box_h))
                x_lo = int(np.clip(x_a - x_off, 0, 128 - self.box_w))
                y_hi = y_lo + self.box_h
                x_hi = x_lo + self.box_w

                sub     = pix_lbl[y_lo:y_hi, x_lo:x_hi]
                n_valid = int((sub > 0).sum())

                if n_valid >= self.min_valid:
                    m = np.zeros((128, 128), dtype='float32')
                    m[y_lo:y_hi, x_lo:x_hi] = 1.0
                    box_mask   = m
                    conv_frac  = float((sub == _CONV_VAL).sum())  / n_valid
                    strat_frac = float((sub == _STRAT_VAL).sum()) / n_valid
                    # obs_frac = fraction of MCS footprint (Tb < 270K) in box
                    mcs_fp   = tb_norm[1] < _TB_MCS_THRESH
                    n_mcs    = max(int(mcs_fp.sum()), 1)
                    obs_frac = float((m.astype(bool) & mcs_fp).sum()) / n_mcs
                    break

        if box_mask is None:
            # fallback: full GPM swath (same as v6)
            box_mask = (pix_lbl > 0).astype('float32')

        # ── 7-channel input ───────────────────────────────────────────────────
        inp = torch.from_numpy(
            np.concatenate([tb_norm, prec_norm, box_mask[None]], axis=0)
        )   # (7, 128, 128)

        # ── scalars (v6 layout; obs_frac replaced by box coverage) ───────────
        ls     = float(row['life_stage']) / self.life_stage_max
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

        scalars = torch.tensor([
            ls, log_lt, log_pk, rel_sz, obs_frac,
            tod_sin, tod_cos, toy_sin, toy_cos,
            lat, lon_sin, lon_cos, is_land,
            tb_mean, tb_std, frac_cold, frac_mod, frac_warm,
        ], dtype=torch.float32)

        target = torch.tensor([conv_frac, strat_frac], dtype=torch.float32)
        return inp, scalars, target


class NpyPatchDatasetV9(NpyPatchDatasetV8):
    """
    Extends V8 with:
    - Mixed box sizes (randomly drawn from box_sizes each call)
    - Scale-invariant obs_frac = (box ∩ mcs_fp).area / box.area

    Parameters
    ----------
    box_sizes     : list of (h, w) tuples, e.g. [(32, 32), (64, 64)]
    box_threshold : min fraction of box pixels in GPM swath (default 0.80)
    max_retries   : anchor-based placement attempts before fallback
    """

    def __init__(self, meta_df,
                 cache_path=NPY_CACHE_PATH,
                 precip_cache_path=PRECIP_CACHE_PATH,
                 pixel_label_path=PIXEL_LABEL_PATH,
                 augment=False,
                 life_stage_max=1.0,
                 box_sizes=None,
                 box_threshold=0.80,
                 max_retries=30):

        if box_sizes is None:
            box_sizes = [(32, 32), (64, 64)]

        # initialise parent with the largest box (sets self.box_h, self.box_w,
        # self.min_valid, self.max_retries); these are overridden per call
        largest_h = max(h for h, w in box_sizes)
        largest_w = max(w for h, w in box_sizes)
        super().__init__(meta_df,
                         cache_path=cache_path,
                         precip_cache_path=precip_cache_path,
                         pixel_label_path=pixel_label_path,
                         augment=augment,
                         life_stage_max=life_stage_max,
                         box_h=largest_h,
                         box_w=largest_w,
                         box_threshold=box_threshold,
                         max_retries=max_retries)

        self.box_sizes     = box_sizes
        self.box_threshold = box_threshold

    def __getitem__(self, i):
        row = self.meta.iloc[i]
        hi  = int(row['idx'])

        # ── raw arrays ────────────────────────────────────────────────────────
        tb_raw   = self._cache[hi].astype('float32')
        prec_raw = np.array(self._precip_cache[hi], dtype='float32')
        pix_lbl  = np.array(self._pixel_cache[hi],  dtype='int8')

        # ── synchronised augmentation ─────────────────────────────────────────
        if self.augment:
            if np.random.rand() > 0.5:
                tb_raw   = np.ascontiguousarray(tb_raw[:,   :, ::-1])
                prec_raw = np.ascontiguousarray(prec_raw[:,  :, ::-1])
                pix_lbl  = np.ascontiguousarray(pix_lbl[:,     ::-1])
            if np.random.rand() > 0.5:
                tb_raw   = np.ascontiguousarray(tb_raw[:,   ::-1, :])
                prec_raw = np.ascontiguousarray(prec_raw[:,  ::-1, :])
                pix_lbl  = np.ascontiguousarray(pix_lbl[::-1,     :])
            k = np.random.randint(4)
            if k:
                tb_raw   = np.ascontiguousarray(np.rot90(tb_raw,   k, axes=(1, 2)))
                prec_raw = np.ascontiguousarray(np.rot90(prec_raw,  k, axes=(1, 2)))
                pix_lbl  = np.ascontiguousarray(np.rot90(pix_lbl,   k, axes=(0, 1)))

        # ── normalise ─────────────────────────────────────────────────────────
        tb_norm   = np.clip((tb_raw - TB_MIN) / (TB_MAX - TB_MIN), 0.0, 1.0)
        prec_norm = np.clip(prec_raw, 0.0, 1.0)
        mcs_fp    = tb_norm[1] < _TB_MCS_THRESH   # (128, 128) MCS cloud footprint

        # ── sample box size for this epoch step ───────────────────────────────
        size_idx          = np.random.randint(len(self.box_sizes))
        box_h, box_w      = self.box_sizes[size_idx]
        min_valid         = int(self.box_threshold * box_h * box_w)

        # ── anchor-based box placement ────────────────────────────────────────
        obs_yx  = np.argwhere(pix_lbl > 0)
        box_mask   = None
        conv_frac  = float(row['conv_frac'])
        strat_frac = float(row['strat_frac'])
        obs_frac   = 0.0
        n_box      = box_h * box_w

        if len(obs_yx) >= min_valid:
            for _ in range(self.max_retries):
                anc      = obs_yx[np.random.randint(len(obs_yx))]
                y_a, x_a = int(anc[0]), int(anc[1])
                y_off    = np.random.randint(0, box_h)
                x_off    = np.random.randint(0, box_w)
                y_lo     = int(np.clip(y_a - y_off, 0, 128 - box_h))
                x_lo     = int(np.clip(x_a - x_off, 0, 128 - box_w))
                y_hi     = y_lo + box_h
                x_hi     = x_lo + box_w

                sub     = pix_lbl[y_lo:y_hi, x_lo:x_hi]
                n_valid = int((sub > 0).sum())

                if n_valid >= min_valid:
                    m = np.zeros((128, 128), dtype='float32')
                    m[y_lo:y_hi, x_lo:x_hi] = 1.0
                    box_mask   = m
                    conv_frac  = float((sub == _CONV_VAL).sum())  / n_valid
                    strat_frac = float((sub == _STRAT_VAL).sum()) / n_valid

                    # ── scale-invariant obs_frac ──────────────────────────────
                    # fraction of BOX that is inside MCS cloud body (Tb < 270K)
                    # scale-invariant: same interpretation for any box size
                    mcs_in_box  = int((m.astype(bool) & mcs_fp).sum())
                    obs_frac    = mcs_in_box / n_box
                    break

        if box_mask is None:
            # fallback: full GPM swath
            box_mask = (pix_lbl > 0).astype('float32')
            mcs_in_box = int((box_mask.astype(bool) & mcs_fp).sum())
            obs_frac   = mcs_in_box / max(int(box_mask.sum()), 1)

        # ── 7-channel input ───────────────────────────────────────────────────
        inp = torch.from_numpy(
            np.concatenate([tb_norm, prec_norm, box_mask[None]], axis=0)
        )   # (7, 128, 128)

        # ── scalars (18 elements; obs_frac at position 4 redefined) ──────────
        ls     = float(row['life_stage']) / self.life_stage_max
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

        scalars = torch.tensor([
            ls, log_lt, log_pk, rel_sz, obs_frac,   # obs_frac redefined (scale-invariant)
            tod_sin, tod_cos, toy_sin, toy_cos,
            lat, lon_sin, lon_cos, is_land,
            tb_mean, tb_std, frac_cold, frac_mod, frac_warm,
        ], dtype=torch.float32)

        target = torch.tensor([conv_frac, strat_frac], dtype=torch.float32)
        return inp, scalars, target


class NpyPatchDatasetV10(NpyPatchDatasetV9):
    """
    Mixed training: box masks (V9) + full GPM swath (run19-style).

    Parameters
    ----------
    full_swath_prob : float [0, 1]
        Probability of using the full GPM swath instead of a random box.
        Default 1/3 gives equal weight to {16×16 box, 32×32 box, full swath}.
    box_sizes, box_threshold, max_retries : same as V9
    """

    def __init__(self, meta_df,
                 cache_path=NPY_CACHE_PATH,
                 precip_cache_path=PRECIP_CACHE_PATH,
                 pixel_label_path=PIXEL_LABEL_PATH,
                 augment=False,
                 life_stage_max=1.0,
                 box_sizes=None,
                 box_threshold=0.80,
                 max_retries=30,
                 full_swath_prob=1/3):

        if box_sizes is None:
            box_sizes = [(16, 16), (32, 32)]

        super().__init__(meta_df,
                         cache_path=cache_path,
                         precip_cache_path=precip_cache_path,
                         pixel_label_path=pixel_label_path,
                         augment=augment,
                         life_stage_max=life_stage_max,
                         box_sizes=box_sizes,
                         box_threshold=box_threshold,
                         max_retries=max_retries)

        self.full_swath_prob = float(full_swath_prob)

    def __getitem__(self, i):
        # ── decide: full swath mode or box mode? ──────────────────────────────
        if np.random.rand() < self.full_swath_prob:
            return self._getitem_full_swath(i)
        else:
            return super().__getitem__(i)   # V9 box logic

    def _getitem_full_swath(self, i):
        """Full GPM swath as mask — identical to run19 training."""
        row = self.meta.iloc[i]
        hi  = int(row['idx'])

        tb_raw   = self._cache[hi].astype('float32')
        prec_raw = np.array(self._precip_cache[hi], dtype='float32')
        pix_lbl  = np.array(self._pixel_cache[hi],  dtype='int8')

        # ── synchronised augmentation ─────────────────────────────────────────
        if self.augment:
            if np.random.rand() > 0.5:
                tb_raw   = np.ascontiguousarray(tb_raw[:,   :, ::-1])
                prec_raw = np.ascontiguousarray(prec_raw[:,  :, ::-1])
                pix_lbl  = np.ascontiguousarray(pix_lbl[:,     ::-1])
            if np.random.rand() > 0.5:
                tb_raw   = np.ascontiguousarray(tb_raw[:,   ::-1, :])
                prec_raw = np.ascontiguousarray(prec_raw[:,  ::-1, :])
                pix_lbl  = np.ascontiguousarray(pix_lbl[::-1,     :])
            k = np.random.randint(4)
            if k:
                tb_raw   = np.ascontiguousarray(np.rot90(tb_raw,   k, axes=(1, 2)))
                prec_raw = np.ascontiguousarray(np.rot90(prec_raw,  k, axes=(1, 2)))
                pix_lbl  = np.ascontiguousarray(np.rot90(pix_lbl,   k, axes=(0, 1)))

        tb_norm   = np.clip((tb_raw - TB_MIN) / (TB_MAX - TB_MIN), 0.0, 1.0)
        prec_norm = np.clip(prec_raw, 0.0, 1.0)
        mcs_fp    = tb_norm[1] < _TB_MCS_THRESH

        # ── full GPM swath mask ───────────────────────────────────────────────
        swath_mask = (pix_lbl > 0).astype('float32')   # (128, 128)

        # scale-invariant obs_frac: fraction of swath-observed pixels in MCS cloud
        n_swath  = max(int(swath_mask.sum()), 1)
        mcs_in   = int((swath_mask.astype(bool) & mcs_fp).sum())
        obs_frac = mcs_in / n_swath

        # targets from metadata (full-swath fractions, already computed)
        conv_frac  = float(row['conv_frac'])
        strat_frac = float(row['strat_frac'])

        # ── 7-channel input ───────────────────────────────────────────────────
        inp = torch.from_numpy(
            np.concatenate([tb_norm, prec_norm, swath_mask[None]], axis=0)
        )

        # ── scalars ───────────────────────────────────────────────────────────
        ls     = float(row['life_stage']) / self.life_stage_max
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

        scalars = torch.tensor([
            ls, log_lt, log_pk, rel_sz, obs_frac,
            tod_sin, tod_cos, toy_sin, toy_cos,
            lat, lon_sin, lon_cos, is_land,
            tb_mean, tb_std, frac_cold, frac_mod, frac_warm,
        ], dtype=torch.float32)

        target = torch.tensor([conv_frac, strat_frac], dtype=torch.float32)
        return inp, scalars, target


class NpyPatchDatasetV11(NpyPatchDatasetV10):
    """
    Same training modes as V10 (full-swath / 16x16 box / 32x32 box), but the
    mask channel is 3-valued (+1 swath&system, -1 swath&~system, 0 no-swath)
    instead of binary.

    Box samples with zero +1 pixels are never trained on: a different random
    training sample is drawn instead of falling back to the full swath.
    """

    def __init__(self, meta_df,
                 cache_path=NPY_CACHE_PATH,
                 precip_cache_path=PRECIP_CACHE_PATH,
                 pixel_label_path=PIXEL_LABEL_PATH,
                 swath_raw_path=SWATH_RAW_PATH,
                 augment=False,
                 life_stage_max=1.0,
                 box_sizes=None,
                 box_threshold=0.80,
                 max_retries=30,
                 full_swath_prob=1/3,
                 max_redraws=8):

        super().__init__(meta_df,
                         cache_path=cache_path,
                         precip_cache_path=precip_cache_path,
                         pixel_label_path=pixel_label_path,
                         augment=augment,
                         life_stage_max=life_stage_max,
                         box_sizes=box_sizes,
                         box_threshold=box_threshold,
                         max_retries=max_retries,
                         full_swath_prob=full_swath_prob)

        self._swath_raw_cache = np.load(swath_raw_path, mmap_mode='r')
        self.max_redraws      = max_redraws

    # ── shared helpers ──────────────────────────────────────────────────────

    def _load_arrays(self, i):
        row = self.meta.iloc[i]
        hi  = int(row['idx'])

        tb_raw    = self._cache[hi].astype('float32')
        prec_raw  = np.array(self._precip_cache[hi],     dtype='float32')
        pix_lbl   = np.array(self._pixel_cache[hi],      dtype='int8')
        swath_raw = np.array(self._swath_raw_cache[hi],  dtype='int8')

        if self.augment:
            if np.random.rand() > 0.5:
                tb_raw    = np.ascontiguousarray(tb_raw[:,   :, ::-1])
                prec_raw  = np.ascontiguousarray(prec_raw[:,  :, ::-1])
                pix_lbl   = np.ascontiguousarray(pix_lbl[:,     ::-1])
                swath_raw = np.ascontiguousarray(swath_raw[:,   ::-1])
            if np.random.rand() > 0.5:
                tb_raw    = np.ascontiguousarray(tb_raw[:,   ::-1, :])
                prec_raw  = np.ascontiguousarray(prec_raw[:,  ::-1, :])
                pix_lbl   = np.ascontiguousarray(pix_lbl[::-1,     :])
                swath_raw = np.ascontiguousarray(swath_raw[::-1,   :])
            k = np.random.randint(4)
            if k:
                tb_raw    = np.ascontiguousarray(np.rot90(tb_raw,    k, axes=(1, 2)))
                prec_raw  = np.ascontiguousarray(np.rot90(prec_raw,   k, axes=(1, 2)))
                pix_lbl   = np.ascontiguousarray(np.rot90(pix_lbl,    k, axes=(0, 1)))
                swath_raw = np.ascontiguousarray(np.rot90(swath_raw,  k, axes=(0, 1)))

        return row, tb_raw, prec_raw, pix_lbl, swath_raw

    @staticmethod
    def _mask3_from(pix_lbl, swath_raw):
        """+1 swath&system, -1 swath&~system, 0 no-swath."""
        m3 = np.where(pix_lbl > 0, 1.0, np.where(swath_raw > 0, -1.0, 0.0))
        return m3.astype('float32')

    def _scalars(self, row, tb_norm, obs_frac):
        ls     = float(row['life_stage']) / self.life_stage_max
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
        return torch.tensor([
            ls, log_lt, log_pk, rel_sz, obs_frac,
            tod_sin, tod_cos, toy_sin, toy_cos,
            lat, lon_sin, lon_cos, is_land,
            tb_mean, tb_std, frac_cold, frac_mod, frac_warm,
        ], dtype=torch.float32)

    # ── dispatch ─────────────────────────────────────────────────────────────

    def __getitem__(self, i):
        if np.random.rand() < self.full_swath_prob:
            return self._getitem_full_swath(i)
        return self._getitem_box_3val(i)

    # ── full swath (3-valued) ───────────────────────────────────────────────

    def _getitem_full_swath(self, i):
        row, tb_raw, prec_raw, pix_lbl, swath_raw = self._load_arrays(i)

        tb_norm   = np.clip((tb_raw - TB_MIN) / (TB_MAX - TB_MIN), 0.0, 1.0)
        prec_norm = np.clip(prec_raw, 0.0, 1.0)
        mcs_fp    = tb_norm[1] < _TB_MCS_THRESH

        mask3 = self._mask3_from(pix_lbl, swath_raw)

        # scale-invariant obs_frac: unaffected by the -1/0 distinction —
        # still computed from the +1 (swath&system) region only, same as V10.
        swath_mask = (pix_lbl > 0)
        n_swath  = max(int(swath_mask.sum()), 1)
        mcs_in   = int((swath_mask & mcs_fp).sum())
        obs_frac = mcs_in / n_swath

        conv_frac  = float(row['conv_frac'])
        strat_frac = float(row['strat_frac'])

        inp = torch.from_numpy(
            np.concatenate([tb_norm, prec_norm, mask3[None]], axis=0)
        )
        scalars = self._scalars(row, tb_norm, obs_frac)
        target  = torch.tensor([conv_frac, strat_frac], dtype=torch.float32)
        return inp, scalars, target

    # ── box (3-valued, drop-if-no-overlap) ──────────────────────────────────

    def _getitem_box_3val(self, i, _redraw=0):
        row, tb_raw, prec_raw, pix_lbl, swath_raw = self._load_arrays(i)

        tb_norm   = np.clip((tb_raw - TB_MIN) / (TB_MAX - TB_MIN), 0.0, 1.0)
        prec_norm = np.clip(prec_raw, 0.0, 1.0)
        mcs_fp    = tb_norm[1] < _TB_MCS_THRESH

        size_idx     = np.random.randint(len(self.box_sizes))
        box_h, box_w = self.box_sizes[size_idx]
        n_box        = box_h * box_w

        obs_yx    = np.argwhere(pix_lbl > 0)   # anchor on the +1 region, as in V9/V10
        box_found = False
        conv_frac = strat_frac = obs_frac = 0.0
        mask3 = None

        if len(obs_yx) > 0:
            for _ in range(self.max_retries):
                anc      = obs_yx[np.random.randint(len(obs_yx))]
                y_a, x_a = int(anc[0]), int(anc[1])
                y_off    = np.random.randint(0, box_h)
                x_off    = np.random.randint(0, box_w)
                y_lo     = int(np.clip(y_a - y_off, 0, 128 - box_h))
                x_lo     = int(np.clip(x_a - x_off, 0, 128 - box_w))
                y_hi     = y_lo + box_h
                x_hi     = x_lo + box_w

                sub_lbl = pix_lbl[y_lo:y_hi, x_lo:x_hi]
                n_valid = int((sub_lbl > 0).sum())   # >=1 +1-pixel required (was >=80% before)

                if n_valid >= 1:
                    sub_swath = swath_raw[y_lo:y_hi, x_lo:x_hi]
                    m3 = np.zeros((128, 128), dtype='float32')
                    m3[y_lo:y_hi, x_lo:x_hi] = self._mask3_from(sub_lbl, sub_swath)
                    mask3      = m3
                    conv_frac  = float((sub_lbl == _CONV_VAL).sum())  / n_valid
                    strat_frac = float((sub_lbl == _STRAT_VAL).sum()) / n_valid

                    box_b      = np.zeros((128, 128), dtype=bool)
                    box_b[y_lo:y_hi, x_lo:x_hi] = True
                    mcs_in_box = int((box_b & mcs_fp).sum())
                    obs_frac   = mcs_in_box / n_box   # scale-invariant, same as V9/V10
                    box_found  = True
                    break

        if not box_found:
            # No box anywhere in this system touches the +1 (swath&system) region
            # within max_retries -> never train on it; substitute a different
            # random training sample instead (no full-swath fallback).
            if _redraw >= self.max_redraws:
                return self._getitem_full_swath(i)   # extremely rare last resort
            j = int(np.random.randint(len(self.meta)))
            return self._getitem_box_3val(j, _redraw=_redraw + 1)

        inp = torch.from_numpy(
            np.concatenate([tb_norm, prec_norm, mask3[None]], axis=0)
        )
        scalars = self._scalars(row, tb_norm, obs_frac)
        target  = torch.tensor([conv_frac, strat_frac], dtype=torch.float32)
        return inp, scalars, target


# ── training ──────────────────────────────────────────────────────────────────
def make_conv_weighted_sampler(meta_df, conv_scale=5.0):
    """
    WeightedRandomSampler that upsamples conv-dominated training samples.

    weight_i = 1 + conv_scale * conv_frac_i

    conv_scale=5 means a sample with conv_frac=1 is drawn 6× more often than
    one with conv_frac=0.  Typical values: 3–10.
    """
    w = 1.0 + conv_scale * meta_df['conv_frac'].values.astype('float64')
    return WeightedRandomSampler(
        weights=torch.from_numpy(w).float(),
        num_samples=len(w),
        replacement=True,
    )


def run_epoch(model, loader, optimizer, device, train=True,
              lambda_consistency=0.0, n_aug=4, grad_clip=0.0):
    """
    One pass over loader.

    If lambda_consistency > 0 and train=True, generates n_aug randomly
    augmented views per batch and adds a consistency penalty:
        L = L_fraction(original) + lambda_consistency * Var(all views)
    """
    model.train(train)
    total_loss = total_frac_loss = total_cons_loss = total_mae = n = 0
    with torch.set_grad_enabled(train):
        for tb, scalars, target in loader:
            tb, scalars, target = (x.to(device) for x in (tb, scalars, target))
            pred      = model(tb, scalars)
            obs_frac  = scalars[:, NpyPatchDatasetV2.OBS_FRAC_IDX]
            frac_loss = fraction_loss(pred, target, weights=obs_frac)
            loss      = frac_loss
            cons_loss = 0.0

            if train and lambda_consistency > 0.0:
                aug_preds = [pred]
                for _ in range(n_aug):
                    aug_preds.append(model(_random_augment_tb(tb), scalars))
                # variance across (n_aug+1) views, averaged over batch and outputs
                cons_loss = torch.stack(aug_preds, dim=0).var(dim=0).mean()
                loss = frac_loss + lambda_consistency * cons_loss

            if train:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            bs               = len(tb)
            total_loss      += loss.item() * bs
            total_frac_loss += frac_loss.item() * bs
            total_cons_loss += (cons_loss.item() if isinstance(cons_loss, torch.Tensor) else cons_loss) * bs
            total_mae       += (pred - target).abs().mean(dim=1).sum().item()
            n               += bs
    return total_loss / n, total_frac_loss / n, total_cons_loss / n, total_mae / n


def train(
    model,
    train_loader,
    val_loader,
    *,
    device=None,
    lr=3e-4,
    weight_decay=1e-4,
    max_epochs=100,
    patience=12,
    lr_factor=0.5,
    lr_patience=6,
    ema_alpha=0.3,
    checkpoint_dir=CHECKPOINT_DIR,
    checkpoint_every=5,
    lambda_consistency=0.0,
    n_aug=4,
    grad_clip=1.0,
):
    """
    Training loop with ReduceLROnPlateau, early stopping, and checkpoint saving.

    Saves
    -----
    checkpoint_dir/best_model.pt         — best val-loss weights
    checkpoint_dir/checkpoint_epoch_N.pt — full state every checkpoint_every epochs
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    if device is None:
        device = torch.device(
            'cuda' if torch.cuda.is_available() else
            'mps'  if torch.backends.mps.is_available() else 'cpu'
        )
    model.to(device)
    print(f'Training on {device}')

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=lr_factor, patience=lr_patience
    )
    stopper = EarlyStopping(patience=patience, ema_alpha=ema_alpha)
    history = {k: [] for k in ('train_loss', 'val_loss', 'train_mae', 'val_mae',
                               'train_frac_loss', 'train_cons_loss', 'lr')}

    for epoch in range(1, max_epochs + 1):
        tr_loss, tr_frac, tr_cons, tr_mae = run_epoch(
            model, train_loader, optimizer, device, train=True,
            lambda_consistency=lambda_consistency, n_aug=n_aug, grad_clip=grad_clip)
        vl_loss, vl_frac, _vl_cons, vl_mae = run_epoch(
            model, val_loader, optimizer, device, train=False)

        scheduler.step(vl_loss)
        stopper(vl_loss, model)

        current_lr = optimizer.param_groups[0]['lr']
        history['train_loss'].append(tr_loss)
        history['val_loss'].append(vl_loss)
        history['train_mae'].append(tr_mae)
        history['val_mae'].append(vl_mae)
        history['train_frac_loss'].append(tr_frac)
        history['train_cons_loss'].append(tr_cons)
        history['lr'].append(current_lr)

        cons_str = f'  cons {tr_cons:.4f}' if lambda_consistency > 0 else ''
        print(f'Epoch {epoch:3d}  '
              f'train {tr_loss:.4f} (frac {tr_frac:.4f}{cons_str})  mae {tr_mae:.4f}  '
              f'val {vl_loss:.4f}  mae {vl_mae:.4f}  '
              f'lr {current_lr:.1e}', flush=True)

        if stopper.counter == 0:
            torch.save({'epoch': epoch,
                        'model_state_dict': stopper.best_state,
                        'val_loss': vl_loss},
                       os.path.join(checkpoint_dir, 'best_model.pt'))
            print(f'  → best model saved (val_loss={vl_loss:.5f})', flush=True)

        if epoch % checkpoint_every == 0:
            ckpt_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch:03d}.pt')
            torch.save({'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'history': history,
                        'val_loss': vl_loss},
                       ckpt_path)
            print(f'  → checkpoint saved: {ckpt_path}', flush=True)

        if stopper.stop:
            print(f'Early stopping at epoch {epoch}.')
            break

    stopper.restore_best(model)
    print(f'\nBest val loss: {stopper.best_loss:.5f}')
    return history
