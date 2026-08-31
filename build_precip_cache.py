"""
build_precip_cache.py
=====================
Extract 128×128 IMERG precipitation patches for every sample in the metadata
and save to a (N, 3, 128, 128) float16 npy cache.

Output channels:  [precip_tm1, precip_t, precip_tp1]  (30 min before/at/after Tb)
Normalisation:    log1p(P) / log1p(PRECIP_CLIP)  →  [0, 1]  (PRECIP_CLIP = 50 mm/hr)

Grid notes
----------
Both TbExpand.nc and ImergExpand.nc share the same 0.04° grid:
  lon: -180 → +179.96  (9000 pts)  step +0.04°
  lat:  +40  →  -40.00  (2001 pts)  step -0.04°

Usage
-----
    python build_precip_cache.py \\
        --imerg-tar  "/Volumes/Extreme Pro/convection/gpm_select_ImergExpand.tar" \\
        --meta       "/Volumes/Extreme Pro/convection/data_from_hpc/patch_metadata_v2.parquet" \\
        --out        "/Volumes/Extreme Pro/convection/data/precip_patches_128.npy"
"""

import os
import sys
import argparse
import tarfile
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import netCDF4 as nc

# ── constants ─────────────────────────────────────────────────────────────────
PATCH_SIZE  = 128
HALF        = PATCH_SIZE // 2        # 64
LAT0        = 40.0                   # lat at grid index 0
LON0        = -180.0                 # lon at grid index 0
DLON        = 0.04
DLAT        = 0.04                   # absolute step; lat decreases with index
NLON        = 9000
NLAT        = 2001
PRECIP_CLIP = 50.0                   # mm/hr clip value
LOG_SCALE   = float(np.log1p(PRECIP_CLIP))   # ≈ 3.93


# ─────────────────────────────────────────────────────────────────────────────
# Grid helpers
# ─────────────────────────────────────────────────────────────────────────────

def latlon_to_idx(center_lat, center_lon):
    i_lat = int(round((LAT0 - center_lat) / DLAT))
    i_lon = int(round((center_lon - LON0) / DLON))
    return i_lat, i_lon


def extract_patch(field_2d, i_lat, i_lon):
    """
    (NLAT, NLON) → (PATCH_SIZE, PATCH_SIZE) centred on (i_lat, i_lon).
    Lat boundary: zero-pad.  Lon boundary: circular wrap.
    """
    r0, r1 = i_lat - HALF, i_lat + HALF

    # lat clamp
    src_r0 = max(r0, 0);   src_r1 = min(r1, NLAT)
    dst_r0 = src_r0 - r0;  dst_r1 = dst_r0 + (src_r1 - src_r0)

    patch = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype='float32')
    if src_r0 >= src_r1:
        return patch

    # lon circular wrap
    c0, c1 = i_lon - HALF, i_lon + HALF
    cols = np.arange(c0, c1) % NLON
    patch[dst_r0:dst_r1, :] = field_2d[src_r0:src_r1, :][:, cols]
    return patch


def normalise(patch):
    return (np.log1p(np.clip(patch, 0.0, PRECIP_CLIP)) / LOG_SCALE).astype('float16')


# ─────────────────────────────────────────────────────────────────────────────
# File loader
# ─────────────────────────────────────────────────────────────────────────────

class ImergLoader:
    """Opens ImergExpand.nc files from a directory or directly from a tar."""

    def __init__(self, imerg_dir=None, imerg_tar=None):
        self._dir  = imerg_dir
        self._tarf = tarfile.open(imerg_tar, 'r') if imerg_tar else None
        self._cache = {}   # date_str → (time_arr, precip_arr)

    def _fname(self, date_str):
        return f'{date_str}_ImergExpand.nc'

    def has(self, date_str):
        if self._dir:
            return os.path.exists(os.path.join(self._dir, self._fname(date_str)))
        try:
            self._tarf.getmember(self._fname(date_str)); return True
        except KeyError:
            return False

    def _open(self, date_str):
        if self._dir:
            return nc.Dataset(os.path.join(self._dir, self._fname(date_str)))
        data = self._tarf.extractfile(self._fname(date_str)).read()
        return nc.Dataset('inmemory.nc', memory=data)

    def _load(self, date_str, t_indices):
        """Load only the required time slices (much faster than reading all 48)."""
        ds = self._open(date_str)
        t  = np.array(ds.variables['time'][:], dtype='float32')
        P  = {ti: np.array(ds.variables['Precipitation'][ti], dtype='float32')
              for ti in t_indices}
        ds.close()
        return t, P

    def get(self, date_str, t_indices):
        """Return (time_arr, {t_idx: field_2d}) loading only needed slices."""
        if date_str not in self._cache:
            self._cache[date_str] = self._load(date_str, t_indices)
            if len(self._cache) > 3:
                del self._cache[next(iter(self._cache))]
        else:
            # add any newly requested slices not yet cached
            t_arr, P_dict = self._cache[date_str]
            missing = [ti for ti in t_indices if ti not in P_dict]
            if missing:
                ds = self._open(date_str)
                for ti in missing:
                    P_dict[ti] = np.array(ds.variables['Precipitation'][ti], dtype='float32')
                ds.close()
        return self._cache[date_str]

    def close(self):
        if self._tarf:
            self._tarf.close()


def adj_date(date_str, delta):
    return (datetime.strptime(date_str, '%Y%m%d') + timedelta(days=delta)).strftime('%Y%m%d')


def resolve(date_str, t_idx):
    """Resolve a potentially out-of-range t_idx to (actual_date, actual_t_idx)."""
    if t_idx < 0:
        return adj_date(date_str, -1), 48 + t_idx
    if t_idx >= 48:
        return adj_date(date_str, +1), t_idx - 48
    return date_str, t_idx


def precip_field(loader, date_str, t_idx, preloaded_dates):
    """Return (NLAT, NLON) array, using pre-loaded slices where possible."""
    d, ti = resolve(date_str, t_idx)
    if not loader.has(d):
        return None
    _, P = loader.get(d, preloaded_dates.get(d, set()))
    return P.get(ti)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--imerg-dir', default=None)
    p.add_argument('--imerg-tar', default=None)
    p.add_argument('--meta', default='/Volumes/Extreme Pro/convection/data_from_hpc/patch_metadata_v2.parquet')
    p.add_argument('--out',  default='/Volumes/Extreme Pro/convection/data/precip_patches_128.npy')
    return p.parse_args()


def main():
    args = parse_args()
    if not args.imerg_dir and not args.imerg_tar:
        print('ERROR: provide --imerg-dir or --imerg-tar'); sys.exit(1)

    print('Loading metadata …')
    meta = pd.read_parquet(args.meta)
    N    = len(meta)
    print(f'  {N:,} samples')

    # Output size must match the H5 file (indexed by idx, not sequential row number)
    N_cache = int(meta['idx'].max()) + 1
    print(f'  max idx={N_cache-1}  →  cache shape ({N_cache}, 3, {PATCH_SIZE}, {PATCH_SIZE})')

    done_path = args.out.replace('.npy', '_done.npy')
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    resuming = os.path.exists(args.out) and os.path.exists(done_path)
    if resuming:
        out  = np.lib.format.open_memmap(args.out,  mode='r+', dtype='float16', shape=(N_cache, 3, PATCH_SIZE, PATCH_SIZE))
        done = np.lib.format.open_memmap(done_path, mode='r+', dtype='bool',    shape=(N_cache,))
        n_done = done.sum()
        print(f'Resuming — {n_done:,} samples already done, {N - n_done:,} remaining')
    else:
        print(f'Creating output: {args.out}')
        out  = np.lib.format.open_memmap(args.out,  mode='w+', dtype='float16', shape=(N_cache, 3, PATCH_SIZE, PATCH_SIZE))
        done = np.lib.format.open_memmap(done_path, mode='w+', dtype='bool',    shape=(N_cache,))

    loader  = ImergLoader(imerg_dir=args.imerg_dir, imerg_tar=args.imerg_tar)
    missing = 0

    meta['_date_str'] = meta['date'].astype(str).str[:8]
    groups = meta.groupby('_date_str', sort=True)
    print(f'  {len(groups)} unique dates\n')

    processed = 0
    for date_str, grp in groups:
        if not loader.has(date_str):
            print(f'  SKIP {date_str} — file missing ({len(grp)} samples)')
            missing += len(grp); processed += len(grp)
            continue

        # ── skip entire date if all samples are already done ──────────────────
        if all(done[int(row['idx'])] for _, row in grp.iterrows()):
            processed += len(grp)
            continue

        # ── pre-compute all time indices needed for this date ─────────────────
        # Load a throwaway time array to resolve utc_hour → t_idx
        tmp_ds = loader._open(date_str)
        time_arr = np.array(tmp_ds.variables['time'][:], dtype='float32')
        tmp_ds.close()

        needed = {}   # date_str → set of t_indices to pre-load
        for _, row in grp.iterrows():
            utc_h = float(row.get('utc_hour_tb', row['utc_hour_flag']))
            ti    = int(np.argmin(np.abs(time_arr - utc_h)))
            for dt in (-1, 0, +1):
                d, t = resolve(date_str, ti + dt)
                needed.setdefault(d, set()).add(t)

        # Pre-load only the required slices for each date
        for d, tset in needed.items():
            if loader.has(d):
                loader.get(d, tset)

        # ── extract patches ───────────────────────────────────────────────────
        for _, row in grp.iterrows():
            idx   = int(row['idx'])

            if done[idx]:          # already written in a previous run
                processed += 1
                continue

            utc_h = float(row.get('utc_hour_tb', row['utc_hour_flag']))
            ti    = int(np.argmin(np.abs(time_arr - utc_h)))
            i_lat, i_lon = latlon_to_idx(float(row['center_lat']),
                                          float(row['center_lon']))

            channels = []
            for dt in (-1, 0, +1):
                f = precip_field(loader, date_str, ti + dt, needed)
                p = extract_patch(f, i_lat, i_lon) if f is not None \
                    else np.zeros((PATCH_SIZE, PATCH_SIZE), dtype='float32')
                channels.append(normalise(p))

            out[idx]  = np.stack(channels, axis=0)
            done[idx] = True
            processed += 1

            if processed % 5000 == 0:
                out.flush(); done.flush()
                print(f'  {processed:,}/{N:,}  ({100*processed/N:.1f}%)  '
                      f'missing={missing}', flush=True)

    out.flush(); done.flush()
    loader.close()
    print(f'\nDone.  {processed:,} samples  missing={missing}')
    print(f'Output: {args.out}  ({os.path.getsize(args.out)/1e9:.2f} GB)')


if __name__ == '__main__':
    main()
