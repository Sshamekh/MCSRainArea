"""
build_full_track_cache.py
=========================
Build Tb + IMERG patch caches and metadata for ALL MCS timesteps in the
full TOOCAN track file (not just GPM-overlapping ones).

Outputs (per year, in --out-dir)
---------------------------------
  tb_patches_full_128_{year}.npy      — (N_yr, 3, 128, 128) float16
  precip_patches_full_128_{year}.npy  — (N_yr, 3, 128, 128) float16
  sys_mask_full_128_{year}.npy        — (N_yr, 128, 128)    int8  (TOOCAN system
                                        mask = DCS_number == dcs_id, the tracking
                                        boundary; analogue of the H5's
                                        sys_mask_patches for full-track systems)
  full_track_done_{year}.npy          — (N_yr,) bool  (Tb/precip resume flag)
  full_track_sysmask_done_{year}.npy  — (N_yr,) bool  (sys_mask resume flag)

  full_track_meta.parquet             — combined metadata across all years

The sys_mask cache has its OWN done flag, so it can be backfilled onto an
existing Tb/precip build without recomputing them:
  python build_full_track_cache.py ... --year 2015 --sys-mask-only

Within each year file, idx is 0-based (row in that year's npy array).
The metadata parquet has a 'year' column to identify which file to load.

Usage (HPC example)
-------------------
    python build_full_track_cache.py \\
        --tracks     /glade/derecho/scratch/user/data_conv/mcs_tracks_full.parquet \\
        --tb-dir     /glade/derecho/scratch/user/data_mcs \\
        --imerg-dir  /glade/derecho/scratch/user/data_mcs \\
        --out-dir    /glade/derecho/scratch/user/data_conv \\
        --area-min   10000 \\
        --lifetime-min 6

    # Process a single year (e.g. for reruns or PBS array jobs):
    python build_full_track_cache.py ... --year 2008
"""

import os, sys, argparse, math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import netCDF4 as nc

# ── grid constants (identical to TbExpand / ImergExpand grid) ─────────────────
PATCH_SIZE  = 128
HALF        = PATCH_SIZE // 2
LAT0        = 40.0
LON0        = -180.0
DLON = DLAT = 0.04
NLON        = 9000
NLAT        = 2001
PRECIP_CLIP = 50.0
LOG_SCALE   = float(np.log1p(PRECIP_CLIP))
TB_FILL     = 310.0   # fill for masked/missing Tb — matches training pipeline (tracks_compute.py → NaN → TB_MAX=310)


# ── grid helpers ──────────────────────────────────────────────────────────────

def latlon_to_idx(lat, lon):
    return int(round((LAT0 - lat) / DLAT)), int(round((lon - LON0) / DLON))


def extract_patch(field_2d, i_lat, i_lon, fill=0.0):
    r0, r1  = i_lat - HALF, i_lat + HALF
    src_r0  = max(r0, 0);  src_r1 = min(r1, NLAT)
    dst_r0  = src_r0 - r0; dst_r1 = dst_r0 + (src_r1 - src_r0)
    patch   = np.full((PATCH_SIZE, PATCH_SIZE), fill, dtype='float32')
    if src_r0 >= src_r1:
        return patch
    cols = np.arange(i_lon - HALF, i_lon + HALF) % NLON
    patch[dst_r0:dst_r1, :] = field_2d[src_r0:src_r1][:, cols]
    return patch


def adj_date(date_str, delta):
    return (datetime.strptime(date_str, '%Y%m%d') + timedelta(days=delta)).strftime('%Y%m%d')


def resolve(date_str, t_idx):
    if t_idx < 0:
        return adj_date(date_str, -1), 48 + t_idx
    if t_idx >= 48:
        return adj_date(date_str, +1), t_idx - 48
    return date_str, t_idx


# ── file loaders ──────────────────────────────────────────────────────────────

class DailyLoader:
    """Generic loader for TbExpand.nc or ImergExpand.nc."""

    def __init__(self, data_dir, suffix, var_name, fill, as_int=False):
        self._dir  = data_dir
        self._suf  = suffix
        self._var  = var_name
        self._fill = fill
        self._as_int = as_int   # True for DCS_number segmentation (exact integer ids)
        self._cache = {}   # date_str → (time_arr, {t_idx: 2d_array})

    def _path(self, date_str):
        return os.path.join(self._dir, f'{date_str}{self._suf}')

    def has(self, date_str):
        return os.path.exists(self._path(date_str))

    def get_time(self, date_str):
        if date_str not in self._cache:
            ds = nc.Dataset(self._path(date_str))
            t  = np.array(ds.variables['time'][:], dtype='float32')
            ds.close()
            self._cache[date_str] = (t, {})
        return self._cache[date_str][0]

    def get_slice(self, date_str, t_idx):
        if date_str not in self._cache:
            self._cache[date_str] = (self.get_time(date_str), {})
        t_arr, slices = self._cache[date_str]
        if t_idx not in slices:
            ds  = nc.Dataset(self._path(date_str))
            raw = ds.variables[self._var][t_idx]
            ds.close()
            if self._as_int:
                # DCS_number: per-pixel system id — keep EXACT (ids reach ~2e9,
                # not representable in float32). 0 / masked / sentinels = no system.
                if hasattr(raw, 'filled'):
                    raw = raw.filled(0)
                arr = np.asarray(raw)
                arr = np.where(arr < 0, 0, arr).astype('int64')
            else:
                # handle netCDF4 masked arrays and source-data sentinels (e.g. -10000)
                if hasattr(raw, 'filled'):
                    raw = raw.filled(self._fill)
                arr = np.array(raw, dtype='float32')
                arr[arr <= -9000.0] = self._fill   # replace outside-MCS sentinels
                arr[~np.isfinite(arr)] = self._fill
            slices[t_idx] = arr
        if len(self._cache) > 4:
            oldest = next(iter(self._cache))
            del self._cache[oldest]
        return slices[t_idx]

    def patch_3ch(self, date_str, t_idx, i_lat, i_lon):
        """Return (3, 128, 128) for t-1, t, t+1."""
        channels = []
        for dt in (-1, 0, +1):
            d, ti = resolve(date_str, t_idx + dt)
            if self.has(d):
                field = self.get_slice(d, ti)
                p = extract_patch(field, i_lat, i_lon, fill=self._fill)
            else:
                p = np.full((PATCH_SIZE, PATCH_SIZE), self._fill, dtype='float32')
            channels.append(p)
        return np.stack(channels, axis=0)   # (3, 128, 128)


# ── track-level scalar computation ───────────────────────────────────────────

def compute_track_stats(tracks):
    """Add peak_area_km2, total_lifetime_h, life_stage to each row."""
    stats = tracks.groupby('dcs_id').agg(
        peak_area_km2  = ('area_km2', 'max'),
        birth_time     = ('datetime', 'min'),
        death_time     = ('datetime', 'max'),
    ).reset_index()
    stats['total_lifetime_h'] = (
        (stats['death_time'] - stats['birth_time']).dt.total_seconds() / 3600
    )
    tracks = tracks.merge(stats[['dcs_id', 'peak_area_km2',
                                  'total_lifetime_h', 'birth_time', 'death_time']],
                          on='dcs_id', how='left')
    dt_h = (tracks['datetime'] - tracks['birth_time']).dt.total_seconds() / 3600
    tracks['life_stage'] = (dt_h / tracks['total_lifetime_h'].clip(lower=1e-3)).clip(0, 1)
    return tracks


def is_land_simple(lat, lon):
    """Very rough land flag based on coarse continent bounding boxes."""
    boxes = [
        (-35, 37, -18, 52),   # Africa
        (  0, 40,  70, 145),  # Asia
        ( 35, 70,  -5,  60),  # Europe
        (-55, 15, -82,  -35), # S. America
        ( 15, 72, -170, -55), # N. America
        (-46,  0,  110, 180), # Australia+SE Asia
    ]
    for (lat_s, lat_n, lon_w, lon_e) in boxes:
        if lat_s <= lat <= lat_n and lon_w <= lon <= lon_e:
            return 1.0
    return 0.0


# ── argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--tracks',       required=True,
                   help='mcs_tracks_full.parquet')
    p.add_argument('--tb-dir',       required=True,
                   help='Directory with YYYYMMDD_TbExpand.nc files')
    p.add_argument('--imerg-dir',    required=True,
                   help='Directory with YYYYMMDD_ImergExpand.nc files')
    p.add_argument('--out-dir',      required=True,
                   help='Output directory')
    p.add_argument('--area-min',     type=float, default=10000.0,
                   help='Per-TIMESTEP min area (km^2). Set 0 to keep all timesteps '
                        '(full lifecycle incl. small birth/decay stages).')
    p.add_argument('--peak-area-min', type=float, default=0.0,
                   help='Per-SYSTEM min PEAK area (km^2). Keeps every timestep of any '
                        'system that ever reaches this size — use with --area-min 0 to '
                        'retain the full lifecycle of genuine MCS only.')
    p.add_argument('--lifetime-min', type=float, default=6.0)
    p.add_argument('--date-start',   type=str,   default=None,
                   help='Start date YYYYMMDD (optional)')
    p.add_argument('--date-end',     type=str,   default=None,
                   help='End date YYYYMMDD (optional)')
    p.add_argument('--year',         type=int,   default=None,
                   help='Process only this year (e.g. --year 2008)')
    p.add_argument('--chunk',        type=int,   default=5000,
                   help='Flush every N samples')
    p.add_argument('--sys-mask-only', action='store_true',
                   help='Only build the sys_mask_full cache (DCS_number) — leaves '
                        'existing Tb/precip caches untouched. Use to backfill the '
                        'tracking-boundary mask onto a year already built.')
    p.add_argument('--no-meta', action='store_true',
                   help='Skip the final full_track_meta.parquet rebuild. Use when '
                        'running many years in PARALLEL (the meta already exists and '
                        'is unchanged by a sys-mask backfill) so jobs never write it '
                        'concurrently. Refresh meta once afterwards if needed.')
    return p.parse_args()


# ── per-year processing ───────────────────────────────────────────────────────

META_COLS = ['idx', 'year', 'dcs_id', 'date', 'utc_hour_flag', 'center_lat',
             'center_lon', 'A_km2', 'peak_area_km2', 'total_lifetime_h',
             'life_stage', 'doy', 'obs_frac', 'conv_frac', 'strat_frac',
             'is_land', 'datetime']


def process_year(year, yr_tracks, out_dir, tb_loader, imerg_loader, seg_loader,
                 chunk, sys_mask_only):
    N_yr   = len(yr_tracks)
    shape3 = (N_yr, 3, PATCH_SIZE, PATCH_SIZE)
    shape1 = (N_yr, PATCH_SIZE, PATCH_SIZE)

    tb_path       = os.path.join(out_dir, f'tb_patches_full_128_{year}.npy')
    prec_path     = os.path.join(out_dir, f'precip_patches_full_128_{year}.npy')
    done_path     = os.path.join(out_dir, f'full_track_done_{year}.npy')
    sys_path      = os.path.join(out_dir, f'sys_mask_full_128_{year}.npy')
    sys_done_path = os.path.join(out_dir, f'full_track_sysmask_done_{year}.npy')

    # ── sys_mask cache (own done flag, so it can be backfilled onto an existing
    #    Tb/precip build via --sys-mask-only) ──────────────────────────────────
    if os.path.exists(sys_done_path):
        sys_cache = np.lib.format.open_memmap(sys_path,      mode='r+', dtype='int8', shape=shape1)
        sys_done  = np.lib.format.open_memmap(sys_done_path, mode='r+', dtype='bool', shape=(N_yr,))
        print(f'  {year}: sys_mask resuming  {sys_done.sum():,} / {N_yr:,} already done')
    else:
        sys_cache = np.lib.format.open_memmap(sys_path,      mode='w+', dtype='int8', shape=shape1)
        sys_done  = np.lib.format.open_memmap(sys_done_path, mode='w+', dtype='bool', shape=(N_yr,))

    # ── Tb / precip caches (untouched in --sys-mask-only mode) ────────────────
    if sys_mask_only:
        tb_cache = prec_cache = done = None
        print(f'  {year}: sys-mask-only — Tb/precip caches untouched')
    elif os.path.exists(done_path):
        tb_cache   = np.lib.format.open_memmap(tb_path,   mode='r+', dtype='float16', shape=shape3)
        prec_cache = np.lib.format.open_memmap(prec_path, mode='r+', dtype='float16', shape=shape3)
        done       = np.lib.format.open_memmap(done_path, mode='r+', dtype='bool',    shape=(N_yr,))
        print(f'  {year}: Tb/precip resuming  {done.sum():,} / {N_yr:,} already done')
    else:
        tb_cache   = np.lib.format.open_memmap(tb_path,   mode='w+', dtype='float16', shape=shape3)
        prec_cache = np.lib.format.open_memmap(prec_path, mode='w+', dtype='float16', shape=shape3)
        done       = np.lib.format.open_memmap(done_path, mode='w+', dtype='bool',    shape=(N_yr,))

    print(f'  {year}: {N_yr:,} timesteps')

    yr_tracks = yr_tracks.copy()
    yr_tracks['_date_str'] = yr_tracks['date'].astype(str).str[:8]
    groups = yr_tracks.groupby('_date_str', sort=True)
    processed = skipped = 0

    for date_str, grp in groups:
        if not tb_loader.has(date_str):
            print(f'    SKIP {date_str} — Tb file missing')
            skipped += len(grp); processed += len(grp)
            continue

        time_arr = tb_loader.get_time(date_str)

        for row in grp.itertuples():
            idx = int(row.idx)
            need_tb  = (not sys_mask_only) and (not done[idx])
            need_sys = not sys_done[idx]
            if not need_tb and not need_sys:
                processed += 1
                continue

            utc_h  = float(row.utc_hour_flag)
            t_idx  = int(np.argmin(np.abs(time_arr - utc_h)))
            i_lat, i_lon = latlon_to_idx(float(row.center_lat), float(row.center_lon))

            if need_tb:
                tb3 = tb_loader.patch_3ch(date_str, t_idx, i_lat, i_lon)
                tb_cache[idx] = tb3.astype('float16')
                if imerg_loader.has(date_str):
                    p3 = imerg_loader.patch_3ch(date_str, t_idx, i_lat, i_lon)
                else:
                    p3 = np.zeros((3, PATCH_SIZE, PATCH_SIZE), dtype='float32')
                prec_cache[idx] = (np.log1p(np.clip(p3, 0, PRECIP_CLIP))
                                   / LOG_SCALE).astype('float16')
                done[idx] = True

            if need_sys:
                # crop (DCS_number == this system's id) at the SAME centre as the
                # Tb patch; equality done at full res in int space (exact), then
                # the 0/1 mask is cropped (0/1 is exact in float32).
                dcs_full  = seg_loader.get_slice(date_str, t_idx)
                mask_full = (dcs_full == int(row.dcs_id)).astype('float32')
                sys_patch = extract_patch(mask_full, i_lat, i_lon, fill=0.0)
                sys_cache[idx] = (sys_patch > 0.5).astype('int8')
                sys_done[idx] = True

            processed += 1

            if processed % chunk == 0:
                if not sys_mask_only:
                    tb_cache.flush(); prec_cache.flush(); done.flush()
                sys_cache.flush(); sys_done.flush()
                pct = 100 * processed / N_yr
                print(f'    {year}: {processed:>7,} / {N_yr:,}  ({pct:.1f}%)  '
                      f'skipped={skipped}', flush=True)

    if not sys_mask_only:
        tb_cache.flush(); prec_cache.flush(); done.flush()
    sys_cache.flush(); sys_done.flush()
    print(f'  {year}: done.  skipped={skipped}')
    print(f'    sys_mask : {sys_path}   ({os.path.getsize(sys_path)/1e9:.2f} GB)')
    if not sys_mask_only:
        print(f'    Tb    : {tb_path}')
        print(f'    IMERG : {prec_path}')


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # ── load and filter tracks ────────────────────────────────────────────────
    print('Loading tracks …')
    tracks = pd.read_parquet(args.tracks)
    tracks['datetime'] = pd.to_datetime(tracks['datetime'])
    print(f'  Raw : {len(tracks):,} timesteps  {tracks["dcs_id"].nunique():,} MCS')

    if args.date_start:
        tracks = tracks[tracks['date'] >= args.date_start]
    if args.date_end:
        tracks = tracks[tracks['date'] <= args.date_end]

    # ── compute track-level stats ─────────────────────────────────────────────
    print('Computing track-level stats …')
    tracks = compute_track_stats(tracks)

    # ── filters ───────────────────────────────────────────────────────────────
    n0 = len(tracks)
    if args.peak_area_min > 0:                                    # keep full life of real MCS
        tracks = tracks[tracks['peak_area_km2'] >= args.peak_area_min].copy()
    tracks = tracks[tracks['area_km2']          >= args.area_min  ].copy()
    tracks = tracks[tracks['total_lifetime_h']  >= args.lifetime_min].copy()
    tracks = tracks.reset_index(drop=True)
    print(f'  Filters: peak_area>={args.peak_area_min:.0f}, area>={args.area_min:.0f}, '
          f'lifetime>={args.lifetime_min:.0f}h  ->  {len(tracks):,}  '
          f'({100*len(tracks)/n0:.1f}% of raw)')

    # ── add derived columns ───────────────────────────────────────────────────
    tracks['year']         = pd.to_datetime(tracks['date'], format='%Y%m%d').dt.year
    tracks['utc_hour_flag'] = tracks['utc_hour']
    tracks['center_lat']   = tracks['lat']
    tracks['center_lon']   = tracks['lon']
    tracks['A_km2']        = tracks['area_km2']
    tracks['doy']          = pd.to_datetime(tracks['date'], format='%Y%m%d').dt.dayofyear
    tracks['obs_frac']     = 0.0
    tracks['conv_frac']    = float('nan')
    tracks['strat_frac']   = float('nan')
    tracks['is_land']      = tracks.apply(
        lambda r: is_land_simple(r['lat'], r['lon']), axis=1)

    # ── select years to process ───────────────────────────────────────────────
    all_years = sorted(tracks['year'].unique())
    if args.year is not None:
        if args.year not in all_years:
            print(f'ERROR: --year {args.year} not found in tracks (available: {all_years})')
            sys.exit(1)
        years_to_run = [args.year]
    else:
        years_to_run = all_years
    print(f'Years to process: {years_to_run}')

    # ── loaders ───────────────────────────────────────────────────────────────
    tb_loader    = DailyLoader(args.tb_dir,    '_TbExpand.nc',    'Tb',            TB_FILL)
    imerg_loader = DailyLoader(args.imerg_dir, '_ImergExpand.nc', 'Precipitation', 0.0)
    # DCS_number lives in the SAME TbExpand files; read it exact (integer ids).
    seg_loader   = DailyLoader(args.tb_dir,    '_TbExpand.nc',    'DCS_number',    0, as_int=True)

    # ── per-year extraction ───────────────────────────────────────────────────
    for year in years_to_run:
        print(f'\n── Year {year} ──────────────────────────────────────────────')
        yr_tracks = tracks[tracks['year'] == year].copy().reset_index(drop=True)
        yr_tracks['idx'] = yr_tracks.index.astype(int)
        process_year(year, yr_tracks, args.out_dir, tb_loader, imerg_loader,
                     seg_loader, args.chunk, args.sys_mask_only)

    # ── save / update combined metadata ──────────────────────────────────────
    if args.no_meta:
        print('\n--no-meta: skipping full_track_meta.parquet rebuild '
              '(safe for parallel runs).')
        print('\nAll done.')
        return

    # Rebuild metadata from all years present in out_dir
    print('\nSaving combined metadata …')
    meta_parts = []
    for year in all_years:
        done_path = os.path.join(args.out_dir, f'full_track_done_{year}.npy')
        if not os.path.exists(done_path):
            continue
        yr_tracks = tracks[tracks['year'] == year].copy().reset_index(drop=True)
        yr_tracks['idx'] = yr_tracks.index.astype(int)
        meta_parts.append(yr_tracks[META_COLS])

    if meta_parts:
        meta = pd.concat(meta_parts, ignore_index=True)
        meta_path = os.path.join(args.out_dir, 'full_track_meta.parquet')
        meta.to_parquet(meta_path, index=False)
        print(f'  Metadata saved: {meta_path}  ({len(meta):,} rows, {len(meta_parts)} years)')
    else:
        print('  No years completed — metadata not saved.')

    print('\nAll done.')


if __name__ == '__main__':
    main()
