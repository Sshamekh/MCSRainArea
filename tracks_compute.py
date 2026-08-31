"""
tracks_compute.py
=================
Extract MCS track data from TbExpand files and save output files:

  DATA_DIR/mcs_tracks_full.parquet   — one row per (system, timestep)
  DATA_DIR/mcs_tracks_summary.csv    — one row per system (lifecycle summary)
  DATA_DIR/mcs_patches.h5            — 128×128 Tb + flag patches at GPM overpass times

Usage
-----
  python tracks_compute.py                  # run on all TbExpand files (tracks only)
  python tracks_compute.py --test           # run on first 5 files only
  python tracks_compute.py --skip-full      # load existing parquet, only redo summary
  python tracks_compute.py --patches        # build patch HDF5 (GPM overpass times only)
  python tracks_compute.py --patches --test # test patch extraction on first 5 files
"""

import numpy as np
import netCDF4 as nc
import pandas as pd
import glob, os, sys, traceback, argparse
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR    = '/Users/ss18284/codes/convection/data'
OUT_FULL    = f'{DATA_DIR}/mcs_tracks_full.parquet'
OUT_SUMMARY = f'{DATA_DIR}/mcs_tracks_summary.csv'
OUT_PATCHES = f'{DATA_DIR}/mcs_patches.h5'

CROP_SIZE   = 128    # pixels — 128 × 0.04° × 111 km/° ≈ 568 km per side

# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Extract per-(timestep, system) snapshots from one TbExpand file
# ─────────────────────────────────────────────────────────────────────────────

def extract_snapshots_one_file(fpath):
    """
    Read one TbExpand .nc file and return a list of dicts,
    one per (timestep, system).

    Fields per record:
        date, utc_hour, dcs_id, lon, lat, area_km2, min_tb, mean_tb
    """
    date_str = os.path.basename(fpath)[:8]
    ds       = nc.Dataset(fpath)
    lon      = ds.variables['lon'][:]         # (nlon,)
    lat      = ds.variables['lat'][:]         # (nlat,)
    time_tb  = ds.variables['time'][:]        # (nt,) UTC hours
    dcs_grid = ds.variables['DCS_number'][:]  # (nt, nlat, nlon)
    tb_grid  = ds.variables['Tb'][:]          # (nt, nlat, nlon)
    ds.close()

    area_per_grid = (0.04 * 111.0) ** 2      # ~19.8 km² per 0.04° pixel

    records = []
    for t in range(len(time_tb)):
        dcs_t = dcs_grid[t]
        tb_t  = tb_grid[t]

        unique_ids = np.unique(dcs_t)
        unique_ids = unique_ids[(unique_ids > 0) & (unique_ids < 2e9)]

        for sid in unique_ids:
            mask    = dcs_t == sid
            rows, cols = np.where(mask)
            tb_vals = tb_t[mask]

            tb_filled = np.ma.filled(tb_vals, np.nan).astype(float)
            records.append({
                'date'    : date_str,
                'utc_hour': float(time_tb[t]),
                'dcs_id'  : int(sid),
                'lon'     : float(lon[cols].mean()),
                'lat'     : float(lat[rows].mean()),
                'area_km2': float(len(rows) * area_per_grid),
                'min_tb'  : float(np.nanmin(tb_filled)),
                'mean_tb' : float(np.nanmean(tb_filled)),
            })
    return records


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: Build full track table
# ─────────────────────────────────────────────────────────────────────────────

def build_full_tracks(tb_files):
    """
    Loop over all TbExpand files, extract snapshots, return a DataFrame
    sorted by (dcs_id, datetime).
    """
    all_records = []
    n_errors    = 0

    for fpath in tqdm(tb_files, desc='TbExpand files'):
        try:
            recs = extract_snapshots_one_file(fpath)
            all_records.extend(recs)
        except Exception as e:
            n_errors += 1
            if n_errors <= 10:
                print(f'  ERROR {os.path.basename(fpath)}: {e}')
                traceback.print_exc()

    print(f'\nExtraction done — {n_errors} files had errors.')

    df = pd.DataFrame(all_records)
    df['datetime'] = (pd.to_datetime(df['date'], format='%Y%m%d') +
                      pd.to_timedelta(df['utc_hour'], unit='h'))
    df = df.sort_values(['dcs_id', 'datetime']).reset_index(drop=True)

    print(f'Total snapshots : {len(df):,}')
    print(f'Unique systems  : {df["dcs_id"].nunique():,}')
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Per-system summary
# ─────────────────────────────────────────────────────────────────────────────

def haversine_km(lon1, lat1, lon2, lat2):
    R    = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a    = (np.sin(dlat / 2) ** 2 +
            np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) *
            np.sin(dlon / 2) ** 2)
    return R * 2 * np.arcsin(np.sqrt(a))


def system_summary_full(grp):
    """Compute lifecycle summary for one system (grouped by dcs_id)."""
    grp       = grp.sort_values('datetime')
    duration_h = ((grp['datetime'].max() - grp['datetime'].min())
                  .total_seconds() / 3600 + 0.5)   # +0.5: each step covers 30 min

    lon_birth = float(grp.iloc[0]['lon']);  lat_birth = float(grp.iloc[0]['lat'])
    lon_death = float(grp.iloc[-1]['lon']); lat_death = float(grp.iloc[-1]['lat'])
    utc_birth = float(grp.iloc[0]['utc_hour'])

    dist_km     = haversine_km(lon_birth, lat_birth, lon_death, lat_death)
    speed_kmh   = dist_km / duration_h if duration_h > 0 else np.nan
    direction_deg = float(np.degrees(
        np.arctan2(lon_death - lon_birth, lat_death - lat_birth))) % 360

    return pd.Series({
        'n_steps'        : len(grp),
        'duration_h'     : duration_h,
        'peak_area_km2'  : float(grp['area_km2'].max()),
        'mean_area_km2'  : float(grp['area_km2'].mean()),
        'min_tb'         : float(grp['min_tb'].min()),
        'mean_tb'        : float(grp['mean_tb'].mean()),
        'lon_birth'      : lon_birth,
        'lat_birth'      : lat_birth,
        'lon_death'      : lon_death,
        'lat_death'      : lat_death,
        'utc_birth'      : utc_birth,
        'date_birth'     : grp.iloc[0]['date'],
        'propagation_km' : dist_km,
        'speed_kmh'      : speed_kmh,
        'direction_deg'  : direction_deg,
        'mean_lon'       : float(grp['lon'].mean()),
        'mean_lat'       : float(grp['lat'].mean()),
    })


def build_summary(df_full):
    """Apply system_summary_full to all systems; keep only those with ≥2 steps."""
    print('Computing per-system summaries...')
    summary    = df_full.groupby('dcs_id').apply(system_summary_full).reset_index()
    sys_tracks = summary[summary['n_steps'] >= 2].copy()
    print(f'Systems with ≥2 timesteps: {len(sys_tracks):,}')
    print(sys_tracks.sort_values('duration_h', ascending=False).head(5).to_string())
    return sys_tracks


# ─────────────────────────────────────────────────────────────────────────────
# Step 4: Patch extraction — 128×128 Tb + flag crops at GPM overpass times
# ─────────────────────────────────────────────────────────────────────────────

def _crop_patch(arr2d, center_row, center_col, crop_size, fill, nlat, nlon):
    """
    Extract a crop_size × crop_size patch centred on (center_row, center_col).

    Longitude axis wraps (modulo nlon).
    Latitude axis is clamped — out-of-bounds rows are filled with `fill`.

    Parameters
    ----------
    arr2d       : 2-D array (nlat, nlon)
    center_row  : int — row index of patch centre
    center_col  : int — col index of patch centre
    crop_size   : int — side length in pixels (must be even)
    fill        : scalar — value used for out-of-bounds latitude rows
    nlat, nlon  : grid dimensions

    Returns
    -------
    patch : ndarray (crop_size, crop_size), same dtype as arr2d
    """
    half = crop_size // 2

    # Column indices — wrap around the longitude seam
    col_idx = np.arange(center_col - half, center_col - half + crop_size) % nlon

    # Row indices — clamp at poles
    row_start = center_row - half
    row_idx   = np.arange(row_start, row_start + crop_size)
    valid     = (row_idx >= 0) & (row_idx < nlat)

    patch = np.full((crop_size, crop_size), fill, dtype=arr2d.dtype)
    if valid.any():
        patch[valid, :] = arr2d[np.ix_(row_idx[valid], col_idx)]
    return patch


def extract_patches_one_file(tb_path, flag_path):
    """
    For one date, extract 128×128 patches for every (system, GPM-overpass) pair
    where the flag file has ≥50 observed pixels inside the system.

    Three Tb frames are stored — all centred on the system centroid at time t
    so that spatial alignment is consistent across frames.  The system will
    appear slightly offset in tm1/tp1 due to propagation (~2-4 px at 30 min),
    which gives the model implicit motion context.

    If the overpass falls on the first (ti=0) or last (ti=nt-1) TbExpand
    timestep of the day, the missing frame is stored as a NaN patch.

    Returns a list of dicts, one per (system, overpass):
        dcs_id, date, utc_hour_tb, utc_hour_flag,
        center_lon, center_lat, n_tb_px, n_flag_px, obs_frac,
        tb_patch_tm1 : (CROP_SIZE, CROP_SIZE) float16  — Tb at t-1 (NaN if unavailable)
        tb_patch_t   : (CROP_SIZE, CROP_SIZE) float16  — Tb at t   (overpass time)
        tb_patch_tp1 : (CROP_SIZE, CROP_SIZE) float16  — Tb at t+1 (NaN if unavailable)
        flag_patch   : (CROP_SIZE, CROP_SIZE) int8     — 1/2/3 observed, 0 elsewhere
    """
    date_str = os.path.basename(tb_path)[:8]

    ds_tb   = nc.Dataset(tb_path)
    lon     = ds_tb.variables['lon'][:]          # (nlon,)
    lat     = ds_tb.variables['lat'][:]          # (nlat,)
    tb_time = ds_tb.variables['time'][:]         # (nt,) UTC hours, 0.5-h grid
    dcs_arr = ds_tb.variables['DCS_number'][:]   # (nt, nlat, nlon)
    tb_arr  = ds_tb.variables['Tb'][:]           # (nt, nlat, nlon)
    ds_tb.close()

    ds_flag   = nc.Dataset(flag_path)
    flag_time = ds_flag.variables['time'][:]     # (nf,) UTC hours at GPM overpass
    flag_arr  = ds_flag.variables['flag'][:]     # (nf, nlat, nlon)
    ds_flag.close()

    nlat, nlon = len(lat), len(lon)
    nt         = len(tb_time)

    # Map each flag timestep → nearest TbExpand timestep index
    tb_time_arr = np.array(tb_time)
    flag_to_tb  = np.array([
        int(np.argmin(np.abs(tb_time_arr - ft))) for ft in flag_time
    ])

    records = []

    for fi, ti in enumerate(flag_to_tb):
        dcs_t  = np.ma.filled(dcs_arr[ti],  0).astype(np.int64)
        tb_t   = np.ma.filled(tb_arr[ti],   np.nan).astype(np.float32)
        flag_t = np.ma.filled(flag_arr[fi], 0).astype(np.int8)

        # Adjacent frames — None signals a day boundary (handled below)
        tb_tm1 = (np.ma.filled(tb_arr[ti - 1], np.nan).astype(np.float32)
                  if ti > 0       else None)
        tb_tp1 = (np.ma.filled(tb_arr[ti + 1], np.nan).astype(np.float32)
                  if ti < nt - 1  else None)

        # Systems present at this Tb timestep
        unique_ids = np.unique(dcs_t)
        unique_ids = unique_ids[(unique_ids > 0) & (unique_ids < 2_000_000_000)]

        for sid in unique_ids:
            sys_mask  = dcs_t == sid
            flag_mask = (flag_t > 0) & sys_mask
            n_flag    = int(flag_mask.sum())

            # Only process systems with at least 50 observed flag pixels
            if n_flag < 50:
                continue

            n_tb = int(sys_mask.sum())
            rows, cols = np.where(sys_mask)

            # Patch centre = system centroid at t (same for all three frames)
            center_row = int(round(rows.mean()))
            center_col = int(round(cols.mean()))

            def _patch_tb(frame):
                # None = day boundary → return all-NaN patch
                if frame is None:
                    return np.full((CROP_SIZE, CROP_SIZE), np.nan, dtype=np.float16)
                return _crop_patch(
                    frame, center_row, center_col,
                    CROP_SIZE, fill=np.nan, nlat=nlat, nlon=nlon,
                ).astype(np.float16)

            # Extract flag patch — fill unobserved with 0
            flag_patch = _crop_patch(
                flag_t, center_row, center_col,
                CROP_SIZE, fill=0, nlat=nlat, nlon=nlon,
            )  # already int8

            # Extract MCS footprint patch — 1 inside this system, 0 outside.
            # Needed to restrict fraction computation to GPM ∩ MCS overlap.
            sys_mask_patch = _crop_patch(
                sys_mask.astype(np.uint8), center_row, center_col,
                CROP_SIZE, fill=0, nlat=nlat, nlon=nlon,
            )  # uint8

            records.append(dict(
                dcs_id         = int(sid),
                date           = date_str,
                utc_hour_tb    = float(tb_time[ti]),
                utc_hour_flag  = float(flag_time[fi]),
                center_lon     = float(lon[center_col]),
                center_lat     = float(lat[center_row]),
                n_tb_px        = n_tb,
                n_flag_px      = n_flag,
                obs_frac       = float(n_flag / max(n_tb, 1)),
                tb_patch_tm1   = _patch_tb(tb_tm1),
                tb_patch_t     = _patch_tb(tb_t),
                tb_patch_tp1   = _patch_tb(tb_tp1),
                flag_patch     = flag_patch,
                sys_mask_patch = sys_mask_patch,
            ))

    return records


def build_patches(tb_files, flag_by_date, out_path):
    """
    Loop over all TbExpand files, extract patches at GPM overpass times,
    and write incrementally to an HDF5 file.

    HDF5 layout
    -----------
    /tb_patches_tm1  (N, CROP_SIZE, CROP_SIZE)  float16  — Tb at t-1 (NaN at day boundary)
    /tb_patches_t    (N, CROP_SIZE, CROP_SIZE)  float16  — Tb at t   (overpass time)
    /tb_patches_tp1  (N, CROP_SIZE, CROP_SIZE)  float16  — Tb at t+1 (NaN at day boundary)
    /flag_patches    (N, CROP_SIZE, CROP_SIZE)  int8     — 1/2/3 observed, 0 elsewhere
    /dcs_id          (N,)  int64
    /date            (N,)  variable-length str
    /utc_hour_tb     (N,)  float32
    /utc_hour_flag   (N,)  float32
    /center_lon      (N,)  float32
    /center_lat      (N,)  float32
    /n_tb_px         (N,)  int32
    /n_flag_px       (N,)  int32
    /obs_frac        (N,)  float32
    """
    import h5py

    CHUNK = 256   # rows per HDF5 chunk

    def _make_tb_ds(hf, name):
        return hf.create_dataset(name, shape=(0, CROP_SIZE, CROP_SIZE),
                                 maxshape=(None, CROP_SIZE, CROP_SIZE),
                                 dtype='float16', chunks=(CHUNK, CROP_SIZE, CROP_SIZE),
                                 compression='gzip', compression_opts=4)

    n_errors = 0
    n_total  = 0

    with h5py.File(out_path, 'w') as hf:
        # Three Tb frame datasets + flag
        ds_tm1  = _make_tb_ds(hf, 'tb_patches_tm1')
        ds_t    = _make_tb_ds(hf, 'tb_patches_t')
        ds_tp1  = _make_tb_ds(hf, 'tb_patches_tp1')
        ds_flag = hf.create_dataset('flag_patches', shape=(0, CROP_SIZE, CROP_SIZE),
                                    maxshape=(None, CROP_SIZE, CROP_SIZE),
                                    dtype='int8', chunks=(CHUNK, CROP_SIZE, CROP_SIZE),
                                    compression='gzip', compression_opts=4)
        # MCS footprint mask: 1 where this system's Tb pixels are, 0 elsewhere.
        # Used to restrict fraction computation to GPM-band ∩ MCS-footprint overlap.
        ds_sys  = hf.create_dataset('sys_mask_patches', shape=(0, CROP_SIZE, CROP_SIZE),
                                    maxshape=(None, CROP_SIZE, CROP_SIZE),
                                    dtype='uint8', chunks=(CHUNK, CROP_SIZE, CROP_SIZE),
                                    compression='gzip', compression_opts=4)
        patch_ds = [ds_tm1, ds_t, ds_tp1, ds_flag, ds_sys]

        meta_ds = {}
        for name, dtype in [('dcs_id',        'int64'),
                             ('date',          h5py.special_dtype(vlen=str)),
                             ('utc_hour_tb',   'float32'),
                             ('utc_hour_flag', 'float32'),
                             ('center_lon',    'float32'),
                             ('center_lat',    'float32'),
                             ('n_tb_px',       'int32'),
                             ('n_flag_px',     'int32'),
                             ('obs_frac',      'float32')]:
            meta_ds[name] = hf.create_dataset(name, shape=(0,), maxshape=(None,),
                                              dtype=dtype)

        # Store config as attributes
        hf.attrs['crop_size']      = CROP_SIZE
        hf.attrs['resolution_deg'] = 0.04
        hf.attrs['km_per_pixel']   = 0.04 * 111.0
        hf.attrs['frames']         = 'tb_patches_tm1, tb_patches_t, tb_patches_tp1'
        hf.attrs['flag_values']    = '0=unobserved, 1=conv, 2=nonconv, 3=norain'

        for fpath in tqdm(tb_files, desc='Patch extraction'):
            date_str = os.path.basename(fpath)[:8]
            if date_str not in flag_by_date:
                continue
            try:
                recs = extract_patches_one_file(fpath, flag_by_date[date_str])
            except Exception as e:
                n_errors += 1
                if n_errors <= 10:
                    print(f'  ERROR {date_str}: {e}')
                    traceback.print_exc()
                continue

            if not recs:
                continue

            n_new = len(recs)
            n_old = ds_t.shape[0]

            # Resize all datasets
            for ds in patch_ds:
                ds.resize(n_old + n_new, axis=0)
            for ds in meta_ds.values():
                ds.resize(n_old + n_new, axis=0)

            # Write batch
            ds_tm1[n_old:]  = np.stack([r['tb_patch_tm1']   for r in recs])
            ds_t[n_old:]    = np.stack([r['tb_patch_t']     for r in recs])
            ds_tp1[n_old:]  = np.stack([r['tb_patch_tp1']   for r in recs])
            ds_flag[n_old:] = np.stack([r['flag_patch']     for r in recs])
            ds_sys[n_old:]  = np.stack([r['sys_mask_patch'] for r in recs])
            for name in meta_ds:
                meta_ds[name][n_old:] = [r[name] for r in recs]

            n_total += n_new

        print(f'\nPatch extraction done — {n_total:,} patches written, {n_errors} file errors.')
        print(f'HDF5 size: {os.path.getsize(out_path)/1e9:.2f} GB → {out_path}')


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Build MCS track tables from TbExpand files')
    parser.add_argument('--test',      action='store_true',
                        help='Run on first 5 files only (quick sanity check)')
    parser.add_argument('--skip-full', action='store_true',
                        help='Skip extraction; load existing parquet and only redo summary')
    parser.add_argument('--patches',   action='store_true',
                        help='Build 128×128 Tb+flag patch HDF5 (skips track tables)')
    args = parser.parse_args()

    tb_files   = sorted(glob.glob(f'{DATA_DIR}/*_TbExpand.nc'))
    flag_files = sorted(glob.glob(f'{DATA_DIR}/*.CnvStrNorainFlag.nc'))
    if len(tb_files) == 0:
        sys.exit(f'No TbExpand files found in {DATA_DIR}')

    flag_by_date = {os.path.basename(p).split('.')[0]: p for p in flag_files}
    print(f'Found {len(tb_files)} TbExpand files, {len(flag_files)} flag files')

    if args.test:
        tb_files = tb_files[:5]
        print(f'--test mode: using first {len(tb_files)} files')

    # ── Step 4 (optional): build patch HDF5 ──────────────────────────────────
    if args.patches:
        print(f'\nBuilding {CROP_SIZE}×{CROP_SIZE} patches → {OUT_PATCHES}')
        build_patches(tb_files, flag_by_date, OUT_PATCHES)
        return   # skip track table steps when running patches

    # ── Step 1+2: build full track table ─────────────────────────────────────
    if args.skip_full:
        if not os.path.exists(OUT_FULL):
            sys.exit(f'--skip-full requested but {OUT_FULL} does not exist')
        print(f'Loading existing full track table from {OUT_FULL} ...')
        df_full = pd.read_parquet(OUT_FULL)
        df_full['datetime'] = pd.to_datetime(df_full['datetime'])
        print(f'Loaded {len(df_full):,} snapshots, {df_full["dcs_id"].nunique():,} unique systems')
    else:
        df_full = build_full_tracks(tb_files)
        df_full.to_parquet(OUT_FULL, index=False)
        print(f'Full track table saved → {OUT_FULL}')

    # ── Step 3: per-system summary ────────────────────────────────────────────
    sys_tracks = build_summary(df_full)
    sys_tracks.to_csv(OUT_SUMMARY, index=False)
    print(f'Summary saved → {OUT_SUMMARY}')


if __name__ == '__main__':
    main()
