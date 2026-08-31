"""
merge_full_track_predictions.py
=================================
Concatenate row-sharded outputs of the full-track inference scripts
(`full_track_predictions_{year}_v2_rowsSSSSSSS-EEEEEEE.parquet`) into a
single `full_track_predictions_{year}_v2.parquet`, sorted by `idx`.

Usage
-----
    python merge_full_track_predictions.py --year 2015
    python merge_full_track_predictions.py --year 2015 --remove-shards

For the full-dataset chunk run (infer_full_track_chunk.py), pass its base:
    python merge_full_track_predictions.py --year 2015 \
        --base full_track_chunk_predictions_2015
"""

import os
import glob
import argparse

import pandas as pd

from mcs_ml_model import DATA_DIR


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--year',          type=int, required=True)
    p.add_argument('--data-dir',      type=str, default=DATA_DIR)
    p.add_argument('--base',          type=str, default=None,
                   help='Output base name (default: full_track_predictions_{year}_v2). '
                        'For the chunk run use full_track_chunk_predictions_{year}.')
    p.add_argument('--remove-shards', action='store_true')
    args = p.parse_args()

    base = args.base or f'full_track_predictions_{args.year}_v2'
    pattern = os.path.join(args.data_dir, f'{base}_rows*-*.parquet')
    shard_paths = sorted(glob.glob(pattern))
    if not shard_paths:
        print(f'No shard files found matching {pattern}')
        return

    print(f'Found {len(shard_paths)} shards:')
    for sp in shard_paths:
        print(f'  {sp}')

    dfs = [pd.read_parquet(sp) for sp in shard_paths]
    merged = pd.concat(dfs, ignore_index=True)
    n_before = len(merged)
    merged = merged.sort_values('idx').drop_duplicates(subset='idx').reset_index(drop=True)
    if len(merged) != n_before:
        print(f'  dropped {n_before - len(merged):,} duplicate idx rows '
              f'(overlapping shards?)')

    out_path = os.path.join(args.data_dir, f'{base}.parquet')
    merged.to_parquet(out_path, index=False)
    print(f'\nSaved merged -> {out_path}  ({len(merged):,} rows from {len(shard_paths)} shards)')

    if args.remove_shards:
        for sp in shard_paths:
            os.remove(sp)
        print(f'Removed {len(shard_paths)} shard files')


if __name__ == '__main__':
    main()
