"""
get_shard_plan.py
==================
Print the qsub command for `submit_infer_full_track_v2.pbs` for a given year,
sized so that each shard covers `--shard-size` rows.

Usage
-----
    python get_shard_plan.py --year 2016
    python get_shard_plan.py --year 2016 --shard-size 25000
"""

import argparse
import math

import pandas as pd

from mcs_ml_model import DATA_DIR


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--year',       type=int, required=True)
    p.add_argument('--shard-size', type=int, default=25000)
    p.add_argument('--data-dir',   type=str, default=DATA_DIR)
    p.add_argument('--quiet',      action='store_true',
                   help='print only "N_SAMPLES N_SHARDS" (for scripting)')
    args = p.parse_args()

    meta = pd.read_parquet(f'{args.data_dir}/full_track_meta.parquet')
    n = int((meta['year'] == args.year).sum())
    n_shards = math.ceil(n / args.shard_size)

    if args.quiet:
        print(f'{n} {n_shards}')
        return

    log_dir = '/glade/work/user/new_con/logs'
    out_log = f'{log_dir}/infer_full_track_v2_{args.year}_^array_index^.log'
    err_log = f'{log_dir}/infer_full_track_v2_{args.year}_^array_index^.err'

    print(f'year {args.year}: {n:,} scenes -> {n_shards} shards of {args.shard_size:,}')
    print()
    print(f'qsub -v YEAR={args.year},N_SAMPLES={n},SHARD_SIZE={args.shard_size} '
          f'-o {out_log} -e {err_log} '
          f'-J 1-{n_shards} submit_infer_full_track_v2.pbs')


if __name__ == '__main__':
    main()
