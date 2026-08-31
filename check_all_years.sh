#!/bin/bash
# =============================================================================
# check_all_years.sh — progress dashboard for the run_all_years.sh sweep.
# For each year x system: shards done/expected, leftover checkpoints
# (= unfinished shards), merged-file row count, and sys_mask backfill status.
#
#   bash check_all_years.sh
#   YEARS="2014 2016" SHARD_SIZE=12500 bash check_all_years.sh
# =============================================================================
set -uo pipefail

YEARS="${YEARS:-2014 2015 2016 2017 2018 2019 2020}"
SHARD_SIZE="${SHARD_SIZE:-12500}"
DATA="${DATA:-/glade/derecho/scratch/user/data_conv}"

python - "$SHARD_SIZE" "$DATA" $YEARS <<'PY'
import sys, os, glob, math
import numpy as np, pandas as pd

ss   = int(sys.argv[1]); data = sys.argv[2]; years = [int(y) for y in sys.argv[3:]]
meta = pd.read_parquet(f'{data}/full_track_meta.parquet', columns=['year'])

def rows(p):
    try:    return len(pd.read_parquet(p, columns=['idx']))
    except Exception: return -1

print(f'{"year":<6}{"system":<10}{"shards":>9}{"ckpt":>6}{"merged rows":>14}   {"sysmask":>11}')
print('-'*60)
for y in years:
    n   = int((meta['year'] == y).sum())
    exp = math.ceil(n/ss) if n else 0

    smdone = f'{data}/full_track_sysmask_done_{y}.npy'
    if os.path.exists(smdone):
        d = np.load(smdone, mmap_mode='r'); sm = f'{int(d.sum())}/{len(d)}'
    else:
        sm = '--'

    for k, sysn in enumerate(['mcs_fp', 'sys_mask']):
        base   = f'full_track_chunk_predictions_{sysn}_{y}'
        shards = glob.glob(f'{data}/{base}_rows*-*.parquet')
        ckpts  = glob.glob(f'{data}/{base}_rows*.checkpoint.npz')
        merged = f'{data}/{base}.parquet'
        if os.path.exists(merged):
            r = rows(merged); mstr = f'{r:,}' if r > 0 else 'ERR'
        else:
            mstr = '--'
        smcol = sm if sysn == 'sys_mask' else ''
        flag  = '  <-- unfinished' if ckpts else ''
        print(f'{y:<6}{sysn:<10}{len(shards):>4}/{exp:<4}{len(ckpts):>6}{mstr:>14}   {smcol:>11}{flag}')
    print()
PY
