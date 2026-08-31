#!/bin/bash
# =============================================================================
# run_all_years.sh
# -----------------------------------------------------------------------------
# Submit the FULL chunk pipeline for several years in one shot, wired together
# with PBS job dependencies so nothing runs before its inputs are ready:
#
#   build (sys_mask backfill, or full if Tb/precip missing)
#        -> mcs_fp  inference array  -> merge mcs_fp
#        -> sys_mask inference array -> merge sys_mask
#
# All years run in PARALLEL. The sys-mask backfill builds run with --no-meta so
# they never write full_track_meta.parquet concurrently (the meta already exists
# and a sys-mask backfill doesn't change it). Per year: both inference arrays
# wait for that year's build (afterok); each merge waits for its whole inference
# array (afterokarray).
#
# Usage (from the code dir, on a login node):
#   bash run_all_years.sh
#   YEARS="2016 2017" SHARD_SIZE=12500 bash run_all_years.sh
#
# 2015 is excluded by default (already done) — re-running it would recompute and
# OVERWRITE its results. Add it to YEARS only if you want to redo it.
#
# This orchestrator only does the sys-mask backfill + inference + merge, so it
# requires each year's Tb/precip cache to ALREADY exist. A year whose Tb cache
# is missing is skipped with a message (do a full build_full_track_cache first).
# =============================================================================
set -uo pipefail

YEARS="${YEARS:-2014 2016 2017 2018 2019 2020}"
SHARD_SIZE="${SHARD_SIZE:-12500}"
DATA="${DATA:-/glade/derecho/scratch/user/data_conv}"
CODE="${CODE:-/glade/work/user/new_con}"
LOGS="$CODE/logs"

cd "$CODE"

for Y in $YEARS; do
  echo "==================== year $Y ===================="

  # --- N_SAMPLES + shard count from the metadata (no torch import) ----------
  read NS NSH < <(python - "$Y" "$SHARD_SIZE" "$DATA" <<'PY'
import sys, math, pandas as pd
y, ss, data = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
m = pd.read_parquet(f'{data}/full_track_meta.parquet', columns=['year'])
n = int((m['year'] == y).sum())
print(n, (math.ceil(n/ss) if n else 0))
PY
)
  if [ "${NS:-0}" -eq 0 ]; then
    echo "  SKIP $Y: 0 systems in full_track_meta.parquet "
    echo "          (Tb/precip not built for this year — build it first, then re-run)"
    continue
  fi
  echo "  $NS systems -> $NSH shards of $SHARD_SIZE"

  # --- require Tb/precip to already exist (this orchestrator only backfills) -
  if [ ! -f "$DATA/tb_patches_full_128_${Y}.npy" ]; then
    echo "  SKIP $Y: Tb/precip cache missing — run a full build_full_track_cache"
    echo "          for this year first, then re-run run_all_years.sh"
    continue
  fi

  # --- 1) build: sys-mask backfill, --no-meta so parallel years don't race --
  BJID=$(qsub -v "YEAR=$Y,SYS_MASK_ONLY=1,NO_META=1" -N "build_${Y}" \
      -o "$LOGS/build_full_track_${Y}.log" -e "$LOGS/build_full_track_${Y}.err" \
      submit_build_full_track.pbs) || { echo "  build qsub FAILED"; continue; }
  echo "  build      : $BJID"

  # --- 2) inference arrays (both wait for this year's build) -----------------
  MFJID=$(qsub -W depend=afterok:$BJID \
      -v "SYSTEM=mcs_fp,YEAR=$Y,N_SAMPLES=$NS,SHARD_SIZE=$SHARD_SIZE" -N "inf_mcsfp_${Y}" \
      -o "$LOGS/inf_mcsfp_${Y}_^array_index^.log" -e "$LOGS/inf_mcsfp_${Y}_^array_index^.err" \
      -J "1-$NSH" submit_infer_full_track_chunk.pbs)
  echo "  mcs_fp inf : $MFJID"

  SMJID=$(qsub -W depend=afterok:$BJID \
      -v "SYSTEM=sys_mask,YEAR=$Y,N_SAMPLES=$NS,SHARD_SIZE=$SHARD_SIZE" -N "inf_sysmask_${Y}" \
      -o "$LOGS/inf_sysmask_${Y}_^array_index^.log" -e "$LOGS/inf_sysmask_${Y}_^array_index^.err" \
      -J "1-$NSH" submit_infer_full_track_chunk.pbs)
  echo "  sys_mask in: $SMJID"

  # --- 3) merges (each waits for its whole inference array) ------------------
  qsub -W depend=afterokarray:$MFJID \
      -v "YEAR=$Y,BASE=full_track_chunk_predictions_mcs_fp_${Y}" -N "merge_mcsfp_${Y}" \
      -o "$LOGS/merge_mcsfp_${Y}.log" -e "$LOGS/merge_mcsfp_${Y}.err" \
      submit_merge_full_track.pbs
  qsub -W depend=afterokarray:$SMJID \
      -v "YEAR=$Y,BASE=full_track_chunk_predictions_sys_mask_${Y}" -N "merge_sysmask_${Y}" \
      -o "$LOGS/merge_sysmask_${Y}.log" -e "$LOGS/merge_sysmask_${Y}.err" \
      submit_merge_full_track.pbs
  echo "  merges     : submitted (dependent on the arrays)"
done

echo "==================== all submitted ===================="
echo "Watch with:  qstat -u \$USER -t"
echo "A merge that never runs => one of its shards failed; finish that shard and"
echo "re-merge:  qsub -v YEAR=YYYY,BASE=full_track_chunk_predictions_SYS_YYYY submit_merge_full_track.pbs"
