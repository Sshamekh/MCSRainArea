# Whole-system convective / stratiform composition of MCSs

Code accompanying the manuscript. A convolutional network is trained on GPM-DPR rain-type
labels inside the DPR swath, then applied to the **whole** tracked cloud system, so that
convective / stratiform / non-raining fractions are available at every 30-min TOOCAN time
step, including the ~96% of time steps with no satellite overpass.

`DATA_DIR` (environment variable) points at the directory holding every cache and parquet.

## Scope of this release

This repository covers the full path: building the caches, training the model, running
inference over every tracked time step, and producing the analyses and figures.

## External inputs (not in this repository)

| input | used for |
|---|---|
| TOOCAN `YYYYMMDD_TbExpand.nc` (brightness temperature + `DCS_number`) | tracking, Tb patches, system masks |
| `YYYYMMDD.CnvStrNorainFlag.nc` (GPM-DPR rain type, overpass times only) | labels / evaluation |
| `YYYYMMDD_ImergExpand.nc` (IMERG precipitation) | model input channels |

## The model and the training code

`mcs_ml_model.py` is the published model ("run28") in one self-contained file: a 7-channel
128x128 input (Tb at t-1/t/t+1, IMERG at t-1/t/t+1, and a swath mask channel encoded `+1`
swath-and-system, `-1` swath-not-system, `0` no swath) plus 18 scalars, through four
convolutional blocks and average/max/std pooling, to a stick-breaking head returning
[convective, stratiform] fractions that are non-negative and sum with the non-raining
remainder to one. 1,780,322 parameters.

`mcs_ml_dataset.py` holds the patch dataset and the training loop.

In the working repository both lived in a chain of eight module versions that subclassed one
another. They are flattened here into these two files. The flattening was verified rather than
assumed: the network produces identical `state_dict` keys and shapes and bitwise-identical
outputs, and the dataset returns tensors identical to the original chain over 360 comparisons
spanning both the plain and augmented paths. The six dataset classes are reproduced verbatim in
definition order (`NpyPatchDatasetV2` -> `V6` -> `V8` -> `V9` -> `V10` -> `V11`), so every
override behaves as it did when the published checkpoint was trained. The old class and constant
names are kept as aliases, so the training and inference scripts import unchanged.

## Run order

**1. Caches**
```
python tracks_compute.py                                       # -> mcs_patches.h5, track tables
python build_precip_cache.py                                   # -> precipitation patch cache
qsub -v YEAR=2015 submit_build_full_track.pbs                  # full-track Tb / precip / DCS_number
qsub -v YEAR=2015,SYS_MASK_ONLY=1 submit_build_full_track.pbs  # backfill tracking masks only
```

**2. Training**
```
qsub submit_train_run28.pbs        # -> train_run28.py -> checkpoints/run28/best_model.pt
```
The mask channel is 3-valued and training draws either the full swath or a random 16x16 / 32x32
box from it, so the network sees the partial-coverage geometries it will meet at inference.

**3. Inference** (uses the checkpoint in `checkpoints/run28/`)
```
qsub submit_infer_overpass_compare.pbs                  # paired overpass snapshots
qsub -v SYSTEM=sys_mask submit_infer_full_track_chunk.pbs  # whole system, every time step
qsub submit_merge_full_track.pbs                           # merge row shards
./run_all_years.sh        # the whole pipeline, all years, with PBS dependencies
./check_all_years.sh      # progress dashboard
```

The whole-system estimate runs the network on the real swath piece, slices the remaining
system area into elongated chunks along the swath's cross-track axis, runs the network on
each chunk, and combines by pixel-count-weighted average (`chunk_remainder` and
`combine_chunks` in `infer_overpass_compare.py`).

**4. Analyses and figures**
```
qsub submit_make_paper_figures.pbs        # make_paper_figures.ipynb
qsub submit_growth_composition.pbs        # growth_composition_analysis.ipynb
qsub submit_composition_persistence.pbs   # + _multivar / _areas variants
# eval_checkpoint.ipynb reports the model's skill against DPR truth on the validation split
# make_variability_figures.ipynb is run the same way (DATA_DIR / YEARS from the environment)
python gpm_only_growth_baseline.py        # GPM-only baseline; runs locally on the track parquets
python make_chunk_schematic.py            # method schematics
python make_arch_schematic.py
```

## Layout

Files are flat because the modules import each other by bare name, as on the system where the
results were produced.

| group | files |
|---|---|
| model + training | `mcs_ml_model.py`, `mcs_ml_dataset.py`, `train_run28.py` |
| caches | `tracks_compute.py`, `build_full_track_cache.py`, `build_precip_cache.py` |
| inference | `infer_full_track.py`, `infer_overpass_compare.py`, `infer_full_track_chunk.py`, `merge_full_track_predictions.py` |
| analysis | `make_variability_figures.ipynb`, `growth_composition_analysis.ipynb`, `make_paper_figures.ipynb`, `composition_persistence{,_multivar,_areas}.py`, `gpm_only_growth_baseline.py`, `eval_checkpoint.ipynb` |
| schematics | `make_chunk_schematic.py`, `make_arch_schematic.py` |
| jobs | `submit_*.pbs`, `run_all_years.sh`, `check_all_years.sh` |

`infer_full_track.py` is not an entry point; `infer_overpass_compare.py` imports its
sample builder and model runner.

**Only run28 is loaded.** The manuscript reports run28, so the `models` dictionary in
`infer_overpass_compare.py` holds that entry alone. The binary-mask (`'solid'`) code paths
of the earlier run27 model are still present and the comparison can be restored by
uncommenting the `'27'` entry and supplying that checkpoint.

## Environment

`pip install -r requirements.txt`. The published runs used Python 3.11 with PyTorch 2.x on
NVIDIA GPUs. Everything downstream of inference is NumPy / pandas / matplotlib only and runs
on a laptop given the parquet outputs.
