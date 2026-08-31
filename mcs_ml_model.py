"""
mcs_ml_model.py — the convolutional model reported in the manuscript ("run28").

This is a flattened, self-contained version of the model definition. In the working
repository the same class was reached through a chain of eight module versions that
subclassed one another; everything that chain actually contributed to the published
model is reproduced here in one file.

The network takes a 7-channel 128x128 patch plus 18 scalars:

    channels 0-2 : brightness temperature at t-1, t, t+1  (normalised with TB_MIN/TB_MAX)
    channels 3-5 : IMERG precipitation at t-1, t, t+1
    channel  6   : swath mask. run28 encodes it with three values,
                   +1 inside the swath and inside the system,
                   -1 inside the swath but outside the system,
                    0 where there is no swath.

and returns [convective, stratiform] area fractions through a stick-breaking head, so
the two outputs and the implied non-raining remainder are non-negative and sum to one.

Paths default to `$DATA_DIR` (the directory holding every cache and parquet) and to a
`checkpoints/` directory beside this file. Both can be overridden with environment
variables.
"""
import os

import numpy as np
import torch
import torch.nn as nn

# ── paths ─────────────────────────────────────────────────────────────────────
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get(
    'DATA_DIR', os.path.normpath(os.path.join(CODE_DIR, '..', '..', 'data')))
CHECKPOINT_DIR = os.environ.get('CHECKPOINT_DIR', os.path.join(CODE_DIR, 'checkpoints'))

H5_PATH           = os.path.join(DATA_DIR, 'mcs_patches.h5')
META_PATH_V2      = os.path.join(DATA_DIR, 'patch_metadata_v2.parquet')
NPY_CACHE_PATH    = os.path.join(DATA_DIR, 'tb_cache_128.npy')
PRECIP_CACHE_PATH = os.path.join(DATA_DIR, 'precip_patches_128.npy')
PIXEL_LABEL_PATH  = os.path.join(DATA_DIR, 'pixel_labels_128.npy')
SWATH_RAW_PATH    = os.path.join(DATA_DIR, 'swath_raw_128.npy')

# ── constants ─────────────────────────────────────────────────────────────────
TB_MIN, TB_MAX = 190.0, 310.0        # Tb normalisation range [K]
CROP_SIZE      = 128
N_SCALARS      = 18                  # scalar features concatenated after pooling

_THRESH_COLD   = 0.25                # normalised-Tb thresholds used by the scalar features
_THRESH_MOD    = 0.5
_TB_MCS_THRESH = (270.0 - TB_MIN) / (TB_MAX - TB_MIN)   # 270 K cold-cloud shield

_CONV_VAL  = 1                       # GPM rain-type codes in the label patches
_STRAT_VAL = 2


# ── network ───────────────────────────────────────────────────────────────────
class _ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.net(x)


class FractionCNN(nn.Module):
    """
    FractionCNNv3 with 7-channel input:
      ch 0-2 : Tb (t-1, t, t+1)
      ch 3-5 : IMERG precipitation (t-1, t, t+1)
      ch 6   : GPM observation mask (binary — tells the model WHERE the
               fraction labels were computed from)

    Architecture
    ------------
    7-ch input → backbone (conv blocks, max-pool) → GAP + GMP + GStd pooling
    → concat 18 scalars → FC head → stick-breaking [conv, strat] fractions
    """

    def __init__(self, channels=(32, 64, 128, 256), dropout=0.3,
                 n_scalars=N_SCALARS, in_channels=7):
        super().__init__()
        blocks, in_ch = [], in_channels
        for out_ch in channels:
            blocks.append(_ConvBlock(in_ch, out_ch))
            in_ch = out_ch
        self.backbone = nn.Sequential(*blocks)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)

        feat_dim = channels[-1] * 3
        hidden   = max(feat_dim, 128)
        self.head = nn.Sequential(
            nn.Linear(feat_dim + n_scalars, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )

    def forward(self, x, scalars):
        fmap   = self.backbone(x)
        avg    = self.gap(fmap).flatten(1)
        mx     = self.gmp(fmap).flatten(1)
        std    = fmap.var(dim=(-2, -1), unbiased=False).add(1e-6).sqrt()
        feat   = torch.cat([avg, mx, std], dim=1)
        logits = self.head(torch.cat([feat, scalars], dim=1))
        conv   = torch.sigmoid(logits[:, 0])
        strat  = (1.0 - conv) * torch.sigmoid(logits[:, 1])
        return torch.stack([conv, strat], dim=1)

# ── names used by the inference scripts ───────────────────────────────────────
# The published checkpoint was written by the versioned modules, so the class and
# constant names they used are kept as aliases. The objects are identical.
FractionCNNv6 = FractionCNNv8 = FractionCNNv9 = FractionCNNv10 = FractionCNNv11 = FractionCNN
N_SCALARS_V6 = N_SCALARS_V8 = N_SCALARS_V9 = N_SCALARS_V10 = N_SCALARS_V11 = N_SCALARS


# ── swath-footprint cache ─────────────────────────────────────────────────────
def build_swath_raw_cache(h5_path=H5_PATH, out_path=SWATH_RAW_PATH, chunk=512):
    """
    Build (N, 128, 128) int8 cache: RAW GPM swath footprint (flag_patches > 0),
    WITHOUT zeroing pixels outside sys_mask_patches — unlike pixel_labels_128.npy,
    this preserves "swath but no system" pixels (value 1 here -> "-1" in mask3).
    """
    import h5py
    with h5py.File(h5_path, 'r') as f:
        N = f['flag_patches'].shape[0]

    print(f'Building raw-swath cache: {N:,} samples -> ({N}, 128, 128) int8')
    print(f'Output: {out_path}')
    out = np.lib.format.open_memmap(
        out_path, mode='w+', dtype='int8', shape=(N, 128, 128)
    )
    with h5py.File(h5_path, 'r') as f:
        for start in range(0, N, chunk):
            end   = min(start + chunk, N)
            flags = f['flag_patches'][start:end]
            out[start:end] = (flags > 0).astype('int8')
            print(f'  {end:,}/{N:,}', end='\r', flush=True)
    out.flush()
    print(f'\nDone -> {os.path.getsize(out_path)/1e9:.2f} GB -> {out_path}')
    return out_path
