#!/usr/bin/env python
"""
Persistence of MCS composition anomalies: is the MCS-to-MCS variability a storm property?

Question
--------
At fixed lifecycle stage, whole-system composition (conv / strat / norain fractions) varies
widely between MCSs.  Is that residual (a) a *persistent* property of each storm — a system that
is more stratiform-heavy than the composite early in life stays so later (=> a missing state
variable, predictable in principle) — or (b) re-drawn at every stage (=> effectively stochastic
from storm history at the resolved scale)?

Diagnostics (all MCS-weighted: one value per dcs_id per lifecycle bin; cluster bootstrap on dcs_id)
------------------------------------------------------------------------------------------------
 1. Stage-lag persistence matrix  r(anom_i, anom_j) for lifecycle bins i,j (9x9, per category),
    plus r as a function of stage lag, and the headline r(early=0.2-0.3, late=0.6-0.7).
 2. Tercile transition matrix: P(late tercile | early tercile).  Intuitive "does a top-tercile
    storm stay top-tercile".
 3. Hours-lag autocorrelation of the per-time-step anomaly (0.5 h steps) if `datetime` exists.
 4. Residual definition sensitivity: anomaly relative to the lifecycle composite only
    ('stage'), or additionally conditioned on peak-area tercile ('stage_size') and land/ocean
    ('stage_size_land').  Persistence that survives the conditioning is variance that the
    *known* predictors do not explain.
 5. Retrieval-error control (compare parquet, MCSs with >=2 overpasses at different stages):
    persistence of the DPR-truth anomaly vs the same-support prediction anomaly vs the
    same-support ERROR (pred - truth).  If the error itself persists within a track, model
    persistence is inflated by retrieval bias and the truth-based number is the honest one.
 6. Borrowed-geometry control: headline r recomputed from individual K members.
 7. Held-out (2019-2020) only reproduction, and size / land-ocean strata.

Outputs (FIGDIR): CSVs for every statistic, PDF/PNG figures, and `composition_persistence_summary.md`
with paste-ready sentences.

Environment (same conventions as make_variability_figures.ipynb):
  DATA_DIR, YEARS (colon separated), SYSTEM (sys_mask|mcs_fp), SIZE_MODE, SIZE_MIN, N_BOOT,
  FIGDIR (default persistence_figs), MIN_BIN_STEPS (min time steps for a MCS-bin value, default 1).
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore', category=RuntimeWarning)

# ----------------------------------------------------------------------------- config
DATA_DIR = os.environ.get('DATA_DIR', '/glade/derecho/scratch/user/data_conv')
FIGDIR   = os.environ.get('FIGDIR', 'persistence_figs'); os.makedirs(FIGDIR, exist_ok=True)
_env     = os.environ.get('YEARS')
YEARS    = [int(y) for y in _env.split(':')] if _env else [2014, 2015, 2016, 2017, 2018, 2019, 2020]
HELDOUT  = [2019, 2020]
SYSTEM   = os.environ.get('SYSTEM', 'sys_mask')
SIZE_MODE = os.environ.get('SIZE_MODE', 'per_timestep')
SIZE_MIN  = float(os.environ.get('SIZE_MIN', 10000.0))
N_BOOT    = int(os.environ.get('N_BOOT', 1000))
MIN_BIN_STEPS = int(os.environ.get('MIN_BIN_STEPS', 1))
TAG   = '28'
SEED  = 0
rng   = np.random.default_rng(SEED)

LB_EDGES = np.round(np.arange(0.0, 0.901, 0.1), 3)      # 9 bins, 0..0.9 (final bin dropped)
LB_CTR   = np.round(0.5 * (LB_EDGES[:-1] + LB_EDGES[1:]), 3)
N_LB     = len(LB_CTR)
EARLY_BIN, LATE_BIN = 2, 6                                # 0.2-0.3 vs 0.6-0.7 (headline pair)
CATS  = [('conv', 'Convective'), ('strat', 'Stratiform'), ('norain', 'Non-raining')]
FCOL  = {'conv': '#d62728', 'strat': '#1f77b4', 'norain': '#7f7f7f'}
STEP_H = 0.5                                              # native time step (hours)
ACF_LAGS_STEPS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48]   # 0.5 h .. 24 h

LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)

def savefig(fig, stem):
    fig.savefig(f'{FIGDIR}/{stem}.pdf', bbox_inches='tight')
    fig.savefig(f'{FIGDIR}/{stem}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

# ----------------------------------------------------------------------------- helpers
def pearson(x, y, w=None):
    """(weighted) Pearson r on finite pairs; returns (r, n)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if w is not None:
        w = np.asarray(w, float); m &= np.isfinite(w) & (w > 0)
    x, y = x[m], y[m]
    if len(x) < 3: return np.nan, int(len(x))
    if w is None: w = np.ones(len(x))
    else: w = w[m]
    w = w / w.sum()
    mx, my = (w * x).sum(), (w * y).sum()
    cxy = (w * (x - mx) * (y - my)).sum()
    sx, sy = np.sqrt((w * (x - mx) ** 2).sum()), np.sqrt((w * (y - my) ** 2).sum())
    return (cxy / (sx * sy) if sx > 0 and sy > 0 else np.nan), int(len(x))

def cluster_boot_r(x, y, groups, n_boot=N_BOOT, seed=SEED):
    """Cluster bootstrap CI of Pearson r, resampling whole groups (dcs_id)."""
    x = np.asarray(x, float); y = np.asarray(y, float); groups = np.asarray(groups)
    m = np.isfinite(x) & np.isfinite(y); x, y, groups = x[m], y[m], groups[m]
    if len(x) < 3: return np.nan, np.nan, np.nan
    uid, inv = np.unique(groups, return_inverse=True)
    G = len(uid); r = np.full(n_boot, np.nan)
    rg = np.random.default_rng(seed)
    # per-group sums via bincount -> fast weighted r with integer replication weights
    for b in range(n_boot):
        cnt = np.bincount(rg.integers(0, G, G), minlength=G).astype(float)
        w = cnt[inv]
        if w.sum() == 0: continue
        r[b], _ = pearson(x, y, w)
    r0, _ = pearson(x, y)
    lo, hi = np.nanpercentile(r, [2.5, 97.5])
    return r0, lo, hi

def stage_bin(ls):
    b = np.digitize(np.asarray(ls, float), LB_EDGES) - 1
    b[(b < 0) | (b >= N_LB)] = -1
    return b

# ----------------------------------------------------------------------------- load
def load_full(system):
    parts = []
    for y in YEARS:
        p = os.path.join(DATA_DIR, f'full_track_chunk_predictions_{system}_{y}.parquet')
        if not os.path.exists(p):
            log('  MISSING', p); continue
        d = pd.read_parquet(p)
        if 'idx' in d.columns: d = d.drop_duplicates('idx')
        d['year'] = y; parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else None

log(f'== composition_persistence  system={SYSTEM} years={YEARS} size[{SIZE_MODE}>={SIZE_MIN:.0f}] N_BOOT={N_BOOT}')
sm = load_full(SYSTEM)
if sm is None: sys.exit('full-track parquet not found')
n0 = len(sm)
if SIZE_MODE == 'peak':           sm = sm[sm['peak_area_km2'] >= SIZE_MIN]
elif SIZE_MODE == 'per_timestep': sm = sm[sm['A_km2'] >= SIZE_MIN]
sm = sm.reset_index(drop=True)
log(f'full-track: {n0:,} -> {len(sm):,} rows, {sm["dcs_id"].nunique():,} MCS, has_gpm={int(sm["has_gpm"].sum()):,}')

# whole-system fractions (K-borrowed ensemble mean)
sm['f_conv']   = sm['conv_pred_chunk_mean'].astype(float)
sm['f_strat']  = sm['strat_pred_chunk_mean'].astype(float)
sm['f_norain'] = 1.0 - sm['f_conv'] - sm['f_strat']
K_MEMBERS = sorted({int(c.split('_k')[-1]) for c in sm.columns if c.startswith('conv_pred_chunk_k')})
for k in K_MEMBERS:
    sm[f'f_conv_k{k}']   = sm[f'conv_pred_chunk_k{k}'].astype(float)
    sm[f'f_strat_k{k}']  = sm[f'strat_pred_chunk_k{k}'].astype(float)
    sm[f'f_norain_k{k}'] = 1.0 - sm[f'f_conv_k{k}'] - sm[f'f_strat_k{k}']
log(f'K borrowed members found: {K_MEMBERS}')

sm['lb'] = stage_bin(sm['life_stage'])
sm = sm[sm['lb'] >= 0].reset_index(drop=True)
HAS_TIME = 'datetime' in sm.columns
if HAS_TIME: sm['datetime'] = pd.to_datetime(sm['datetime'])
log(f'datetime column present: {HAS_TIME}')

# per-MCS static covariates
peak = sm.groupby('dcs_id')['peak_area_km2'].max() if 'peak_area_km2' in sm.columns else sm.groupby('dcs_id')['A_km2'].max()
size_ter = pd.qcut(peak.rank(method='first'), 3, labels=[0, 1, 2]).astype(int)
land = (sm.groupby('dcs_id')['is_land'].mean() >= 0.5).astype(int) if 'is_land' in sm.columns else pd.Series(0, index=peak.index)
heldout_mcs = sm.groupby('dcs_id')['year'].min().isin(HELDOUT)
mcs_static = pd.DataFrame({'size_ter': size_ter, 'is_land': land, 'heldout': heldout_mcs})

# ----------------------------------------------------------------------------- MCS x bin matrices
FCOLS = ['f_conv', 'f_strat', 'f_norain'] + [f'f_{c}_k{k}' for k in K_MEMBERS for c, _ in CATS]
g = sm.groupby(['dcs_id', 'lb'])
mb = g[FCOLS].mean()
mb['n_steps'] = g.size()
mb = mb[mb['n_steps'] >= MIN_BIN_STEPS].reset_index().merge(mcs_static, left_on='dcs_id', right_index=True)
log(f'MCS-bin values: {len(mb):,} ({mb["dcs_id"].nunique():,} MCS); bins/MCS median={mb.groupby("dcs_id").size().median():.0f}')

def anomalies(mb, mode, col_suffix=''):
    """Residual of each MCS-bin value relative to the (MCS-weighted) composite for its stratum."""
    keys = {'stage': ['lb'], 'stage_size': ['lb', 'size_ter'], 'stage_size_land': ['lb', 'size_ter', 'is_land']}[mode]
    out = mb[['dcs_id', 'lb', 'size_ter', 'is_land', 'heldout']].copy()
    for c, _ in CATS:
        col = f'f_{c}{col_suffix}'
        out[f'a_{c}'] = mb[col] - mb.groupby(keys)[col].transform('mean')
    return out

def wide(an, c):
    """MCS x bin matrix of anomalies (NaN where MCS has no value in bin)."""
    return an.pivot(index='dcs_id', columns='lb', values=f'a_{c}').reindex(columns=range(N_LB))

# ----------------------------------------------------------------------------- 1. stage-lag persistence
def lag_matrix(W):
    A = W.values; R = np.full((N_LB, N_LB), np.nan); N = np.zeros((N_LB, N_LB), int)
    for i in range(N_LB):
        for j in range(N_LB):
            R[i, j], N[i, j] = pearson(A[:, i], A[:, j])
    return R, N

def r_vs_lag(R, N):
    rows = []
    for lag in range(1, N_LB):
        pairs = [(i, i + lag) for i in range(N_LB - lag)]
        rs = np.array([R[i, j] for i, j in pairs]); ns = np.array([N[i, j] for i, j in pairs])
        ok = np.isfinite(rs) & (ns > 0)
        rows.append({'lag_bins': lag, 'lag_stage': round(0.1 * lag, 2),
                     'r_mean': float(np.average(rs[ok], weights=ns[ok])) if ok.any() else np.nan,
                     'r_min': float(np.nanmin(rs)), 'r_max': float(np.nanmax(rs)), 'n_pairs_total': int(ns.sum())})
    return pd.DataFrame(rows)

headline, lagtabs = [], []
LAGMAT = {}
for mode in ['stage', 'stage_size', 'stage_size_land']:
    an = anomalies(mb, mode)
    for c, cname in CATS:
        W = wide(an, c); R, N = lag_matrix(W); LAGMAT[(mode, c)] = (R, N)
        pd.DataFrame(R, index=LB_CTR, columns=LB_CTR).to_csv(f'{FIGDIR}/lagmatrix_r_{mode}_{c}.csv')
        pd.DataFrame(N, index=LB_CTR, columns=LB_CTR).to_csv(f'{FIGDIR}/lagmatrix_n_{mode}_{c}.csv')
        t = r_vs_lag(R, N); t['mode'] = mode; t['cat'] = c; lagtabs.append(t)
        # headline early->late with cluster-bootstrap CI (rows are MCSs, so bootstrap over rows)
        x, y = W.iloc[:, EARLY_BIN].values, W.iloc[:, LATE_BIN].values
        r0, lo, hi = cluster_boot_r(x, y, W.index.values)
        # adjacent-bin mean r and the r at the largest common lag
        adj = t.loc[t['lag_bins'] == 1, 'r_mean'].item()
        # variance of the LATE residual explained by the EARLY residual (= r^2), i.e. how much of
        # the lifecycle-unexplained variance is predictable from the storm's own history
        headline.append({'mode': mode, 'cat': c, 'r_early_late': r0, 'ci_lo': lo, 'ci_hi': hi,
                         'r2_early_late': r0 ** 2, 'n_mcs': int((np.isfinite(x) & np.isfinite(y)).sum()),
                         'r_adjacent_bins': adj, 'r_lag0.4_mean': t.loc[t['lag_bins'] == 4, 'r_mean'].item()})
        log(f'[{mode:16s}] {cname:12s} r(early 0.2-0.3, late 0.6-0.7) = {r0:+.3f} [{lo:+.3f},{hi:+.3f}]  '
            f'n={headline[-1]["n_mcs"]:,}   adjacent-bin r={adj:+.3f}')
HEAD = pd.DataFrame(headline); HEAD.to_csv(f'{FIGDIR}/table_persistence_headline.csv', index=False)
LAGT = pd.concat(lagtabs, ignore_index=True); LAGT.to_csv(f'{FIGDIR}/table_r_vs_stage_lag.csv', index=False)

# figure: lag matrices (mode=stage) + r vs lag for the three residual definitions
fig, axs = plt.subplots(2, 3, figsize=(15, 9))
for k, (c, cname) in enumerate(CATS):
    R, N = LAGMAT[('stage', c)]
    ax = axs[0, k]; im = ax.imshow(R, vmin=-1, vmax=1, cmap='RdBu_r', origin='lower')
    ax.set_xticks(range(N_LB)); ax.set_yticks(range(N_LB))
    ax.set_xticklabels(LB_CTR, fontsize=9); ax.set_yticklabels(LB_CTR, fontsize=9)
    ax.set_xlabel('life stage'); ax.set_ylabel('life stage'); ax.set_title(f'{cname}: r(anomaly_i, anomaly_j)')
    for i in range(N_LB):
        for j in range(N_LB):
            if np.isfinite(R[i, j]): ax.text(j, i, f'{R[i, j]:.2f}', ha='center', va='center', fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax = axs[1, k]
    for mode, ls in [('stage', '-'), ('stage_size', '--'), ('stage_size_land', ':')]:
        t = LAGT[(LAGT['mode'] == mode) & (LAGT['cat'] == c)]
        ax.plot(t['lag_stage'], t['r_mean'], ls, color=FCOL[c], lw=2, marker='o', label=f'residual: {mode}')
    ax.axhline(0, color='k', lw=0.8); ax.set_ylim(-0.2, 1); ax.grid(alpha=0.3)
    ax.set_xlabel('stage lag'); ax.set_ylabel('mean r across bin pairs'); ax.set_title(f'{cname}: persistence vs stage lag')
    ax.legend(fontsize=9)
fig.suptitle(f'Persistence of whole-system composition anomalies ({SYSTEM}, {YEARS[0]}-{YEARS[-1]})', fontsize=14)
fig.tight_layout(); savefig(fig, 'fig_persistence_stage_lag')

# ----------------------------------------------------------------------------- 2. tercile transitions
an = anomalies(mb, 'stage'); trans_rows = []
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
for k, (c, cname) in enumerate(CATS):
    W = wide(an, c); x, y = W.iloc[:, EARLY_BIN], W.iloc[:, LATE_BIN]
    m = x.notna() & y.notna(); x, y = x[m], y[m]
    tx = pd.qcut(x.rank(method='first'), 3, labels=False); ty = pd.qcut(y.rank(method='first'), 3, labels=False)
    T = pd.crosstab(tx, ty, normalize='index').reindex(index=range(3), columns=range(3)).values
    for i in range(3):
        for j in range(3):
            trans_rows.append({'cat': c, 'early_tercile': i, 'late_tercile': j, 'p': T[i, j], 'n_mcs': int(m.sum())})
    ax = axs[k]; im = ax.imshow(T, vmin=0, vmax=0.7, cmap='Blues', origin='lower')
    for i in range(3):
        for j in range(3): ax.text(j, i, f'{T[i, j]:.2f}', ha='center', va='center', fontsize=11)
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(['low', 'mid', 'high']); ax.set_yticklabels(['low', 'mid', 'high'])
    ax.set_xlabel('anomaly tercile at stage 0.6-0.7'); ax.set_ylabel('anomaly tercile at stage 0.2-0.3')
    ax.set_title(f'{cname}  (n={int(m.sum()):,} MCS; 0.33 = no memory)')
    log(f'tercile persistence {cname:12s}: P(high|high)={T[2,2]:.2f}  P(low|low)={T[0,0]:.2f}  P(high|low)={T[0,2]:.2f}')
fig.tight_layout(); savefig(fig, 'fig_persistence_tercile_transition')
pd.DataFrame(trans_rows).to_csv(f'{FIGDIR}/table_tercile_transition.csv', index=False)

# ----------------------------------------------------------------------------- 3. hours-lag ACF
ACF = None
if HAS_TIME:
    comp = mb.groupby('lb')[['f_conv', 'f_strat', 'f_norain']].mean().reindex(range(N_LB))
    ts = sm[['dcs_id', 'datetime', 'life_stage', 'f_conv', 'f_strat', 'f_norain']].sort_values(['dcs_id', 'datetime']).reset_index(drop=True)
    for c, _ in CATS:   # anomaly vs composite interpolated at the exact life stage
        ts[f'a_{c}'] = ts[f'f_{c}'] - np.interp(ts['life_stage'].values, LB_CTR, comp[f'f_{c}'].values)
    ids = ts['dcs_id'].values; tsec = ts['datetime'].values.astype('datetime64[s]').astype(np.int64)
    rows = []
    for L in ACF_LAGS_STEPS:
        same = ids[:-L] == ids[L:]
        dt_ok = np.abs((tsec[L:] - tsec[:-L]) - L * STEP_H * 3600) < 60      # exactly L native steps apart
        sel = np.where(same & dt_ok)[0]
        if len(sel) < 50:
            rows.append({'lag_h': L * STEP_H, **{f'r_{c}': np.nan for c, _ in CATS}, 'n_pairs': len(sel), 'n_mcs': 0}); continue
        gid = ids[sel]; npairs = pd.Series(gid).map(pd.Series(gid).value_counts()).values
        w = 1.0 / npairs                                                     # each MCS counts equally
        row = {'lag_h': L * STEP_H, 'n_pairs': int(len(sel)), 'n_mcs': int(len(np.unique(gid)))}
        for c, _ in CATS:
            a = ts[f'a_{c}'].values
            r_w, _ = pearson(a[sel], a[sel + L], w); r_p, _ = pearson(a[sel], a[sel + L])
            row[f'r_{c}'] = r_w; row[f'r_pooled_{c}'] = r_p
        rows.append(row)
    ACF = pd.DataFrame(rows); ACF.to_csv(f'{FIGDIR}/table_acf_hours.csv', index=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for c, cname in CATS:
        ax.plot(ACF['lag_h'], ACF[f'r_{c}'], '-o', color=FCOL[c], lw=2, label=cname)
    ax.axhline(0, color='k', lw=0.8); ax.axhline(1 / np.e, color='k', lw=0.8, ls=':', label='1/e')
    ax.set_xlabel('lag (h)'); ax.set_ylabel('autocorrelation of anomaly'); ax.set_ylim(-0.1, 1); ax.grid(alpha=0.3)
    ax.set_title('Composition anomaly persistence within tracks (MCS-weighted)'); ax.legend()
    savefig(fig, 'fig_persistence_acf_hours')
    for c, cname in CATS:
        rr = ACF[f'r_{c}'].values; ll = ACF['lag_h'].values
        below = ll[rr < 1 / np.e]
        efold = below[0] if len(below) else np.inf
        log(f'ACF {cname:12s}: r(1h)={np.interp(1, ll, rr):+.2f} r(6h)={np.interp(6, ll, rr):+.2f} '
            f'r(12h)={np.interp(12, ll, rr):+.2f}  e-folding ~ {efold} h')
else:
    log('no datetime column -> hours-lag ACF skipped')

# ----------------------------------------------------------------------------- 5. retrieval-error control
CTRL = None
cmp_path = os.path.join(DATA_DIR, 'infer_run27_run28_chunk_compare.parquet')
if os.path.exists(cmp_path):
    cmp = pd.read_parquet(cmp_path)
    if SIZE_MODE == 'per_timestep' and 'A_km2' in cmp.columns: cmp = cmp[cmp['A_km2'] >= SIZE_MIN]
    elif SIZE_MODE == 'peak' and 'peak_area_km2' in cmp.columns: cmp = cmp[cmp['peak_area_km2'] >= SIZE_MIN]
    cmp = cmp.copy(); cmp['lb'] = stage_bin(cmp['life_stage']); cmp = cmp[cmp['lb'] >= 0]
    cmp['t_conv'] = cmp['conv_frac']; cmp['t_strat'] = cmp['strat_frac']; cmp['t_norain'] = 1 - cmp['t_conv'] - cmp['t_strat']
    cmp['p_conv'] = cmp[f'conv_pred_{TAG}_true']; cmp['p_strat'] = cmp[f'strat_pred_{TAG}_true']; cmp['p_norain'] = 1 - cmp['p_conv'] - cmp['p_strat']
    cmp['w_conv'] = cmp[f'conv_pred_{TAG}_chunk_true']; cmp['w_strat'] = cmp[f'strat_pred_{TAG}_chunk_true']; cmp['w_norain'] = 1 - cmp['w_conv'] - cmp['w_strat']
    for c, _ in CATS: cmp[f'e_{c}'] = cmp[f'p_{c}'] - cmp[f't_{c}']
    cols = [f'{p}_{c}' for p in ['t', 'p', 'w', 'e'] for c, _ in CATS]
    cb = cmp.groupby(['dcs_id', 'lb'])[cols].mean().reset_index()
    for col in cols:                                    # anomaly relative to the stage composite of the SAME quantity
        cb[f'a_{col}'] = cb[col] - cb.groupby('lb')[col].transform('mean')
    # all pairs of distinct bins within a MCS, with stage lag >= 0.2 (two bins apart) to mimic early/late
    cb = cb.sort_values(['dcs_id', 'lb']); prs = cb.merge(cb, on='dcs_id', suffixes=('_1', '_2'))
    prs = prs[prs['lb_2'] - prs['lb_1'] >= 2]
    log(f'retrieval-error control: {len(prs):,} overpass pairs (>=2 bins apart) from {prs["dcs_id"].nunique():,} MCS')
    rows = []
    for c, cname in CATS:
        row = {'cat': c, 'n_pairs': int(len(prs)), 'n_mcs': int(prs['dcs_id'].nunique())}
        for p, name in [('t', 'DPR truth (swath)'), ('p', 'same-support prediction (swath)'),
                        ('w', 'whole-system estimate'), ('e', 'same-support error (pred-truth)')]:
            r0, lo, hi = cluster_boot_r(prs[f'a_{p}_{c}_1'], prs[f'a_{p}_{c}_2'], prs['dcs_id'], n_boot=min(N_BOOT, 500))
            row[f'r_{p}'] = r0; row[f'r_{p}_lo'] = lo; row[f'r_{p}_hi'] = hi
        rows.append(row)
        log(f'  {cname:12s} r_truth={row["r_t"]:+.3f} [{row["r_t_lo"]:+.2f},{row["r_t_hi"]:+.2f}]  '
            f'r_pred={row["r_p"]:+.3f}  r_whole={row["r_w"]:+.3f}  r_error={row["r_e"]:+.3f} [{row["r_e_lo"]:+.2f},{row["r_e_hi"]:+.2f}]')
    CTRL = pd.DataFrame(rows); CTRL.to_csv(f'{FIGDIR}/table_retrieval_error_control.csv', index=False)
    fig, ax = plt.subplots(figsize=(8, 4.2)); xs = np.arange(3); wdt = 0.2
    for i, (p, name) in enumerate([('t', 'DPR truth'), ('p', 'same-support pred.'), ('w', 'whole-system'), ('e', 'same-support error')]):
        vals = CTRL[f'r_{p}'].values; err = np.vstack([vals - CTRL[f'r_{p}_lo'].values, CTRL[f'r_{p}_hi'].values - vals])
        ax.bar(xs + (i - 1.5) * wdt, vals, wdt, yerr=err, capsize=3, label=name)
    ax.set_xticks(xs); ax.set_xticklabels([n for _, n in CATS]); ax.axhline(0, color='k', lw=0.8)
    ax.set_ylabel('r(anomaly early, anomaly late)'); ax.set_title('Persistence on repeat overpasses: truth vs prediction vs error'); ax.legend(fontsize=9); ax.grid(alpha=0.3)
    savefig(fig, 'fig_persistence_retrieval_error_control')
else:
    log('compare parquet not found -> retrieval-error control skipped')

# ----------------------------------------------------------------------------- 6/7. K members, held-out, strata
sens = []
an0 = anomalies(mb, 'stage')
for c, cname in CATS:
    W = wide(an0, c); x, y = W.iloc[:, EARLY_BIN], W.iloc[:, LATE_BIN]
    base, _ = pearson(x, y)
    sens.append({'cat': c, 'variant': 'all years, K-mean', 'r_early_late': base, 'n_mcs': int((x.notna() & y.notna()).sum())})
    for k in K_MEMBERS:
        Wk = wide(anomalies(mb, 'stage', col_suffix=f'_k{k}'), c)
        r, n = pearson(Wk.iloc[:, EARLY_BIN], Wk.iloc[:, LATE_BIN]); sens.append({'cat': c, 'variant': f'member k{k}', 'r_early_late': r, 'n_mcs': n})
    ho = W.index.map(mcs_static['heldout'])
    r, n = pearson(x[ho], y[ho]); sens.append({'cat': c, 'variant': 'held-out 2019-2020 only', 'r_early_late': r, 'n_mcs': n})
    for t in range(3):
        sel = W.index.map(mcs_static['size_ter']) == t
        r, n = pearson(x[sel], y[sel]); sens.append({'cat': c, 'variant': f'peak-area tercile {t}', 'r_early_late': r, 'n_mcs': n})
    for lv, nm in [(0, 'ocean'), (1, 'land')]:
        sel = W.index.map(mcs_static['is_land']) == lv
        r, n = pearson(x[sel], y[sel]); sens.append({'cat': c, 'variant': nm, 'r_early_late': r, 'n_mcs': n})
    # longevity: bins covered by the MCS (proxy for lifetime); >=7 bins vs <7
    nb = W.notna().sum(axis=1)
    for nm, sel in [('long tracks (>=7 bins)', nb >= 7), ('short tracks (<7 bins)', nb < 7)]:
        r, n = pearson(x[sel], y[sel]); sens.append({'cat': c, 'variant': nm, 'r_early_late': r, 'n_mcs': n})
SENS = pd.DataFrame(sens); SENS.to_csv(f'{FIGDIR}/table_persistence_sensitivity.csv', index=False)
log('sensitivity (r early->late):'); log(SENS.pivot(index='variant', columns='cat', values='r_early_late').round(3).to_string())

# ----------------------------------------------------------------------------- summary
def fmt(r): return 'n/a' if not np.isfinite(r) else f'{r:+.2f}'
S = [f'# Composition-anomaly persistence ({SYSTEM}, {YEARS[0]}-{YEARS[-1]})', '',
     'Anomaly = per-MCS lifecycle-bin mean of the whole-system fraction minus the MCS-weighted composite '
     'for that bin (and, for the conditioned variants, for that bin x peak-area tercile [x land/ocean]). '
     'Persistence r = Pearson correlation across MCSs of the anomaly at stage 0.2-0.3 with the anomaly at '
     'stage 0.6-0.7; r^2 = share of the lifecycle-unexplained late-stage variance predictable from the '
     "storm's own early composition. CIs: cluster bootstrap over dcs_id.", '', '## Headline', '']
for c, cname in CATS:
    h = HEAD[(HEAD['mode'] == 'stage') & (HEAD['cat'] == c)].iloc[0]
    h2 = HEAD[(HEAD['mode'] == 'stage_size_land') & (HEAD['cat'] == c)].iloc[0]
    S.append(f'- **{cname}**: r = {h.r_early_late:+.2f} [{h.ci_lo:+.2f}, {h.ci_hi:+.2f}] (n={h.n_mcs:,} MCS), '
             f'r^2 = {h.r2_early_late:.2f}; adjacent-bin r = {h.r_adjacent_bins:+.2f}; after conditioning on '
             f'size and land/ocean r = {h2.r_early_late:+.2f} [{h2.ci_lo:+.2f}, {h2.ci_hi:+.2f}].')
S += ['', '## Interpretation guide', '',
      '- r substantially > 0 (and r^2 comparable to or larger than the lifecycle-only R^2): the residual is a '
      'persistent storm property -> a missing state variable exists; composition is predictable from history.',
      '- r ~ 0: the residual is re-drawn between stages -> effectively stochastic from storm history at the '
      'resolved scale; supports a stochastic representation around the composite.',
      '- Compare with `table_retrieval_error_control.csv`: if r_error (persistence of the same-support error) is '
      'a sizeable fraction of r_pred, part of the model persistence is retrieval bias and the DPR-truth r is the '
      'honest lower bound.']
if CTRL is not None:
    S += ['', '## Retrieval-error control (repeat overpasses, >=0.2 stage apart)', '']
    for _, r in CTRL.iterrows():
        S.append(f'- {dict(CATS)[r["cat"]]}: r_truth={fmt(r.r_t)} [{fmt(r.r_t_lo)},{fmt(r.r_t_hi)}], r_pred={fmt(r.r_p)}, '
                 f'r_whole={fmt(r.r_w)}, r_error={fmt(r.r_e)} [{fmt(r.r_e_lo)},{fmt(r.r_e_hi)}]  (n={int(r.n_pairs):,} pairs, {int(r.n_mcs):,} MCS)')
if ACF is not None:
    S += ['', '## Hours-lag autocorrelation (MCS-weighted)', '', ACF[['lag_h'] + [f'r_{c}' for c, _ in CATS] + ['n_pairs', 'n_mcs']].round(3).to_string(index=False)]
S += ['', '## Sensitivity (r early->late)', '', SENS.pivot(index='variant', columns='cat', values='r_early_late').round(3).to_string(),
      '', '## Log', ''] + [f'    {l}' for l in LOG]
open(f'{FIGDIR}/composition_persistence_summary.md', 'w').write('\n'.join(S))
log(f'done -> {FIGDIR}/composition_persistence_summary.md')
