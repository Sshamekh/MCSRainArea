#!/usr/bin/env python
"""
Multivariate persistence: how much of each LATE composition component is predictable from the
FULL early composition (conv, strat, norain together), rather than from the same component only.

Companion to composition_persistence.py (same loading, same anomaly definition).  Because the three
fractions sum to one, the three early anomalies are exactly collinear; the regressions therefore use
(conv, strat) as predictors -- the R^2 is identical for any two of the three.

For the headline pair (stage 0.2-0.3 -> 0.6-0.7) and for every bin pair at each stage lag:
  * own-component r^2 (univariate; what composition_persistence.py reports)
  * 3x3 cross-correlation matrix  r(a_c_early, a_c'_late)
  * linear model  a_c'_late ~ a_conv_early + a_strat_early     (5-fold CV R^2, MCS = row)
  * + known predictors:  ... + log peak area + land/ocean         (does anything beyond history help?)
  * nonlinear check: HistGradientBoosting on the same predictors  (if scikit-learn is available)
  * standardized coefficients of the linear model (which early component carries the information)
Cluster-bootstrap CIs (rows are MCSs) for the headline linear R^2.

Env: DATA_DIR, YEARS (colon separated), SYSTEM, SIZE_MODE, SIZE_MIN, N_BOOT (default 200),
     FIGDIR (default persistence_figs), MIN_BIN_STEPS.
"""
import os, sys, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore', category=RuntimeWarning)

DATA_DIR = os.environ.get('DATA_DIR', '/glade/derecho/scratch/user/data_conv')
FIGDIR   = os.environ.get('FIGDIR', 'persistence_figs'); os.makedirs(FIGDIR, exist_ok=True)
_env     = os.environ.get('YEARS')
YEARS    = [int(y) for y in _env.split(':')] if _env else [2014, 2015, 2016, 2017, 2018, 2019, 2020]
HELDOUT  = [2019, 2020]
SYSTEM   = os.environ.get('SYSTEM', 'sys_mask')
SIZE_MODE = os.environ.get('SIZE_MODE', 'per_timestep')
SIZE_MIN  = float(os.environ.get('SIZE_MIN', 10000.0))
N_BOOT    = int(os.environ.get('N_BOOT', 200))
MIN_BIN_STEPS = int(os.environ.get('MIN_BIN_STEPS', 1))
SEED = 0; N_FOLD = 5

LB_EDGES = np.round(np.arange(0.0, 0.901, 0.1), 3); LB_CTR = np.round(0.5 * (LB_EDGES[:-1] + LB_EDGES[1:]), 3); N_LB = len(LB_CTR)
EARLY_BIN, LATE_BIN = 2, 6
CATS = [('conv', 'Convective'), ('strat', 'Stratiform'), ('norain', 'Non-raining')]
FCOL = {'conv': '#d62728', 'strat': '#1f77b4', 'norain': '#7f7f7f'}
PRED = ['conv', 'strat']          # norain is redundant (anomalies sum to zero)

try:
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAS_SK = True
except Exception:
    HAS_SK = False

LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
def savefig(fig, stem):
    fig.savefig(f'{FIGDIR}/{stem}.pdf', bbox_inches='tight'); fig.savefig(f'{FIGDIR}/{stem}.png', dpi=300, bbox_inches='tight'); plt.close(fig)

# ----------------------------------------------------------------------------- load (as composition_persistence.py)
def load_full(system):
    parts = []
    for y in YEARS:
        p = os.path.join(DATA_DIR, f'full_track_chunk_predictions_{system}_{y}.parquet')
        if not os.path.exists(p): log('  MISSING', p); continue
        d = pd.read_parquet(p)
        if 'idx' in d.columns: d = d.drop_duplicates('idx')
        d['year'] = y; parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else None

log(f'== composition_persistence_multivar  system={SYSTEM} years={YEARS} N_BOOT={N_BOOT} sklearn={HAS_SK}')
sm = load_full(SYSTEM)
if sm is None: sys.exit('full-track parquet not found')
if SIZE_MODE == 'peak':           sm = sm[sm['peak_area_km2'] >= SIZE_MIN]
elif SIZE_MODE == 'per_timestep': sm = sm[sm['A_km2'] >= SIZE_MIN]
sm = sm.reset_index(drop=True)
sm['f_conv'] = sm['conv_pred_chunk_mean'].astype(float); sm['f_strat'] = sm['strat_pred_chunk_mean'].astype(float)
sm['f_norain'] = 1.0 - sm['f_conv'] - sm['f_strat']
sm['lb'] = np.digitize(sm['life_stage'].astype(float), LB_EDGES) - 1
sm = sm[(sm['lb'] >= 0) & (sm['lb'] < N_LB)].reset_index(drop=True)
log(f'full-track: {len(sm):,} rows, {sm["dcs_id"].nunique():,} MCS')

peak = sm.groupby('dcs_id')['peak_area_km2'].max() if 'peak_area_km2' in sm.columns else sm.groupby('dcs_id')['A_km2'].max()
land = (sm.groupby('dcs_id')['is_land'].mean() >= 0.5).astype(int) if 'is_land' in sm.columns else pd.Series(0, index=peak.index)
static = pd.DataFrame({'logA': np.log10(peak), 'is_land': land, 'heldout': sm.groupby('dcs_id')['year'].min().isin(HELDOUT)})

g = sm.groupby(['dcs_id', 'lb']); mb = g[['f_conv', 'f_strat', 'f_norain']].mean(); mb['n_steps'] = g.size()
mb = mb[mb['n_steps'] >= MIN_BIN_STEPS].reset_index()
for c, _ in CATS: mb[f'a_{c}'] = mb[f'f_{c}'] - mb.groupby('lb')[f'f_{c}'].transform('mean')
W = {c: mb.pivot(index='dcs_id', columns='lb', values=f'a_{c}').reindex(columns=range(N_LB)) for c, _ in CATS}
IDS = W['conv'].index.values
STAT = static.reindex(IDS)

# ----------------------------------------------------------------------------- models
def design(i, extra=False):
    X = np.column_stack([W[p].values[:, i] for p in PRED])
    if extra: X = np.column_stack([X, STAT['logA'].values, STAT['is_land'].values])
    return X

def cv_r2_linear(X, y, n_fold=N_FOLD, seed=SEED, w=None):
    """Pooled 5-fold CV R^2 of OLS with intercept. Rows = MCS. Optional integer replication weights (bootstrap)."""
    n = len(y); rs = np.random.default_rng(seed); folds = rs.integers(0, n_fold, n)
    if w is None: w = np.ones(n)
    Xi = np.column_stack([np.ones(n), X]); sw = np.sqrt(w)
    sse = sst = 0.0; ybar = np.average(y, weights=w)
    for k in range(n_fold):
        tr, te = folds != k, folds == k
        beta = np.linalg.lstsq(Xi[tr] * sw[tr, None], y[tr] * sw[tr], rcond=None)[0]
        res = y[te] - Xi[te] @ beta
        sse += (w[te] * res ** 2).sum(); sst += (w[te] * (y[te] - ybar) ** 2).sum()
    return 1 - sse / sst if sst > 0 else np.nan

def cv_r2_gbm(X, y, n_fold=N_FOLD, seed=SEED):
    if not HAS_SK: return np.nan
    n = len(y); folds = np.random.default_rng(seed).integers(0, n_fold, n); sse = sst = 0.0
    for k in range(n_fold):
        tr, te = folds != k, folds == k
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=seed).fit(X[tr], y[tr])
        sse += ((y[te] - m.predict(X[te])) ** 2).sum(); sst += ((y[te] - y.mean()) ** 2).sum()
    return 1 - sse / sst

def std_coefs(X, y):
    Xs = (X - X.mean(0)) / X.std(0); ys = (y - y.mean()) / y.std()
    return np.linalg.lstsq(np.column_stack([np.ones(len(ys)), Xs]), ys, rcond=None)[0][1:]

def rows_ok(i, j, extra=False):
    m = np.isfinite(design(i, extra)).all(1)
    return m & np.all([np.isfinite(W[c].values[:, j]) for c, _ in CATS], axis=0)

# ----------------------------------------------------------------------------- headline pair
i, j = EARLY_BIN, LATE_BIN
ok = rows_ok(i, j, extra=True); n_ok = int(ok.sum())
log(f'headline pair bins {LB_CTR[i]} -> {LB_CTR[j]}: n={n_ok:,} MCS')
X2 = design(i)[ok]; X4 = design(i, extra=True)[ok]
XC = {c: W[c].values[ok, i] for c, _ in CATS}
head, cross = [], []
for c, cname in CATS:
    y = W[c].values[ok, j]
    r_own = np.corrcoef(XC[c], y)[0, 1]
    for cp, _ in CATS: cross.append({'early': cp, 'late': c, 'r': np.corrcoef(XC[cp], y)[0, 1]})
    r2_own_cv = cv_r2_linear(XC[c][:, None], y)
    r2_all = cv_r2_linear(X2, y); r2_all_x = cv_r2_linear(X4, y); r2_gbm = cv_r2_gbm(X2, y); r2_gbm_x = cv_r2_gbm(X4, y)
    # cluster bootstrap (rows are MCSs) on the linear all-component CV R^2
    rb = np.random.default_rng(SEED); boots = []
    for b in range(N_BOOT):
        w = np.bincount(rb.integers(0, n_ok, n_ok), minlength=n_ok).astype(float)
        boots.append(cv_r2_linear(X2, y, w=w))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    beta = std_coefs(X2, y)
    head.append({'late': c, 'n_mcs': n_ok, 'r_own': r_own, 'r2_own': r_own ** 2, 'r2_own_cv': r2_own_cv,
                 'r2_all_linear_cv': r2_all, 'ci_lo': lo, 'ci_hi': hi, 'r2_all_plus_size_land_cv': r2_all_x,
                 'r2_all_gbm_cv': r2_gbm, 'r2_all_plus_size_land_gbm_cv': r2_gbm_x,
                 'beta_std_conv_early': beta[0], 'beta_std_strat_early': beta[1]})
    log(f'  late {cname:12s}: own r^2={r_own**2:.3f}  all-linear R^2={r2_all:.3f} [{lo:.3f},{hi:.3f}]  '
        f'+size/land={r2_all_x:.3f}  gbm={r2_gbm:.3f}  gbm+size/land={r2_gbm_x:.3f}  '
        f'beta_std(conv,strat)=({beta[0]:+.2f},{beta[1]:+.2f})')
HEAD = pd.DataFrame(head); HEAD.to_csv(f'{FIGDIR}/table_multivar_headline.csv', index=False)
CROSS = pd.DataFrame(cross).pivot(index='early', columns='late', values='r').reindex(index=[c for c, _ in CATS], columns=[c for c, _ in CATS])
CROSS.to_csv(f'{FIGDIR}/table_multivar_crosscorr.csv'); log('cross-correlation r(early row -> late col):'); log(CROSS.round(3).to_string())

# held-out only
ho = ok & STAT['heldout'].values
for c, cname in CATS:
    y = W[c].values[ho, j]; r2 = cv_r2_linear(design(i)[ho], y)
    HEAD.loc[HEAD['late'] == c, 'r2_all_linear_cv_heldout'] = r2; HEAD.loc[HEAD['late'] == c, 'n_mcs_heldout'] = int(ho.sum())
    log(f'  held-out only, late {cname:12s}: all-linear R^2={r2:.3f} (n={int(ho.sum()):,})')
HEAD.to_csv(f'{FIGDIR}/table_multivar_headline.csv', index=False)

# ----------------------------------------------------------------------------- lag sweep (linear, all pairs)
rows = []
for lag in range(1, N_LB):
    for a in range(N_LB - lag):
        b = a + lag; m = rows_ok(a, b)
        if m.sum() < 200: continue
        Xa = design(a)[m]
        for c, _ in CATS:
            y = W[c].values[m, b]
            rows.append({'lag_bins': lag, 'lag_stage': round(0.1 * lag, 2), 'early_bin': LB_CTR[a], 'late_bin': LB_CTR[b], 'late': c,
                         'n_mcs': int(m.sum()), 'r2_own': np.corrcoef(W[c].values[m, a], y)[0, 1] ** 2, 'r2_all_linear_cv': cv_r2_linear(Xa, y)})
LAG = pd.DataFrame(rows); LAG.to_csv(f'{FIGDIR}/table_multivar_vs_lag_pairs.csv', index=False)
LAG['_w_own'] = LAG['r2_own'] * LAG['n_mcs']; LAG['_w_all'] = LAG['r2_all_linear_cv'] * LAG['n_mcs']
agg = LAG.groupby(['late', 'lag_bins']).agg(lag_stage=('lag_stage', 'first'), _w_own=('_w_own', 'sum'), _w_all=('_w_all', 'sum'),
                                             n_pairs=('n_mcs', 'size'), n_mcs_total=('n_mcs', 'sum')).reset_index()
agg['r2_own'] = agg['_w_own'] / agg['n_mcs_total']; agg['r2_all_linear_cv'] = agg['_w_all'] / agg['n_mcs_total']
agg = agg.drop(columns=['_w_own', '_w_all'])
agg.to_csv(f'{FIGDIR}/table_multivar_vs_lag.csv', index=False)

# ----------------------------------------------------------------------------- figure
fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
for k, (c, cname) in enumerate(CATS):
    d = agg[agg['late'] == c]; ax = axs[k]
    ax.plot(d['lag_stage'], d['r2_own'], '--o', color=FCOL[c], lw=2, label='own component only ($r^2$)')
    ax.plot(d['lag_stage'], d['r2_all_linear_cv'], '-s', color=FCOL[c], lw=2, label='all early components (CV $R^2$)')
    ax.axhline(0, color='k', lw=0.8); ax.set_ylim(-0.02, 0.9); ax.grid(alpha=0.3)
    ax.set_xlabel('stage lag'); ax.set_ylabel('late-stage residual variance explained'); ax.set_title(f'late {cname}'); ax.legend(fontsize=9)
fig.suptitle('Predicting late composition anomalies from early composition', fontsize=13); fig.tight_layout()
savefig(fig, 'fig_persistence_multivar')

# ----------------------------------------------------------------------------- summary
S = [f'# Multivariate persistence ({SYSTEM}, {YEARS[0]}-{YEARS[-1]})', '',
     f'Headline pair stage {LB_CTR[i]} -> {LB_CTR[j]}, n={n_ok:,} MCS. Predictors = early (conv, strat) anomalies '
     '(norain redundant). CV = 5-fold over MCSs. CI = cluster bootstrap over MCSs on the linear all-component CV R^2.', '',
     '| late component | own r^2 | all early, linear CV R^2 [CI] | + size & land | GBM | GBM + size & land | beta_std (conv, strat) |', '|---|---|---|---|---|---|---|']
for _, h in HEAD.iterrows():
    S.append(f'| {dict(CATS)[h["late"]]} | {h.r2_own:.3f} | {h.r2_all_linear_cv:.3f} [{h.ci_lo:.3f}, {h.ci_hi:.3f}] | {h.r2_all_plus_size_land_cv:.3f} | '
             f'{h.r2_all_gbm_cv:.3f} | {h.r2_all_plus_size_land_gbm_cv:.3f} | ({h.beta_std_conv_early:+.2f}, {h.beta_std_strat_early:+.2f}) |')
S += ['', '## Cross-correlations r(early row -> late column)', '', CROSS.round(3).to_string(), '',
      '## Reading it', '',
      '- all-linear R^2 vs own r^2: the gain from knowing the *whole* early composition instead of the same component.',
      '- + size & land vs all-linear: what known static predictors add beyond the storm\'s own history.',
      '- GBM vs linear: whether the history -> future mapping is nonlinear.',
      '- beta_std: which early component carries the information for each late component.', '',
      '## vs stage lag (n-weighted mean over bin pairs)', '', agg.round(3).to_string(index=False), '', '## Log', ''] + [f'    {l}' for l in LOG]
open(f'{FIGDIR}/composition_persistence_multivar_summary.md', 'w').write('\n'.join(S))
log(f'done -> {FIGDIR}/composition_persistence_multivar_summary.md')
