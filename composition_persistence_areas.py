#!/usr/bin/env python
"""
Convective -> stratiform conversion in AREA space.

In fraction space, early convective anomaly adds only ~0.03 R^2 to the prediction of late stratiform
fraction (composition_persistence_multivar.py).  Fractions normalise away the very effect we expect:
convection converting to stratiform raises the stratiform *fraction* only if it outpaces growth of the
non-raining shield.  Here the same questions are asked of component AREAS:

    area_c = f_c * A_km2        (conv, strat, norain; total = A)

worked in log10 space (log10(area + AREA_FLOOR)) so large systems do not dominate, with anomalies
relative to the MCS-weighted lifecycle-bin composite (same convention as the other persistence scripts).

Tests (headline pair stage 0.2-0.3 -> 0.6-0.7, plus a lag sweep):
  T1  late stratiform area  ~ early strat area                     (own memory)
                            ~ early strat + early conv area        (does early convection add?)
                            ~ early strat + early conv + early A   (…beyond size?)
      -> incremental R^2 from early conv, partial r(conv_e, strat_l | strat_e[, A_e]), standardized betas,
         cluster-bootstrap CI on the increment.
  T2  stratiform area GROWTH  dlog(strat) = strat_l - strat_e  ~ early conv area, controlling for early
      strat area and early A (regression to the mean handled by the strat_e control).
  T3  same table for every late target (conv, strat, norain, total area) and, side by side, the
      fraction-space equivalents so the two metrics can be compared directly.
  T4  early->late cross-correlation matrix in log-area space, and same-bin correlations among components.
  T5  lag sweep of the early-conv increment for late strat, area vs fraction space.
Figure: (a) increment vs lag, area vs fraction; (b) binned late-strat-area anomaly vs early-conv-area
anomaly within terciles of early strat-area anomaly (the conditional relationship, visually).

Env: DATA_DIR, YEARS (colon separated), SYSTEM, SIZE_MODE, SIZE_MIN, N_BOOT (default 200), FIGDIR
     (default persistence_figs), MIN_BIN_STEPS, AREA_FLOOR (km^2 added before log10, default 20 ~ one pixel).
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
AREA_FLOOR = float(os.environ.get('AREA_FLOOR', 20.0))
SEED = 0; N_FOLD = 5

LB_EDGES = np.round(np.arange(0.0, 0.901, 0.1), 3); LB_CTR = np.round(0.5 * (LB_EDGES[:-1] + LB_EDGES[1:]), 3); N_LB = len(LB_CTR)
EARLY_BIN, LATE_BIN = 2, 6
CATS = [('conv', 'Convective'), ('strat', 'Stratiform'), ('norain', 'Non-raining')]
FCOL = {'conv': '#d62728', 'strat': '#1f77b4', 'norain': '#7f7f7f', 'total': 'k'}

LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
def savefig(fig, stem):
    fig.savefig(f'{FIGDIR}/{stem}.pdf', bbox_inches='tight'); fig.savefig(f'{FIGDIR}/{stem}.png', dpi=300, bbox_inches='tight'); plt.close(fig)

# ----------------------------------------------------------------------------- load
def load_full(system):
    parts = []
    for y in YEARS:
        p = os.path.join(DATA_DIR, f'full_track_chunk_predictions_{system}_{y}.parquet')
        if not os.path.exists(p): log('  MISSING', p); continue
        d = pd.read_parquet(p)
        if 'idx' in d.columns: d = d.drop_duplicates('idx')
        d['year'] = y; parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else None

log(f'== composition_persistence_areas  system={SYSTEM} years={YEARS} N_BOOT={N_BOOT} floor={AREA_FLOOR} km2')
sm = load_full(SYSTEM)
if sm is None: sys.exit('full-track parquet not found')
if SIZE_MODE == 'peak':           sm = sm[sm['peak_area_km2'] >= SIZE_MIN]
elif SIZE_MODE == 'per_timestep': sm = sm[sm['A_km2'] >= SIZE_MIN]
sm = sm.reset_index(drop=True)
sm['f_conv'] = sm['conv_pred_chunk_mean'].astype(float); sm['f_strat'] = sm['strat_pred_chunk_mean'].astype(float)
sm['f_norain'] = 1.0 - sm['f_conv'] - sm['f_strat']
A = sm['A_km2'].astype(float).values
for c, _ in CATS: sm[f'area_{c}'] = sm[f'f_{c}'].values * A
sm['area_total'] = A
sm['lb'] = np.digitize(sm['life_stage'].astype(float), LB_EDGES) - 1
sm = sm[(sm['lb'] >= 0) & (sm['lb'] < N_LB)].reset_index(drop=True)
log(f'full-track: {len(sm):,} rows, {sm["dcs_id"].nunique():,} MCS')

# per-MCS-bin means: fractions and areas (areas averaged in linear space, then logged)
COMPS = ['conv', 'strat', 'norain', 'total']
g = sm.groupby(['dcs_id', 'lb'])
mb = g[[f'f_{c}' for c, _ in CATS] + [f'area_{c}' for c in COMPS]].mean(); mb['n_steps'] = g.size()
mb = mb[mb['n_steps'] >= MIN_BIN_STEPS].reset_index()
for c in COMPS: mb[f'la_{c}'] = np.log10(mb[f'area_{c}'] + AREA_FLOOR)
# anomalies relative to the MCS-weighted stage composite
for c, _ in CATS: mb[f'af_{c}'] = mb[f'f_{c}'] - mb.groupby('lb')[f'f_{c}'].transform('mean')
for c in COMPS:   mb[f'aa_{c}'] = mb[f'la_{c}'] - mb.groupby('lb')[f'la_{c}'].transform('mean')
def wide(col): return mb.pivot(index='dcs_id', columns='lb', values=col).reindex(columns=range(N_LB))
WF = {c: wide(f'af_{c}').values for c, _ in CATS}          # fraction anomalies
WA = {c: wide(f'aa_{c}').values for c in COMPS}            # log-area anomalies
IDS = wide('af_conv').index.values
heldout = sm.groupby('dcs_id')['year'].min().isin(HELDOUT).reindex(IDS).values

# ----------------------------------------------------------------------------- helpers
def cv_r2(X, y, w=None, n_fold=N_FOLD, seed=SEED):
    n = len(y); folds = np.random.default_rng(seed).integers(0, n_fold, n)
    if w is None: w = np.ones(n)
    Xi = np.column_stack([np.ones(n), X]) if X is not None else np.ones((n, 1)); sw = np.sqrt(w)
    sse = sst = 0.0; ybar = np.average(y, weights=w)
    for k in range(n_fold):
        tr, te = folds != k, folds == k
        beta = np.linalg.lstsq(Xi[tr] * sw[tr, None], y[tr] * sw[tr], rcond=None)[0]
        res = y[te] - Xi[te] @ beta; sse += (w[te] * res ** 2).sum(); sst += (w[te] * (y[te] - ybar) ** 2).sum()
    return 1 - sse / sst if sst > 0 else np.nan
def std_beta(X, y):
    Xs = (X - X.mean(0)) / X.std(0); ys = (y - y.mean()) / y.std()
    return np.linalg.lstsq(np.column_stack([np.ones(len(ys)), Xs]), ys, rcond=None)[0][1:]
def partial_r(x, y, Z):
    """correlation of x and y after regressing both on Z (with intercept)."""
    Zi = np.column_stack([np.ones(len(x)), Z])
    rx = x - Zi @ np.linalg.lstsq(Zi, x, rcond=None)[0]; ry = y - Zi @ np.linalg.lstsq(Zi, y, rcond=None)[0]
    return np.corrcoef(rx, ry)[0, 1]
def fin(*cols): return np.all([np.isfinite(c) for c in cols], axis=0)

# ----------------------------------------------------------------------------- T1-T3: headline pair, area vs fraction
i, j = EARLY_BIN, LATE_BIN
rows = []
for space, W, targets, preds in [('area', WA, COMPS, ['conv', 'strat', 'norain']), ('fraction', WF, [c for c, _ in CATS], ['conv', 'strat'])]:
    for tgt in targets:
        y_all = W[tgt][:, j]
        Xe = {p: W[p][:, i] for p in preds}; Ae = WA['total'][:, i]
        m = fin(y_all, Ae, *Xe.values()); y = y_all[m]; Ae = Ae[m]; Xe = {p: v[m] for p, v in Xe.items()}
        own = tgt if tgt in Xe else 'total'
        x_own = Xe[own] if own in Xe else WA['total'][m, i]
        r_own = np.corrcoef(x_own, y)[0, 1]
        r2_own = cv_r2(x_own[:, None], y)
        X_all = np.column_stack([Xe[p] for p in preds]); r2_all = cv_r2(X_all, y)
        X_allA = np.column_stack([X_all, Ae]); r2_allA = cv_r2(X_allA, y)
        # early-conv specific numbers (the conversion question), relevant when target != conv
        r_conv = np.corrcoef(Xe['conv'], y)[0, 1]
        ctrl = [Xe[p] for p in preds if p != 'conv']
        pr_conv = partial_r(Xe['conv'], y, np.column_stack(ctrl)) if ctrl else np.nan
        pr_convA = partial_r(Xe['conv'], y, np.column_stack(ctrl + [Ae])) if ctrl else np.nan
        X_noconv = np.column_stack(ctrl) if ctrl else None
        r2_noconv = cv_r2(X_noconv, y) if ctrl else np.nan
        X_noconvA = np.column_stack(ctrl + [Ae]) if ctrl else Ae[:, None]; r2_noconvA = cv_r2(X_noconvA, y)
        beta = std_beta(X_allA, y)
        # bootstrap on the conv increment (all vs no-conv)
        rb = np.random.default_rng(SEED); inc = []
        for b in range(N_BOOT):
            w = np.bincount(rb.integers(0, len(y), len(y)), minlength=len(y)).astype(float)
            inc.append(cv_r2(X_all, y, w) - (cv_r2(X_noconv, y, w) if ctrl else 0.0))
        lo, hi = np.nanpercentile(inc, [2.5, 97.5])
        # held-out
        ho = heldout[m]; r2_all_ho = cv_r2(X_all[ho], y[ho]); r2_noconv_ho = cv_r2(X_noconv[ho], y[ho]) if ctrl else np.nan
        rows.append({'space': space, 'late_target': tgt, 'n_mcs': int(m.sum()), 'r_own': r_own, 'r2_own_cv': r2_own,
                     'r_early_conv': r_conv, 'partial_r_conv_given_others': pr_conv, 'partial_r_conv_given_others_and_A': pr_convA,
                     'r2_without_conv_cv': r2_noconv, 'r2_all_cv': r2_all, 'increment_from_conv': r2_all - r2_noconv, 'inc_ci_lo': lo, 'inc_ci_hi': hi,
                     'r2_without_conv_plusA_cv': r2_noconvA, 'r2_all_plusA_cv': r2_allA, 'increment_from_conv_givenA': r2_allA - r2_noconvA,
                     'r2_all_cv_heldout': r2_all_ho, 'increment_from_conv_heldout': r2_all_ho - r2_noconv_ho,
                     **{f'beta_std_{p}_e': beta[k] for k, p in enumerate(preds)}, 'beta_std_A_e': beta[-1]})
        log(f'[{space:8s}] late {tgt:6s}: own r={r_own:+.3f}  r(conv_e)={r_conv:+.3f}  partial r(conv_e|others)={pr_conv:+.3f} (|+A {pr_convA:+.3f})  '
            f'R2 no-conv={r2_noconv:.3f} all={r2_all:.3f} (+A {r2_allA:.3f})  increment={r2_all - r2_noconv:+.3f} [{lo:+.3f},{hi:+.3f}]')
HEAD = pd.DataFrame(rows); HEAD.to_csv(f'{FIGDIR}/table_area_headline.csv', index=False)

# ----------------------------------------------------------------------------- T2: stratiform area growth
ys = WA['strat'][:, j] - WA['strat'][:, i]          # dlog10 strat area anomaly, early -> late
m = fin(ys, WA['conv'][:, i], WA['strat'][:, i], WA['total'][:, i], WA['norain'][:, i])
y = ys[m]; ce, se, ae, ne = WA['conv'][m, i], WA['strat'][m, i], WA['total'][m, i], WA['norain'][m, i]
grow = {'n_mcs': int(m.sum()), 'r_conv_e': np.corrcoef(ce, y)[0, 1], 'r_strat_e': np.corrcoef(se, y)[0, 1], 'r_A_e': np.corrcoef(ae, y)[0, 1],
        'partial_r_conv_given_strat': partial_r(ce, y, se[:, None]), 'partial_r_conv_given_strat_A': partial_r(ce, y, np.column_stack([se, ae])),
        'partial_r_conv_given_strat_norain': partial_r(ce, y, np.column_stack([se, ne])),
        'r2_strat_only_cv': cv_r2(se[:, None], y), 'r2_strat_conv_cv': cv_r2(np.column_stack([se, ce]), y),
        'r2_strat_conv_A_cv': cv_r2(np.column_stack([se, ce, ae]), y)}
b = std_beta(np.column_stack([se, ce, ae]), y); grow.update({'beta_std_strat_e': b[0], 'beta_std_conv_e': b[1], 'beta_std_A_e': b[2]})
# growth in raw (linear) area, standardized per bin, as a check on the log transform
yl = (mb.pivot(index='dcs_id', columns='lb', values='area_strat').reindex(columns=range(N_LB)).values)
dl = yl[:, j] - yl[:, i]; cl = mb.pivot(index='dcs_id', columns='lb', values='area_conv').reindex(columns=range(N_LB)).values[:, i]
ml = fin(dl, cl, yl[:, i]); grow['r_conv_e_linear_area'] = np.corrcoef(cl[ml], dl[ml])[0, 1]
grow['partial_r_conv_given_strat_linear_area'] = partial_r(cl[ml], dl[ml], yl[ml, i][:, None])
GROW = pd.DataFrame([grow]); GROW.to_csv(f'{FIGDIR}/table_area_strat_growth.csv', index=False)
log('stratiform area growth (dlog strat, 0.25->0.65):'); log(GROW.T.round(3).to_string())

# ----------------------------------------------------------------------------- T4: cross-correlations (area space)
cross = pd.DataFrame(index=COMPS, columns=COMPS, dtype=float); same_e = pd.DataFrame(index=COMPS, columns=COMPS, dtype=float)
for a in COMPS:
    for b_ in COMPS:
        m = fin(WA[a][:, i], WA[b_][:, j]); cross.loc[a, b_] = np.corrcoef(WA[a][m, i], WA[b_][m, j])[0, 1]
        m = fin(WA[a][:, i], WA[b_][:, i]); same_e.loc[a, b_] = np.corrcoef(WA[a][m, i], WA[b_][m, i])[0, 1]
cross.to_csv(f'{FIGDIR}/table_area_crosscorr_early_late.csv'); same_e.to_csv(f'{FIGDIR}/table_area_samebin_corr_early.csv')
log('log-area anomalies, r(early row -> late col):'); log(cross.round(3).to_string())
log('log-area anomalies, same-bin r at early stage:'); log(same_e.round(3).to_string())
same_f = pd.DataFrame(index=[c for c, _ in CATS], columns=[c for c, _ in CATS], dtype=float)
for a, _ in CATS:
    for b_, _ in CATS:
        m = fin(WF[a][:, i], WF[b_][:, i]); same_f.loc[a, b_] = np.corrcoef(WF[a][m, i], WF[b_][m, i])[0, 1]
same_f.to_csv(f'{FIGDIR}/table_fraction_samebin_corr_early.csv'); log('fraction anomalies, same-bin r at early stage:'); log(same_f.round(3).to_string())

# ----------------------------------------------------------------------------- T5: lag sweep of the conv increment for late strat
rows = []
for lag in range(1, N_LB):
    for a in range(N_LB - lag):
        b_ = a + lag
        for space, W, preds in [('area', WA, ['conv', 'strat', 'norain']), ('fraction', WF, ['conv', 'strat'])]:
            y_all = W['strat'][:, b_]; Xe = {p: W[p][:, a] for p in preds}; m = fin(y_all, *Xe.values())
            if m.sum() < 200: continue
            y = y_all[m]; ctrl = np.column_stack([Xe[p][m] for p in preds if p != 'conv']); allX = np.column_stack([Xe[p][m] for p in preds])
            rows.append({'space': space, 'lag_bins': lag, 'lag_stage': round(0.1 * lag, 2), 'early_bin': LB_CTR[a], 'late_bin': LB_CTR[b_], 'n_mcs': int(m.sum()),
                         'r_conv_e': np.corrcoef(Xe['conv'][m], y)[0, 1], 'partial_r_conv': partial_r(Xe['conv'][m], y, ctrl),
                         'r2_without_conv': cv_r2(ctrl, y), 'r2_all': cv_r2(allX, y)})
LAG = pd.DataFrame(rows); LAG['increment'] = LAG['r2_all'] - LAG['r2_without_conv']; LAG.to_csv(f'{FIGDIR}/table_area_vs_lag_pairs.csv', index=False)
for col in ['r_conv_e', 'partial_r_conv', 'r2_without_conv', 'r2_all', 'increment']: LAG[f'_w_{col}'] = LAG[col] * LAG['n_mcs']
agg = LAG.groupby(['space', 'lag_bins']).agg(lag_stage=('lag_stage', 'first'), n_pairs=('n_mcs', 'size'), n_mcs_total=('n_mcs', 'sum'),
                                             **{f'_w_{c}': (f'_w_{c}', 'sum') for c in ['r_conv_e', 'partial_r_conv', 'r2_without_conv', 'r2_all', 'increment']}).reset_index()
for col in ['r_conv_e', 'partial_r_conv', 'r2_without_conv', 'r2_all', 'increment']: agg[col] = agg[f'_w_{col}'] / agg['n_mcs_total']; agg = agg.drop(columns=[f'_w_{col}'])
agg.to_csv(f'{FIGDIR}/table_area_vs_lag.csv', index=False)

# ----------------------------------------------------------------------------- figure
fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
ax = axs[0]
for space, ls in [('area', '-'), ('fraction', '--')]:
    d = agg[agg['space'] == space]
    ax.plot(d['lag_stage'], d['increment'], ls, marker='s', color=FCOL['strat'], lw=2, label=f'{space} space: R$^2$ gain from early conv')
    ax.plot(d['lag_stage'], d['partial_r_conv'], ls, marker='o', color=FCOL['conv'], lw=1.5, label=f'{space} space: partial r(conv$_e$ | strat$_e$…)')
ax.axhline(0, color='k', lw=0.8); ax.grid(alpha=0.3); ax.set_xlabel('stage lag'); ax.set_ylabel('value'); ax.legend(fontsize=8)
ax.set_title('Does early convection add to late stratiform prediction?')
# (b) conditional relationship: late strat area anomaly vs early conv area anomaly, within early-strat terciles
m = fin(WA['strat'][:, j], WA['conv'][:, i], WA['strat'][:, i]); ce, se, yl_ = WA['conv'][m, i], WA['strat'][m, i], WA['strat'][m, j]
ter = pd.qcut(pd.Series(se).rank(method='first'), 3, labels=False).values
ax = axs[1]
for t, col, nm in [(0, '#9ecae1', 'low early strat'), (1, '#4292c6', 'mid early strat'), (2, '#08306b', 'high early strat')]:
    s = ter == t; edges = np.nanpercentile(ce[s], np.linspace(2, 98, 13)); ctr = 0.5 * (edges[1:] + edges[:-1])
    med = [np.nanmedian(yl_[s][(ce[s] >= edges[k]) & (ce[s] < edges[k + 1])]) for k in range(len(ctr))]
    ax.plot(ctr, med, '-o', color=col, lw=2, label=nm)
ax.axhline(0, color='k', lw=0.8); ax.axvline(0, color='k', lw=0.8); ax.grid(alpha=0.3); ax.legend(fontsize=9)
ax.set_xlabel('early convective log-area anomaly (stage 0.25)'); ax.set_ylabel('late stratiform log-area anomaly (stage 0.65), median')
ax.set_title('Conditional on early stratiform area')
# (c) same for growth
ax = axs[2]; mg = fin(ys, WA['conv'][:, i], WA['strat'][:, i]); ce, se, yg = WA['conv'][mg, i], WA['strat'][mg, i], ys[mg]
ter = pd.qcut(pd.Series(se).rank(method='first'), 3, labels=False).values
for t, col, nm in [(0, '#9ecae1', 'low early strat'), (1, '#4292c6', 'mid early strat'), (2, '#08306b', 'high early strat')]:
    s = ter == t; edges = np.nanpercentile(ce[s], np.linspace(2, 98, 13)); ctr = 0.5 * (edges[1:] + edges[:-1])
    med = [np.nanmedian(yg[s][(ce[s] >= edges[k]) & (ce[s] < edges[k + 1])]) for k in range(len(ctr))]
    ax.plot(ctr, med, '-o', color=col, lw=2, label=nm)
ax.axhline(0, color='k', lw=0.8); ax.axvline(0, color='k', lw=0.8); ax.grid(alpha=0.3); ax.legend(fontsize=9)
ax.set_xlabel('early convective log-area anomaly (stage 0.25)'); ax.set_ylabel('$\\Delta$log$_{10}$ stratiform area anomaly, 0.25$\\to$0.65 (median)')
ax.set_title('Stratiform area growth vs early convection')
fig.tight_layout(); savefig(fig, 'fig_persistence_area_conversion')

# ----------------------------------------------------------------------------- summary
S = [f'# Convective -> stratiform conversion in area space ({SYSTEM}, {YEARS[0]}-{YEARS[-1]})', '',
     f'Component area = fraction x A_km2, log10(area+{AREA_FLOOR:.0f}), anomaly vs MCS-weighted stage composite. Headline pair '
     f'stage {LB_CTR[i]} -> {LB_CTR[j]}. CV = 5-fold over MCSs; CI = cluster bootstrap on the early-conv increment.', '',
     '## T1/T3 — late target from early composition (area vs fraction space)', '',
     '| space | late target | n | own r | r(conv_e) | partial r(conv_e \\| others) | \\| +A | R2 without conv | R2 all | increment [CI] | R2 all +A | increment given A | held-out increment |',
     '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
for _, h in HEAD.iterrows():
    S.append(f'| {h.space} | {h.late_target} | {h.n_mcs:,} | {h.r_own:+.3f} | {h.r_early_conv:+.3f} | {h.partial_r_conv_given_others:+.3f} | {h.partial_r_conv_given_others_and_A:+.3f} | '
             f'{h.r2_without_conv_cv:.3f} | {h.r2_all_cv:.3f} | {h.increment_from_conv:+.3f} [{h.inc_ci_lo:+.3f}, {h.inc_ci_hi:+.3f}] | {h.r2_all_plusA_cv:.3f} | '
             f'{h.increment_from_conv_givenA:+.3f} | {h.increment_from_conv_heldout:+.3f} |')
S += ['', '## T2 — stratiform area growth (dlog10 strat area, early -> late)', '', GROW.T.round(3).to_string(), '',
      '## T4 — log-area anomalies: r(early row -> late col)', '', cross.round(3).to_string(), '',
      'same-bin r at early stage (area):', '', same_e.round(3).to_string(), '', 'same-bin r at early stage (fraction):', '', same_f.round(3).to_string(), '',
      '## T5 — lag sweep (late strat; n-weighted over bin pairs)', '', agg.round(3).to_string(index=False), '',
      '## Reading it', '',
      '- increment = CV R2(all early components) - CV R2(early components except conv) for the late target: the unique predictive content of early convection.',
      '- partial r(conv_e | others) is the same thing as a correlation; compare area vs fraction rows for the same late target.',
      '- T2 partial_r_conv_given_strat > 0 means: at equal early stratiform area, more early convection -> more stratiform area growth (conversion).',
      '- "given A" rows separate conversion from plain size: does early convection still matter once early total area is known?', '',
      '## Log', ''] + [f'    {l}' for l in LOG]
open(f'{FIGDIR}/composition_persistence_areas_summary.md', 'w').write('\n'.join(S))
log(f'done -> {FIGDIR}/composition_persistence_areas_summary.md')
