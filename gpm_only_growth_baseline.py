"""GPM-only baseline for the growth/decay vs composition question.

Runs on the LOCAL parquets (no GLADE caches needed):
  records_df.parquet      — one row per GPM overpass snapshot (Ac_km2 = coverage-corrected
                            convective area, coverage = GPM fraction of the system seen)
  toocan_tend_df.parquet  — every TOOCAN 30-min step with dA/dt

It establishes what the GPM-partially-sampled route can say about
    dA/dt at t   vs   convective area / convective fraction at t
so the whole-system result from growth_composition_analysis.ipynb has something to beat.

Headline diagnostics
  1. overpass census — how many systems even have two overpasses
  2. model ladder — does swath composition add skill over size + life stage
  3. attenuation — does the fitted slope grow with GPM coverage (errors-in-variables signature),
     checked within fixed system-size bins so it is not a size confound
  4. vanishing area — how often a GROWING system is reported with zero convective or stratiform
     area, and whether that rate is set by GPM coverage (uses data/patch_metadata.parquet, which
     holds the DPR-swath truth fractions for the same overpass population)

Outputs: gpm_only_growth_baseline.csv, gpm_only_growth_baseline.png,
         gpm_only_zero_area.png
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SIZE_MIN = 1e4          # km^2, matches the paper's per-timestep size filter
SEED = 0

# ── load ─────────────────────────────────────────────────────────────────────
rec = pd.read_parquet('records_df.parquet').copy()
tt  = pd.read_parquet('toocan_tend_df.parquet')
print(f'overpass records : {len(rec):,}  ({rec.dcs_id.nunique():,} MCS)')
print(f'TOOCAN steps     : {len(tt):,}  ({tt.dcs_id.nunique():,} MCS)')

# ── 1. overpass census ───────────────────────────────────────────────────────
npass = rec.groupby('dcs_id').size()
census = dict(n_mcs=int(len(npass)),
              mcs_1_overpass=int((npass == 1).sum()),
              mcs_ge2_overpass=int((npass >= 2).sum()),
              frac_ge2=float((npass >= 2).mean()))
print(f'\noverpass census: {census["mcs_1_overpass"]:,} MCS with exactly one overpass, '
      f'{census["mcs_ge2_overpass"]:,} with two or more ({100*census["frac_ge2"]:.1f}%)')

# ── assemble paired (composition at t, dA/dt over t -> t+1) ──────────────────
rec['dt_round'] = rec['datetime'].dt.round('30min')
m = tt.merge(rec[['dcs_id', 'dt_round', 'Ac_km2', 'coverage']], on=['dcs_id', 'dt_round'], how='inner')
m = m[np.isfinite(m.dA_dt) & np.isfinite(m.Ac_km2) & (m.A_km2 >= SIZE_MIN)].reset_index(drop=True)
m['f_conv'] = (m.Ac_km2 / m.A_km2).clip(0, 1)
m['g']      = m.dA_dt / m.A_km2 * 3600.0        # specific growth rate [1/h]
m['dAdt_h'] = m.dA_dt * 3600.0                  # [km2/h]
m['logA']   = np.log10(m.A_km2)
print(f'paired snapshots (A >= {SIZE_MIN:.0f} km2): {len(m):,}  ({m.dcs_id.nunique():,} MCS)')

# ── 2. model ladder, grouped 5-fold CV by MCS ────────────────────────────────
def grouped_cv_r2(df, cols, ycol, k=5, seed=SEED):
    X = df[cols].values.astype(float); y = df[ycol].values.astype(float)
    ug = np.unique(df.dcs_id.values)
    rng = np.random.default_rng(seed)
    fold = df.dcs_id.map(dict(zip(ug, rng.integers(0, k, len(ug))))).values
    yp = np.full(len(y), np.nan)
    for i in range(k):
        tr, te = fold != i, fold == i
        A = np.column_stack([np.ones(tr.sum()), X[tr]])
        b, *_ = np.linalg.lstsq(A, y[tr], rcond=None)
        yp[te] = np.column_stack([np.ones(te.sum()), X[te]]) @ b
    ok = np.isfinite(y) & np.isfinite(yp)
    return 1 - ((y[ok]-yp[ok])**2).sum() / ((y[ok]-y[ok].mean())**2).sum()

BASE = ['logA', 'A_km2', 'life_stage']
ladder = []
for ycol, lbl in [('dAdt_h', 'dA/dt [km2/h]'), ('g', 'specific g = dA/dt/A [1/h]')]:
    r0 = grouped_cv_r2(m, BASE, ycol)
    r1 = grouped_cv_r2(m, BASE + ['Ac_km2'], ycol)
    r2 = grouped_cv_r2(m, BASE + ['f_conv'], ycol)
    r3 = grouped_cv_r2(m, BASE + ['Ac_km2', 'f_conv'], ycol)
    ladder.append(dict(target=lbl, N=len(m), R2_size_stage=r0, R2_plus_conv_area=r1,
                       R2_plus_conv_frac=r2, R2_plus_both=r3,
                       dR2_area=r1-r0, dR2_frac=r2-r0, dR2_both=r3-r0))
    print(f'\n{lbl}: CV R2 {r0:.3f} (size+stage) -> {r1:.3f} (+conv area) '
          f'-> {r2:.3f} (+conv fraction) -> {r3:.3f} (+both)   [dR2_both={r3-r0:+.3f}]')

# ── 3. attenuation: slope vs coverage, overall and within size bins ──────────
def partial_slope(df, xcol='f_conv', ycol='g', ctrl=('logA', 'life_stage')):
    C = np.column_stack([np.ones(len(df))] + [df[c].values.astype(float) for c in ctrl])
    def resid(v):
        b, *_ = np.linalg.lstsq(C, v, rcond=None); return v - C @ b
    rx, ry = resid(df[xcol].values.astype(float)), resid(df[ycol].values.astype(float))
    return (rx @ ry) / (rx @ rx), float(np.corrcoef(rx, ry)[0, 1])

cov_edges = [0, .3, .4, .5, .6, .7, .8, 1.01]
rows = []
print('\nslope of specific growth on convective fraction, by GPM coverage:')
for lo, hi in zip(cov_edges[:-1], cov_edges[1:]):
    s = m[(m.coverage >= lo) & (m.coverage < hi)]
    if len(s) < 300: continue
    sl, r = partial_slope(s)
    rows.append(dict(cov_lo=lo, cov_hi=hi, cov_mean=s.coverage.mean(), N=len(s),
                     slope=sl, partial_r=r, median_A_km2=s.A_km2.median(),
                     var_f_conv=s.f_conv.var()))
    print(f'  coverage {lo:.1f}-{hi:.1f}  <cov>={s.coverage.mean():.2f}  N={len(s):6,}  '
          f'slope={sl:+.4f} /h  partial r={r:+.3f}  median A={s.A_km2.median():8.0f} km2')
att = pd.DataFrame(rows)
b, a = np.polyfit(att.cov_mean, att.slope, 1)
print(f'\n  linear extrapolation to full coverage: slope(cov=1) = {a+b:+.4f} /h')
print(f'  at the median coverage {m.coverage.median():.2f} the slope is '
      f'{np.polyval([b,a], m.coverage.median())/(a+b):.2f} of that value')

# within size quartiles (rules out a system-size confound)
print('\nsame within fixed size quartiles [slope (partial r)]:')
qs = m.A_km2.quantile([0, .25, .5, .75, 1.0]).values
size_rows = []
for i in range(4):
    sz = m[(m.A_km2 >= qs[i]) & (m.A_km2 < qs[i+1] if i < 3 else m.A_km2 <= qs[i+1])]
    cells = []
    for lo, hi in [(0, .45), (.45, .6), (.6, .7), (.7, 1.01)]:
        s = sz[(sz.coverage >= lo) & (sz.coverage < hi)]
        if len(s) < 300: cells.append(np.nan); continue
        sl, r = partial_slope(s); cells.append(sl)
        size_rows.append(dict(A_lo=qs[i], A_hi=qs[i+1], cov_lo=lo, cov_hi=hi,
                              N=len(s), slope=sl, partial_r=r))
    txt = ' | '.join('   --  ' if not np.isfinite(c) else f'{c:+.4f}' for c in cells)
    print(f'  A {qs[i]:8.0f}-{qs[i+1]:9.0f} km2  N={len(sz):6,} | {txt}')
print('  columns = coverage <0.45 | 0.45-0.6 | 0.6-0.7 | >0.7')

# ── 4. vanishing convective / stratiform area during growth ──────────────────
# records_df carries a coverage-corrected Ac only; the raw DPR fractions (which can be exactly
# zero) live in the patch metadata for the same overpass population.
pm = pd.read_parquet('data/patch_metadata.parquet').copy()
pm['datetime'] = (pd.to_datetime(pm.date.astype(str), format='%Y%m%d')
                  + pd.to_timedelta(pm.utc_hour_flag, unit='h'))
pm['dt_round'] = pm.datetime.dt.round('30min')
z = tt.merge(pm[['dcs_id', 'dt_round', 'conv_frac', 'strat_frac', 'obs_frac']],
             on=['dcs_id', 'dt_round'], how='inner')
z = z[np.isfinite(z.dA_dt) & (z.A_km2 >= SIZE_MIN)].copy()
z['Ac'] = z.conv_frac * z.A_km2
z['As'] = z.strat_frac * z.A_km2
print(f'\nDPR-swath truth paired with dA/dt: {len(z):,} snapshots')

zero_rows = []
grow_q = z[z.dA_dt > 0].dA_dt.quantile(.75)
for lbl, s in [('growing', z[z.dA_dt > 0]), ('decaying', z[z.dA_dt < 0]),
               ('strong growth', z[z.dA_dt >= grow_q]), ('all', z)]:
    r = dict(segments=lbl, N=len(s),
             conv_zero_pct=100*np.mean(s.conv_frac <= 0),
             strat_zero_pct=100*np.mean(s.strat_frac <= 0),
             either_zero_pct=100*np.mean((s.conv_frac <= 0) | (s.strat_frac <= 0)),
             conv_lt25km2_pct=100*np.mean(s.Ac < 25),
             conv_lt1pctA_pct=100*np.mean(s.Ac < 0.01*s.A_km2))
    zero_rows.append(r)
    print(f'  {lbl:14s} N={len(s):7,}  conv==0 {r["conv_zero_pct"]:5.2f}%  '
          f'strat==0 {r["strat_zero_pct"]:5.2f}%  conv<1% of A {r["conv_lt1pctA_pct"]:5.2f}%')

print('\nzero-area rate among GROWING segments, by GPM coverage:')
zcov_rows = []
g = z[z.dA_dt > 0]
for lo, hi in [(0, .2), (.2, .3), (.3, .45), (.45, .6), (.6, .75), (.75, 1.01)]:
    s = g[(g.obs_frac >= lo) & (g.obs_frac < hi)]
    if len(s) < 200: continue
    zcov_rows.append(dict(cov_lo=lo, cov_hi=hi, cov_mean=s.obs_frac.mean(), N=len(s),
                          conv_zero_pct=100*np.mean(s.conv_frac <= 0),
                          strat_zero_pct=100*np.mean(s.strat_frac <= 0),
                          conv_lt1pctA_pct=100*np.mean(s.Ac < 0.01*s.A_km2)))
    print(f'  cov {lo:.2f}-{hi:.2f}  N={len(s):6,}  conv==0 {100*np.mean(s.conv_frac<=0):5.2f}%  '
          f'strat==0 {100*np.mean(s.strat_frac<=0):5.2f}%  conv<1% of A '
          f'{100*np.mean(s.Ac<0.01*s.A_km2):5.2f}%')
zcov = pd.DataFrame(zcov_rows)

fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5))
ax = axes2[0]
zr = pd.DataFrame(zero_rows).set_index('segments')
x = np.arange(len(zr)); w = 0.27
ax.bar(x-w, zr.conv_zero_pct, w, color='#d62728', label='convective area exactly 0')
ax.bar(x,   zr.strat_zero_pct, w, color='#1f77b4', label='stratiform area exactly 0')
ax.bar(x+w, zr.conv_lt1pctA_pct, w, color='#d62728', alpha=0.45,
       label='convective area $<1\\%$ of $A$')
ax.set_xticks(x); ax.set_xticklabels(zr.index, fontsize=11)
ax.set_ylabel('% of overpass snapshots', fontsize=13)
ax.set_title('Vanishing area in the DPR swath', fontsize=14)
ax.grid(alpha=0.3); ax.legend(fontsize=10)

ax = axes2[1]
if len(zcov):
    ax.plot(zcov.cov_mean, zcov.conv_zero_pct, '-o', color='#d62728',
            label='convective exactly 0')
    ax.plot(zcov.cov_mean, zcov.strat_zero_pct, '-o', color='#1f77b4',
            label='stratiform exactly 0')
    ax.plot(zcov.cov_mean, zcov.conv_lt1pctA_pct, '--s', color='#d62728', alpha=0.6,
            label='convective $<1\\%$ of $A$')
    ax.legend(fontsize=10)
ax.set_xlabel('GPM coverage of the system', fontsize=13)
ax.set_ylabel('% of growing snapshots', fontsize=13)
ax.set_title('Growing systems: zeros come from poor coverage', fontsize=14)
ax.grid(alpha=0.3)
fig2.tight_layout()
fig2.savefig('gpm_only_zero_area.png', dpi=200, bbox_inches='tight')

# ── save ─────────────────────────────────────────────────────────────────────
pd.concat([
    pd.DataFrame(zero_rows).assign(block='zero_area_rates'),
    zcov.assign(block='zero_area_vs_coverage'),
    pd.DataFrame(ladder).assign(block='model_ladder'),
    att.assign(block='coverage_attenuation'),
    pd.DataFrame(size_rows).assign(block='coverage_attenuation_by_size'),
    pd.DataFrame([census]).assign(block='overpass_census'),
], ignore_index=True).to_csv('gpm_only_growth_baseline.csv', index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
ax.plot(att.cov_mean, att.slope, '-o', color='#b8860b')
xs = np.linspace(0, 1, 50); ax.plot(xs, a + b*xs, ':', color='#b8860b', lw=1.2)
ax.scatter([1], [a+b], marker='*', s=180, color='k', zorder=5,
           label=f'extrapolated to full coverage: {a+b:+.2f} /h')
ax.set_xlabel('GPM coverage of the system', fontsize=13)
ax.set_ylabel('slope of $\\dot A/A$ on $f_c$  [h$^{-1}$]', fontsize=13)
ax.set_title('Partial sampling attenuates the relationship', fontsize=14)
ax.grid(alpha=0.3); ax.legend(fontsize=10)

ax = axes[1]
for i in range(4):
    sub = pd.DataFrame(size_rows)
    sub = sub[(sub.A_lo == qs[i])]
    if not len(sub): continue
    ax.plot(0.5*(sub.cov_lo+sub.cov_hi), sub.slope, '-o',
            label=f'A {qs[i]/1e3:.0f}-{qs[i+1]/1e3:.0f}$\\times10^3$ km$^2$')
ax.set_xlabel('GPM coverage of the system', fontsize=13)
ax.set_ylabel('slope of $\\dot A/A$ on $f_c$  [h$^{-1}$]', fontsize=13)
ax.set_title('Not a system-size confound', fontsize=14)
ax.grid(alpha=0.3); ax.legend(fontsize=9, title='size quartile', title_fontsize=9)
fig.tight_layout()
fig.savefig('gpm_only_growth_baseline.png', dpi=200, bbox_inches='tight')
print('\nwrote gpm_only_growth_baseline.csv and gpm_only_growth_baseline.png')
