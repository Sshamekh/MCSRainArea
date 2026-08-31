"""
make_chunk_schematic.py
=======================
Generates the chunk-inference schematic (paper Fig. 2 / AIES Fig. 2) with
matplotlib, using the REAL chunk-slicing logic on a synthetic system so the
figure is accurate and reproducible.

  (a) Observed piece  — real swath as a 3-valued mask (+1 in-system, -1 out, 0 unobs)
  (b) Borrowed swath  — a different real-swath shape over the same system
  (c) Chunk inference — observed piece + un-observed remainder sliced into
                        contiguous, swath-parallel chunks along the swath axis

Output: paper_figs/fig2_chunk_schematic.{pdf,png}
"""
import os
import numpy as np
from scipy import ndimage as ndi
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch

FIGDIR = 'paper_figs'
os.makedirs(FIGDIR, exist_ok=True)

C_SYS   = '#dcdcdc'   # system (unobserved)
C_POS   = '#2f6fb0'   # +1 observed in system
C_NEG   = '#d1495b'   # -1 observed outside system
C_CHUNK = ['#f4a259', '#e76f51', '#c9468a', '#8a5fbf']   # inferred chunks
C_EDGE  = '0.35'


# ── geometry ──────────────────────────────────────────────────────────────────
def make_blob(rng, n=5, rmax=30):
    Y, X = np.mgrid[0:128, 0:128]; m = np.zeros((128, 128), bool)
    cy, cx = 64, 62
    for _ in range(n):
        oy, ox = rng.integers(-16, 16), rng.integers(-16, 16); r = rng.integers(17, rmax)
        m |= (Y-(cy+oy))**2 + (X-(cx+ox))**2 < r**2
    m = ndi.binary_fill_holes(m)
    return ndi.binary_closing(m, ndi.generate_binary_structure(2, 2), iterations=2)


def make_swath(angle, offset, width=26):
    Y, X = np.mgrid[0:128, 0:128]; th = np.deg2rad(angle)
    d = (X-64)*np.cos(th) + (Y-64)*np.sin(th) - offset
    return np.abs(d) < width/2


def swath_orientation(b):
    ys, xs = np.nonzero(b)
    pts = np.stack([ys-ys.mean(), xs-xs.mean()], 1).astype(float)
    cov = (pts.T @ pts) / len(pts)
    ev, evec = np.linalg.eigh(cov)
    return evec[:, int(np.argmin(ev))]            # cross-track unit vector


def chunk_remainder(cand, sysm, max_chunks=4, close_iters=2, min_px=15):
    st = ndi.generate_binary_structure(2, 2)
    solid = ndi.binary_closing(cand, structure=st, iterations=close_iters) | cand
    covered, remainder = sysm & solid, sysm & ~(sysm & solid)
    v = swath_orientation(cand); chunks = []
    if remainder.any():
        cov_area = max(int(covered.sum()), 1)
        lbl, ncc = ndi.label(remainder, structure=st)
        for ci in range(1, ncc+1):
            cys, cxs = np.nonzero(lbl == ci); carea = len(cys)
            if carea < min_px: continue
            nsub = int(np.clip(round(carea/cov_area), 1, max_chunks))
            if nsub == 1:
                ch = np.zeros_like(sysm); ch[cys, cxs] = True; chunks.append(ch); continue
            proj = cys*v[0] + cxs*v[1]; order = np.argsort(proj, kind='stable')
            edges = np.linspace(0, carea, nsub+1).astype(int)
            for k in range(nsub):
                sel = order[edges[k]:edges[k+1]]
                if len(sel) < min_px: continue
                ch = np.zeros_like(sysm); ch[cys[sel], cxs[sel]] = True; chunks.append(ch)
        if len(chunks) > max_chunks:
            chunks.sort(key=lambda c: c.sum(), reverse=True); chunks = chunks[:max_chunks]
    return covered, chunks, v


# ── drawing ─────────────────────────────────────────────────────────────────
def base_img(sysm):
    img = np.ones((128, 128, 4))
    img[sysm] = to_rgba(C_SYS)
    return img


def style(ax, sysm, title):
    ax.contour(sysm.astype(float), levels=[0.5], colors=C_EDGE, linewidths=1.6)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal')
    ax.set_title(title, fontsize=12)


def main():
    rng = np.random.default_rng(5)
    sysm   = make_blob(rng)
    swath  = make_swath(-32, -18)          # real overpass (panel a + c)
    borrow = make_swath(58, 10)            # borrowed swath (panel b)

    fig, ax = plt.subplots(1, 3, figsize=(15, 5.2))

    # (a) observed piece — 3-valued mask
    img = base_img(sysm)
    img[swath & ~sysm] = to_rgba(C_NEG)
    img[swath & sysm]  = to_rgba(C_POS)
    ax[0].imshow(img, origin='lower', interpolation='nearest')
    style(ax[0], sysm, '(a) Observed piece — real swath')

    # (b) borrowed swath
    img = base_img(sysm)
    img[borrow & ~sysm] = to_rgba(C_NEG)
    img[borrow & sysm]  = to_rgba(C_POS)
    ax[1].imshow(img, origin='lower', interpolation='nearest')
    style(ax[1], sysm, '(b) Borrowed swath (no overpass)')

    # (c) chunk inference
    covered, chunks, v = chunk_remainder(swath, sysm)
    img = base_img(sysm)
    img[covered] = to_rgba(C_POS)
    for k, ch in enumerate(chunks):
        img[ch] = to_rgba(C_CHUNK[k % len(C_CHUNK)])
    ax[2].imshow(img, origin='lower', interpolation='nearest')
    style(ax[2], sysm, '(c) Chunk inference')
    cy, cx = np.array(np.nonzero(sysm)).mean(axis=1)
    ax[2].annotate('', xy=(cx+26*v[1], cy+26*v[0]), xytext=(cx-26*v[1], cy-26*v[0]),
                   arrowprops=dict(arrowstyle='<->', color='k', lw=1.6))
    ax[2].text(cx+30*v[1], cy+30*v[0], 'slice ∥ swath', fontsize=8,
               ha='center', va='center')

    legend = [Patch(facecolor=C_POS, label='+1  observed, in system'),
              Patch(facecolor=C_NEG, label='−1  observed, outside'),
              Patch(facecolor=C_SYS, edgecolor=C_EDGE, label=' 0  system, unobserved'),
              Patch(facecolor=C_CHUNK[1], label='inferred chunks')]
    fig.legend(handles=legend, loc='lower center', ncol=4, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    for ext in ('pdf', 'png'):
        plt.savefig(os.path.join(FIGDIR, f'fig2_chunk_schematic.{ext}'),
                    bbox_inches='tight', dpi=200)
    print('saved', os.path.join(FIGDIR, 'fig2_chunk_schematic.{pdf,png}'))


if __name__ == '__main__':
    main()
