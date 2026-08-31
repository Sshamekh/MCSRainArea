"""
make_arch_schematic.py
======================
Programmatic pipeline / architecture schematic (paper Fig. 1 / AIES Fig. 1):
7-channel input -> CNN encoder -> scalar fusion -> conv/strat/norain fractions.

Output: paper_figs/fig1_architecture.{pdf,png}
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

FIGDIR = 'paper_figs'
os.makedirs(FIGDIR, exist_ok=True)

C_TB   = '#9fb8d4'
C_PR   = '#a8d0a8'
C_MASK = '#e4b7c0'
C_CNN  = '#6a8cae'
C_SC   = '#d9c27a'
C_FC   = '#bdbdbd'
C_OUT  = ['#2f6fb0', '#f4a259', '#cccccc']   # conv / strat / no-rain


def rbox(ax, x, y, w, h, fc, ec='0.3', lw=1.2, r=0.02):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}',
                                fc=fc, ec=ec, lw=lw))


def arrow(ax, x1, y1, x2, y2, lw=1.4, color='0.3'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=14, lw=lw, color=color))


def main():
    fig, ax = plt.subplots(figsize=(15, 5))
    ax.set_xlim(0, 16); ax.set_ylim(0, 6); ax.axis('off')

    # ── Stage 1: inputs ──────────────────────────────────────────────────────
    def stack(x, y0, n, fc, label):
        for k in range(n):
            rbox(ax, x + 0.10*k, y0 + 0.10*k, 0.7, 0.7, fc)
        ax.text(x + 0.35 + 0.05*n, y0 - 0.28, label, ha='center', va='top', fontsize=8)
    stack(0.4, 4.4, 3, C_TB,   'Tb  (t−1,t,t+1)')
    stack(0.4, 2.9, 3, C_PR,   'Precip (t−1,t,t+1)')
    rbox(ax, 0.4, 1.5, 0.7, 0.7, C_MASK)
    ax.text(0.75, 1.22, '3-valued\nmask', ha='center', va='top', fontsize=8)
    ax.text(1.0, 5.65, 'Inputs', ha='center', fontsize=10, fontweight='bold')

    # concat -> 7-channel tensor
    rbox(ax, 2.5, 2.6, 0.9, 2.0, '#eef2f7')
    ax.text(2.95, 3.6, '7×128\n×128', ha='center', va='center', fontsize=8)
    for yy in (4.7, 3.25, 1.85):
        arrow(ax, 1.7, yy, 2.5, 3.6)

    # ── Stage 2: CNN encoder ─────────────────────────────────────────────────
    ax.text(6.0, 5.65, 'Convolutional encoder', ha='center', fontsize=10, fontweight='bold')
    chans = [32, 64, 128, 256]; spatial = ['128', '64', '32', '16']
    x = 4.0
    for ch, sp in zip(chans, spatial):
        h = 0.6 + 0.55*chans.index(ch)
        rbox(ax, x, 3.6 - h/2, 0.85, h, C_CNN)
        ax.text(x + 0.42, 3.6, str(ch), ha='center', va='center', fontsize=8.5,
                color='white', fontweight='bold')
        ax.text(x + 0.42, 3.6 - h/2 - 0.22, sp, ha='center', va='top', fontsize=7, color='0.4')
        x += 1.25
    arrow(ax, 3.45, 3.6, 4.0, 3.6)
    for xi in (4.85, 6.10, 7.35):
        arrow(ax, xi, 3.6, xi + 0.40, 3.6)

    # GAP -> feature vector
    rbox(ax, 8.85, 3.25, 0.8, 0.7, '#eef2f7')
    ax.text(9.25, 3.6, 'GAP\n→256', ha='center', va='center', fontsize=8)
    arrow(ax, 8.55, 3.6, 8.85, 3.6)

    # ── Stage 3: scalar covariates ───────────────────────────────────────────
    rbox(ax, 8.85, 1.2, 0.8, 1.1, C_SC)
    ax.text(9.25, 1.75, '18\ncovariates', ha='center', va='center', fontsize=7.5)
    ax.text(9.25, 0.85, 'life stage, size,\ntime, lat/lon, Tb stats', ha='center', va='top', fontsize=6.5, color='0.4')

    # concat node
    ax.text(10.5, 2.95, '⊕', ha='center', va='center', fontsize=18)
    ax.text(10.5, 2.45, 'concat', ha='center', va='top', fontsize=7, color='0.4')
    arrow(ax, 9.65, 3.6, 10.35, 3.0)
    arrow(ax, 9.65, 1.9, 10.35, 2.7)

    # ── Stage 4: dense -> output ─────────────────────────────────────────────
    rbox(ax, 11.2, 2.6, 0.9, 0.8, C_FC)
    ax.text(11.65, 3.0, 'dense', ha='center', va='center', fontsize=8)
    arrow(ax, 10.75, 2.85, 11.2, 3.0)

    # output stacked bar (conv/strat/norain)
    arrow(ax, 12.1, 3.0, 12.7, 3.0)
    segs = [('Conv', 0.6, C_OUT[0]), ('Strat', 1.1, C_OUT[1]), ('No-rain', 1.6, C_OUT[2])]
    y0 = 2.0
    for name, h, c in segs:
        rbox(ax, 12.9, y0, 0.9, h, c, r=0.0)
        ax.text(14.0, y0 + h/2, name, ha='left', va='center', fontsize=8)
        y0 += h
    ax.text(13.35, 5.0, 'Rain-type\nfractions', ha='center', fontsize=10, fontweight='bold')
    ax.text(13.35, 1.75, 'no-rain = 1 − conv − strat', ha='center', va='top', fontsize=6.5, color='0.4')

    plt.tight_layout()
    for ext in ('pdf', 'png'):
        plt.savefig(os.path.join(FIGDIR, f'fig1_architecture.{ext}'), bbox_inches='tight', dpi=200)
    print('saved', os.path.join(FIGDIR, 'fig1_architecture.{pdf,png}'))


if __name__ == '__main__':
    main()
