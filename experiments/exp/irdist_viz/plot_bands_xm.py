"""Quantile bands of the normalized IR edit distance (normkd_edit), XM only, Dataset-1 and coreutils side by side.
Per re-optimization level: same-function XM pairs (blue) and different-function pairs (orange) as p5-p95 line,
p25-p75 bar and median dot; the =0 share of the same-function pairs is printed at the right.
Writes docs/figs_irdist_2026-11-23/bands_XM.{pdf,png}.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path('/artifact/rell/workspace/docs/figs_irdist_2026-11-23')
LEVELS = ['O0', 'O1', 'O2', 'O3', 'Os', 'Oz', 'Oc']
SAME, DIFF = '#2a78d6', '#eb6834'
INK, INK2, MUTED, GRID, AXIS, SURF, HL = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb', '#eef4fc'
mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2,
                     'xtick.color': MUTED, 'ytick.color': INK2, 'axes.titlecolor': INK, 'figure.facecolor': SURF,
                     'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'axes.linewidth': 0.6})

fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), sharey=True)
for ax, ds in zip(axes, ('Dataset-1', 'coreutils')):
    z = np.load(HERE / f'irdist_{ds}.npz')
    for r, L in enumerate(LEVELS[::-1]):
        if L == 'Oc':
            ax.axhspan(r - 0.45, r + 0.45, color=HL, lw=0, zorder=0)
        for off, kind, c in ((0.15, 'XM', SAME), (-0.15, 'NEG', DIFF)):
            q5, q25, q50, q75, q95 = np.quantile(z[f'{L}_{kind}'], [0.05, 0.25, 0.5, 0.75, 0.95])
            y = r + off
            ax.plot([q5, q95], [y, y], color=c, lw=1.3, solid_capstyle='butt', zorder=2)
            ax.plot([q25, q75], [y, y], color=c, lw=7.5, solid_capstyle='butt', alpha=0.85, zorder=3)
            ax.plot([q50], [y], 'o', ms=6.5, mfc=SURF, mec=c, mew=1.7, zorder=4)
        p0 = float((z[f'{L}_XM'] == 0).mean())
        ax.text(1.02, r + 0.15, f'{p0 * 100:.0f}%', va='center', ha='left', fontsize=7.5, color=INK2, clip_on=False)
    ax.text(1.02, len(LEVELS) - 0.45, '=0', fontsize=7.5, color=INK2, ha='left', clip_on=False)
    ax.set_yticks(range(len(LEVELS)))
    ax.set_yticklabels(LEVELS[::-1])
    for lab in ax.get_yticklabels():
        if lab.get_text() == 'Oc':
            lab.set_fontweight('bold'); lab.set_color(INK)
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(LEVELS) - 0.4)
    ax.set_title(ds, fontsize=10, loc='left')
    ax.set_xlabel('normalized IR edit distance')
    ax.grid(axis='x', color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
h = [mpl.lines.Line2D([], [], color=SAME, lw=7, label='same function, any other build (XM)'),
     mpl.lines.Line2D([], [], color=DIFF, lw=7, label='different functions')]
fig.subplots_adjust(top=0.78, bottom=0.22, wspace=0.16)
fig.legend(handles=h, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.92))
fig.suptitle('Same-function vs different-function IR distance per re-optimization level (XM)', x=0.06, ha='left', y=1.0,
             fontsize=10.5, color=INK)
fig.text(0.06, 0.02, 'Thin line = 5th-95th percentile, thick bar = 25th-75th percentile, dot = median of the pair distances '
         '(normalized token edit distance, 0 = identical IR); 1,000,000 pairs per level and kind. "=0": share of same-'
         'function pairs with identical IR. The gap between the blue and the orange band shows how well a level separates '
         'the two.', fontsize=7, color=INK2, wrap=True)
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'bands_XM.{ext}', dpi=200, bbox_inches='tight')
print('done')
