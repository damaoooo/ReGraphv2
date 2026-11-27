"""Two simpler views of the normalized-IR edit distance (normkd_edit) per re-optimization level.
A  quantile bands: per level, same-function (blue) and different-function (orange) pairs as p5-p95 line, p25-p75 bar,
   median dot; the space between the two bands is how well the level separates them.
B  mirror histograms for O0 / O3 / Oc: same-function pairs up, different-function pairs down.
Writes docs/figs_irdist_2026-11-23/{bands,mirror}_<ds>.{pdf,png}.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path('/artifact/rell/workspace/docs/figs_irdist_2026-11-23')
LEVELS = ['O0', 'O1', 'O2', 'O3', 'Os', 'Oz', 'Oc']
TASKS = ['XA', 'XO', 'XC', 'XM']
SAME, DIFF = '#2a78d6', '#eb6834'
INK, INK2, MUTED, GRID, AXIS, SURF, HL = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb', '#eef4fc'
TASKDEF = {'XA': 'XA: ISA family differs', 'XO': 'XO: optimization level differs', 'XC': 'XC: compiler differs',
           'XM': 'XM: any other build'}
mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2,
                     'xtick.color': MUTED, 'ytick.color': INK2, 'axes.titlecolor': INK, 'figure.facecolor': SURF,
                     'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'axes.linewidth': 0.6})


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def bands(ds, z):
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.2), sharex=True, sharey=True)
    for ax, t in zip(axes, TASKS):
        for r, L in enumerate(LEVELS[::-1]):
            if L == 'Oc':
                ax.axhspan(r - 0.45, r + 0.45, color=HL, lw=0, zorder=0)
            for off, kind, c in ((0.14, t, SAME), (-0.14, 'NEG', DIFF)):
                q5, q25, q50, q75, q95 = np.quantile(z[f'{L}_{kind}'], [0.05, 0.25, 0.5, 0.75, 0.95])
                y = r + off
                ax.plot([q5, q95], [y, y], color=c, lw=1.2, solid_capstyle='butt', zorder=2)
                ax.plot([q25, q75], [y, y], color=c, lw=6.5, solid_capstyle='butt', alpha=0.85, zorder=3)
                ax.plot([q50], [y], 'o', ms=6, mfc=SURF, mec=c, mew=1.6, zorder=4)
            p0 = float((z[f'{L}_{t}'] == 0).mean())
            ax.text(1.02, r + 0.14, f'{p0 * 100:.0f}%', va='center', ha='left', fontsize=7, color=INK2, clip_on=False)
        ax.set_yticks(range(len(LEVELS)))
        ax.set_yticklabels(LEVELS[::-1])
        for lab in ax.get_yticklabels():
            if lab.get_text() == 'Oc':
                lab.set_fontweight('bold'); lab.set_color(INK)
        ax.tick_params(axis='y', length=0)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, len(LEVELS) - 0.4)
        ax.set_title(TASKDEF[t], fontsize=9, loc='left')
        ax.set_xlabel('normalized IR edit distance')
        ax.grid(axis='x', color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s in ('top', 'right', 'left'):
            ax.spines[s].set_visible(False)
        ax.text(1.02, len(LEVELS) - 0.45, '=0', fontsize=7, color=INK2, ha='left', clip_on=False)
    h = [mpl.lines.Line2D([], [], color=SAME, lw=6, label='same function, different build (task)'),
         mpl.lines.Line2D([], [], color=DIFF, lw=6, label='different functions')]
    fig.subplots_adjust(top=0.8, bottom=0.2, wspace=0.18)
    fig.legend(handles=h, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.93))
    fig.suptitle(f'{ds}: how far apart same-function and different-function pairs are, per re-optimization level',
                 x=0.06, ha='left', y=1.0, fontsize=10.5, color=INK)
    fig.text(0.06, 0.02, 'Each band: thin line = 5th-95th percentile, thick bar = 25th-75th percentile, dot = median of the '
             'pair distances (0 = identical normalized IR). The space between the blue and the orange band is how well a '
             'level separates the two; "=0" = share of same-function pairs with identical IR.', fontsize=7, color=INK2,
             wrap=True)
    save(fig, f'bands_{ds}')


def mirror(ds, z):
    lv = ['O0', 'O3', 'Oc']
    bins = np.linspace(0, 1, 41)
    mids = (bins[:-1] + bins[1:]) / 2
    fig, axes = plt.subplots(3, 4, figsize=(12, 6.6), sharex=True, sharey=True)
    for j, t in enumerate(TASKS):
        for i, L in enumerate(lv):
            ax = axes[i, j]
            if L == 'Oc':
                ax.set_facecolor(HL)
            s, d = z[f'{L}_{t}'], z[f'{L}_NEG']
            hs = np.histogram(s, bins=bins)[0] / len(s) * 100
            hd = np.histogram(d, bins=bins)[0] / len(d) * 100
            ax.bar(mids, hs, width=bins[1] - bins[0], color=SAME, alpha=0.85, lw=0)
            ax.bar(mids, -hd, width=bins[1] - bins[0], color=DIFF, alpha=0.85, lw=0)
            ax.axhline(0, color=INK2, lw=0.7)
            for v, c, sgn in ((np.median(s), SAME, 1), (np.median(d), DIFF, -1)):
                ax.plot([v, v], [0, sgn * 9], color=INK, lw=1.2)
                ax.text(v, sgn * 10, f'{v:.2f}', ha='center', va='bottom' if sgn > 0 else 'top', fontsize=7, color=INK)
            ax.set_ylim(-22, 22)
            ax.set_xlim(0, 1)
            ax.set_yticks([-20, -10, 0, 10, 20])
            ax.set_yticklabels(['20%', '10%', '0', '10%', '20%'])
            ax.grid(axis='x', color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            if i == 0:
                ax.set_title(TASKDEF[t], fontsize=9, loc='left')
            if j == 0:
                ax.set_ylabel(L, rotation=0, ha='right', va='center', fontsize=10, color=INK,
                              fontweight='bold' if L == 'Oc' else 'normal')
            if i == 2:
                ax.set_xlabel('normalized IR edit distance')
            p0 = float((s == 0).mean())
            if hs[0] > 22:  # the first bin holds the identical pairs; clipped, value printed
                ax.text(mids[0] + 0.02, 21, f'{hs[0]:.0f}% ↑', fontsize=7, color=SAME, va='top')
    h = [mpl.patches.Patch(color=SAME, label='up: same function, different build (task)'),
         mpl.patches.Patch(color=DIFF, label='down: different functions')]
    fig.subplots_adjust(top=0.86, bottom=0.12, hspace=0.18, wspace=0.12)
    fig.legend(handles=h, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.95))
    fig.suptitle(f'{ds}: distance distributions at O0, O3 and Oc (same function up, different functions down)',
                 x=0.06, ha='left', y=1.0, fontsize=10.5, color=INK)
    fig.text(0.06, 0.03, 'Bars: share of pairs per distance bin (40 bins of 0.025). Black ticks and numbers: medians. The '
             'first bin holds the pairs with identical IR; when it exceeds the axis it is clipped and its value printed.',
             fontsize=7, color=INK2, wrap=True)
    save(fig, f'mirror_{ds}')


for ds in ('coreutils', 'Dataset-1'):
    z = np.load(HERE / f'irdist_{ds}.npz')
    bands(ds, z)
    mirror(ds, z)
    print('done', ds)
