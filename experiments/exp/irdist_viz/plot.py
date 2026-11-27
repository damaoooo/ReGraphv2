"""Distribution figures of the normalized-IR edit distance (normkd_edit) per re-optimization level.
Same-function pairs per task (XA, XO, XC, XM) vs different-function pairs (NEG), 7 levels, both datasets.
Exact-zero distances (byte-identical normalized IR) are a point mass: ridgeline and violin draw the >0 part scaled by its
share of all pairs and print the =0 share; the ECDF shows it as the jump at 0.
Writes docs/figs_irdist_2026-11-23/{ridgeline,violin,ecdf}_<ds>.{pdf,png}.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path('/artifact/rell/workspace/docs/figs_irdist_2026-11-23')
OUT.mkdir(parents=True, exist_ok=True)
LEVELS = ['O0', 'O1', 'O2', 'O3', 'Os', 'Oz', 'Oc']
TASKS = ['XA', 'XO', 'XC', 'XM']
SAME, DIFF = '#2a78d6', '#eb6834'          # categorical slots 1, 2 (validated)
INK, INK2, MUTED, GRID, AXIS, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
TASKDEF = {'XA': 'XA: ISA family differs', 'XO': 'XO: optimization level differs', 'XC': 'XC: compiler differs',
           'XM': 'XM: any other build'}
mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.titlecolor': INK, 'figure.facecolor': SURF,
                     'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'axes.linewidth': 0.6})
BINS = np.linspace(0, 1, 51)


def hist_pos(x):
    """density of the >0 part on (0,1], scaled so that its area is the >0 share of all pairs."""
    p0 = float((x == 0).mean())
    h, _ = np.histogram(x[x > 0], bins=BINS, density=True)
    return h * (1 - p0), p0


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def ridgeline(ds, z):
    fig, axes = plt.subplots(1, 4, figsize=(11, 6.2), sharex=True)
    mids = (BINS[:-1] + BINS[1:]) / 2
    for ax, t in zip(axes, TASKS):
        rows = {L: (hist_pos(z[f'{L}_{t}']), hist_pos(z[f'{L}_NEG'])) for L in LEVELS}
        top = max(max(a[0].max(), b[0].max()) for a, b in rows.values())
        step = 1.0
        for r, L in enumerate(LEVELS[::-1]):
            base = r * step
            (hs, p0s), (hd, _) = rows[L]
            scale = 0.92 * step / top
            if L == 'Oc':
                ax.axhspan(base - 0.04, base + step * 0.96, color='#eef4fc', zorder=0, lw=0)
            for h, c in ((hd, DIFF), (hs, SAME)):
                y = base + h * scale
                ax.fill_between(mids, base, y, step='mid', color=c, alpha=0.28, lw=0, zorder=2)
                ax.step(mids, y, where='mid', color=c, lw=1.2, zorder=3)
            ax.axhline(base, color=AXIS, lw=0.5, zorder=1)
            med_s = float(np.median(z[f'{L}_{t}']))
            med_d = float(np.median(z[f'{L}_NEG']))
            for m, c in ((med_s, SAME), (med_d, DIFF)):
                ax.plot([m, m], [base, base + 0.18 * step], color=c, lw=1.6, zorder=4, solid_capstyle='butt')
            ax.text(0.015, base + 0.62 * step, f'=0: {p0s * 100:.0f}%', fontsize=6.5, color=INK2, zorder=5)
        ax.set_yticks([r * step + 0.3 for r in range(len(LEVELS))])
        ax.set_yticklabels(LEVELS[::-1] if ax is axes[0] else [])
        for lab in ax.get_yticklabels():
            if lab.get_text() == 'Oc':
                lab.set_fontweight('bold'); lab.set_color(INK)
        ax.tick_params(axis='y', length=0)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.08, len(LEVELS) * step)
        ax.set_title(TASKDEF[t], fontsize=8.5, loc='left')
        ax.set_xlabel('normalized IR edit distance')
        for s in ('top', 'right', 'left'):
            ax.spines[s].set_visible(False)
        ax.grid(axis='x', color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('re-optimization level')
    h1 = mpl.patches.Patch(facecolor=SAME, alpha=0.5, edgecolor=SAME, label='same function, different build (task)')
    h2 = mpl.patches.Patch(facecolor=DIFF, alpha=0.5, edgecolor=DIFF, label='different functions (NEG)')
    fig.subplots_adjust(top=0.86, bottom=0.11); fig.legend(handles=[h1, h2], loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f'{ds}: distribution of the normalized IR edit distance per re-optimization level', y=0.995, fontsize=10,
                 color=INK, x=0.06, ha='left')
    fig.text(0.06, 0.01, 'Each row: histogram of the >0 distances (50 bins), area = share of pairs with distance >0; '
             '"=0" = share of byte-identical normalized IR (same-function pairs; NEG has none). Ticks at the baseline = medians. '
             'Rows share one height scale per task. 1,000,000 pairs per task and kind (fewer at O1-Oz for coreutils: 12 '
             'mips32 modules without .bc).', fontsize=6.5, color=INK2, wrap=True)
    save(fig, f'ridgeline_{ds}')


def violin(ds, z):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharey=True)
    xs = np.arange(len(LEVELS))
    for ax, t in zip(axes.flat, TASKS):
        if True:
            ax.axvspan(len(LEVELS) - 1.5, len(LEVELS) - 0.5, color='#eef4fc', zorder=0, lw=0)
        for i, L in enumerate(LEVELS):
            for side, kind, c in ((-1, t, SAME), (1, 'NEG', DIFF)):
                x = z[f'{L}_{kind}']
                h, p0 = hist_pos(x)
                h = np.convolve(h, np.ones(3) / 3, mode='same')  # light smoothing of the 50-bin histogram
                w = 0.42 * h / 4.5                                 # one width scale for every violin of the figure
                ys = (BINS[:-1] + BINS[1:]) / 2
                ax.fill_betweenx(ys, i, i + side * w, color=c, alpha=0.35, lw=0, zorder=2)
                ax.plot(i + side * w, ys, color=c, lw=0.9, zorder=3)
                q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
                ax.plot([i, i + side * 0.18], [med, med], color=INK, lw=1.4, zorder=4)
                ax.plot([i + side * 0.04] * 2, [q1, q3], color=INK2, lw=0.9, zorder=4)
                if kind == t:
                    ax.text(i - 0.05, -0.085, f'{p0 * 100:.0f}%', ha='right', va='top', fontsize=6, color=INK2)
            ax.axvline(i, color=AXIS, lw=0.5, zorder=1)
        ax.set_xticks(xs)
        ax.set_xticklabels(LEVELS)
        for lab in ax.get_xticklabels():
            if lab.get_text() == 'Oc':
                lab.set_fontweight('bold'); lab.set_color(INK)
        ax.set_xlim(-0.6, len(LEVELS) - 0.4)
        ax.set_ylim(-0.13, 1.0)
        ax.set_title(TASKDEF[t], fontsize=8.5, loc='left')
        ax.grid(axis='y', color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel('normalized IR edit distance')
    h1 = mpl.patches.Patch(facecolor=SAME, alpha=0.5, edgecolor=SAME, label='left half: same function, different build (task)')
    h2 = mpl.patches.Patch(facecolor=DIFF, alpha=0.5, edgecolor=DIFF, label='right half: different functions (NEG)')
    fig.subplots_adjust(top=0.86, bottom=0.11, hspace=0.32); fig.legend(handles=[h1, h2], loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f'{ds}: split violins of the normalized IR edit distance per re-optimization level', y=0.995, fontsize=10,
                 color=INK, x=0.06, ha='left')
    fig.text(0.06, 0.01, 'Violin halves: >0 distances (50-bin histogram, lightly smoothed), width = density x share of pairs '
             'with distance >0, one width scale for the whole figure. Black tick = median, gray bar = interquartile range '
             '(both over all pairs). Percent under each violin = share of same-function pairs with distance 0.',
             fontsize=6.5, color=INK2, wrap=True)
    save(fig, f'violin_{ds}')


def ecdf(ds, z):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True, sharey=True)
    style = {'O0': (INK, 1.3, '-'), 'O1': (MUTED, 0.8, '-'), 'O2': (MUTED, 0.8, '-'), 'O3': (MUTED, 0.8, '-'),
             'Os': ('#b7d3f6', 1.0, '-'), 'Oz': ('#86b6ef', 1.0, '-'), 'Oc': (SAME, 2.0, '-')}
    for ax, t in zip(axes.flat, TASKS):
        for L in LEVELS:
            x = np.sort(z[f'{L}_{t}'])
            y = np.arange(1, len(x) + 1) / len(x)
            k = np.linspace(0, len(x) - 1, 4000).astype(int)
            c, lw, ls = style[L]
            ax.step(np.r_[0, x[k]], np.r_[0, y[k]], where='post', color=c, lw=lw, ls=ls, zorder=3 if L in ('O0', 'Oc') else 2,
                    label=f'{L} same function')
        for L, c in (('O0', INK), ('Oc', DIFF)):
            x = np.sort(z[f'{L}_NEG'])
            y = np.arange(1, len(x) + 1) / len(x)
            k = np.linspace(0, len(x) - 1, 4000).astype(int)
            ax.step(x[k], y[k], where='post', color=c, lw=1.4, ls='--', zorder=3, label=f'{L} different functions')
        ax.set_title(TASKDEF[t], fontsize=8.5, loc='left')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.0)
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel('normalized IR edit distance')
    for ax in axes[:, 0]:
        ax.set_ylabel('share of pairs with distance <= x')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.subplots_adjust(top=0.88, bottom=0.11, hspace=0.28); fig.legend(h, l, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.955), fontsize=7)
    fig.suptitle(f'{ds}: cumulative distribution of the normalized IR edit distance', y=1.1, fontsize=10, color=INK, x=0.06,
                 ha='left')
    fig.text(0.06, 0.01, 'Solid: same-function pairs of the task at each re-optimization level (O1-O3 gray, nearly '
             'identical; Oc thick blue). Dashed: different-function pairs at O0 (black) and Oc (orange). Higher and further '
             'left = more similar; the height at x = 0 is the share of byte-identical normalized IR.', fontsize=6.5,
             color=INK2, wrap=True)
    save(fig, f'ecdf_{ds}')


for ds in ('coreutils', 'Dataset-1'):
    z = np.load(HERE / f'irdist_{ds}.npz')
    ridgeline(ds, z)
    violin(ds, z)
    ecdf(ds, z)
    print('done', ds)
