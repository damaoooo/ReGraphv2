"""Overlaid distance distributions (normkd_edit) for O0 / O3 / Oc: per task, same-function pairs (solid, filled) and
different-function pairs (dashed). Densities of the >0 distances (200-bin histogram, Gaussian smoothing with reflection at
0 and 1), scaled by the share of pairs with distance >0; the identical-IR share (distance 0) is printed per level.
Writes docs/figs_irdist_2026-11-23/density_<ds>.{pdf,png} (and density_all7_<ds> with all 7 levels, same-function only).
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path('/artifact/rell/workspace/docs/figs_irdist_2026-11-23')
TASKS = ['XA', 'XO', 'XC', 'XM']
LV = {'O0': '#1baf7a', 'O3': '#eb6834', 'Oc': '#2a78d6'}   # categorical slots 3, 2, 1 (validated, all pairs)
INK, INK2, MUTED, GRID, AXIS, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
TASKDEF = {'XA': 'XA: ISA family differs', 'XO': 'XO: optimization level differs', 'XC': 'XC: compiler differs',
           'XM': 'XM: any other build'}
mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.titlecolor': INK, 'figure.facecolor': SURF,
                     'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'axes.linewidth': 0.6})
NB = 200
EDGES = np.linspace(0, 1, NB + 1)
X = (EDGES[:-1] + EDGES[1:]) / 2


def density(x, sigma_bins=4.0):
    """smoothed density of the >0 part on [0,1], area = share of pairs with distance >0; returns (curve, share at 0)."""
    p0 = float((x == 0).mean())
    h = np.histogram(x[x > 0], bins=EDGES)[0].astype(float)
    k = np.arange(-int(4 * sigma_bins), int(4 * sigma_bins) + 1)
    g = np.exp(-0.5 * (k / sigma_bins) ** 2); g /= g.sum()
    pad = len(k) // 2
    hp = np.r_[h[pad - 1::-1], h, h[:-pad - 1:-1]]          # reflect at 0 and 1
    s = np.convolve(hp, g, mode='same')[pad:pad + NB]
    s = s / (s.sum() * (1 / NB)) * (1 - p0) if s.sum() else s
    return s, p0


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def main_fig(ds, z):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), sharex=True, sharey=True)
    for ax, t in zip(axes, TASKS):
        zero = []
        for L, c in LV.items():
            ds_, p0 = density(z[f'{L}_{t}'])
            dn, _ = density(z[f'{L}_NEG'])
            ax.fill_between(X, ds_, color=c, alpha=0.13, lw=0, zorder=1)
            ax.plot(X, ds_, color=c, lw=2.0, zorder=3)
            ax.plot(X, dn, color=c, lw=1.6, ls=(0, (4, 2)), zorder=2)
            zero.append((L, c, p0))
            # direct labels: level name at the peak of each curve
            i = int(np.argmax(ds_[5:])) + 5
            ax.text(X[i], ds_[i] + 0.06, L, color=INK, fontsize=7.5, ha='center', va='bottom', fontweight='bold' if L == 'Oc' else 'normal')
            j = int(np.argmax(dn))
            ax.text(X[j] - 0.01, dn[j] + 0.06, L, color=INK2, fontsize=7, ha='right', va='bottom')
        ax.text(0.02, 0.97, 'identical IR (=0):', transform=ax.transAxes, fontsize=7, color=INK2, va='top')
        for k, (L, c, p0) in enumerate(zero):
            ax.text(0.02, 0.89 - 0.075 * k, f'■', transform=ax.transAxes, fontsize=7, color=c, va='top')
            ax.text(0.06, 0.89 - 0.075 * k, f'{L} {p0 * 100:.0f}%', transform=ax.transAxes, fontsize=7, color=INK2, va='top')
        ax.set_title(TASKDEF[t], fontsize=9, loc='left')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, None)
        ax.set_xlabel('normalized IR edit distance')
        ax.grid(axis='x', color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel('density (pairs with distance > 0)')
    h = [mpl.lines.Line2D([], [], color=c, lw=2.2, label=L) for L, c in LV.items()]
    h += [mpl.lines.Line2D([], [], color=INK2, lw=2.0, label='solid: same function, different build'),
          mpl.lines.Line2D([], [], color=INK2, lw=1.6, ls=(0, (4, 2)), label='dashed: different functions')]
    fig.subplots_adjust(top=0.78, bottom=0.2, wspace=0.14)
    for a in axes[:-1]: a.set_xticks([0, 0.2, 0.4, 0.6, 0.8]); 
    axes[-1].set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    fig.legend(handles=h, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.93))
    fig.suptitle(f'{ds}: distribution of the normalized IR edit distance at O0, O3 and Oc', x=0.06, ha='left', y=1.0,
                 fontsize=10.5, color=INK)
    fig.text(0.06, 0.01, 'Curves: smoothed density of the pair distances above 0 (200 bins, Gaussian smoothing with sigma 0.02), area = share '
             'of pairs with distance > 0; the share with identical normalized IR (distance 0) is listed per level. '
             '1,000,000 pairs per task, level and kind.', fontsize=7, color=INK2, wrap=True)
    save(fig, f'density_{ds}')


def all7(ds, z):
    order = ['O0', 'O1', 'O2', 'O3', 'Os', 'Oz', 'Oc']
    col = {'O0': '#1baf7a', 'O1': '#c3c2b7', 'O2': '#c3c2b7', 'O3': '#eb6834', 'Os': '#b7d3f6', 'Oz': '#86b6ef', 'Oc': '#2a78d6'}
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), sharex=True, sharey=True)
    for ax, t in zip(axes, TASKS):
        for L in order:
            d, _ = density(z[f'{L}_{t}'])
            ax.plot(X, d, color=col[L], lw=2.2 if L in ('O0', 'O3', 'Oc') else 1.1, zorder=3 if L == 'Oc' else 2)
        for L in ('O0', 'Oc'):
            dn, _ = density(z[f'{L}_NEG'])
            ax.plot(X, dn, color=col[L], lw=1.4, ls=(0, (4, 2)), zorder=1)
        ax.set_title(TASKDEF[t], fontsize=9, loc='left')
        ax.set_xlim(0, 1); ax.set_ylim(0, None)
        ax.set_xlabel('normalized IR edit distance')
        ax.grid(axis='x', color=GRID, lw=0.5); ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel('density (pairs with distance > 0)')
    h = [mpl.lines.Line2D([], [], color=col[L], lw=2.2 if L in ('O0', 'O3', 'Oc') else 1.1, label=L) for L in order]
    h += [mpl.lines.Line2D([], [], color=INK2, lw=1.4, ls=(0, (4, 2)), label='dashed: different functions (O0, Oc)')]
    fig.subplots_adjust(top=0.78, bottom=0.2, wspace=0.14)
    for a in axes[:-1]: a.set_xticks([0, 0.2, 0.4, 0.6, 0.8]); 
    axes[-1].set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    fig.legend(handles=h, loc='upper center', ncol=8, frameon=False, bbox_to_anchor=(0.5, 0.93))
    fig.suptitle(f'{ds}: same-function distance distribution at all 7 levels (O1 and O2 gray, close to O3)', x=0.06,
                 ha='left', y=1.0, fontsize=10.5, color=INK)
    fig.text(0.06, 0.01, 'Solid: same-function pairs; dashed: different-function pairs at O0 and Oc. Densities as in the '
             'O0/O3/Oc figure (distance > 0 only, area = share of pairs with distance > 0).', fontsize=7, color=INK2,
             wrap=True)
    save(fig, f'density_all7_{ds}')


for ds in ('coreutils', 'Dataset-1'):
    z = np.load(HERE / f'irdist_{ds}.npz')
    main_fig(ds, z)
    all7(ds, z)
    print('done', ds)
