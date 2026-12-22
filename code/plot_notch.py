"""Redraw the notch-experiment figures (1-3) in the paper style.

Fig. 1 and Fig. 3 come from results/notch_results.csv.
Fig. 2 (error vs mask amplitude) is recomputed in a few seconds from one recording.

Usage (folder with npy/, obfuscation.py and results/notch_results.csv):
    python plot_notch.py
    python plot_notch.py --file W1_P1 --snr 20
"""
import argparse
import csv
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from obfuscation import make_mask, add_noise, deobfuscate

STRENGTH_COLORS = {'weak': '#fc9272', 'medium': '#ef3b2c', 'strong': '#99000d'}
OMIN_COLORS = {0.1: '#9ecae1', 0.3: '#3182bd', 0.5: '#08306b'}
KIND = {'sinusoidal': 'Sinusoidal', 'reflection': 'Reflection'}

plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 11, 'axes.labelsize': 10, 'legend.fontsize': 8})


def load_rows(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ['o_min', 'snr', 'deobf_nmse_db', 'obf_distortion_db']:
            r[k] = float(r[k])
    return rows


def mean(rows, field, **cond):
    v = [r[field] for r in rows if all(r[k] == val for k, val in cond.items())]
    return np.mean(v) if v else np.nan


def fig1(rows, out):
    snrs = sorted({r['snr'] for r in rows})
    omin = min(r['o_min'] for r in rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, kind in zip(axes, ['sinusoidal', 'reflection']):
        ax.plot(snrs, [-s for s in snrs], ':', color='grey', lw=1.2)
        for strength, color in STRENGTH_COLORS.items():
            for method, ls in [('division', '-'), ('lmmse', '--')]:
                y = [mean(rows, 'deobf_nmse_db', kind=kind, strength=strength,
                          o_min=omin, method=method, snr=s) for s in snrs]
                ax.plot(snrs, y, ls, color=color, marker='o', ms=4, lw=1.5)
        ax.set_title(f'{KIND[kind]} mask')
        ax.set_xlabel('SNR (dB)')
        ax.set_xticks(snrs)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel('De-obfuscation NMSE (dB)')
    handles = [Line2D([], [], color=c, lw=2, label=s.capitalize()) for s, c in STRENGTH_COLORS.items()]
    handles += [Line2D([], [], color='black', ls='-', label='Division'),
                Line2D([], [], color='black', ls='--', label='LMMSE'),
                Line2D([], [], color='grey', ls=':', label='No mask (noise only)')]
    fig.legend(handles=handles, loc='lower center', ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f'De-obfuscation error vs SNR ($O_{{min}}$ = {omin:g})', fontsize=11)
    plt.tight_layout(rect=(0, 0.07, 1, 1))
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)


def fig2(name, snr_db, out, packets=2000, skip=300):
    H = np.load(os.path.join('npy', name + '.npy'))
    counts = np.load(os.path.join('npy', name + '_antcount.npy'))
    valid = np.load(os.path.join('npy', 'valid_subcarriers.npy'))
    H = H[counts == counts.max()][skip:skip + packets][:, :, valid].astype(np.complex128)
    freqs = (np.flatnonzero(valid) - valid.size // 2) * 78.125e3
    p_sig = np.mean(np.abs(H) ** 2)
    rng = np.random.default_rng(0)
    O = make_mask('sinusoidal', 'strong', freqs, H.shape[0], rng, 80e6, o_min=0.1)[:, None, :]
    Y, sigma2 = add_noise(H * O, snr_db, p_sig, rng)
    err = (np.abs(deobfuscate(Y, O, 'division') - H) ** 2 / p_sig).ravel()
    mag = np.broadcast_to(np.abs(O), H.shape).ravel()
    bins = np.linspace(mag.min(), mag.max(), 25)
    idx = np.digitize(mag, bins)
    c, m = [], []
    for b in range(1, len(bins)):
        sel = idx == b
        if sel.sum() > 100:
            c.append(mag[sel].mean())
            m.append(10 * np.log10(err[sel].mean()))
    c = np.array(c)
    grid = np.linspace(c.min(), c.max(), 200)
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.plot(grid, 10 * np.log10(10 ** (-snr_db / 10) / grid ** 2), '-', color='#bdbdbd', lw=4,
            label=r'Theory: $\sigma^2/|O|^2$')
    ax.plot(c, m, 'o', color='#99000d', ms=5, label='Measured (real CSI)')
    ax.axvspan(c.min(), 0.3, color='#fee0d2', alpha=0.6, lw=0)
    ax.text(0.31, ax.get_ylim()[1] - 1, 'notch region', fontsize=8, color='#99000d', va='top')
    ax.set_xlabel('Mask amplitude $|O|$ on the subcarrier')
    ax.set_ylabel('Normalised squared error (dB)')
    ax.set_title(f'Notch effect (sinusoidal, strong, SNR {snr_db:g} dB)')
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)


def fig3(rows, out):
    snrs = sorted({r['snr'] for r in rows})
    snr = snrs[len(snrs) // 2]
    omins = sorted({r['o_min'] for r in rows})
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for kind, marker, ls in [('sinusoidal', 'o', '-'), ('reflection', 's', '--')]:
        for o in omins:
            xs = [mean(rows, 'obf_distortion_db', kind=kind, strength=s, o_min=o,
                       snr=snr, method='division') for s in STRENGTH_COLORS]
            ys = [mean(rows, 'deobf_nmse_db', kind=kind, strength=s, o_min=o,
                       snr=snr, method='division') for s in STRENGTH_COLORS]
            ax.plot(xs, ys, ls, marker=marker, color=OMIN_COLORS.get(o, 'k'), ms=6, lw=1.5)
            if o == omins[0]:
                for s, x, y in zip(['W', 'M', 'S'], xs, ys):
                    ax.annotate(s, (x, y), textcoords='offset points', xytext=(0, 7),
                                ha='center', fontsize=7, color='#555555')
    ax.set_xlabel('Distortion seen by the attacker (dB)  →  more privacy')
    ax.set_ylabel('De-obfuscation NMSE (dB)  ↓  better')
    ax.set_title(f'Privacy vs fidelity (SNR {snr:g} dB, division)')
    ax.grid(alpha=0.25)
    handles = [Line2D([], [], color=OMIN_COLORS.get(o, 'k'), lw=2, label=f'$O_{{min}}$ = {o:g}') for o in omins]
    handles += [Line2D([], [], color='black', marker='o', ls='-', label='Sinusoidal'),
                Line2D([], [], color='black', marker='s', ls='--', label='Reflection')]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=5, frameon=False)
    ax.text(0.01, 0.98, 'W/M/S = weak/medium/strong mask', transform=ax.transAxes,
            ha='left', va='top', fontsize=7, color='#555555')
    plt.tight_layout()
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='results/notch_results.csv')
    ap.add_argument('--file', default='E1', help='recording used for Fig. 2')
    ap.add_argument('--snr', type=float, default=20)
    a = ap.parse_args()
    rows = load_rows(a.csv)
    fig1(rows, 'results/fig1_deobf_nmse_vs_snr.png')
    fig2(a.file, a.snr, 'results/fig2_notch_effect.png')
    fig3(rows, 'results/fig3_privacy_vs_fidelity.png')
    print('saved results/fig1_deobf_nmse_vs_snr.png, fig2_notch_effect.png, fig3_privacy_vs_fidelity.png')
