"""Draw the activity-recognition figure from a results CSV.

Usage:
    python plot_har.py results/har_results.csv
    python plot_har.py results/har_results_beta.csv --out results/fig4_beta.png --snr 20
"""
import argparse
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SERIES = [
    ('attacker_naive',   'Attacker (naive)',          '#f4a582'),
    ('attacker_retrain', 'Attacker (retrained)',      '#d6604d'),
    ('attacker_ratio',   'Attacker (antenna ratio)',  '#8c2d04'),
    ('legit_division',   'Legitimate (division)',     '#6baed6'),
    ('legit_lmmse',      'Legitimate (LMMSE)',        '#2171b5'),
    ('legit_retrain',    'Legitimate (retrained)',    '#08306b'),
]
KIND = {'sinusoidal': 'Sinusoidal', 'reflection': 'Reflection'}


def parse(key):
    """'sinusoidal-strong-Omin0.3-beta0.05' -> dict."""
    parts = key.split('-')
    out = {'kind': parts[0], 'strength': parts[1]}
    for p in parts[2:]:
        if p.startswith('Omin'):
            out['omin'] = p[4:]
        elif p.startswith('beta'):
            out['beta'] = p[4:]
    return out


def label(info, show):
    lines = [KIND.get(info['kind'], info['kind'])]
    if 'strength' in show:
        lines.append(info['strength'])
    if 'omin' in show and 'omin' in info:
        lines.append(f"$O_{{min}}$ = {info['omin']}")
    if 'beta' in show and 'beta' in info:
        lines.append(f"$\\beta$ = {info['beta']}")
    return '\n'.join(lines)


def make_figure(csv_path, out_path, snr=None):
    rows = list(csv.DictReader(open(csv_path)))
    for r in rows:
        r['acc'] = float(r['acc'])

    def mean_std(mask, metric):
        v = [r['acc'] for r in rows if r['mask'] == mask and r['metric'] == metric]
        return np.mean(v), np.std(v)

    masks = [m for m in dict.fromkeys(r['mask'] for r in rows) if m != 'none']
    infos = [parse(m) for m in masks]
    # only show the settings that actually vary across masks
    show = [k for k in ['strength', 'omin', 'beta']
            if len({i.get(k) for i in infos}) > 1]

    present = {r['metric'] for r in rows}
    series = [s for s in SERIES if s[0] in present]
    x = np.arange(len(masks))
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(max(7, 1.25 * len(masks) + 2), 4.6))
    for j, (metric, name, color) in enumerate(series):
        ms = [mean_std(m, metric) for m in masks]
        ax.bar(x + (j - (len(series) - 1) / 2) * width, [100 * a for a, _ in ms], width,
               yerr=[100 * s for _, s in ms], capsize=2, error_kw={'lw': 0.8},
               color=color, label=name, edgecolor='white', linewidth=0.5)

    clean = 100 * mean_std('none', 'clean')[0]
    ax.axhline(clean, color='black', ls='--', lw=1, label=f'Clean, no mask ({clean:.0f}%)')
    ax.axhline(25, color='grey', ls=':', lw=1, label='Chance (25%)')

    # separator between mask families
    kinds = [i['kind'] for i in infos]
    for k in range(1, len(kinds)):
        if kinds[k] != kinds[k - 1]:
            ax.axvline(k - 0.5, color='lightgrey', lw=1)

    ax.set_xticks(x)
    ax.set_xticklabels([label(i, show) for i in infos], fontsize=9)
    ax.set_xlim(-0.6, len(masks) - 0.4)
    ax.set_ylim(0, 112)
    ax.set_ylabel('Activity recognition accuracy (%)')
    ax.spines[['top', 'right']].set_visible(False)
    title = 'Attackers vs legitimate receiver'
    if snr is not None:
        title += f', SNR {snr:g} dB'
    ax.set_title(title, fontsize=11)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2 if len(show) > 1 else -0.15),
              ncol=4, fontsize=8, frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return out_path


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('--out', default=None)
    ap.add_argument('--snr', type=float, default=20)
    a = ap.parse_args()
    out = a.out or a.csv.replace('.csv', '.png').replace('har_results', 'fig4_har_accuracy')
    print('saved', make_figure(a.csv, out, a.snr))
