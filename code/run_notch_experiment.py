"""Experiment 1: obfuscation strength vs de-obfuscation fidelity (the notch effect).

For each mask type, strength, minimum mask amplitude O_min and SNR, it applies
the mask, adds noise AFTER the mask (Y = H*O + n), de-obfuscates with plain
division and with LMMSE, and measures:
  - de-obfuscation NMSE (dB): legitimate receiver, lower is better
  - obfuscation distortion NMSE (dB): what an attacker sees, higher = more privacy

Usage (in the folder that contains npy/):
    python run_notch_experiment.py
    python run_notch_experiment.py --files E1 W1_P1 --packets 2000
Outputs: results/notch_results.csv and results/*.png
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from obfuscation import make_mask, add_noise, deobfuscate, nmse_db

SUBCARRIER_SPACING = 78.125e3    # IEEE 802.11ax
BANDWIDTH = 80e6
CARRIER = 5.785e9                 # channel 157


def load(name, n_packets, skip):
    H = np.load(os.path.join('npy', name + '.npy'))
    counts = np.load(os.path.join('npy', name + '_antcount.npy'))
    valid = np.load(os.path.join('npy', 'valid_subcarriers.npy'))
    H = H[counts == counts.max()][skip:skip + n_packets][:, :, valid]
    freqs = (np.flatnonzero(valid) - valid.size // 2) * SUBCARRIER_SPACING
    return H.astype(np.complex128), freqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--files', nargs='+', default=['E1', 'W1_P1'])
    ap.add_argument('--packets', type=int, default=2000)
    ap.add_argument('--skip', type=int, default=300, help='drop start-up transient')
    ap.add_argument('--snrs', nargs='+', type=float, default=[10.0, 20.0, 30.0])
    ap.add_argument('--omins', nargs='+', type=float, default=[0.1, 0.3, 0.5])
    ap.add_argument('--seeds', type=int, default=3)
    args = ap.parse_args()
    os.makedirs('results', exist_ok=True)

    rows = []
    notch_example = None
    for name in args.files:
        H, freqs = load(name, args.packets, args.skip)
        p_sig = np.mean(np.abs(H) ** 2)
        print(f'{name}: using {H.shape[0]} packets x {H.shape[1]} antennas x {H.shape[2]} subcarriers')
        for kind in ['sinusoidal', 'reflection']:
            for strength in ['weak', 'medium', 'strong']:
                for o_min in args.omins:
                    for seed in range(args.seeds):
                        rng = np.random.default_rng(seed)
                        O = make_mask(kind, strength, freqs, H.shape[0], rng,
                                      BANDWIDTH, CARRIER, o_min=o_min)
                        O3 = O[:, None, :]          # same mask on every receive antenna
                        clean_obf = H * O3
                        for snr in args.snrs:
                            Y, sigma2 = add_noise(clean_obf, snr, p_sig, rng)
                            privacy = nmse_db(Y, H)
                            for method in ['division', 'lmmse']:
                                H_hat = deobfuscate(Y, O3, method, sigma2, p_sig)
                                rows.append(dict(file=name, kind=kind, strength=strength,
                                                 o_min=o_min, seed=seed, snr=snr,
                                                 method=method,
                                                 deobf_nmse_db=nmse_db(H_hat, H),
                                                 obf_distortion_db=privacy))
                            if (notch_example is None and kind == 'sinusoidal'
                                    and strength == 'strong' and o_min == args.omins[0]
                                    and snr == 20):
                                H_div = deobfuscate(Y, O3, 'division')
                                err = np.abs(H_div - H) ** 2 / p_sig
                                notch_example = (np.broadcast_to(np.abs(O3), err.shape).ravel(),
                                                 err.ravel())
            print(f'  {kind} done')

    # ---- save table ----
    import csv
    keys = list(rows[0].keys())
    with open('results/notch_results.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print('saved results/notch_results.csv')

    # ---- figure 1: de-obfuscation NMSE vs SNR ----
    import itertools
    data = {}
    for r in rows:
        key = (r['kind'], r['strength'], r['o_min'], r['method'], r['snr'])
        data.setdefault(key, []).append(r['deobf_nmse_db'])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    styles = {'division': '-', 'lmmse': '--'}
    colors = {'weak': 'tab:green', 'medium': 'tab:orange', 'strong': 'tab:red'}
    for ax, kind in zip(axes, ['sinusoidal', 'reflection']):
        for strength, method in itertools.product(['weak', 'medium', 'strong'], ['division', 'lmmse']):
            y = [np.mean(data[(kind, strength, args.omins[0], method, s)]) for s in args.snrs]
            ax.plot(args.snrs, y, styles[method], color=colors[strength], marker='o',
                    label=f'{strength}, {method}')
        ref = [-s for s in args.snrs]
        ax.plot(args.snrs, ref, ':', color='grey', label='no mask (noise only)')
        ax.set_title(f'{kind} mask, O_min = {args.omins[0]}')
        ax.set_xlabel('SNR (dB)')
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('de-obfuscation NMSE (dB), lower is better')
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig('results/fig1_deobf_nmse_vs_snr.png', dpi=130)

    # ---- figure 2: notch effect, error vs mask amplitude ----
    if notch_example is not None:
        mag, err = notch_example
        bins = np.linspace(mag.min(), mag.max(), 25)
        idx = np.digitize(mag, bins)
        centers, means = [], []
        for b in range(1, len(bins)):
            sel = idx == b
            if sel.sum() > 100:
                centers.append(mag[sel].mean())
                means.append(10 * np.log10(err[sel].mean()))
        centers = np.array(centers)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.plot(centers, means, 'o-', label='measured (division)')
        sigma2_rel = 10 ** (-20 / 10)
        ax.plot(centers, 10 * np.log10(sigma2_rel / centers ** 2), '--',
                label='theory: sigma^2 / |O|^2')
        ax.set_xlabel('mask amplitude |O| on the subcarrier')
        ax.set_ylabel('normalised squared error (dB)')
        ax.set_title('Notch effect: sinusoidal strong, SNR 20 dB')
        ax.grid(alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig('results/fig2_notch_effect.png', dpi=130)

    # ---- figure 3: privacy vs fidelity trade-off for O_min ----
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    markers = {0.1: 'o', 0.3: 's', 0.5: '^'}
    snr_mid = args.snrs[len(args.snrs) // 2]
    for kind, ls in [('sinusoidal', '-'), ('reflection', '--')]:
        for o_min in args.omins:
            xs, ys = [], []
            for strength in ['weak', 'medium', 'strong']:
                sel = [r for r in rows if r['kind'] == kind and r['strength'] == strength
                       and r['o_min'] == o_min and r['snr'] == snr_mid and r['method'] == 'division']
                xs.append(np.mean([r['obf_distortion_db'] for r in sel]))
                ys.append(np.mean([r['deobf_nmse_db'] for r in sel]))
            ax.plot(xs, ys, ls, marker=markers.get(o_min, 'x'), label=f'{kind}, O_min={o_min}')
    ax.set_xlabel('obfuscation distortion seen by attacker (dB), higher = more privacy')
    ax.set_ylabel('de-obfuscation NMSE (dB), lower = better')
    ax.set_title(f'Privacy vs fidelity, SNR {snr_mid:g} dB, division')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig('results/fig3_privacy_vs_fidelity.png', dpi=130)
    print('saved figures in results/')


if __name__ == '__main__':
    main()
