"""Experiment 3: two-antenna secret precoding against the CSI-ratio attacker.

Single-antenna masks are cancelled by a multi-antenna attacker:
    (H_a O) / (H_0 O) = H_a / H_0.
Countermeasure: the transmitter uses Nt = 2 antennas and a secret precoder o(k) that
changes every packet. Receive antenna a then measures
    Y_a(k) = H_a1 o_1(k) + H_a2 o_2(k) + n,
so the ratio Y_a / Y_0 no longer cancels. The legitimate receiver knows o(k) and
solves for H_a1 from each PAIR OF ADJACENT SUBCARRIERS of the same packet
(2x2 system), assuming the channel is the same on both. Pairing in frequency,
not in time, makes the recovery immune to the random per-packet phase offset of
real Wi-Fi CSI (CFO / timing), which is common to both subcarriers.

Precoder designs (theta secret, random per packet and per subcarrier pair):
  orthogonal : o(2m) = [1,  e^{j theta}]/sqrt2,  o(2m+1) = [1, -e^{j theta}]/sqrt2
               -> always well conditioned
  random     : o(f) = [1, e^{j theta_f}]/sqrt2, theta_f independent per subcarrier
               -> can be nearly singular (a two-antenna "notch" effect)

Designs compared (option --designs):
  mask             : single-antenna fast mask only (baseline from Experiment 2)
  orthogonal       : two-antenna orthogonal precoder only
  random           : two-antenna random precoder only
  orthogonal+mask  : orthogonal precoder AND a common fast mask (full countermeasure).
                     The legitimate receiver first divides by the mask, then solves.

Semi-synthetic emulation: the dataset has one transmit antenna. The channel of the
second transmit antenna is emulated with a cyclic shift of the receive antennas of
the same recording (same person and motion, different spatial path):
    H_a2(k) = H_{(a+1) mod 4}(k).

Usage (same folder as the other scripts):
    python run_mimo_countermeasure.py
Outputs: results/mimo_results.csv, results/fig5_mimo_countermeasure.png,
         results/fig6_precoder_conditioning.png
"""
import argparse
import csv
import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from obfuscation import add_noise, make_mask
from har_features import amplitude_features, ratio_features, windows
from run_har_experiment import load, recording_names, featurize, CLASSES, BANDWIDTH, CARRIER
import dataset_config as DS

SERIES = [
    ('attacker_naive',         'Attacker (naive)',               '#f4a582'),
    ('attacker_retrain',       'Attacker (retrained)',           '#d6604d'),
    ('attacker_ratio',         'Attacker (antenna ratio)',       '#8c2d04'),
    ('attacker_ratio_retrain', 'Attacker (ratio, retrained)',    '#4d0000'),
    ('legit',                  'Legitimate (clean-trained)',     '#6baed6'),
    ('legit_retrain',          'Legitimate (retrained)',         '#08306b'),
]


def precoder(design, n_packets, n_sc, rng):
    """Return o with shape (n_packets, 2, n_sc), unit total power."""
    n_sc = (n_sc // 2) * 2
    o = np.empty((n_packets, 2, n_sc), dtype=np.complex64)
    o[:, 0, :] = 1.0
    if design == 'orthogonal':
        theta = rng.uniform(0, 2 * np.pi, (n_packets, n_sc // 2))
        rot = np.repeat(np.exp(1j * theta), 2, axis=1)
        sign = np.where(np.arange(n_sc) % 2 == 0, 1.0, -1.0)[None, :]
        o[:, 1, :] = sign * rot
    elif design == 'random':
        o[:, 1, :] = np.exp(1j * rng.uniform(0, 2 * np.pi, (n_packets, n_sc)))
    else:
        raise ValueError(design)
    return o / np.sqrt(2)


def legit_recover(Y, o):
    """Solve the 2x2 system on each pair of adjacent subcarriers -> estimate of H_a1.

    Y: (K, A, S), o: (K, 2, S) with S even. Returns H1_hat (K, A, S) and |det| (K, S/2).
    """
    Ye, Yo = Y[:, :, 0::2], Y[:, :, 1::2]           # (K, A, S/2)
    a, b = o[:, 0, 0::2], o[:, 1, 0::2]             # codes on even subcarriers (K, S/2)
    c, d = o[:, 0, 1::2], o[:, 1, 1::2]             # codes on odd subcarriers
    det = a * d - b * c
    h1 = (d[:, None] * Ye - b[:, None] * Yo) / det[:, None]
    return np.repeat(h1, 2, axis=2), np.abs(det)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snr', type=float, default=20.0)
    DS.add_args(ap)
    ap.add_argument('--skip', type=int, default=300)
    ap.add_argument('--max-packets', type=int, default=12000)
    ap.add_argument('--sc-step', type=int, default=DS.SC_STEP_MIMO,
                    help='keep every n-th subcarrier; adjacent kept ones form a pair')
    ap.add_argument('--win', type=int, default=256)
    ap.add_argument('--hop', type=int, default=128)
    ap.add_argument('--designs', nargs='+',
                    default=['mask', 'orthogonal', 'random', 'orthogonal+mask'])
    ap.add_argument('--mask-kind', default='reflection')
    ap.add_argument('--mask-strength', default='strong')
    ap.add_argument('--omin', type=float, default=0.3)
    ap.add_argument('--alpha', type=float, default=0.5)
    ap.add_argument('--beta', type=float, default=0.5)
    ap.add_argument('--trees', type=int, default=200)
    args = ap.parse_args()
    os.makedirs('results', exist_ok=True)

    names = recording_names()
    feats = {}
    dets = {d: [] for d in args.designs if d != 'mask'}
    t0 = time.time()
    for n_rec, ((c, i), name) in enumerate(names.items()):
        H1, freqs = load(name, args.skip, args.max_packets, args.sc_step)
        S = (H1.shape[2] // 2) * 2                       # even number of subcarriers
        H1, freqs = H1[:, :, :S], freqs[:S]
        H2 = np.roll(H1, -1, axis=1)                # emulated second transmit antenna
        wins = windows(H1.shape[0], args.win, args.hop)
        p_sig = float(np.mean(np.abs(H1) ** 2))
        rng = np.random.default_rng(2000 + n_rec)

        Hn, _ = add_noise(H1, args.snr, p_sig, rng)
        feats.setdefault('clean_amp', {})[(c, i)] = featurize(Hn, wins, amplitude_features)
        feats.setdefault('clean_ratio', {})[(c, i)] = featurize(Hn, wins, ratio_features)
        for design in args.designs:
            use_mask = design.endswith('mask')
            prec = None if design == 'mask' else design.split('+')[0]
            if prec:
                o = precoder(prec, H1.shape[0], S, rng)
                Y = H1 * o[:, None, 0, :] + H2 * o[:, None, 1, :]
            else:
                Y = H1.copy()
            if use_mask:
                O = make_mask(args.mask_kind, args.mask_strength, freqs, H1.shape[0], rng,
                              BANDWIDTH, CARRIER, o_min=args.omin, alpha=args.alpha,
                              beta=args.beta).astype(np.complex64)[:, None, :]
                Y = Y * O
            Y, _ = add_noise(Y, args.snr, p_sig, rng)
            Z = Y / O if use_mask else Y                 # legitimate side removes the mask
            if prec:
                H1_hat, det = legit_recover(Z, o)
                if len(dets[design]) < 10:
                    dets[design].append(det.ravel()[:20000])
            else:
                H1_hat = Z
            feats.setdefault(f'{design}|obf_amp', {})[(c, i)] = featurize(Y, wins, amplitude_features)
            feats.setdefault(f'{design}|obf_ratio', {})[(c, i)] = featurize(Y, wins, ratio_features)
            feats.setdefault(f'{design}|legit', {})[(c, i)] = featurize(H1_hat, wins, amplitude_features)
        print(f'[{time.time() - t0:5.0f}s] features done for {name}')

    def xy(cond, recs):
        X = np.concatenate([feats[cond][r] for r in recs])
        y = np.concatenate([[r[0]] * len(feats[cond][r]) for r in recs])
        return X, y

    def fit(cond, recs):
        X, y = xy(cond, recs)
        return RandomForestClassifier(n_estimators=args.trees, n_jobs=-1, random_state=0).fit(X, y)

    def score(clf, cond, recs):
        X, y = xy(cond, recs)
        p = clf.predict(X)
        return accuracy_score(y, p), f1_score(y, p, average='macro')

    rows = []
    for fold, test, train in DS.folds():
        m_amp, m_ratio = fit('clean_amp', train), fit('clean_ratio', train)
        acc, f1 = score(m_amp, 'clean_amp', test)
        rows.append(dict(fold=fold, mask='none', metric='clean', acc=acc, f1=f1))
        for design in args.designs:
            res = {
                'attacker_naive': score(m_amp, f'{design}|obf_amp', test),
                'attacker_retrain': score(fit(f'{design}|obf_amp', train), f'{design}|obf_amp', test),
                'attacker_ratio': score(m_ratio, f'{design}|obf_ratio', test),
                'attacker_ratio_retrain': score(fit(f'{design}|obf_ratio', train), f'{design}|obf_ratio', test),
                'legit': score(m_amp, f'{design}|legit', test),
                'legit_retrain': score(fit(f'{design}|legit', train), f'{design}|legit', test),
            }
            for metric, (a, f) in res.items():
                rows.append(dict(fold=fold, mask=design, metric=metric, acc=a, f1=f))
        print(f'fold {fold} done')

    with open(f'results/mimo_results{DS.TAG}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['fold', 'mask', 'metric', 'acc', 'f1'])
        w.writeheader()
        w.writerows(rows)

    def ms(mask, metric):
        v = [r['acc'] for r in rows if r['mask'] == mask and r['metric'] == metric]
        return np.mean(v), np.std(v)

    print(f'\nSNR {args.snr:g} dB, accuracy averaged over 4 folds (chance = 0.25)')
    print(f'clean: {ms("none", "clean")[0]:.3f}')
    print(f'{"design":16s}' + ''.join(f'{m:>24s}' for m, _, _ in SERIES))
    for d in args.designs:
        print(f'{d:16s}' + ''.join(f'{ms(d, m)[0]:24.3f}' for m, _, _ in SERIES))

    # ---- Fig. 5: accuracy bars ----
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False})
    x = np.arange(len(args.designs))
    width = 0.8 / len(SERIES)
    fig, ax = plt.subplots(figsize=(max(7.5, 2.4 * len(args.designs)), 4.6))
    for j, (m, label, color) in enumerate(SERIES):
        vals = [ms(d, m) for d in args.designs]
        ax.bar(x + (j - (len(SERIES) - 1) / 2) * width, [100 * v for v, _ in vals], width,
               yerr=[100 * s for _, s in vals], capsize=2, error_kw={'lw': 0.8},
               color=color, label=label, edgecolor='white', linewidth=0.5)
    clean = 100 * ms('none', 'clean')[0]
    ax.axhline(clean, color='black', ls='--', lw=1, label=f'Clean, no mask ({clean:.0f}%)')
    ax.axhline(25, color='grey', ls=':', lw=1, label='Chance (25%)')
    ax.set_xticks(x)
    names_map = {'mask': 'Fast mask\n(1 TX antenna)',
                 'orthogonal': 'Orthogonal precoder\n(2 TX antennas)',
                 'random': 'Random precoder\n(2 TX antennas)',
                 'orthogonal+mask': 'Orthogonal precoder\n+ fast mask\n(2 TX antennas)',
                 'random+mask': 'Random precoder\n+ fast mask\n(2 TX antennas)'}
    ax.set_xticklabels([names_map.get(d, d) for d in args.designs], fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.set_ylabel('Activity recognition accuracy (%)')
    ax.set_title(f'Two-antenna secret precoding, SNR {args.snr:g} dB', fontsize=11)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8, frameon=False)
    plt.tight_layout()
    plt.savefig(f'results/fig5_mimo_countermeasure{DS.TAG}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    # ---- Fig. 6: conditioning of the 2x2 system (complementary CDF) ----
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    colors = {'orthogonal': '#08306b', 'random': '#d6604d'}
    grid = np.linspace(-1, 40, 400)
    for d in [d for d in args.designs if d in ('orthogonal', 'random')]:
        v = np.concatenate(dets[d])
        gain_db = 10 * np.log10(1 / np.maximum(v, 1e-9) ** 2)   # 0 dB = orthogonal (best) case
        ccdf = [(gain_db > g).mean() for g in grid]
        ax.plot(grid, np.maximum(ccdf, 1e-5), color=colors[d], lw=2, label=f'{d.capitalize()} precoder')
    ax.set_yscale('log')
    ax.set_ylim(1e-4, 1.5)
    ax.set_xlabel('Noise amplification of the legitimate recovery (dB)')
    ax.set_ylabel('Fraction of subcarrier pairs above x')
    ax.set_title('Precoder conditioning: the two-antenna notch effect', fontsize=11)
    ax.grid(alpha=0.25, which='both')
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(f'results/fig6_precoder_conditioning{DS.TAG}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'\nsaved results/mimo_results{DS.TAG}.csv, fig5_mimo_countermeasure{DS.TAG}.png, fig6_precoder_conditioning{DS.TAG}.png')


if __name__ == '__main__':
    main()
