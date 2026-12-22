"""Experiment 2: does obfuscation stop an attacker, and does de-obfuscation
restore sensing for the legitimate receiver?

Task: activity recognition, 4 classes (E empty, S standing still, W walking, R running),
4 recordings per class. Cross-validation by recording index: train on 3 recordings
per class, test on the 4th, repeated 4 times. No window from a test recording is
ever used for training (no leakage).

For every mask configuration it reports the accuracy of:
  clean            : model trained and tested on clean CSI (upper bound)
  attacker_naive   : model trained on clean CSI, tested on obfuscated CSI
  attacker_retrain : model trained AND tested on obfuscated CSI (stronger attacker)
  attacker_ratio   : multi-antenna attacker using the CSI ratio H_a / H_0
  legit_division   : clean-trained model, tested on de-obfuscated CSI (division)
  legit_lmmse      : clean-trained model, tested on de-obfuscated CSI (LMMSE)
  legit_retrain    : model trained AND tested on de-obfuscated CSI (division);
                     the legitimate side knows the mask, so it can do this too
Noise is added at the same SNR in every condition, clean included.

Usage (folder containing npy/, obfuscation.py, har_features.py):
    python run_har_experiment.py
    python run_har_experiment.py --snr 20 --max-packets 12000
Outputs: results/har_results.csv, results/fig4_har_accuracy.png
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

from obfuscation import make_mask, add_noise, deobfuscate
from har_features import amplitude_features, ratio_features, windows
from plot_har import make_figure

SUBCARRIER_SPACING = 78.125e3
BANDWIDTH = 80e6
CARRIER = 5.785e9
CLASSES = ['E', 'S', 'W', 'R']


def recording_names():
    names = {}
    for c in CLASSES:
        for i in range(1, 5):
            names[(c, i)] = f'{c}{i}' if c == 'E' else f'{c}{i}_P1'
    return names


def load(name, skip, max_packets, sc_step):
    H = np.load(os.path.join('npy', name + '.npy'))
    counts = np.load(os.path.join('npy', name + '_antcount.npy'))
    valid = np.load(os.path.join('npy', 'valid_subcarriers.npy'))
    idx = np.flatnonzero(valid)[::sc_step]
    H = H[counts == counts.max()][skip:skip + max_packets][:, :, idx]
    freqs = (idx - valid.size // 2) * SUBCARRIER_SPACING
    return H.astype(np.complex64), freqs


def featurize(H, wins, fn):
    return np.stack([fn(H[a:b]) for a, b in wins])


def mask_configs(args):
    return [(k, s, o, b) for k in args.kinds for s in args.strengths
            for o in args.omins for b in args.betas]


def cfg_name(cfg):
    k, s, o, b = cfg
    return f'{k}-{s}-Omin{o}-beta{b}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snr', type=float, default=20.0)
    ap.add_argument('--skip', type=int, default=300)
    ap.add_argument('--max-packets', type=int, default=12000)
    ap.add_argument('--sc-step', type=int, default=4, help='keep every n-th subcarrier')
    ap.add_argument('--win', type=int, default=256)
    ap.add_argument('--hop', type=int, default=128)
    ap.add_argument('--kinds', nargs='+', default=['sinusoidal', 'reflection'])
    ap.add_argument('--strengths', nargs='+', default=['medium', 'strong'])
    ap.add_argument('--omins', nargs='+', type=float, default=[0.1, 0.3])
    ap.add_argument('--betas', nargs='+', type=float, default=[0.0025],
                    help='mask smoothing factor: 0.0025 = thesis (slow), larger = faster masks')
    ap.add_argument('--alpha', type=float, default=0.025, help='mask random-walk step (thesis 0.025)')
    ap.add_argument('--tag', default='', help='suffix for output file names')
    ap.add_argument('--trees', type=int, default=200)
    args = ap.parse_args()
    os.makedirs('results', exist_ok=True)

    names = recording_names()
    cfgs = mask_configs(args)
    feats = {}                                  # feats[condition][(class, rec)] = (n_win, n_feat)
    t0 = time.time()
    for n_rec, ((c, i), name) in enumerate(names.items()):
        H, freqs = load(name, args.skip, args.max_packets, args.sc_step)
        wins = windows(H.shape[0], args.win, args.hop)
        p_sig = float(np.mean(np.abs(H) ** 2))
        rng = np.random.default_rng(1000 + n_rec)
        Hn, _ = add_noise(H, args.snr, p_sig, rng)
        feats.setdefault('clean_amp', {})[(c, i)] = featurize(Hn, wins, amplitude_features)
        feats.setdefault('clean_ratio', {})[(c, i)] = featurize(Hn, wins, ratio_features)
        for cfg in cfgs:
            kind, strength, o_min, beta = cfg
            O = make_mask(kind, strength, freqs, H.shape[0], rng, BANDWIDTH, CARRIER,
                          o_min=o_min, alpha=args.alpha, beta=beta).astype(np.complex64)[:, None, :]
            Y, sigma2 = add_noise(H * O, args.snr, p_sig, rng)
            key = cfg_name(cfg)
            feats.setdefault(key + '|obf_amp', {})[(c, i)] = featurize(Y, wins, amplitude_features)
            feats.setdefault(key + '|obf_ratio', {})[(c, i)] = featurize(Y, wins, ratio_features)
            for method in ['division', 'lmmse']:
                Hh = deobfuscate(Y, O, method, sigma2, p_sig)
                feats.setdefault(f'{key}|deobf_{method}', {})[(c, i)] = featurize(Hh, wins, amplitude_features)
        print(f'[{time.time() - t0:5.0f}s] features done for {name} ({len(wins)} windows)')

    def xy(cond, recs):
        X = np.concatenate([feats[cond][r] for r in recs])
        y = np.concatenate([[r[0]] * len(feats[cond][r]) for r in recs])
        return X, y

    def fit(cond, recs):
        X, y = xy(cond, recs)
        clf = RandomForestClassifier(n_estimators=args.trees, n_jobs=-1, random_state=0)
        return clf.fit(X, y)

    def score(clf, cond, recs):
        X, y = xy(cond, recs)
        p = clf.predict(X)
        return accuracy_score(y, p), f1_score(y, p, average='macro')

    rows = []
    for fold in range(1, 5):
        test = [(c, fold) for c in CLASSES]
        train = [(c, i) for c in CLASSES for i in range(1, 5) if i != fold]
        m_amp = fit('clean_amp', train)
        m_ratio = fit('clean_ratio', train)
        base_acc, base_f1 = score(m_amp, 'clean_amp', test)
        ratio_acc, ratio_f1 = score(m_ratio, 'clean_ratio', test)
        rows.append(dict(fold=fold, mask='none', metric='clean', acc=base_acc, f1=base_f1))
        rows.append(dict(fold=fold, mask='none', metric='clean_ratio', acc=ratio_acc, f1=ratio_f1))
        for cfg in cfgs:
            key = cfg_name(cfg)
            res = {
                'attacker_naive': score(m_amp, key + '|obf_amp', test),
                'attacker_retrain': score(fit(key + '|obf_amp', train), key + '|obf_amp', test),
                'attacker_ratio': score(m_ratio, key + '|obf_ratio', test),
                'legit_division': score(m_amp, key + '|deobf_division', test),
                'legit_lmmse': score(m_amp, key + '|deobf_lmmse', test),
                'legit_retrain': score(fit(key + '|deobf_division', train), key + '|deobf_division', test),
            }
            for metric, (acc, f1) in res.items():
                rows.append(dict(fold=fold, mask=key, metric=metric, acc=acc, f1=f1))
        print(f'fold {fold}: clean accuracy {base_acc:.3f}')

    with open(f'results/har_results{args.tag}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['fold', 'mask', 'metric', 'acc', 'f1'])
        w.writeheader()
        w.writerows(rows)

    # ---- summary table (mean over folds) ----
    def mean(mask, metric, field='acc'):
        return np.mean([r[field] for r in rows if r['mask'] == mask and r['metric'] == metric])

    metrics = ['attacker_naive', 'attacker_retrain', 'attacker_ratio', 'legit_division', 'legit_lmmse', 'legit_retrain']
    print(f'\nSNR {args.snr:g} dB, accuracy averaged over 4 folds (chance = 0.25)')
    print(f'clean (amplitude): {mean("none", "clean"):.3f}   clean (ratio): {mean("none", "clean_ratio"):.3f}')
    header = f'{"mask":44s}' + ''.join(f'{m:>18s}' for m in metrics)
    print(header)
    for cfg in cfgs:
        key = cfg_name(cfg)
        print(f'{key:44s}' + ''.join(f'{mean(key, m):18.3f}' for m in metrics))

    # ---- figure ----
    make_figure(f'results/har_results{args.tag}.csv',
                f'results/fig4_har_accuracy{args.tag}.png', args.snr)
    print(f'\nsaved results/har_results{args.tag}.csv and results/fig4_har_accuracy{args.tag}.png')


if __name__ == '__main__':
    main()
