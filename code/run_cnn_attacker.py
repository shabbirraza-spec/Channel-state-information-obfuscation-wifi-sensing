"""Experiment 4: a deep-learning (CNN) attacker against every defence.

Same data, masks, precoders, noise, windows and 4-fold cross-validation by
recording as run_har_experiment.py and run_mimo_countermeasure.py, but the
classifier is a small 2-D convolutional network that learns its own features
from the CSI time-frequency image instead of hand-crafted features + random forest.

Defences (option --designs):
  none             : no protection (upper bound)
  slowmask         : single-antenna mask, slow walk (alpha=0.025, beta=0.0025)
  fastmask         : single-antenna mask, fast walk (alpha=beta=0.5)
  orthogonal       : two-antenna orthogonal secret precoder
  orthogonal+mask  : orthogonal precoder + fast mask (full countermeasure)

Models, all CNNs (C- prefix = CNN version of the attacker classes in the paper):
  C-A1 naive            : trained on clean amplitude, tested on protected CSI
  C-A2 retrained        : trained and tested on protected amplitude
  C-A3 ratio            : trained on clean CSI ratio, tested on protected ratio
  C-A4 ratio retrained  : trained and tested on protected CSI ratio
  legit                 : trained and tested on the legitimate receiver's estimate
                          (mask removed and/or precoder inverted)

Input images (per window of 256 frames, time averaged by 2 -> 128 steps,
subcarriers averaged into 32 groups):
  amplitude : log |H| per receive antenna, per-packet gain removed  -> 4 x 128 x 32
  ratio     : log|H_a/H_0| and phase(H_a/H_0), a = 1..3            -> 6 x 128 x 32

Install once:   pip install torch
Usage (same folder as the other scripts):
    python run_cnn_attacker.py
    python run_cnn_attacker.py --epochs 30 --seeds 0 1 2
Outputs: results/cnn_results.csv and a summary table on screen.
Runtime on a laptop CPU: roughly 30-90 minutes with the defaults.
"""
import argparse
import csv
import os
import time
import zlib
import numpy as np
import torch
import torch.nn as nn

from obfuscation import add_noise, make_mask
from har_features import windows
from run_har_experiment import load, recording_names, CLASSES, BANDWIDTH, CARRIER
from run_mimo_countermeasure import precoder, legit_recover
import dataset_config as DS

N_GROUPS = 32
T_POOL = 2
LABEL = {c: k for k, c in enumerate(CLASSES)}


# ----------------------------------------------------------------------------
# Input images
# ----------------------------------------------------------------------------
def _group(x, n_groups=N_GROUPS):
    """Average adjacent subcarriers into groups. x: (K, C, S) -> (K, C, G)."""
    K, C, S = x.shape
    gs = S // n_groups
    return x[:, :, :gs * n_groups].reshape(K, C, n_groups, gs).mean(-1)


def _pool_time(x, p=T_POOL):
    """Average p consecutive packets. x: (K, C, G) -> (K//p, C, G)."""
    K = (x.shape[0] // p) * p
    return x[:K].reshape(K // p, p, *x.shape[1:]).mean(1)


def amp_series(H):
    """Per-packet amplitude image of a whole recording: (K', A, G), float32."""
    a = np.abs(H)
    a = a / (a.mean(axis=2, keepdims=True) + 1e-12)       # remove per-packet gain (AGC)
    return _pool_time(np.log(_group(a) + 1e-6)).astype(np.float32)


def ratio_series(H):
    """CSI ratio of antennas 1..3 to antenna 0: (K', 6, G), float32."""
    R = _group(H[:, 1:, :] / (H[:, :1, :] + 1e-12))       # complex mean per group
    mag = np.log(np.abs(R) + 1e-6)
    ph = np.unwrap(np.angle(R), axis=0)
    return _pool_time(np.concatenate([mag, ph], axis=1)).astype(np.float32)


def cut_windows(series, wins):
    """Slice windows (in pooled time) and remove each window's time mean.
    Returns (N, C, T, G)."""
    out = []
    for a, b in wins:
        w = series[a // T_POOL:b // T_POOL]                # (T, C, G)
        w = w - w.mean(axis=0, keepdims=True)
        out.append(np.transpose(w, (1, 0, 2)))
    return np.stack(out).astype(np.float32)


# ----------------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------------
class SmallCNN(nn.Module):
    def __init__(self, in_ch, n_classes=4):
        super().__init__()
        def block(i, o, k):
            return nn.Sequential(nn.Conv2d(i, o, k, padding=(k[0] // 2, k[1] // 2)),
                                 nn.BatchNorm2d(o), nn.ReLU())
        self.net = nn.Sequential(
            block(in_ch, 32, (5, 3)), nn.MaxPool2d(2),
            block(32, 64, (5, 3)), nn.MaxPool2d(2),
            block(64, 64, (3, 3)), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.3), nn.Linear(64, n_classes))

    def forward(self, x):
        return self.net(x)


class Model:
    """CNN + the per-channel standardisation learned on its training set."""

    def __init__(self, X, y, args, seed):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.mu = X.mean(axis=(0, 2, 3), keepdims=True)
        self.sd = X.std(axis=(0, 2, 3), keepdims=True) + 1e-6
        Xt = torch.from_numpy((X - self.mu) / self.sd)
        yt = torch.from_numpy(y)
        self.net = SmallCNN(X.shape[1])
        opt = torch.optim.AdamW(self.net.parameters(), lr=args.lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        loss_fn = nn.CrossEntropyLoss()
        self.net.train()
        for _ in range(args.epochs):
            perm = rng.permutation(len(Xt))
            for s in range(0, len(perm), args.batch):
                idx = torch.from_numpy(perm[s:s + args.batch])
                xb = Xt[idx]
                if args.augment:                          # random time shift (circular)
                    xb = torch.roll(xb, int(rng.integers(0, xb.shape[2])), dims=2)
                opt.zero_grad()
                loss_fn(self.net(xb), yt[idx]).backward()
                opt.step()
            sched.step()
        self.net.eval()

    @torch.no_grad()
    def predict(self, X):
        Xt = torch.from_numpy((X - self.mu) / self.sd)
        return torch.cat([self.net(Xt[s:s + 256]).argmax(1)
                          for s in range(0, len(Xt), 256)]).numpy()


# ----------------------------------------------------------------------------
# Data for one defence
# ----------------------------------------------------------------------------
def build(design, args):
    """Returns data[cond][(class, rec)] = (N, C, T, G) for cond in obf_amp, obf_ratio, legit."""
    data = {'obf_amp': {}, 'obf_ratio': {}, 'legit': {}}
    for n_rec, ((c, i), name) in enumerate(recording_names().items()):
        H1, freqs = load(name, args.skip, args.max_packets, args.sc_step)
        S = (H1.shape[2] // 2) * 2
        H1, freqs = H1[:, :, :S], freqs[:S]
        wins = windows(H1.shape[0], args.win, args.hop)
        p_sig = float(np.mean(np.abs(H1) ** 2))
        rng = np.random.default_rng(3000 + 97 * n_rec + zlib.crc32(design.encode()) % 1000)

        prec = design.split('+')[0] if design.startswith('orthogonal') else None
        if design in ('slowmask', 'fastmask') or design.endswith('+mask'):
            slow = design == 'slowmask'
            O = make_mask(args.mask_kind, args.mask_strength, freqs, H1.shape[0], rng,
                          BANDWIDTH, CARRIER, o_min=args.omin,
                          alpha=0.025 if slow else args.alpha,
                          beta=0.0025 if slow else args.beta).astype(np.complex64)[:, None, :]
        else:
            O = None

        if prec:
            o = precoder(prec, H1.shape[0], S, rng)
            H2 = np.roll(H1, -1, axis=1)                  # emulated second TX antenna
            Y = H1 * o[:, None, 0, :] + H2 * o[:, None, 1, :]
        else:
            Y = H1.copy()
        if O is not None:
            Y = Y * O
        Y, _ = add_noise(Y, args.snr, p_sig, rng)
        Z = Y / O if O is not None else Y                 # legitimate side removes the mask
        Hhat = legit_recover(Z, o)[0] if prec else Z

        data['obf_amp'][(c, i)] = cut_windows(amp_series(Y), wins)
        data['obf_ratio'][(c, i)] = cut_windows(ratio_series(Y), wins)
        data['legit'][(c, i)] = cut_windows(amp_series(Hhat), wins)
    return data


def xy(data, cond, recs):
    X = np.concatenate([data[cond][r] for r in recs])
    y = np.concatenate([[LABEL[r[0]]] * len(data[cond][r]) for r in recs]).astype(np.int64)
    return X, y


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snr', type=float, default=20.0)
    DS.add_args(ap)
    ap.add_argument('--skip', type=int, default=300)
    ap.add_argument('--max-packets', type=int, default=12000)
    ap.add_argument('--sc-step', type=int, default=DS.SC_STEP_MIMO)
    ap.add_argument('--win', type=int, default=256)
    ap.add_argument('--hop', type=int, default=128)
    ap.add_argument('--designs', nargs='+',
                    default=['none', 'slowmask', 'fastmask', 'orthogonal', 'orthogonal+mask'])
    ap.add_argument('--mask-kind', default='reflection')
    ap.add_argument('--mask-strength', default='strong')
    ap.add_argument('--omin', type=float, default=0.3)
    ap.add_argument('--alpha', type=float, default=0.5)
    ap.add_argument('--beta', type=float, default=0.5)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--no-augment', dest='augment', action='store_false')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0])
    ap.add_argument('--threads', type=int, default=os.cpu_count())
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs('results', exist_ok=True)
    t0 = time.time()

    def log(msg):
        print(f'[{time.time() - t0:6.0f}s] {msg}', flush=True)

    # clean models (C-A1 and C-A3 are clean-trained) come from design 'none'
    clean = build('none', args)
    log('clean data ready')
    folds = DS.folds()
    clean_models = {}
    rows = []
    for seed in args.seeds:
        for fold, test, train in folds:
            m_amp = Model(*xy(clean, 'obf_amp', train), args, seed)
            m_rat = Model(*xy(clean, 'obf_ratio', train), args, seed)
            clean_models[(seed, fold)] = (m_amp, m_rat)
            for metric, m, cond in [('clean', m_amp, 'obf_amp'), ('clean_ratio', m_rat, 'obf_ratio')]:
                X, y = xy(clean, cond, test)
                rows.append(dict(seed=seed, fold=fold, design='none', metric=metric,
                                 acc=float(np.mean(m.predict(X) == y))))
            log(f'seed {seed} fold {fold}: clean {rows[-2]["acc"]:.3f}, ratio {rows[-1]["acc"]:.3f}')

    for design in [d for d in args.designs if d != 'none']:
        data = build(design, args)
        log(f'{design}: data ready')
        for seed in args.seeds:
            for fold, test, train in folds:
                m_amp, m_rat = clean_models[(seed, fold)]
                res = {}
                X, y = xy(data, 'obf_amp', test)
                res['C-A1 naive'] = np.mean(m_amp.predict(X) == y)
                res['C-A2 retrained'] = np.mean(Model(*xy(data, 'obf_amp', train), args, seed).predict(X) == y)
                X, y = xy(data, 'obf_ratio', test)
                res['C-A3 ratio'] = np.mean(m_rat.predict(X) == y)
                res['C-A4 ratio retrained'] = np.mean(Model(*xy(data, 'obf_ratio', train), args, seed).predict(X) == y)
                X, y = xy(data, 'legit', test)
                res['legit clean-trained'] = np.mean(m_amp.predict(X) == y)
                res['legit retrained'] = np.mean(Model(*xy(data, 'legit', train), args, seed).predict(X) == y)
                for metric, acc in res.items():
                    rows.append(dict(seed=seed, fold=fold, design=design, metric=metric, acc=float(acc)))
                log(f'{design} seed {seed} fold {fold}: ' +
                    ', '.join(f'{k} {v:.3f}' for k, v in res.items()))
        del data

    with open(f'results/cnn_results{DS.TAG}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['seed', 'fold', 'design', 'metric', 'acc'])
        w.writeheader()
        w.writerows(rows)

    def ms(design, metric):
        v = [r['acc'] for r in rows if r['design'] == design and r['metric'] == metric]
        return 100 * np.mean(v), 100 * np.std(v)

    metrics = ['C-A1 naive', 'C-A2 retrained', 'C-A3 ratio', 'C-A4 ratio retrained',
               'legit clean-trained', 'legit retrained']
    print(f'\nCNN, dataset {DS.DATASET}, SNR {args.snr:g} dB, accuracy % (mean +- std over folds and seeds), chance = 25')
    print(f'clean amplitude {ms("none", "clean")[0]:.1f} +- {ms("none", "clean")[1]:.1f}   '
          f'clean ratio {ms("none", "clean_ratio")[0]:.1f} +- {ms("none", "clean_ratio")[1]:.1f}')
    print(f'{"defence":18s}' + ''.join(f'{m:>22s}' for m in metrics))
    for d in [d for d in args.designs if d != 'none']:
        print(f'{d:18s}' + ''.join(f'{ms(d, m)[0]:15.1f} +-{ms(d, m)[1]:4.1f}' for m in metrics))
    print(f'\nsaved results/cnn_results{DS.TAG}.csv')


if __name__ == '__main__':
    main()
