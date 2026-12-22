"""Dataset settings shared by all experiment scripts.

Choose the dataset with  --dataset ax  (default) or  --dataset ac  on the
command line of any experiment script, e.g.
    python run_har_experiment.py --dataset ac
    python run_mimo_countermeasure.py --dataset ac
    python run_cnn_attacker.py --dataset ac

ax : IEEE 802.11ax dataset (Meneghello et al., AX-CSI), channel 157, 80 MHz,
     1024 subcarriers, 4 RX antennas, 7.5 ms, one room, 4 recordings per
     activity -> 4 folds, each fold holds out one recording.
ac : IEEE 802.11ac dataset (Meneghello et al., Nexmon, SHARP), channel 42,
     80 MHz, 256 subcarriers (242 used), 4 monitor antennas, 6 ms.
     One recording per activity per campaign: each fold holds out one
     campaign (a different day / setup), a harder test than ax.
     Campaigns used: --ac-setups (default 1a 1b 1c 1d; 1e has no S file).
"""
import sys

CLASSES = ['E', 'S', 'W', 'R']


def _arg(flag, default, n=1):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        vals = []
        for v in sys.argv[i + 1:]:
            if v.startswith('--'):
                break
            vals.append(v)
        return vals if n > 1 else vals[0]
    return default


DATASET = _arg('--dataset', 'ax')

if DATASET == 'ax':
    NPY_DIR = 'npy'
    TAG = ''
    SUBCARRIER_SPACING = 78.125e3
    BANDWIDTH = 80e6
    CARRIER = 5.785e9                       # channel 157
    PACKET_INTERVAL = 7.5e-3
    SC_STEP_HAR, SC_STEP_MIMO = 4, 2
    RECORDINGS = {(c, i): (f'{c}{i}' if c == 'E' else f'{c}{i}_P1')
                  for c in CLASSES for i in range(1, 5)}
elif DATASET == 'ac':
    NPY_DIR = 'npy_ac'
    TAG = '_ac'
    SUBCARRIER_SPACING = 312.5e3
    BANDWIDTH = 80e6
    CARRIER = 5.21e9                        # channel 42
    PACKET_INTERVAL = 6e-3
    SC_STEP_HAR, SC_STEP_MIMO = 1, 1
    AC_SETUPS = _arg('--ac-setups', ['1a', '1b', '1c', '1d'], n=2)
    RECORDINGS = {(c, i + 1): f'AR{s}_{c}' for c in CLASSES for i, s in enumerate(AC_SETUPS)}
else:
    raise SystemExit(f'unknown --dataset {DATASET} (use ax or ac)')

N_FOLDS = max(i for _, i in RECORDINGS)


def folds():
    """[(fold, test recordings, train recordings)], one held-out recording index per fold."""
    out = []
    for f in range(1, N_FOLDS + 1):
        test = [(c, f) for c in CLASSES]
        train = [(c, i) for c in CLASSES for i in range(1, N_FOLDS + 1) if i != f]
        out.append((f, test, train))
    return out


def add_args(ap):
    """Register the dataset options so argparse accepts them."""
    ap.add_argument('--dataset', default='ax', choices=['ax', 'ac'])
    ap.add_argument('--ac-setups', nargs='+', default=None)
