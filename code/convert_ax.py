"""Convert SHARPax .mat files into compact NumPy arrays.

Each .mat file holds `cores`: one entry per packet, each with 4 receive
antennas, each with one spatial stream of 1024 complex CFR values.

Output per file:  <name>.npy  with shape (packets, 4 antennas, 1024 subcarriers),
complex64 (half the memory of the original complex128).
Also writes valid_subcarriers.npy (True where the CFR is not always zero).

Usage (run in the folder with the .mat files):
    python convert_ax.py            -> converts every .mat file
    python convert_ax.py E1.mat     -> converts one file
"""
import sys
import glob
import os
import numpy as np
from scipy.io import loadmat


def unwrap(x):
    """Remove the 1x1 MATLAB cell/struct wrappers that loadmat adds."""
    while isinstance(x, np.ndarray) and x.size == 1 and (x.dtype == object or x.dtype.names):
        x = x.flat[0] if x.dtype == object else x.reshape(-1)[0]
    return x


def get_field(x, name):
    x = unwrap(x)
    return unwrap(x[name])


def antenna_cfr(ant):
    """CFR vector (1024 complex values) of one antenna entry."""
    return np.asarray(get_field(get_field(ant, 'nss'), 'data')).ravel()


def load_cfr(path):
    """Return H (packets x antennas x subcarriers) and the antenna count per packet.

    Some packets report fewer antennas (cores) than others. Missing antennas are
    filled with NaN so they can be detected and skipped later.
    """
    cores = loadmat(path)['cores']
    n_packets = cores.shape[1]
    counts = np.array([np.size(cores[0, p]) for p in range(n_packets)])
    n_ant = int(counts.max())
    n_sc = antenna_cfr(cores[0, 0].flat[0]).size
    H = np.full((n_packets, n_ant, n_sc), np.nan + 1j * np.nan, dtype=np.complex64)
    for p in range(n_packets):
        ants = cores[0, p]
        for a in range(np.size(ants)):
            H[p, a] = antenna_cfr(ants.flat[a])
    return H, counts


def main():
    files = sys.argv[1:] or sorted(glob.glob('*.mat'))
    os.makedirs('npy', exist_ok=True)
    valid = None
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        H, counts = load_cfr(f)
        np.save(os.path.join('npy', name + '.npy'), H)
        np.save(os.path.join('npy', name + '_antcount.npy'), counts)
        values, freq = np.unique(counts, return_counts=True)
        print(f'{name}: antennas per packet -> ' +
              ', '.join(f'{v} antennas: {c} packets' for v, c in zip(values, freq)))
        nonzero = np.any(np.nan_to_num(np.abs(H)) > 0, axis=(0, 1))
        valid = nonzero if valid is None else (valid | nonzero)
        print(f'{name}: {H.shape[0]} packets, {H.shape[1]} antennas, '
              f'{H.shape[2]} subcarriers, {nonzero.sum()} non-zero subcarriers')
    np.save(os.path.join('npy', 'valid_subcarriers.npy'), valid)
    print('valid subcarriers overall:', int(valid.sum()))


if __name__ == '__main__':
    main()
