"""Convert the IEEE 802.11ac CSI dataset (Meneghello et al., Nexmon, 80 MHz) to the
same NumPy format as the 802.11ax data, so every experiment script can use it.

Input  : the dataset folder with sub-folders AR-1a, AR-1b, ... (files ARxy_Z.mat,
         variable 'csi_buff' with shape (N*4, 256): N packets x 4 monitor antennas).
Output : npy_ac/<ARxy_Z>.npy           complex64, shape (N, 4, 256), subcarriers
                                       ordered -128 ... 127 (index 128 = DC)
         npy_ac/<ARxy_Z>_antcount.npy   number of non-empty antennas per packet
         npy_ac/valid_subcarriers.npy   True on the 242 used subcarriers
                                       {-122..-2, 2..122}

Processing, as described in the dataset README / SHARP code:
  1. split the 4 monitor antennas (row layout detected from the data and printed);
  2. put the subcarriers in frequency order -128..127 (FFT order detected and printed);
  3. invert the sign of subcarriers -63 ... 122 (hardware artefact noted in the README).

Usage (from the processed_files folder):
    python convert_ac.py --src "..\\dataset"
    python convert_ac.py --src "..\\dataset" --setups 1a 1b 1c 1d 1e --activities E S W R
"""
import argparse
import glob
import os
import numpy as np
from scipy.io import loadmat

N_ANT = 4
N_SC = 256
K_IDX = np.arange(N_SC) - N_SC // 2                         # -128 ... 127
VALID = ((K_IDX >= -122) & (K_IDX <= -2)) | ((K_IDX >= 2) & (K_IDX <= 122))
FLIP = (K_IDX >= -63) & (K_IDX <= 122)


def row_corr(A, lag, n=2000):
    """Median correlation between amplitude profiles of rows r and r+lag."""
    rows = np.linspace(0, A.shape[0] - lag - 1, min(n, A.shape[0] - lag)).astype(int)
    x, y = A[rows], A[rows + lag]
    x = x - x.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    c = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1) + 1e-12)
    return float(np.median(c))


def detect_layout(raw):
    """'interleaved' (packet0-ant0, packet0-ant1, ...) or 'blocks' (all ant0, then ant1, ...)."""
    A = np.abs(raw)
    c1, c4 = row_corr(A, 1), row_corr(A, N_ANT)
    return ('interleaved' if c4 > c1 + 0.02 else 'blocks'), c1, c4


def detect_fft_order(raw):
    """True if the columns are in FFT order (DC in column 0) and need fftshift."""
    p = np.mean(np.abs(raw) ** 2, axis=0) + 1e-20
    shifted_nulls = np.flatnonzero(~VALID)                  # if already -128..127
    fft_nulls = np.fft.ifftshift(np.arange(N_SC))[shifted_nulls]
    ratio_shifted = p[shifted_nulls].mean() / p.mean()
    ratio_fft = p[fft_nulls].mean() / p.mean()
    return ratio_fft < ratio_shifted, ratio_fft, ratio_shifted


def convert(path, out_dir):
    raw = loadmat(path)['csi_buff']
    n_rows = (raw.shape[0] // N_ANT) * N_ANT
    raw = raw[:n_rows]
    layout, c1, c4 = detect_layout(raw)
    fft_order, r_fft, r_sh = detect_fft_order(raw)
    K = n_rows // N_ANT
    if layout == 'interleaved':
        H = raw.reshape(K, N_ANT, N_SC)
    else:
        H = raw.reshape(N_ANT, K, N_SC).transpose(1, 0, 2)
    if fft_order:
        H = np.fft.fftshift(H, axes=2)
    H = H * np.where(FLIP, -1.0, 1.0)[None, None, :]
    H[:, :, ~VALID] = 0
    counts = (np.abs(H[:, :, VALID]).sum(axis=2) > 0).sum(axis=1)
    name = os.path.splitext(os.path.basename(path))[0]
    np.save(os.path.join(out_dir, name + '.npy'), H.astype(np.complex64))
    np.save(os.path.join(out_dir, name + '_antcount.npy'), counts)
    print(f'{name:12s} packets {K:6d} | rows: {layout:11s} (corr lag1 {c1:.2f}, lag4 {c4:.2f}) | '
          f'columns: {"FFT order -> shifted" if fft_order else "already shifted"} '
          f'(null power {min(r_fft, r_sh):.3f} vs {max(r_fft, r_sh):.3f}) | '
          f'packets with 4 antennas {np.mean(counts == N_ANT):.1%}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.join('..', 'dataset'))
    ap.add_argument('--out', default='npy_ac')
    ap.add_argument('--setups', nargs='+', default=['1a', '1b', '1c', '1d', '1e'])
    ap.add_argument('--activities', nargs='+', default=['E', 'S', 'W', 'R'])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    np.save(os.path.join(args.out, 'valid_subcarriers.npy'), VALID)
    for s in args.setups:
        for a in args.activities:
            hits = sorted(glob.glob(os.path.join(args.src, '**', f'AR{s}_{a}.mat'), recursive=True))
            if not hits:   # some campaigns number their traces: AR1d_C1.mat, AR1d_C2.mat
                hits = sorted(glob.glob(os.path.join(args.src, '**', f'AR{s}_{a}[0-9]*.mat'), recursive=True))
                if hits:
                    print(f'note: AR{s}_{a}.mat not found, using {os.path.basename(hits[0])} saved as AR{s}_{a}')
            if not hits:
                print(f'MISSING: AR{s}_{a}.mat')
                continue
            src = hits[0]
            convert(src, args.out)
            want = os.path.join(args.out, f'AR{s}_{a}')
            got = os.path.join(args.out, os.path.splitext(os.path.basename(src))[0])
            if got != want:
                for ext in ['.npy', '_antcount.npy']:
                    os.replace(got + ext, want + ext)
    print(f'\ndone: files in {args.out}/')


if __name__ == '__main__':
    main()
