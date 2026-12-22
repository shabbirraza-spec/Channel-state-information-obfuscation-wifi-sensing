"""Lightweight features for Wi-Fi human activity recognition (HAR) from CSI windows.

Two feature families:
  amplitude_features : what a typical attacker (or legitimate receiver) uses,
                       |H| normalised per packet, grouped subcarriers, time
                       statistics + Doppler band powers.
  ratio_features     : CSI ratio between receive antennas, H_a / H_0. Because a
                       transmitter-side mask O multiplies every receive antenna
                       in the same way, the ratio cancels it:
                       (H_a O) / (H_0 O) = H_a / H_0.
                       This models a multi-antenna attacker.
"""
import numpy as np

from dataset_config import PACKET_INTERVAL     # s, 7.5 ms (ax) or 6 ms (ac)
BAND_EDGES_HZ = [0.3, 1, 2, 4, 8, 16, 32, 66]


def _group(x, n_groups):
    """Average adjacent subcarriers into n_groups groups. x: (T, C, S)."""
    T, C, S = x.shape
    gs = S // n_groups
    return x[:, :, :gs * n_groups].reshape(T, C, n_groups, gs).mean(-1)


def _ts_features(x):
    """Time-series features of x with shape (T, C, G) -> 1-D vector."""
    x = x - x.mean(axis=0, keepdims=True)
    std = x.std(axis=0)
    T = x.shape[0]
    win = np.hanning(T)[:, None, None]
    spec = np.abs(np.fft.rfft(x * win, axis=0)) ** 2
    freqs = np.fft.rfftfreq(T, d=PACKET_INTERVAL)
    total = spec[1:].sum(axis=0) + 1e-12
    bands = []
    for lo, hi in zip(BAND_EDGES_HZ[:-1], BAND_EDGES_HZ[1:]):
        sel = (freqs >= lo) & (freqs < hi)
        bands.append(spec[sel].sum(axis=0) / total)
    bands = np.stack(bands)                   # (B, C, G)
    return np.concatenate([np.log(std + 1e-9).ravel(), np.log(bands + 1e-9).ravel()])


def amplitude_features(Hw, n_groups=32):
    """Hw: complex window (T packets, A antennas, S subcarriers)."""
    amp = np.abs(Hw)
    amp = amp / (amp.mean(axis=2, keepdims=True) + 1e-12)   # remove per-packet gain (AGC)
    return _ts_features(_group(amp, n_groups))


def ratio_features(Hw, n_groups=32):
    """CSI-ratio features between antenna a>0 and antenna 0."""
    R = Hw[:, 1:, :] / (Hw[:, :1, :] + 1e-12)
    R = _group(R, n_groups)                                  # complex average per group
    mag = np.log(np.abs(R) + 1e-9)
    phase = np.unwrap(np.angle(R), axis=0)
    return np.concatenate([_ts_features(mag), _ts_features(phase)])


def windows(n_packets, length, hop):
    starts = range(0, n_packets - length + 1, hop)
    return [(s, s + length) for s in starts]
