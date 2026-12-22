"""CSI obfuscation masks and de-obfuscation methods.

Masks follow Raza, PhD thesis (Univ. Brescia, 2026), Sec. 4.7:
  - sinusoidal mask (Eq. 4.9), N = 3 components
  - reflection mask (Eq. 4.10), N = 2 virtual reflections
  - parameters evolve per packet as a clipped Markov walk (Eq. 4.11)
    smoothed by an exponential filter (Eq. 4.12)

The journal extension adds:
  - noise injected AFTER the mask (Y = H*O + n), so the notch effect appears
  - a minimum-amplitude ("notch-aware") constraint on the mask, O_min
  - an LMMSE (Wiener) de-obfuscator in addition to plain division
"""
import numpy as np

C = 299_792_458.0

STRENGTHS = {
    'sinusoidal': {
        'weak':   {'a': [(0.1, 0.2)] * 3},
        'medium': {'a': [(0.2, 0.3)] * 3},
        'strong': {'a': [(0.3, 0.4)] * 3},
    },
    'reflection': {
        'weak':   {'a': [(0.2, 0.4), (0.1, 0.2)]},
        'medium': {'a': [(0.4, 0.6), (0.2, 0.3)]},
        'strong': {'a': [(0.6, 0.8), (0.2, 0.4)]},
    },
}


def markov_walk(n, lo, hi, rng, alpha=0.025, beta=0.0025):
    """Eq. 4.11-4.12: clipped random walk, then exponential smoothing."""
    span = hi - lo
    raw = np.empty(n)
    out = np.empty(n)
    raw_k = rng.uniform(lo, hi)
    out_k = raw_k
    for k in range(n):
        raw_k = np.clip(raw_k + alpha * rng.uniform(-1, 1) * span / 2, lo, hi)
        out_k = (1 - beta) * out_k + beta * raw_k
        raw[k] = raw_k
        out[k] = out_k
    return out


def clip_modulus(O, o_min, o_max):
    """Clip |O| into [o_min, o_max] and keep the phase."""
    mag = np.abs(O)
    scale = np.clip(mag, o_min, o_max) / np.maximum(mag, 1e-12)
    return O * scale


def make_mask(kind, strength, freqs_hz, n_packets, rng, bandwidth_hz,
              carrier_hz=5.785e9, o_min=0.1, o_max=1.9, alpha=0.025, beta=0.0025):
    """Return the mask O with shape (n_packets, n_subcarriers)."""
    amp_ranges = STRENGTHS[kind][strength]['a']
    f = freqs_hz[None, :]
    O = np.ones((n_packets, freqs_hz.size), dtype=np.complex128)
    if kind == 'sinusoidal':
        for n, (lo, hi) in enumerate(amp_ranges, start=1):
            a = markov_walk(n_packets, lo, hi, rng, alpha, beta)[:, None]
            phi = markov_walk(n_packets, -np.pi, np.pi, rng, alpha, beta)[:, None]
            O += a * np.sin(n * 2 * np.pi * f / bandwidth_hz + phi)
    elif kind == 'reflection':
        wavelength = C / carrier_hz
        bases = [3.0, 9.0]                       # metres, thesis Table 4.2
        for (lo, hi), d0 in zip(amp_ranges, bases):
            a = markov_walk(n_packets, lo, hi, rng, alpha, beta)[:, None]
            delta = markov_walk(n_packets, d0, d0 + wavelength, rng, alpha, beta)[:, None]
            O += a * np.exp(-2j * np.pi * (carrier_hz + f) * delta / C)
    else:
        raise ValueError(kind)
    return clip_modulus(O, o_min, o_max)


def add_noise(Y, snr_db, ref_power, rng):
    """Add complex Gaussian noise at the given SNR relative to ref_power."""
    sigma2 = ref_power / 10 ** (snr_db / 10)
    noise = np.sqrt(sigma2 / 2) * (rng.standard_normal(Y.shape) + 1j * rng.standard_normal(Y.shape))
    return Y + noise, sigma2


def deobfuscate(Y, O, method='division', sigma2=None, signal_power=None):
    """Recover H from Y = H*O + n, knowing the mask O (shared secret)."""
    if method == 'division':
        return Y / O
    if method == 'lmmse':
        # Per-subcarrier LMMSE with prior E|H|^2 = signal_power
        g = np.conj(O) * signal_power / (np.abs(O) ** 2 * signal_power + sigma2)
        return g * Y
    raise ValueError(method)


def nmse_db(estimate, reference, axis=-1):
    err = np.sum(np.abs(estimate - reference) ** 2, axis=axis)
    ref = np.sum(np.abs(reference) ** 2, axis=axis)
    return 10 * np.log10(np.mean(err / ref))
