"""Quick look at the converted CFR: amplitude over subcarriers and over time.

Usage:  python plot_cfr.py npy/E1.npy npy/W1_P1.npy
"""
import sys
import numpy as np
import matplotlib.pyplot as plt

valid = np.load('npy/valid_subcarriers.npy')
files = sys.argv[1:]

fig, axes = plt.subplots(2, len(files), figsize=(6 * len(files), 7), squeeze=False)
for col, f in enumerate(files):
    H = np.load(f)[:, :, valid]
    counts = np.load(f.replace(".npy", "_antcount.npy"))
    H = H[counts == counts.max()]                     # keep packets with all antennas
    amp_db = 20 * np.log10(np.abs(H) + 1e-12)

    ax = axes[0, col]
    for a in range(H.shape[1]):
        ax.plot(amp_db[0, a], lw=0.8, label=f'antenna {a}')
    ax.set_title(f'{f}: packet 0')
    ax.set_xlabel('valid subcarrier index')
    ax.set_ylabel('|H| (dB)')
    ax.legend(fontsize=8)

    ax = axes[1, col]
    im = ax.imshow(amp_db[:3000, 0].T, aspect='auto', origin='lower', cmap='viridis')
    ax.set_title('antenna 0, first 3000 packets')
    ax.set_xlabel('packet')
    ax.set_ylabel('valid subcarrier index')
    fig.colorbar(im, ax=ax, label='|H| (dB)')

plt.tight_layout()
plt.savefig('cfr_overview.png', dpi=120)
print('saved cfr_overview.png')
