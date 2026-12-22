# Transmitter-Side CSI Obfuscation for Privacy-Preserving Wi-Fi Sensing

Code, results and paper source for:

> S. Raza, "Transmitter-Side CSI Obfuscation for Privacy-Preserving Wi-Fi Sensing:
> The Notch Effect, Adaptive and Multi-Antenna Attacks, and a Two-Antenna
> Countermeasure," manuscript in preparation.

The study uses two public CSI datasets by Meneghello et al. (IEEE DataPort):
- IEEE 802.11ax CSI dataset for human activity recognition (doi 10.21227/7bd6-xs14):
  channel 157, 80 MHz, 4 receive antennas, activities E, S, W, R.
- CSI dataset for wireless human sensing on 80 MHz Wi-Fi channels, 802.11ac
  (doi 10.21227/xbhv-f125): setup 1, campaigns 1a-1d, activities E, S, W, R.

The datasets are **not** included in this repository; download them from the
original source and cite them.

## Contents

| Path | What it does |
|---|---|
| `code/convert_ax.py` | Converts the 802.11ax `.mat` files to NumPy arrays (`npy/`) |
| `code/convert_ac.py` | Converts the 802.11ac `.mat` files to NumPy arrays (`npy_ac/`) |
| `code/dataset_config.py` | Dataset settings; every experiment accepts `--dataset ax` or `--dataset ac` |
| `code/plot_cfr.py` | Amplitude overview of the measured CSI |
| `code/obfuscation.py` | Masks (sinusoidal, reflection), Markov parameter walk, noise, de-obfuscation (division, LMMSE), NMSE |
| `code/run_notch_experiment.py` | Notch-effect experiment (Figs. 1-3) |
| `code/plot_notch.py` | Paper-style versions of Figs. 1-3 |
| `code/har_features.py` | Amplitude and CSI-ratio features for activity recognition |
| `code/run_har_experiment.py` | Attackers A1-A4 and legitimate receivers (Fig. 4, Tables III-IV) |
| `code/plot_har.py` | Bar charts for the HAR results |
| `code/run_mimo_countermeasure.py` | Two-antenna secret precoding (Fig. 2, Table IV) |
| `code/run_cnn_attacker.py` | CNN attacker against every defence (Table V) |
| `paper/` | LaTeX source (IEEEtran) and figures |
| `results/` | CSV outputs and run logs |

## Setup

Python 3.10 or newer.

```
pip install -r requirements.txt
```

## Reproducing the results

Folder layout:
```
csi_experiments/
    dataset/            802.11ac dataset (AR-1a, AR-1b, ...)
    processed_files/    802.11ax .mat files + the scripts in code/
```
Run from `processed_files`:

```
python convert_ax.py                                  # 802.11ax -> npy/
python convert_ac.py --src "../dataset"               # 802.11ac -> npy_ac/

python run_notch_experiment.py                        # notch effect (802.11ax)
python plot_notch.py

python run_har_experiment.py                          # slow masks, 802.11ax
python run_har_experiment.py --dataset ac             # slow masks, 802.11ac
python run_mimo_countermeasure.py                     # countermeasure, 802.11ax
python run_mimo_countermeasure.py --dataset ac        # countermeasure, 802.11ac
python run_cnn_attacker.py --dataset ac --designs none slowmask orthogonal+mask
```

802.11ac outputs end in `_ac` (e.g. `results/mimo_results_ac.csv`).
Main settings: SNR 20 dB, 12,000 packets per recording after skipping 300,
windows of 256 frames with hop 128, random forest with 200 trees,
4-fold cross-validation by recording (802.11ac: by day).

<!-- TODO: add the exact commands used for the mask-speed table (beta sweep and alpha 0.5). -->

## Licence

All rights reserved until publication. A licence (e.g. MIT for code)
will be added when the repository is made public.
