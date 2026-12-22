# Transmitter-Side CSI Obfuscation for Privacy-Preserving Wi-Fi Sensing

Code, results and paper source for:

> S. Raza, "Transmitter-Side CSI Obfuscation for Privacy-Preserving Wi-Fi Sensing:
> The Notch Effect, Adaptive and Multi-Antenna Attacks, and a Two-Antenna
> Countermeasure," manuscript in preparation.

The study uses the public IEEE 802.11ax CSI dataset of Meneghello et al.
(channel 157, 80 MHz, 4 receive antennas; activities E, S, W, R).
The dataset is **not** included in this repository; download it from its
original source and cite it.

## Contents

| Path | What it does |
|---|---|
| `code/convert_ax.py` | Converts the dataset `.mat` files to NumPy arrays (`npy/`) |
| `code/plot_cfr.py` | Amplitude overview of the measured CSI |
| `code/obfuscation.py` | Masks (sinusoidal, reflection), Markov parameter walk, noise, de-obfuscation (division, LMMSE), NMSE |
| `code/run_notch_experiment.py` | Notch-effect experiment (Figs. 1-3) |
| `code/plot_notch.py` | Paper-style versions of Figs. 1-3 |
| `code/har_features.py` | Amplitude and CSI-ratio features for activity recognition |
| `code/run_har_experiment.py` | Attackers A1-A4 and legitimate receivers (Fig. 4, Tables III-IV) |
| `code/plot_har.py` | Bar charts for the HAR results |
| `code/run_mimo_countermeasure.py` | Two-antenna secret precoding (Figs. 5-6, Table V) |
| `paper/` | LaTeX source (IEEEtran) and figures |
| `results/` | CSV outputs and run logs |

## Setup

Python 3.10 or newer.

```
pip install -r requirements.txt
```

## Reproducing the results

Run all commands from the folder that contains the dataset `.mat` files,
with the scripts next to them (or adjust the paths).

```
python convert_ax.py                 # creates npy/
python run_notch_experiment.py       # notch effect, Figs. 1-3
python plot_notch.py                 # paper-style Figs. 1-3
python run_har_experiment.py         # slow masks, Fig. 4 and Table III
python run_har_experiment.py --alpha 0.5 --betas 0.5 --tag fast   # fast masks
python run_mimo_countermeasure.py    # countermeasure, Figs. 5-6 and Table V
```

Main settings: SNR 20 dB, 12,000 packets per recording after skipping 300,
windows of 256 frames with hop 128, random forest with 200 trees,
4-fold cross-validation by recording.

<!-- TODO: replace the command list with the exact commands used for every
     table and figure, including the beta sweep. -->

## Licence

All rights reserved until publication. A licence (e.g. MIT for code)
will be added when the repository is made public.
