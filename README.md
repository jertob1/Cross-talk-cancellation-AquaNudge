# CTC on Raspberry Pi 5 (AquaNudge prototype)

Crosstalk cancellation (CTC) for two small speakers at ±15° and 0.5 m, driven by a Raspberry
Pi 5. It is a prototype for AquaNudge, a water-cooler attachment that plays water sounds while
a bottle fills, and the final project for a 3D Audio course (NYU, Fall 2026). The report is in
`report/report.tex`.

The repo compares two CTC methods, both designed from the KEMAR (D2) HRIRs of SADIE II:

- Method 1, recursive delay-and-subtract: the crosstalk is modelled as a delayed, quieter copy
  of the direct sound, giving the filters `1/(1 ± g z^-τ)` on the mid and side channels.
- Method 2, full inverse: `1/(Hi ± Hc)` computed from the measured HRTFs, limited to
  200 Hz–15 kHz, and applied as FIR filters.

## What is where

| Path | Contents |
|---|---|
| `ctc/hrir.py` | Loads the SADIE II HRIRs, builds the 2×2 speaker-to-ear plant, checks the azimuth convention |
| `ctc/design.py` | Filter design for Method 1 (τ, g) and Method 2 (FIR inverse) |
| `ctc/scene.py` | The synthesized water scene (rain, trickle, fountain, drops, moving splash) placed with HRIRs |
| `ctc/analysis.py` | Fractional-octave smoothing used by the result script |
| `scripts/design_filters.py` | Designs both filters and writes `filters/*_<head>.npy` and `filters/design_<head>.json` |
| `scripts/simulated_results.py` | Separation, coloration and filter effort on three heads; writes `figures/sim_*.png` and `results/simulated_results.json` |
| `scripts/make_demo.py` | Renders the demo (CTC off, then Method 1, then Method 2) as speaker feeds and a headphone version |
| `config.yaml` | Every parameter: geometry, heads, design band, scene, playback devices |
| `tests/` | Azimuth convention, filter stability, H·C ≈ I for Method 2, and the scene placement |

## Results (simulated)

The filters are designed on KEMAR (D2) and tested on three heads: KEMAR itself, a KU100 (D1)
and a human subject (H4). The numbers are the crosstalk relative to the direct sound,
averaged over 200 Hz–4 kHz and both ears. Lower is better.

| | KEMAR (D2), design head | KU100 (D1) | Human (H4) |
|---|---|---|---|
| CTC off | −4.0 dB | −4.5 dB | −4.2 dB |
| Method 1 | −11.4 dB | −9.6 dB | −9.9 dB |
| Method 2 | −21.9 dB | −12.4 dB | −17.9 dB |

Method 2 cancels much more on the design head but loses a lot of that on a different head.
Method 1 gives a steady −10 dB or so on all of them, but above 4 kHz it cancels more than
there is crosstalk to remove, and it colors sounds in the centre. Method 1 needs 12 dB of
headroom and Method 2 needs 16 dB. The full numbers are in `results/simulated_results.json`.

I also tried to measure the system on a real KU100 dummy head, but the results are not
reported (the report explains why). That code is on the `ku100-measurement` branch.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On the Pi, first run `sudo apt install -y libportaudio2 libsndfile1`, then run the scripts
with `CTC_MACHINE=pi`.

## Data (not in git)

Download the SADIE II (University of York) subjects D1 (KU100), D2 (KEMAR) and H4 (human),
and unzip them so that these files exist:

```
data/D1/D1_HRIR_SOFA/D1_48K_24bit_256tap_FIR_SOFA.sofa
data/D2/D2_HRIR_SOFA/D2_48K_24bit_256tap_FIR_SOFA.sofa
data/H4/H4_HRIR_SOFA/H4_48K_24bit_256tap_FIR_SOFA.sofa
```

## Run

From the repo root:

```bash
.venv/bin/python scripts/design_filters.py      # filters/*_D2.*
.venv/bin/python scripts/simulated_results.py   # figures/sim_*.png, results/simulated_results.json
.venv/bin/python scripts/make_demo.py           # results/demo/ (the wav files are gitignored)
.venv/bin/python -m pytest -q                   # tests
```

To play the demo on the Pi, copy it over with
`scp -r results/demo/speakers jertob1@aquanudge.local:~/ctc-demo` and play it with
`aplay -D plughw:CARD=sndrpihifiberry ~/ctc-demo/sequence.wav`. The folder
`results/demo/headphones/` has the simulated ear signals, for listening on headphones.

All sounds are synthesized (the drops use van den Doel's 2005 resonating-bubble model), so the
demo needs no audio files.
