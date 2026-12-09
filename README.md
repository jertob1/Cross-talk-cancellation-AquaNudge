# CTC on Raspberry Pi 5 (AquaNudge prototype)

Real-time loudspeaker crosstalk cancellation: Method 1 (recursive delay-and-subtract)
vs Method 2 (Schroeder full inverse with 1/H equalization).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On the Pi first: `sudo apt install -y libportaudio2 libsndfile1`, and run with `CTC_MACHINE=pi`.

## Data (not in git)

Download SADIE II (University of York) subjects **D2** (KEMAR) and **H4**, and unzip them so that:

```
data/D2/D2_HRIR_SOFA/D2_48K_24bit_256tap_FIR_SOFA.sofa
data/H4/H4_HRIR_SOFA/H4_48K_24bit_256tap_FIR_SOFA.sofa
```

## Demo: 20 s water scene (CTC off -> Method 1 -> Method 2)

```bash
.venv/bin/python scripts/design_filters.py   # Method 1 + Method 2 filters -> filters/
.venv/bin/python scripts/make_demo.py        # scene -> results/demo/ (wav, gitignored)
```

- `results/demo/speakers/`: speaker feeds for the Pi. Copy and play:
  `scp -r results/demo/speakers jertob1@aquanudge.local:~/ctc-demo` then
  `aplay -D plughw:CARD=sndrpihifiberry ~/ctc-demo/sequence.wav`
- `results/demo/headphones/`: simulated ear signals (D2 head), backup if the speakers fail.
- `sequence.wav` = CTC off, Method 1, Method 2 (20 s each, 2 s gaps); also one file per method.
- `results/demo/demo.json`: every source (azimuth, time, level), level matching, peaks.

Scene (edit `demo:` in config.yaml): rain bed at +/-60 deg, trickle at +70 deg (left),
fountain at -45 deg (right, from 5 s), 10 single drops between -80 and +80 deg, and a splash
moving left -> front -> right at 11-15.5 s. All sounds are synthesized (drops: resonating-bubble
model, van den Doel 2005). To use recordings instead, put mono 48 kHz CC0 clips named
`rain.wav`, `trickle.wav`, `fountain.wav` in `data/stimuli/` and list their Freesound sources here.

The evaluation tools (separation and sweet-spot analysis, headphone simulator, listening test,
Method 2-full) are parked on the local branch `archive/eval-tools`.

## Tests

```bash
.venv/bin/python -m pytest -q
```
