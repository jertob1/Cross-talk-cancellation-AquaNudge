# CTC on Raspberry Pi 5 (AquaNudge prototype)

Loudspeaker crosstalk cancellation (CTC) for two small speakers at ±15°, 0.5 m, driven by a
Raspberry Pi 5. Two methods are compared:

- **Method 1**: recursive delay-and-subtract, `1/(1 ± g z^-τ)` on mid/side.
- **Method 2**: Schroeder full inverse with 1/H equalization, `1/(Hi ± Hc)` as FIR filters.

## Where to look

| Path | What it is |
|---|---|
| `ctc/hrir.py` | Loads SADIE II HRIRs, builds the 2×2 speaker-to-ear plant, checks the azimuth convention |
| `ctc/design.py` | Method 1 (τ, g) and Method 2 (FIR inverse) filter design |
| `ctc/scene.py` | Synthesized water scene (rain, trickle, fountain, drops, moving splash) placed with HRIRs |
| `scripts/design_filters.py` | Designs both filter sets → `filters/` (+ `design.json` with τ, g, gains, guard) |
| `scripts/make_demo.py` | Renders the demo: CTC off → Method 1 → Method 2, speaker feeds and headphone version |
| `ctc/measure.py` | Rebuilds the played signal, aligns the KU100 recording, estimates the 2×2 ear responses |
| `scripts/measured_separation.py` | Measured channel separation from a recording on a real KU100 head |
| `scripts/ear_response.py` | Ear-response coloration (Choueiri's E metrics), measured vs simulated |
| `scripts/speaker_response.py` | Speaker responses of the filters (Choueiri's S metrics) and plant condition number |
| `figures/` | Simulated separation (M1 vs M2) and measured vs simulated |
| `results/` | JSON parameter logs for the demo and the measurement |
| `config.yaml` | All parameters (geometry, heads, design band and guard, scene, measurement) |

## Results

Crosstalk relative to direct sound, averaged 500 Hz–4 kHz (lower is better):

| | Measured, real KU100 | Simulated KU100 | Simulated KEMAR |
|---|---|---|---|
| CTC off | −5.0 dB | −5.0 dB | −4.3 dB |
| Method 1 | −4.9 dB | −9.6 dB | −11.3 dB |
| Method 2 | −6.9 dB | −12.2 dB | −21.5 dB |

The measurement played filters designed on KEMAR (D2). CTC off matches the simulation, which
validates the measurement. In the real room Method 1 gives no gain and Method 2 gains about
2–3.5 dB; the room, the 0.5 m vs 1.2 m HRIR distance, head placement and speaker distortion
limit the result more than the head mismatch. Details: `results/measured_separation.json`,
`figures/measured_vs_simulated.png`.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On the Pi first: `sudo apt install -y libportaudio2 libsndfile1`, and run with `CTC_MACHINE=pi`.

## Data (not in git)

Download SADIE II (University of York) subjects **D1** (KU100), **D2** (KEMAR) and **H4**
(human), and unzip them so that:

```
data/D1/D1_HRIR_SOFA/D1_48K_24bit_256tap_FIR_SOFA.sofa
data/D2/D2_HRIR_SOFA/D2_48K_24bit_256tap_FIR_SOFA.sofa
data/H4/H4_HRIR_SOFA/H4_48K_24bit_256tap_FIR_SOFA.sofa
```

## Run

```bash
.venv/bin/python scripts/design_filters.py       # filters/
.venv/bin/python scripts/make_demo.py            # results/demo/ (wav files are gitignored)
.venv/bin/python scripts/measured_separation.py  # needs the recording path in config.yaml
.venv/bin/python scripts/ear_response.py         # same recording
.venv/bin/python scripts/speaker_response.py     # filters only
.venv/bin/python -m pytest -q                    # tests
```

Demo playback on the Pi:
`scp -r results/demo/speakers jertob1@aquanudge.local:~/ctc-demo`, then
`aplay -D plughw:CARD=sndrpihifiberry ~/ctc-demo/sequence.wav`.
`results/demo/headphones/` holds the simulated ear signals as a headphone backup.

All sounds are synthesized (drops: resonating-bubble model, van den Doel 2005), so the demo
needs no external audio.
