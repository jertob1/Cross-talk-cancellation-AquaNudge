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

## Tests

```bash
.venv/bin/python -m pytest -q
```
