"""Render the 30 s water-scene demo for CTC off, Method 1 and Method 2.

  .venv/bin/python scripts/design_filters.py   # once, if filters/ is missing
  .venv/bin/python scripts/make_demo.py

Signal flow (all (2, n), order [L, R]):
  d = scene: every source placed with the head's HRIRs       (what the ears should get)
  s = C d    speaker feeds (CTC off: C = I)                  -> results/demo/speakers/
  e = H s    simulated ears for headphones (backup)           -> results/demo/headphones/

Levels: each method is scaled so the simulated ear signals have equal RMS. The listener
then hears the same loudness, and the comparison is about space, not volume. One common
factor then puts the loudest sample of all methods at demo.peak_dbfs. This plays the role of
the input attenuation, set from the actual filtered peaks instead of the worst case.
"""
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ctc.config import REPO_ROOT, load_config  # noqa: E402
from ctc.design import ms_to_matrix  # noqa: E402
from ctc.hrir import build_plant, load_hrirs  # noqa: E402
from ctc.scene import build_scene  # noqa: E402

METHODS = {"off": "CTC off", "m1": "Method 1", "m2": "Method 2"}


def apply_matrix(M, x):
    """y[o] = sum_i M[o, i] * x[i] (convolution). M: (2, 2, k), x: (2, n)."""
    return np.stack([sum(signal.oaconvolve(M[o, i], x[i]) for i in range(2)) for o in range(2)])


def load_filters(head):
    fdir = REPO_ROOT / "filters"
    if not (fdir / f"design_{head}.json").exists():
        raise SystemExit(f"filters for {head} missing: run scripts/design_filters.py first")
    with open(fdir / f"design_{head}.json") as f:
        design = json.load(f)
    eye = np.zeros((2, 2, 1))
    eye[0, 0, 0] = eye[1, 1, 0] = 1.0
    m1, m2 = np.load(fdir / f"method1_fir_{head}.npy"), np.load(fdir / f"method2_{head}.npy")
    return design, {
        "off": (eye, 0),
        "m1": (ms_to_matrix(m1[0], m1[1]), design["method1"]["modelling_delay_samples"]),
        "m2": (ms_to_matrix(m2[0], m2[1]), design["method2"]["modelling_delay_samples"]),
    }


def peak_db(x):
    return float(20 * np.log10(np.max(np.abs(x)) + 1e-20))


def rms_db(x):
    return float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-20))


def main():
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    cfg = load_config()
    fs, c = cfg["fs"], cfg["demo"]
    methods = c["methods"]
    bad = [m for m in methods if m not in METHODS]
    if bad:
        raise SystemExit(f"Unknown demo method(s) {bad}; valid {list(METHODS)} (quote 'off' in YAML)")
    design, filters = load_filters(cfg["hrir"]["design_head"])
    hset = load_hrirs(cfg, c["head"])
    plant = build_plant(cfg, c["head"], hset=hset)

    print(f"Building the {c['duration_s']} s scene on {c['head']} ...", flush=True)
    d, sources = build_scene(cfg, hset, REPO_ROOT)
    n = d.shape[1]

    # ---- speaker feeds and simulated ears per method
    spk, ears = {}, {}
    for m in methods:
        C, delay = filters[m]
        s = apply_matrix(C, d)[:, delay:delay + n]          # remove the modelling delay
        spk[m] = s
        ears[m] = apply_matrix(plant.H, s)[:, :n]

    # ---- levels: equal RMS at the ears, then one common factor to the peak target
    ref = rms_db(ears[methods[0]])
    match = {m: ref - rms_db(ears[m]) for m in methods}
    trim = 10 ** (np.array(c["channel_trim_db"]) / 20)[:, None]
    for m in methods:
        g = 10 ** (match[m] / 20)
        spk[m] = spk[m] * g * trim                           # the trim is for the real speakers only
        ears[m] = ears[m] * g
    k_spk = c["peak_dbfs"] - max(peak_db(spk[m]) for m in methods)
    k_hp = c["peak_dbfs"] - max(peak_db(ears[m]) for m in methods)
    for m in methods:
        spk[m] *= 10 ** (k_spk / 20)
        ears[m] *= 10 ** (k_hp / 20)

    # ---- write files
    out = REPO_ROOT / c["out_dir"]
    gap = np.zeros((2, int(c["gap_s"] * fs)))
    report = {"created": datetime.now().isoformat(timespec="seconds"), "fs": fs, "head": c["head"],
              "method_params": {"Method 1": {k: design["method1"][k] for k in ("tau_samples", "g")},
                                "Method 2": {k: design["method2"][k] for k in
                                             ("n_fft", "band_lo_hz", "band_hi_hz", "floor_db")}},
              "sources": sources, "loudness_match_db": {METHODS[m]: round(match[m], 2) for m in methods},
              "common_gain_db": {"speakers": round(k_spk, 2), "headphones": round(k_hp, 2)},
              "channel_trim_db": c["channel_trim_db"], "files": {}, "sequence": []}
    for kind, sig in (("speakers", spk), ("headphones", ears)):
        (out / kind).mkdir(parents=True, exist_ok=True)
        seq, t = [], 0.0
        for i, m in enumerate(methods, 1):
            name = f"{i}_{METHODS[m].lower().replace(' ', '_')}.wav"
            sf.write(out / kind / name, sig[m].T, fs, subtype="PCM_16")
            report["files"][f"{kind}/{name}"] = {"peak_dbfs": round(peak_db(sig[m]), 2),
                                                 "rms_dbfs": round(rms_db(sig[m]), 2)}
            seq += [sig[m], gap]
            if kind == "speakers":
                report["sequence"].append({"method": METHODS[m], "start_s": round(t, 2)})
            t += (n + gap.shape[1]) / fs
        sf.write(out / kind / "sequence.wav", np.concatenate(seq[:-1], axis=1).T, fs, subtype="PCM_16")
    with open(out / "demo.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"{len(sources)} sources; loudness match (dB): "
          + ", ".join(f"{METHODS[m]} {match[m]:+.1f}" for m in methods))
    print(f"Common gain: speakers {k_spk:+.1f} dB, headphones {k_hp:+.1f} dB (peak target {c['peak_dbfs']} dBFS)")
    print(f"Sequence: " + " | ".join(f"{s['start_s']:.0f} s {s['method']}" for s in report["sequence"]))
    rel = out.relative_to(REPO_ROOT)
    print(f"\nWrote {rel}/speakers/*.wav, {rel}/headphones/*.wav, {rel}/demo.json")
    print("Pi:   scp -r results/demo/speakers jertob1@aquanudge.local:~/ctc-demo")
    print("      aplay -D plughw:CARD=sndrpihifiberry ~/ctc-demo/sequence.wav")
    print("Mac:  afplay results/demo/headphones/sequence.wav   (headphones)")


if __name__ == "__main__":
    main()
