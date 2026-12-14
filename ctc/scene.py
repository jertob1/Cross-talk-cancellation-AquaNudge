"""Water-sound demo scene: synthesize mono sources, place each one with HRIRs, mix to binaural d.

Every source is a mono signal placed at an azimuth (positive = LEFT, SADIE convention) by
convolving it with the head's HRIR pair. The sum over sources is the binaural scene d (2, n),
i.e. what the listener's ears should receive. CTC then tries to deliver d through two speakers.

Synthesis (no recordings needed; clips in data/stimuli/ replace the textures if present):
  drop      resonating bubble: damped sine with rising pitch (van den Doel 2005) + impact click
  rain      dense Poisson stream of tiny high bubbles + soft hiss
  trickle   bursty stream of medium bubbles + low gurgle noise
  fountain  splashing: noise grains with fast random envelope + many bubbles
"""
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from .hrir import get_hrir


# ---------------------------------------------------------------- building blocks

def bubble(fs, f0, damping_scale=0.3, pitch_rise=0.1, click=0.0, rng=None):
    """One resonating bubble: x(t) = sin(phi(t)) exp(-d t), f(t) = f0 (1 + xi d t).

    d = damping_scale * (0.13 f0 + 0.0072 f0^1.5) is van den Doel's damping (1/s); the rising
    pitch is what makes a drop sound like water ("plink") instead of a bell.
    click > 0 adds a short broadband impact at the start: a pure tone is hard to localize,
    the broadband onset gives the ears timing and level cues.
    """
    d = damping_scale * (0.13 * f0 + 0.0072 * f0 ** 1.5)
    n = int(min(6.0 / d, 0.4) * fs)                  # ~6 time constants, at most 0.4 s
    t = np.arange(n) / fs
    phase = 2 * np.pi * np.cumsum(f0 * (1 + pitch_rise * d * t)) / fs
    x = np.sin(phase) * np.exp(-d * t)
    if click > 0:
        rng = rng or np.random.default_rng()
        nc = int(0.003 * fs)
        x[:nc] += click * rng.standard_normal(nc) * np.exp(-np.arange(nc) / (0.0006 * fs))
    return x


def poisson_bubbles(fs, n, rate_hz, f_range, amp_range, damping_scale, pitch_rise, rng,
                    rate_env=None):
    """Sum of bubbles at random (Poisson) times. rate_env (n,) scales the rate over time."""
    out = np.zeros(n)
    t = 0.0
    lo, hi = np.log(f_range[0]), np.log(f_range[1])
    while True:
        r = rate_hz * (rate_env[min(int(t * fs), n - 1)] if rate_env is not None else 1.0)
        t += rng.exponential(1.0 / max(r, 1e-3))
        i = int(t * fs)
        if i >= n:
            return out
        b = bubble(fs, np.exp(rng.uniform(lo, hi)), damping_scale, pitch_rise)
        b *= rng.uniform(*amp_range)
        m = min(len(b), n - i)
        out[i:i + m] += b[:m]


def colored_noise(n, rng, band, fs, order=2):
    sos = signal.butter(order, band, btype="band", fs=fs, output="sos")
    return signal.sosfilt(sos, rng.standard_normal(n))


def slow_random(n, fs, rng, rate_hz, depth):
    """Smooth random envelope 1 +/- depth, changing at about rate_hz."""
    k = max(int(n / fs * rate_hz) + 2, 2)
    pts = 1 + depth * rng.uniform(-1, 1, k)
    return np.interp(np.arange(n), np.linspace(0, n - 1, k), pts)


def normalize_rms(x):
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-20)


# ---------------------------------------------------------------- textures

def rain(fs, n, rng, dm):
    x = poisson_bubbles(fs, n, 260, (2500, 7000), (0.05, 0.4), dm["damping_scale"] * 2,
                        dm["pitch_rise"], rng)
    x += 0.08 * normalize_rms(colored_noise(n, rng, (1500, 9000), fs)) * slow_random(n, fs, rng, 0.5, 0.3)
    return normalize_rms(x)


def trickle(fs, n, rng, dm):
    env = np.clip(slow_random(n, fs, rng, 3.0, 0.9), 0.05, None)      # bursty flow
    x = poisson_bubbles(fs, n, 45, (700, 2600), (0.2, 1.0), dm["damping_scale"],
                        dm["pitch_rise"], rng, rate_env=env)
    x += 0.15 * normalize_rms(colored_noise(n, rng, (300, 2500), fs)) * env
    return normalize_rms(x)


def fountain(fs, n, rng, dm):
    grains = np.abs(slow_random(n, fs, rng, 40.0, 1.0))               # fast splashy envelope
    x = normalize_rms(colored_noise(n, rng, (400, 7000), fs)) * grains
    x += 0.6 * normalize_rms(poisson_bubbles(fs, n, 140, (500, 4000), (0.2, 1.0),
                                             dm["damping_scale"] * 1.5, dm["pitch_rise"], rng))
    return normalize_rms(x)


def load_clip(path, fs, n, rng):
    """Mono clip looped/trimmed to n samples (random start), RMS-normalized."""
    x, sr = sf.read(path, always_2d=True)
    if sr != fs:
        raise ValueError(f"{path}: {sr} Hz, resample to {fs} Hz")
    x = x.mean(axis=1)
    x = np.tile(x, int(np.ceil(n / len(x))) + 1)
    s = rng.integers(0, len(x) - n)
    return normalize_rms(x[s:s + n])


# ---------------------------------------------------------------- spatialization

def place_static(x, hset, az):
    """(2, len(x) + taps - 1): mono x at azimuth az."""
    h, used = get_hrir(hset, az, 0.0)
    return np.stack([signal.oaconvolve(x, h[e]) for e in (0, 1)]), used[0]


def place_moving(x, hset, az_path, frame=1024):
    """Mono x moving along az_path (piecewise linear over the whole signal).

    Overlap-add of 50 %-overlapped Hann frames, each convolved with the HRIR at the frame's
    centre azimuth, so the HRIRs crossfade smoothly (no clicks when the direction changes).
    """
    hop = frame // 2
    win = signal.windows.hann(frame, sym=False)          # periodic Hann at 50 % sums to 1
    n = len(x)
    taps = hset.ir.shape[-1]
    out = np.zeros((2, n + 2 * frame + taps))   # room for the last frame + HRIR tail
    xp = np.concatenate([np.zeros(hop), x, np.zeros(frame)])
    knots = np.linspace(0, n, len(az_path))
    for start in range(0, n + hop, hop):
        seg = xp[start:start + frame] * win
        if not np.any(seg):
            continue
        # xp is x delayed by hop, so this frame is centred on sample `start` of x
        az = float(np.interp(start, knots, az_path))
        h, _ = get_hrir(hset, az, 0.0)
        for e in (0, 1):
            out[e, start:start + frame + taps - 1] += signal.oaconvolve(seg, h[e])
    return out[:, hop:hop + n + taps - 1]


def add_at(mix, y, start):
    m = min(y.shape[1], mix.shape[1] - start)
    if m > 0:
        mix[:, start:start + m] += y[:, :m]


def fade(n, fs, t_in, t_out):
    env = np.ones(n)
    a, b = int(t_in * fs), int(t_out * fs)
    if a:
        env[:a] = np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    if b:
        env[-b:] = np.cos(np.linspace(0, np.pi / 2, b)) ** 2
    return env


# ---------------------------------------------------------------- the scene

def build_scene(cfg, hset, repo_root):
    """Binaural scene d (2, n) and a list describing every source (for the JSON log)."""
    fs = cfg["fs"]
    c = cfg["demo"]
    dm = c["drop_model"]
    rng = np.random.default_rng(c["seed"])
    n = int(c["duration_s"] * fs)
    hp = signal.butter(4, c["highpass_hz"], btype="high", fs=fs, output="sos")
    clips = Path(repo_root) / c["clips_dir"]
    mix = np.zeros((2, n))
    log = []

    def texture(name, synth, length):
        f = clips / f"{name}.wav"
        if f.exists():
            return load_clip(f, fs, length, rng), f"clip {f.name}"
        return synth(fs, length, rng, dm), "synthesized"

    def put(name, mono, az, start_s, level_db, src, moving_path=None):
        mono = signal.sosfilt(hp, mono) * 10 ** (level_db / 20)
        if moving_path is None:
            y, used = place_static(mono, hset, az)
        else:
            y, used = place_moving(mono, hset, moving_path), None
        add_at(mix, y, int(start_s * fs))
        log.append({"source": name, "az_deg": az if moving_path is None else moving_path,
                    "grid_az_used": used, "start_s": round(start_s, 3),
                    "dur_s": round(len(mono) / fs, 3), "level_db": level_db, "from": src})

    # bed: two independent rain sources
    for i, az in enumerate(c["bed"]["az_deg"]):
        x, src = texture("rain", rain, n)
        if src != "synthesized" and i == 1:          # decorrelate a single clip: shift by half
            x = np.roll(x, n // 2)
        put(f"rain bed {i + 1}", x, az, 0.0, c["bed"]["level_db"], src)

    for name, synth in (("trickle", trickle), ("fountain", fountain)):
        s = c[name]
        length = int((s["end_s"] - s["start_s"]) * fs)
        x, src = texture(name, synth, length)
        x *= fade(length, fs, 0.8, 0.8)
        put(name, x, s["az_deg"], s["start_s"], s["level_db"], src)

    # single drops: random times (min spacing) and azimuths, avoiding the moving splash
    d = c["drops"]
    mv = c["moving"]
    times = []
    while len(times) < d["count"]:
        t = rng.uniform(d["start_s"], d["end_s"])
        busy = mv["start_s"] - 0.3 < t < mv["start_s"] + mv["dur_s"] + 0.3
        if not busy and all(abs(t - u) >= d["min_gap_s"] for u in times):
            times.append(t)
    # az_mode "spread" (default): azimuths evenly spread over the range (+/- small jitter), in
    # random order, so both sides always get drops. "random": each drop draws its azimuth
    # after its sound, exactly as the Dec 8 version did; kept so that the 30 s demo recorded
    # on the KU100 on Dec 11 can be rebuilt sample-for-sample (same seed, same draw order).
    lo, hi = d["az_range_deg"]
    spread = d.get("az_mode", "spread") == "spread"
    if spread:
        step = (hi - lo) / max(d["count"] - 1, 1)
        azs = np.clip(np.linspace(lo, hi, d["count"]) + rng.uniform(-step / 3, step / 3, d["count"]), lo, hi)
        rng.shuffle(azs)
    else:
        azs = [None] * d["count"]
    for t, az in zip(sorted(times), azs):
        f0 = np.exp(rng.uniform(np.log(500), np.log(1600)))
        x = bubble(fs, f0, dm["damping_scale"], dm["pitch_rise"], click=0.5, rng=rng)
        x /= np.max(np.abs(x))
        if az is None:
            az = rng.uniform(lo, hi)
        az = float(np.round(az))
        put(f"drop {f0:.0f} Hz", x, az, t, d["level_db"], "synthesized")

    # moving splash: left -> front -> right
    length = int(mv["dur_s"] * fs)
    x = fountain(fs, length, rng, dm) * fade(length, fs, 0.4, 0.6)
    put("moving splash", x, None, mv["start_s"], mv["level_db"], "synthesized",
        moving_path=[float(a) for a in mv["az_path_deg"]])

    mix *= fade(n, fs, c["fade_in_s"], c["fade_out_s"])
    return mix, log
