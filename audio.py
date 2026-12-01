"""Reading, writing and measuring audio, and fetching the benchmark's recordings."""

import functools
import hashlib
import json
import os
import shutil
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"
CACHE = Path(os.environ.get("AUDIOENGBENCH_CACHE", "~/.cache/audioengbench")).expanduser()
MANIFEST = json.loads((HERE / "audio.json").read_text())
CANARY = MANIFEST["canary"]


def write(path, x, rate, bits=24):
    """WAV, integer PCM or (bits=32) float."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, dtype=np.float64)
    x = x[:, None] if x.ndim == 1 else x
    if bits == 32:
        raw, fmt = x.astype("<f4").tobytes(), 3
    else:
        full = float(1 << (bits - 1))
        codes = np.clip(np.rint(x * full), -full, full - 1).astype("<i4")
        raw = codes.reshape(-1, 1).view(np.uint8).reshape(-1, 4)[:, :bits // 8].tobytes()
        fmt = 1
    ch, width = x.shape[1], bits // 8
    head = (b"RIFF" + (36 + len(raw)).to_bytes(4, "little") + b"WAVEfmt " +
            (16).to_bytes(4, "little") + fmt.to_bytes(2, "little") + ch.to_bytes(2, "little") +
            int(rate).to_bytes(4, "little") + (int(rate) * ch * width).to_bytes(4, "little") +
            (ch * width).to_bytes(2, "little") + bits.to_bytes(2, "little") +
            b"data" + len(raw).to_bytes(4, "little"))
    path.write_bytes(head + raw)
    return path


def read(path):
    """Any file ffmpeg reads, as 64-bit float frames, and its rate."""
    probe = ffprobe(path)
    rate, ch = int(probe["sample_rate"]), int(probe["channels"])
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-f", "f64le", "-acodec",
                          "pcm_f64le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, "<f8").reshape(-1, ch).copy(), rate


def ffprobe(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "a:0", "-show_entries",
                          "stream=sample_rate,channels,bits_per_raw_sample,bits_per_sample,codec_name",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    return json.loads(out)["streams"][0]


def bits_of(probe):
    return int(probe.get("bits_per_raw_sample") or probe.get("bits_per_sample") or 0)


def ebur128(path):
    """ffmpeg's EBU R128 meter: integrated loudness, loudness range, true peak."""
    text = subprocess.run([FFMPEG, "-hide_banner", "-nostats", "-i", str(path), "-af",
                           "ebur128=peak=true:framelog=quiet", "-f", "null", "-"],
                          capture_output=True, text=True).stderr
    summary = text[text.rfind("Summary:"):]

    def field(key):
        for line in summary.splitlines():
            if line.strip().startswith(key):
                return float(line.split(":")[1].split()[0])
        return float("nan")
    return {"lufs": field("I:"), "lra": field("LRA:"), "dbtp": field("Peak:")}


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def power_db(x):
    return 10 * np.log10(np.mean(np.square(x)) + 1e-24)


def resample(x, rate, to):
    if rate == to:
        return x
    g = np.gcd(int(rate), int(to))
    return signal.resample_poly(x, int(to) // g, int(rate) // g, axis=0)


def delay(x, seconds, rate):
    """x later by any fraction of a sample; what falls off the end is dropped."""
    n = len(x)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfftfreq(size, 1 / rate)
    turn = np.exp(-2j * np.pi * f * seconds)
    turn = turn[:, None] if x.ndim == 2 else turn
    return np.fft.irfft(np.fft.rfft(x, size, axis=0) * turn, size, axis=0)[:n]


def convolve(x, h):
    """Each column of x through h (or through the matching column of h)."""
    n = len(x) + len(h) - 1
    size = 1 << int(np.ceil(np.log2(n)))
    x2 = x[:, None] if x.ndim == 1 else x
    h2 = h[:, None] if h.ndim == 1 else h
    y = np.fft.irfft(np.fft.rfft(x2, size, axis=0) * np.fft.rfft(h2, size, axis=0), size, axis=0)
    y = y[:len(x)]
    return y[:, 0] if x.ndim == 1 and h.ndim == 1 else y


def peaking(x, hz, gain_db, q, rate):
    a = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * hz / rate
    al = np.sin(w0) / (2 * q)
    return signal.lfilter([1 + al * a, -2 * np.cos(w0), 1 - al * a],
                          [1 + al / a, -2 * np.cos(w0), 1 - al / a], x, axis=0)


def erb_edges(low, high, step=0.25):
    """Edges a quarter ERB apart (Glasberg and Moore 1990)."""
    def to(f): return 21.4 * np.log10(1 + 0.00437 * f)
    def back(e): return (10 ** (e / 21.4) - 1) / 0.00437
    return back(np.arange(to(low), to(high) + step, step))


def soft_limit(y, ceiling):
    """4x-oversampled tanh knee: the reference masters' own limiter."""
    up = signal.resample_poly(y, 4, 1, axis=0)
    up = ceiling * np.tanh(up / ceiling)
    return signal.resample_poly(up, 1, 4, axis=0) * 0.97


def master(y, rate, lufs, dbtp, scratch):
    """Gain to the target and a soft limiter under the ceiling, again until both hold."""
    tmp = Path(scratch) / "pre-master.wav"
    x = y
    for _ in range(8):
        m = ebur128(write(tmp, x, rate, 32))
        if abs(m["lufs"] - lufs) <= 0.05 and m["dbtp"] <= dbtp - 0.1:
            break
        y = y * 10 ** ((lufs - m["lufs"]) / 20)
        x = soft_limit(y, 10 ** ((dbtp - 0.3) / 20))
    tmp.unlink()
    return x


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name):
    """A recording the manifest names, from the cache or the share, checked by
    SHA-256. Fetching accepts the recordings' licence (audio.json "license")."""
    entry = MANIFEST["files"][name]
    path = CACHE / name
    if path.exists() and sha256(path) == entry["sha256"]:
        return path
    if os.environ.get("AUDIOENGBENCH_ACCEPT_LICENSE") != "1":
        raise SystemExit(f"audioengbench: the recordings are licensed:\n\n{MANIFEST['license']}\n\n"
                         f"Run `bench fetch --accept-license` to accept it and fetch them.")
    CACHE.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    url = f"{MANIFEST['share']}/download/{urllib.parse.quote(Path(name).stem)}?l={accepted()}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT)) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f)
    got = sha256(part)
    if got != entry["sha256"]:
        part.unlink()
        raise SystemExit(f"audioengbench: {name} from {MANIFEST['share']} has SHA-256 {got}, not {entry['sha256']}")
    part.rename(path)
    return path


AGENT = {"User-Agent": "audioengbench"}


@functools.lru_cache(maxsize=1)
def accepted():
    """The share's licence, read back, checked against ours and accepted: the token its files want."""
    with urllib.request.urlopen(urllib.request.Request(f"{MANIFEST['share']}/license", headers=AGENT)) as r:
        offered = json.loads(r.read())
    if offered["text"] != MANIFEST["license"]:
        raise SystemExit(f"audioengbench: the share's licence is not the one in audio.json:\n\n{offered['text']}")
    body = json.dumps({"hash": offered["hash"], "name": "audioengbench"}).encode()
    request = urllib.request.Request(f"{MANIFEST['share']}/license/accept", data=body, method="POST",
                                     headers={**AGENT, "Content-Type": "application/json"})
    with urllib.request.urlopen(request) as r:
        return json.loads(r.read())["token"]
