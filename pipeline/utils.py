"""Utility functions shared across pipeline stages."""

from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from types import MappingProxyType as RO

import librosa
import numpy as np
import pretty_midi
import torch
import torchaudio
from scipy.signal import butter, medfilt, sosfiltfilt

from .constants import DEFAULT_FMIN, DEFAULT_FMAX, BASS_STRINGS


def ro(d: dict) -> RO:
    """Create a read-only mapping from a dict."""
    return RO(d)


@contextmanager
def capture_stdout():
    """Context manager to capture stdout."""
    old = sys.stdout
    sys.stdout = StringIO()
    try:
        yield sys.stdout
    finally:
        sys.stdout = old


def apply_filter(x: np.ndarray, sr: int, cutoff: float, mode: str) -> np.ndarray:
    """Apply a Butterworth filter (lowpass or highpass)."""
    nyq = sr / 2.0
    norm = cutoff / nyq if nyq else 0.0
    if not (0.0 < norm < 1.0):
        return x
    sos = butter(4, norm, btype="lowpass" if mode == "lowpass" else "highpass", output="sos")
    return sosfiltfilt(sos, x)


def count_non_overlapping_notes(notes: list[dict], tol: float = 1e-2) -> int:
    """Count notes that don't overlap with previous notes."""
    if not notes:
        return 0
    last_end, n = -float("inf"), 0
    for note in sorted(notes, key=lambda k: float(k.get("start", 0.0))):
        start, dur = float(note.get("start", 0.0)), float(note.get("duration", 0.0))
        if dur <= 0:
            continue
        end = start + dur
        if start >= last_end - tol:
            n, last_end = n + 1, end
        else:
            last_end = max(last_end, end)
    return n


def refine_between_bounds(initial: list[dict], scorer, rounds: int = 10) -> dict | None:
    """Refine threshold parameters using binary search between best candidates."""
    if not initial:
        return None

    def key(c):
        return (c["non_overlap"], -c.get("overlaps", 0), len(c["notes"]))

    ranked = list(initial)
    for _ in range(rounds):
        ranked.sort(key=key, reverse=True)
        a, b = ranked[0], (ranked[1] if len(ranked) > 1 else ranked[0])
        ranked.append(
            scorer(
                (a["params"][0] + b["params"][0]) / 2.0,
                (a["params"][1] + b["params"][1]) / 2.0,
            )
        )
    ranked.sort(key=key, reverse=True)
    return ranked[0]


def safe_percentile(values, q: float, default: float) -> float:
    """Compute percentile with fallback for empty/invalid data."""
    try:
        a = np.asarray(values, dtype=np.float32)
        a = a[np.isfinite(a)]
        return float(np.percentile(a, q)) if a.size else default
    except Exception:
        return default


def clamp(v: float, lo: float, hi: float) -> float:
    """Clamp a value to a range."""
    return max(lo, min(hi, v))


def estimate_bpm_from_audio(y: np.ndarray, sr: int) -> float:
    """Estimate BPM from audio using onset detection."""
    if y is None or not int(sr) or not y.size:
        return 0.0
    try:
        y = np.asarray(y, dtype=np.float32)
        y = y[np.isfinite(y)]
        if not y.size:
            return 0.0
        max_seconds = 90.0
        max_len = int(float(sr) * max_seconds)
        if y.size > max_len:
            y = y[:max_len]
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512, aggregate=np.median, n_mels=48, center=True)
        tempo = np.asarray(librosa.feature.tempo(onset_envelope=onset_env, sr=sr, hop_length=512)).reshape(-1)
        bpm = float(tempo[0]) if tempo.size else 0.0
        if 60 <= bpm < 90:
            bpm *= 2
        elif 15 <= bpm < 60:
            bpm *= 4
        bpm = clamp(bpm, 60.0, 240.0)
        return float(bpm) if np.isfinite(bpm) else 0.0
    except Exception:
        return 0.0


def write_wav_mono(path: Path, y: np.ndarray, sr: int) -> None:
    """Write a mono WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(y, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    t = torch.from_numpy(arr).unsqueeze(0)
    torchaudio.save(str(path), t, int(sr))


def analyze_midi_file(midi_path: Path, dump_path: Path | None = None) -> dict:
    """Analyze a MIDI file and optionally dump stats to JSON."""
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    all_notes = []
    for inst_i, inst in enumerate(pm.instruments):
        for n in inst.notes:
            all_notes.append(
                {
                    "instrument_index": int(inst_i),
                    "program": int(inst.program),
                    "is_drum": bool(inst.is_drum),
                    "pitch": int(n.pitch),
                    "start": float(n.start),
                    "end": float(n.end),
                    "duration": float(n.end - n.start),
                    "velocity": int(getattr(n, "velocity", 0) or 0),
                }
            )

    stats: dict = {
        "path": str(midi_path),
        "instruments": len(pm.instruments),
        "total_notes": len(all_notes),
    }
    if not all_notes:
        if dump_path:
            dump_path.write_text(json.dumps(stats, indent=2))
        return stats

    durs = np.asarray([n["duration"] for n in all_notes], np.float32)
    vels = np.asarray([n["velocity"] for n in all_notes], np.float32)
    pitches = np.asarray([n["pitch"] for n in all_notes], np.int32)
    starts = np.asarray([n["start"] for n in all_notes], np.float32)
    ends = np.asarray([n["end"] for n in all_notes], np.float32)

    def q(a, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
        try:
            return [float(x) for x in np.quantile(a, qs)]
        except Exception:
            return []

    stats.update(
        {
            "pitch_min": int(pitches.min()),
            "pitch_max": int(pitches.max()),
            "dur_quantiles": q(durs),
            "vel_quantiles": q(vels),
        }
    )

    step = 0.01
    T = float(ends.max())
    frames = int(T / step) + 1
    active = np.zeros((frames,), dtype=np.int32)
    for s, e in zip(starts, ends, strict=False):
        a = int(float(s) / step)
        b = int(float(e) / step)
        if b <= a:
            b = a + 1
        active[a:b] += 1
    stats.update(
        {
            "polyphony_max": int(active.max()) if active.size else 0,
            "polyphony_mean": float(active.mean()) if active.size else 0.0,
            "frames": int(frames),
            "frames_poly_ge_2": int((active >= 2).sum()) if active.size else 0,
            "frames_poly_ge_3": int((active >= 3).sum()) if active.size else 0,
            "short_notes_lt_60ms": int((durs < 0.06).sum()),
            "notes_low_velocity_le_8": int((vels <= 8).sum()),
        }
    )

    high = [n for n in all_notes if int(n["pitch"]) >= 72]
    high.sort(key=lambda n: (n["start"], n["pitch"]))
    stats["sample_high_pitch_notes"] = high[:50]

    if dump_path:
        dump_path.write_text(json.dumps(stats, indent=2))
    return stats


def enforce_monophonic_lowest(notes: list[dict], overlap_tol: float = 0.0) -> list[dict]:
    """Remove higher-pitch notes that overlap any already-kept lower-pitch note."""
    if not notes:
        return []
    items = [
        {
            "midi": int(n.get("midi") or 0),
            "start": float(n.get("start") or 0.0),
            "duration": float(n.get("duration") or 0.0),
            "position": n.get("position"),
            "value": n.get("value"),
            "amplitude": float(n.get("amplitude") or 0.0),
        }
        for n in notes
        if float(n.get("duration") or 0.0) > 0
    ]
    items.sort(key=lambda n: (int(n["midi"]), float(n["start"]), float(n["duration"])))

    kept: list[dict] = []
    kept_intervals: list[tuple[float, float]] = []

    def overlaps_any(s: float, e: float) -> bool:
        for ks, ke in kept_intervals:
            if s < (ke - overlap_tol) and e > (ks + overlap_tol):
                return True
        return False

    for n in items:
        s = float(n["start"])
        e = s + float(n["duration"])
        if e <= s:
            continue
        if overlaps_any(s, e):
            continue
        kept.append(n)
        kept_intervals.append((s, e))

    kept.sort(key=lambda n: (float(n["start"]), int(n["midi"])))
    return kept


def filter_notes_by_silence_rms(
    notes: list[dict],
    y: np.ndarray,
    sr: int,
    *,
    hop_length: int = 512,
    frame_length: int = 2048,
    floor_percentile: float = 10.0,
    margin: float = 8.0,
    offset: float = 0.0005,
    pad_seconds: float = 0.02,
) -> tuple[list[dict], dict]:
    """Drop notes that occur in (near) silence, based on local RMS peak."""
    arr = np.asarray(y, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if not notes or not int(sr) or not arr.size:
        return (list(notes or []), {"enabled": False, "reason": "no_audio_or_notes"})

    rms = librosa.feature.rms(y=arr, frame_length=int(frame_length), hop_length=int(hop_length), center=True)[0]
    if not rms.size:
        return (list(notes or []), {"enabled": False, "reason": "no_rms"})
    times = librosa.frames_to_time(np.arange(len(rms)), sr=int(sr), hop_length=int(hop_length))
    r = rms[np.isfinite(rms)]
    floor = float(np.percentile(r, float(floor_percentile))) if r.size else 0.0
    floor = max(floor, 1e-6)
    thr = max(floor * float(margin), floor + float(offset))

    def peak_rms(start: float, end: float) -> float:
        a = int(np.searchsorted(times, start - float(pad_seconds)))
        b = int(np.searchsorted(times, end + float(pad_seconds)))
        a = max(0, min(a, len(rms) - 1))
        b = max(a + 1, min(b, len(rms)))
        w = rms[a:b]
        return float(np.max(w)) if w.size else 0.0

    kept: list[dict] = []
    dropped: list[dict] = []
    for n in notes:
        start = float(n.get("start", 0.0))
        dur = float(n.get("duration", 0.0))
        if dur <= 0:
            continue
        end = start + dur
        p = peak_rms(start, end)
        if np.isfinite(p) and p >= thr:
            kept.append(n)
        else:
            dropped.append({"midi": n.get("midi"), "start": start, "duration": dur, "amplitude": n.get("amplitude"), "peak_rms": p})

    stats = {
        "enabled": True,
        "sr": int(sr),
        "hop_length": int(hop_length),
        "frame_length": int(frame_length),
        "floor_percentile": float(floor_percentile),
        "floor": float(floor),
        "margin": float(margin),
        "offset": float(offset),
        "threshold": float(thr),
        "notes_in": int(len(notes)),
        "notes_out": int(len(kept)),
        "notes_dropped": int(len(dropped)),
        "dropped_sample": dropped[:50],
    }
    return kept, stats


def select_device() -> torch.device:
    """Select the best available device (CUDA, MPS, or CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def notes_to_midi(notes: list[dict], output_path: Path, tempo: float = 120.0) -> None:
    """Write notes to a MIDI file."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=float(tempo))
    inst = pretty_midi.Instrument(program=33, is_drum=False, name="bass")
    for n in notes:
        pitch = int(n.get("midi") or 0)
        start = float(n.get("start") or 0.0)
        dur = float(n.get("duration") or 0.0)
        end = start + dur
        if dur <= 0 or end <= start:
            continue
        vel = int(max(1, min(127, round(float(n.get("amplitude") or 0.5) * 127.0))))
        inst.notes.append(pretty_midi.Note(velocity=vel, pitch=pitch, start=start, end=end))
    pm.instruments.append(inst)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(output_path))
