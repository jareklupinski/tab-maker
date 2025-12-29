"""Stem postprocessing stage: filter, compress, normalize, and align bass."""

from __future__ import annotations

from types import MappingProxyType as RO

import numpy as np
import torch
from basic_pitch.constants import AUDIO_SAMPLE_RATE
from scipy.signal import lfilter
from torchaudio.transforms import Resample

from pipeline.constants import (
    DEFAULT_POST_HIGHPASS_HZ,
    DEFAULT_POST_LOWPASS_HZ,
    DEFAULT_PYIN_HOP,
    DEFAULT_PYIN_FRAME,
)
from pipeline.utils import apply_filter, ro


def _compress(x: np.ndarray, sr: int, threshold_db: float = -12.0, ratio: float = 4.0,
              attack_ms: float = 10.0, release_ms: float = 100.0) -> np.ndarray:
    """Apply dynamic range compression to reduce level variations.
    
    This helps pitch detection by ensuring quiet passages aren't too quiet
    relative to loud ones.
    
    Args:
        x: Audio signal (mono)
        sr: Sample rate
        threshold_db: Level above which compression kicks in (dB)
        ratio: Compression ratio (4.0 = 4:1)
        attack_ms: Attack time in milliseconds
        release_ms: Release time in milliseconds
    
    Returns:
        Compressed audio signal
    """
    if x.size == 0:
        return x
    
    # Convert to envelope (RMS in ~10ms windows)
    window_samples = max(1, int(sr * 0.01))
    
    # Compute running RMS envelope
    x_sq = x ** 2
    # Simple moving average for envelope
    kernel = np.ones(window_samples) / window_samples
    envelope_sq = np.convolve(x_sq, kernel, mode='same')
    envelope = np.sqrt(np.maximum(envelope_sq, 1e-10))
    
    # Convert to dB
    envelope_db = 20 * np.log10(envelope + 1e-10)
    
    # Compute gain reduction (soft knee)
    over_threshold = envelope_db - threshold_db
    # Gain reduction in dB (only when over threshold)
    gain_reduction_db = np.where(
        over_threshold > 0,
        over_threshold * (1 - 1/ratio),
        0.0
    )
    
    # Apply attack/release smoothing to gain
    attack_coef = np.exp(-1.0 / (sr * attack_ms / 1000))
    release_coef = np.exp(-1.0 / (sr * release_ms / 1000))
    
    smoothed_gain_db = np.zeros_like(gain_reduction_db)
    prev = 0.0
    for i in range(len(gain_reduction_db)):
        target = gain_reduction_db[i]
        if target > prev:
            # Attack (gain reduction increasing)
            smoothed_gain_db[i] = attack_coef * prev + (1 - attack_coef) * target
        else:
            # Release (gain reduction decreasing)
            smoothed_gain_db[i] = release_coef * prev + (1 - release_coef) * target
        prev = smoothed_gain_db[i]
    
    # Convert gain reduction to linear and apply
    gain_linear = 10 ** (-smoothed_gain_db / 20)
    return (x * gain_linear).astype(np.float32)


def stem_postprocess(src: RO, stem: RO) -> RO:
    """Postprocess bass stem: filter, normalize, align, and prepare for analysis."""
    bass = stem["bass"].numpy().astype(np.float32)
    if bass.ndim == 1:
        bass_mono = bass
    elif bass.shape[0] == 1:
        bass_mono = bass[0]
    else:
        l, r = bass[0], bass[1]
        bass_mono = l if float(np.sqrt(np.mean(l**2))) >= float(np.sqrt(np.mean(r**2))) else r

    sr = int(stem["sr"])
    x = bass_mono
    
    # Apply frequency filters
    if DEFAULT_POST_HIGHPASS_HZ > 0:
        x = apply_filter(x, sr, DEFAULT_POST_HIGHPASS_HZ, "highpass")
    if DEFAULT_POST_LOWPASS_HZ < sr / 2:
        x = apply_filter(x, sr, DEFAULT_POST_LOWPASS_HZ, "lowpass")

    # Apply compression to reduce dynamic range for consistent pitch detection
    x = _compress(x, sr, threshold_db=-12.0, ratio=4.0, attack_ms=10.0, release_ms=100.0)

    # Normalize amplitude
    absx = np.abs(x)
    if absx.size:
        stride = max(1, int(absx.size / 100000))
        ref = float(np.percentile(absx.flatten()[::stride], 90)) if absx.size > 100000 else float(np.percentile(absx, 90))
        if ref > 1e-6:
            gain = (10 ** (-3.0 / 20)) / ref
            x = np.clip(x * gain, -1.0, 1.0)
        else:
            peak = float(np.max(absx))
            x = x * ((10 ** (-3.0 / 20)) / peak) if peak > 1e-6 else x

    # Apply fade in/out
    fade = int(sr * 0.008)
    if fade > 1 and x.size > fade * 2:
        win = np.hanning(fade * 2)
        x = x.copy()
        x[:fade] *= win[:fade]
        x[-fade:] *= win[-fade:]

    # Align to mix
    source_mono = src["original"].sum(dim=0, keepdim=True).float()
    if src["sr"] != sr:
        source_mono = Resample(src["sr"], sr)(source_mono)
    ref = source_mono.squeeze(0).detach().cpu().numpy().astype(np.float32)
    
    if x.size and ref.size:
        max_shift = int(0.05 * sr)
        window = min(int(sr * 15), x.size, ref.size)
        if window > 0:
            best_off, best = 0, -np.inf
            for off in range(-max_shift, max_shift + 1):
                if off >= 0:
                    a, b = x[off : off + window], ref[:window]
                else:
                    a, b = x[: window + off], ref[-off : -off + (window + off)]
                score = float(np.sum(a * b)) if a.size and b.size else -np.inf
                if score > best:
                    best, best_off = score, off
            y = x[best_off:] if best_off > 0 else (np.concatenate([np.zeros((-best_off,), dtype=x.dtype), x]) if best_off < 0 else x)
            x = (np.pad(y, (0, max(0, ref.size - y.size)))[: ref.size]).astype(np.float32)

    # Prepare for analysis at BasicPitch sample rate
    analysis_sr = int(AUDIO_SAMPLE_RATE)
    analysis_audio = x
    if sr != analysis_sr:
        t = Resample(sr, analysis_sr)(torch.from_numpy(analysis_audio).unsqueeze(0)).squeeze(0)
        analysis_audio = t.detach().cpu().numpy().astype(np.float32)

    ratio = (float(analysis_sr) / float(sr)) if sr else 1.0
    pyin_hop = max(32, int(round(DEFAULT_PYIN_HOP * ratio)))
    pyin_frame = max(pyin_hop * 2, int(round(DEFAULT_PYIN_FRAME * ratio)))
    
    return ro(
        {
            "bass_sr": sr,
            "bass_mono": x.astype(np.float32),
            "source_mono": source_mono.detach().cpu(),
            "analysis_sr": analysis_sr,
            "analysis_audio": analysis_audio.astype(np.float32),
            "pyin_hop": int(pyin_hop),
            "pyin_frame": int(pyin_frame),
            "bpm": float(src.get("bpm", 0.0) or 0.0),
        }
    )
