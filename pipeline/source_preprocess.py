"""Source preprocessing stage: load audio and estimate BPM."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType as RO

import numpy as np
import torchaudio

from pipeline.utils import estimate_bpm_from_audio, ro


def source_preprocess(song: Path) -> RO:
    """Load audio file and estimate BPM from the original mix."""
    original, sr = torchaudio.load(song)
    original = original.detach().cpu()
    sr_i = int(sr)
    
    # BPM should come from the original mix, not the isolated bass stem.
    mix = original
    if mix.ndim == 2 and mix.shape[0] > 1:
        mix = mix.mean(dim=0)
    elif mix.ndim == 2:
        mix = mix.squeeze(0)
    mix_np = mix.detach().cpu().numpy().astype(np.float32)
    bpm = estimate_bpm_from_audio(mix_np, sr_i)
    
    return ro(
        {
            "song": song,
            "name": song.name,
            "stem": song.stem,
            "original": original,
            "sr": sr_i,
            "duration": float(original.shape[1]) / float(sr_i) if sr_i else 0.0,
            "bpm": float(bpm),
        }
    )
