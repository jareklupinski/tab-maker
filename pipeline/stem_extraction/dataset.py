"""Flexible dataset loading for stem separation training.

Supports:
- MUSDB18/MUSDB18-HQ (auto-download)
- MedleyDB (manual placement)
- Custom stem folders (mix.wav + bass.wav pairs)
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterator, Literal

import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader

from .config import SAMPLE_RATE, TRAIN_CHUNK_SECONDS


class StemDataset(Dataset):
    """Dataset for stem separation training."""
    
    def __init__(
        self,
        sources: list[dict],
        chunk_seconds: float = TRAIN_CHUNK_SECONDS,
        sample_rate: int = SAMPLE_RATE,
        augment: bool = True,
    ):
        """
        Args:
            sources: List of {"mix": Path, "bass": Path} dicts
            chunk_seconds: Length of random chunks for training
            sample_rate: Target sample rate
            augment: Apply data augmentation
        """
        self.sources = sources
        self.chunk_samples = int(chunk_seconds * sample_rate)
        self.sample_rate = sample_rate
        self.augment = augment
    
    def __len__(self) -> int:
        return len(self.sources)
    
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        src = self.sources[idx]
        mix, mix_sr = torchaudio.load(src["mix"])
        bass, bass_sr = torchaudio.load(src["bass"])
        
        # Resample if needed
        if mix_sr != self.sample_rate:
            mix = torchaudio.functional.resample(mix, mix_sr, self.sample_rate)
        if bass_sr != self.sample_rate:
            bass = torchaudio.functional.resample(bass, bass_sr, self.sample_rate)
        
        # Ensure stereo
        if mix.shape[0] == 1:
            mix = mix.repeat(2, 1)
        if bass.shape[0] == 1:
            bass = bass.repeat(2, 1)
        
        # Align lengths
        min_len = min(mix.shape[1], bass.shape[1])
        mix, bass = mix[:, :min_len], bass[:, :min_len]
        
        # Random chunk
        if min_len > self.chunk_samples:
            start = random.randint(0, min_len - self.chunk_samples)
            mix = mix[:, start:start + self.chunk_samples]
            bass = bass[:, start:start + self.chunk_samples]
        else:
            # Pad if too short
            pad = self.chunk_samples - min_len
            mix = torch.nn.functional.pad(mix, (0, pad))
            bass = torch.nn.functional.pad(bass, (0, pad))
        
        # Augmentation
        if self.augment:
            mix, bass = self._augment(mix, bass)
        
        return {"mix": mix, "bass": bass}
    
    def _augment(self, mix: torch.Tensor, bass: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply augmentations that preserve mix-bass relationship."""
        # Random gain (same for both)
        if random.random() < 0.5:
            gain = random.uniform(0.5, 1.5)
            mix, bass = mix * gain, bass * gain
        
        # Channel swap (same for both)
        if random.random() < 0.5:
            mix, bass = mix.flip(0), bass.flip(0)
        
        # Polarity inversion (same for both)
        if random.random() < 0.3:
            mix, bass = -mix, -bass
        
        return mix, bass


def load_musdb18(root: Path, split: Literal["train", "test"] = "train") -> list[dict]:
    """Load MUSDB18 dataset paths."""
    sources = []
    split_dir = root / split
    if not split_dir.exists():
        print(f"MUSDB18 not found at {root}. Download with: musdb.download(root='{root}')")
        return []
    
    for track_dir in sorted(split_dir.iterdir()):
        if not track_dir.is_dir():
            continue
        mix_path = track_dir / "mixture.wav"
        bass_path = track_dir / "bass.wav"
        if mix_path.exists() and bass_path.exists():
            sources.append({"mix": mix_path, "bass": bass_path, "name": track_dir.name})
    
    return sources


def load_medleydb(root: Path) -> list[dict]:
    """Load MedleyDB dataset paths (requires manual download)."""
    sources = []
    if not root.exists():
        print(f"MedleyDB not found at {root}")
        return []
    
    for track_dir in sorted(root.iterdir()):
        if not track_dir.is_dir():
            continue
        
        # MedleyDB structure: track/track_MIX.wav and track/track_STEMS/
        mix_path = track_dir / f"{track_dir.name}_MIX.wav"
        stems_dir = track_dir / f"{track_dir.name}_STEMS"
        
        if not mix_path.exists() or not stems_dir.exists():
            continue
        
        # Find bass stem (naming varies)
        bass_stems = list(stems_dir.glob("*[Bb]ass*.wav"))
        if bass_stems:
            sources.append({"mix": mix_path, "bass": bass_stems[0], "name": track_dir.name})
    
    return sources


def load_custom_stems(root: Path) -> list[dict]:
    """Load custom stem folders (expects mix.wav + bass.wav in each subfolder)."""
    sources = []
    if not root.exists():
        return []
    
    for track_dir in sorted(root.iterdir()):
        if not track_dir.is_dir():
            continue
        
        mix_path = track_dir / "mix.wav"
        bass_path = track_dir / "bass.wav"
        
        # Also check common alternatives
        if not mix_path.exists():
            for alt in ["mixture.wav", "full.wav", "song.wav"]:
                if (track_dir / alt).exists():
                    mix_path = track_dir / alt
                    break
        
        if mix_path.exists() and bass_path.exists():
            sources.append({"mix": mix_path, "bass": bass_path, "name": track_dir.name})
    
    return sources


def create_dataloader(
    sources: list[dict],
    batch_size: int = 4,
    num_workers: int = 4,
    **dataset_kwargs,
) -> DataLoader:
    """Create a DataLoader from source list."""
    dataset = StemDataset(sources, **dataset_kwargs)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
