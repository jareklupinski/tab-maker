"""High-quality bass stem extraction module.

This module provides:
- Pretrained model inference (Demucs, SCNet)
- Ensemble methods for improved SDR
- Training pipeline for custom bass separation models
- Flexible dataset loading (MUSDB18, MedleyDB, custom stems)

Target: Match or exceed proprietary BS-RoFormer (~14.87 SDR on bass).
"""

from .ensemble import extract_bass, BassEnsemble
from .models import load_pretrained, DemucsWrapper, SCNetWrapper, BSRoformerWrapper, BassSeparator
from .training import train, sdr_loss, CombinedLoss, tta_inference
from .dataset import StemDataset, create_dataloader

__all__ = [
    # Main API
    "extract_bass",
    "BassEnsemble",
    "load_pretrained",
    # Models
    "BassSeparator",
    "DemucsWrapper",
    "SCNetWrapper",
    "BSRoformerWrapper",
    # Training
    "train",
    "sdr_loss",
    "CombinedLoss",
    "tta_inference",
    # Data
    "StemDataset",
    "create_dataloader",
]
