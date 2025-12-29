"""Model wrappers for bass separation.

Provides unified interface for:
- Demucs (via pretrained library)
- SCNet/SCNet-Masked (from ZFTurbo)
- Custom trained models
"""

from __future__ import annotations

import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml

from .config import MODELS_DIR, CHECKPOINTS_DIR, SAMPLE_RATE


class BassSeparator(ABC, nn.Module):
    """Abstract base for bass separation models."""
    
    @abstractmethod
    def separate_bass(self, mix: torch.Tensor) -> torch.Tensor:
        """Extract bass from mix. Input/output: (batch, channels, samples)"""
        pass
    
    @property
    @abstractmethod
    def sample_rate(self) -> int:
        pass


class DemucsWrapper(BassSeparator):
    """Wrapper for Demucs models."""
    
    def __init__(self, model_name: str = "htdemucs_ft_bass", device: str = "cpu"):
        super().__init__()
        from demucs.pretrained import get_model
        self.model = get_model(model_name)
        self._device = device
        self._sr = int(self.model.samplerate)
        self.model.to(device)
    
    def separate_bass(self, mix: torch.Tensor) -> torch.Tensor:
        from demucs.apply import apply_model
        mix = mix.to(self._device)
        if mix.dim() == 2:
            mix = mix.unsqueeze(0)
        with torch.no_grad():
            stems = apply_model(self.model, mix, split=True, overlap=0.5)
        bass_idx = self.model.sources.index("bass")
        return stems[:, bass_idx]
    
    @property
    def sample_rate(self) -> int:
        return self._sr
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.separate_bass(x)


class SCNetWrapper(BassSeparator):
    """Wrapper for SCNet models from ZFTurbo."""
    
    def __init__(self, cfg_url: str, ckpt_url: str, masked: bool = False, device: str = "cpu"):
        super().__init__()
        self._device = device
        self._masked = masked
        self.model, self._sr = self._load_model(cfg_url, ckpt_url, device)
    
    def _download(self, url: str, dest: Path) -> Path:
        if dest.exists():
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
        return dest
    
    def _load_model(self, cfg_url: str, ckpt_url: str, device: str):
        # Download files
        name = "scnet_masked" if self._masked else "scnet"
        model_dir = CHECKPOINTS_DIR / name
        cfg_path = self._download(cfg_url, model_dir / "config.yaml")
        ckpt_path = self._download(ckpt_url, model_dir / "model.ckpt")
        
        # Load config
        with open(cfg_path) as f:
            cfg = yaml.load(f, Loader=yaml.UnsafeLoader)
        
        # Get model class (dynamically import from pipeline/models)
        import sys
        models_path = Path(__file__).parent.parent / "models"
        if str(models_path) not in sys.path:
            sys.path.insert(0, str(models_path))
        
        if self._masked:
            from scnet.scnet_masked import SCNet
        else:
            from scnet.scnet import SCNet
        
        model = SCNet(**cfg["model"]).eval().to(device)
        
        # Load weights
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = ckpt.get("state_dict", ckpt.get("state", ckpt))
        state = {k.replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(state)
        
        sr = cfg.get("audio", {}).get("sample_rate", SAMPLE_RATE)
        return model, sr
    
    def separate_bass(self, mix: torch.Tensor) -> torch.Tensor:
        mix = mix.to(self._device).float()
        if mix.dim() == 2:
            mix = mix.unsqueeze(0)
        
        with torch.no_grad():
            stems = self.model(mix)
        
        # Bass is index 1 in MUSDB order (drums, bass, other, vocals)
        if isinstance(stems, dict):
            bass = stems.get("bass", stems[:, 1])
        else:
            bass = stems[:, 1]
        
        return bass
    
    @property
    def sample_rate(self) -> int:
        return self._sr
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.separate_bass(x)


class BSRoformerWrapper(BassSeparator):
    """Wrapper for BS-RoFormer models from ZFTurbo.
    
    Uses sliding window inference for long audio to match MVSep quality.
    """
    
    def __init__(self, cfg_url: str, ckpt_url: str, device: str = "cpu"):
        super().__init__()
        self._device = device
        self.model, self._sr, self._chunk_size = self._load_model(cfg_url, ckpt_url, device)
    
    def _download(self, url: str, dest: Path) -> Path:
        if dest.exists():
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
        return dest
    
    def _ensure_bs_roformer_code(self):
        """Download BS-RoFormer model code from ZFTurbo repo if needed."""
        import sys
        models_path = Path(__file__).parent.parent / "models"
        bs_roformer_path = models_path / "bs_roformer"
        
        if not bs_roformer_path.exists():
            import zipfile
            import io
            
            # Download the repo
            url = "https://github.com/ZFTurbo/Music-Source-Separation-Training/archive/refs/heads/main.zip"
            print(f"Downloading BS-RoFormer model code from {url}...")
            
            with urllib.request.urlopen(url) as resp:
                with zipfile.ZipFile(io.BytesIO(resp.read())) as zf:
                    # Extract only bs_roformer folder
                    for member in zf.namelist():
                        if "/models/bs_roformer/" in member:
                            # Rewrite path
                            rel_path = member.split("/models/bs_roformer/", 1)[1]
                            if rel_path:
                                target = bs_roformer_path / rel_path
                                if member.endswith("/"):
                                    target.mkdir(parents=True, exist_ok=True)
                                else:
                                    target.parent.mkdir(parents=True, exist_ok=True)
                                    with zf.open(member) as src, open(target, "wb") as dst:
                                        dst.write(src.read())
            
            # Fix relative imports
            self._fix_relative_imports(bs_roformer_path)
        
        if str(models_path) not in sys.path:
            sys.path.insert(0, str(models_path))
    
    def _fix_relative_imports(self, path: Path):
        """Fix relative imports in downloaded code."""
        for py_file in path.glob("**/*.py"):
            content = py_file.read_text()
            # Fix imports like 'from models.bs_roformer.attend' -> 'from bs_roformer.attend'
            new_content = content.replace("from models.bs_roformer.", "from bs_roformer.")
            if new_content != content:
                py_file.write_text(new_content)
    
    def _load_model(self, cfg_url: str, ckpt_url: str, device: str):
        # Download files
        model_dir = CHECKPOINTS_DIR / "bs_roformer"
        cfg_path = self._download(cfg_url, model_dir / "config.yaml")
        ckpt_path = self._download(ckpt_url, model_dir / "model.ckpt")
        
        # Ensure model code is available
        self._ensure_bs_roformer_code()
        
        # Load config
        with open(cfg_path) as f:
            cfg = yaml.load(f, Loader=yaml.UnsafeLoader)
        
        # Import and create model
        from bs_roformer.bs_roformer import BSRoformer
        
        model_cfg = cfg.get("model", cfg)
        model = BSRoformer(**model_cfg).eval().to(device)
        
        # Load weights
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = ckpt.get("state_dict", ckpt.get("state", ckpt))
        state = {k.replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(state)
        
        sr = cfg.get("audio", {}).get("sample_rate", SAMPLE_RATE)
        chunk_size = cfg.get("audio", {}).get("chunk_size", 485100)  # ~11s at 44.1kHz
        
        return model, sr, chunk_size
    
    def separate_bass(self, mix: torch.Tensor) -> torch.Tensor:
        """Extract bass using sliding window for long audio."""
        mix = mix.to(self._device).float()
        if mix.dim() == 2:
            mix = mix.unsqueeze(0)
        
        batch_size, channels, total_samples = mix.shape
        chunk_size = self._chunk_size
        hop_size = int(chunk_size * 0.5)  # 50% overlap
        
        # If audio fits in one chunk, process directly
        if total_samples <= chunk_size:
            with torch.no_grad():
                stems = self.model(mix)
            # BS Roformer outputs (batch, stems, channels, samples)
            # Bass is index 1 in MUSDB order (drums, bass, other, vocals)
            if stems.dim() == 4:
                bass = stems[:, 1]  # (batch, channels, samples)
            else:
                bass = stems
            return bass
        
        # Sliding window for long audio
        bass_output = torch.zeros(batch_size, channels, total_samples, device=self._device)
        weight_sum = torch.zeros(1, 1, total_samples, device=self._device)
        
        # Create fade window for smooth blending
        fade_len = hop_size // 2
        fade_in = torch.linspace(0, 1, fade_len, device=self._device)
        fade_out = torch.linspace(1, 0, fade_len, device=self._device)
        window = torch.ones(chunk_size, device=self._device)
        window[:fade_len] = fade_in
        window[-fade_len:] = fade_out
        
        for start in range(0, total_samples, hop_size):
            end = min(start + chunk_size, total_samples)
            chunk = mix[:, :, start:end]
            
            # Pad if needed
            if chunk.shape[-1] < chunk_size:
                pad_size = chunk_size - chunk.shape[-1]
                chunk = torch.nn.functional.pad(chunk, (0, pad_size))
            
            with torch.no_grad():
                stems = self.model(chunk)
            
            if stems.dim() == 4:
                bass_chunk = stems[:, 1]
            else:
                bass_chunk = stems
            
            # Apply window and accumulate
            actual_len = end - start
            w = window[:actual_len].view(1, 1, -1)
            bass_output[:, :, start:end] += bass_chunk[:, :, :actual_len] * w
            weight_sum[:, :, start:end] += w
        
        # Normalize by weights
        bass_output = bass_output / weight_sum.clamp(min=1e-8)
        
        return bass_output
    
    @property
    def sample_rate(self) -> int:
        return self._sr
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.separate_bass(x)


def load_pretrained(name: str, device: str = "cpu") -> BassSeparator:
    """Load a pretrained bass separator by name."""
    from .config import PRETRAINED
    
    if name not in PRETRAINED:
        raise ValueError(f"Unknown model: {name}. Available: {list(PRETRAINED.keys())}")
    
    cfg = PRETRAINED[name]
    
    if cfg["type"] == "demucs":
        return DemucsWrapper(cfg["name"], device=device)
    elif cfg["type"] == "scnet":
        return SCNetWrapper(cfg["cfg"], cfg["ckpt"], masked=False, device=device)
    elif cfg["type"] == "scnet_masked":
        return SCNetWrapper(cfg["cfg"], cfg["ckpt"], masked=True, device=device)
    elif cfg["type"] == "bs_roformer":
        return BSRoformerWrapper(cfg["cfg"], cfg["ckpt"], device=device)
    else:
        raise ValueError(f"Unknown model type: {cfg['type']}")
