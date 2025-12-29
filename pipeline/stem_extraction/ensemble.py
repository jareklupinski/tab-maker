"""Ensemble bass extraction with multiple models.

Main entry point: extract_bass()
"""

from __future__ import annotations

from pathlib import Path

import torch
import torchaudio

from .config import SAMPLE_RATE
from .models import BassSeparator, load_pretrained
from .training import tta_inference


class BassEnsemble(BassSeparator):
    """Ensemble of bass separation models with weighted averaging.
    
    Default configuration replicates MVSep's SCNet XL + BS Roformer SW 
    approach targeting ~14.87 SDR on bass.
    """
    
    def __init__(
        self,
        model_names: list[str] | None = None,
        weights: list[float] | None = None,
        device: str = "cpu",
        use_tta: bool = True,
    ):
        super().__init__()
        # Default to MVSep-style combination: SCNet XL + BS Roformer
        # This achieves ~14.87 SDR on bass according to MVSep
        if model_names is None:
            model_names = ["scnet_xl", "bs_roformer"]
        
        self.model_names = model_names
        self.weights = weights or [1.0] * len(model_names)
        self._device = device
        self.use_tta = use_tta
        
        # Load models (lazy - done on first call)
        self._models: list[BassSeparator] | None = None
    
    def _ensure_models(self):
        if self._models is not None:
            return
        
        self._models = []
        for name in self.model_names:
            # Use CPU for SCNet on MPS (memory issues)
            dev = self._device
            if "scnet" in name and self._device == "mps":
                dev = "cpu"
            
            print(f"Loading {name} on {dev}...")
            model = load_pretrained(name, device=dev)
            self._models.append(model)
    
    def separate_bass(self, mix: torch.Tensor) -> torch.Tensor:
        self._ensure_models()
        
        if mix.dim() == 2:
            mix = mix.unsqueeze(0)
        
        # Collect predictions
        preds = []
        for model, weight in zip(self._models, self.weights):
            if weight <= 0:
                continue
            
            # Move mix to model's device
            model_device = next(model.parameters()).device
            mix_on_device = mix.to(model_device)
            
            # Apply TTA if enabled
            if self.use_tta:
                pred = tta_inference(model, mix_on_device, shifts=2, flip_channels=True)
            else:
                with torch.no_grad():
                    pred = model.separate_bass(mix_on_device)
            
            # Move back to main device and weight
            preds.append((pred.to(self._device) * weight, weight))
        
        # Weighted average
        total_weight = sum(w for _, w in preds)
        result = sum(p for p, _ in preds) / total_weight
        
        return result
    
    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.separate_bass(x)


def extract_bass(
    audio_path: str | Path,
    output_path: str | Path | None = None,
    model_names: list[str] | None = None,
    device: str | None = None,
    use_tta: bool = True,
) -> torch.Tensor:
    """Extract bass from audio file.
    
    Args:
        audio_path: Path to input audio file
        output_path: Optional path to save bass stem
        model_names: Models to use (default: ensemble of best public models)
        device: Torch device (auto-detected if None)
        use_tta: Use test-time augmentation
    
    Returns:
        Bass audio tensor (channels, samples) at 44.1kHz
    """
    # Auto-detect device
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    
    print(f"Using device: {device}")
    
    # Load audio
    audio_path = Path(audio_path)
    audio, sr = torchaudio.load(audio_path)
    
    # Resample if needed
    if sr != SAMPLE_RATE:
        audio = torchaudio.functional.resample(audio, sr, SAMPLE_RATE)
    
    # Ensure stereo
    if audio.shape[0] == 1:
        audio = audio.repeat(2, 1)
    elif audio.shape[0] > 2:
        audio = audio[:2]
    
    # Create ensemble and extract
    ensemble = BassEnsemble(
        model_names=model_names,
        device=device,
        use_tta=use_tta,
    )
    
    bass = ensemble.separate_bass(audio.to(device))
    bass = bass.squeeze(0).cpu()
    
    # Save if requested
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torchaudio.save(str(output_path), bass, SAMPLE_RATE)
        print(f"Saved bass to {output_path}")
    
    return bass
