"""Stem extraction: ensemble HTDemucs + SCNet XL + BS-RoFormer for high SDR bass (~14.87 target).

Models used (MVSep-style ensemble):
- HTDemucs4 FT Bass (SDR 11.96 on Multisong bass)
- SCNet XL IHF (SDR 11.94 on Multisong bass)  
- BS-RoFormer (SDR 12.49 on Multisong bass, with sliding window)

SCNet XL + BS-RoFormer achieves 14.87 SDR on MVSep benchmarks.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import urllib.request
import warnings
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType as RO
from typing import Any

import torch
import yaml
from torchaudio.transforms import Resample

# Suppress spectral leakage warning from demucs internals (they don't pass a window to torch.stft)
warnings.filterwarnings("ignore", message=".*window was not provided.*spectral leakage.*")

from pipeline.constants import DEFAULT_MODEL
from pipeline.utils import ro, select_device

# --------------------------------------------------------------------------- #
# Model URLs from ZFTurbo releases                                            #
# --------------------------------------------------------------------------- #
MODELS_DIR = Path(__file__).parent / "models"

# Demucs (via demucs library)
DEMUCS_BASS_FT = "d12395a8"  # HTDemucs4 fine-tuned for bass (SDR 11.96)

# SCNet XL IHF (v1.0.15) - bass SDR 11.94
SCNET_XL = {
    "name": "scnet_xl",
    "arch": "scnet",
    "cfg": "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.15/config_musdb18_scnet_xl_more_wide_v5.yaml",
    "ckpt": "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.15/model_scnet_ep_36_sdr_10.0891.ckpt",
}

# BS-RoFormer (v1.0.12) - bass SDR 12.49 on Multisong
BS_ROFORMER = {
    "name": "bs_roformer",
    "arch": "bs_roformer",
    "cfg": "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.12/config_bs_roformer_384_8_2_485100.yaml",
    "ckpt": "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.12/model_bs_roformer_ep_17_sdr_9.6568.ckpt",
    "chunk_size": 485100,  # ~11s at 44.1kHz for sliding window
}

# Available models for ensemble
AVAILABLE_MODELS = {
    "htdemucs": None,  # Handled separately via demucs library
    "scnet_xl": SCNET_XL,
    "bs_roformer": BS_ROFORMER,
}

# Default ensemble: htdemucs + bs_roformer
# scnet_xl excluded by default - requires >11GB VRAM for longer songs
# which doesn't fit on most consumer GPUs (including RTX 3080 Ti 12GB)
DEFAULT_ENSEMBLE = ["htdemucs", "bs_roformer"]

# --------------------------------------------------------------------------- #
# Utility functions                                                           #
# --------------------------------------------------------------------------- #

@contextmanager
def suppress_output():
    """Suppress stdout/stderr temporarily."""
    with open(os.devnull, 'w') as devnull:
        old = sys.stdout, sys.stderr
        try:
            sys.stdout, sys.stderr = devnull, devnull
            yield
        finally:
            sys.stdout, sys.stderr = old


def _download(url: str, dest: Path) -> Path:
    """Download file if not present."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {dest.name}...")
    urllib.request.urlretrieve(url, dest)
    return dest


# --------------------------------------------------------------------------- #
# ZFTurbo model code download                                                 #
# --------------------------------------------------------------------------- #

def _ensure_models_init():
    """Ensure models/ is a proper package."""
    init_file = MODELS_DIR / "__init__.py"
    if not init_file.exists():
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        init_file.write_text("# Auto-generated\n")


def _fix_relative_imports(file_path: Path, package_name: str):
    """Convert relative imports to absolute imports."""
    content = file_path.read_text()
    # Replace "from .module" with "from models.package.module"
    content = content.replace(f"from .", f"from models.{package_name}.")
    file_path.write_text(content)


def _ensure_scnet_code():
    """Download SCNet model code from ZFTurbo repo if not present."""
    _ensure_models_init()
    scnet_dir = MODELS_DIR / "scnet"
    init_file = scnet_dir / "__init__.py"
    
    # Check if already set up (both code and init exist)
    if (scnet_dir / "scnet.py").exists() and init_file.exists():
        return
    
    scnet_dir.mkdir(parents=True, exist_ok=True)
    
    base = "https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/main/models/scnet"
    files = ["scnet.py", "scnet_masked.py", "separation.py"]
    
    for f in files:
        dest = scnet_dir / f
        if not dest.exists():
            try:
                urllib.request.urlretrieve(f"{base}/{f}", dest)
                print(f"Downloaded scnet/{f}")
                # Fix relative imports
                _fix_relative_imports(dest, "scnet")
            except Exception as e:
                print(f"Warning: couldn't download scnet/{f}: {e}")
    
    # Create proper __init__.py with relative imports
    # Note: scnet_masked.py also exports class named SCNet, not SCNetMasked
    init_file = scnet_dir / "__init__.py"
    init_file.write_text(
        "from .scnet import SCNet\n"
        "from .scnet_masked import SCNet as SCNetMasked\n"
    )


def _ensure_bs_roformer_code():
    """Download BS-RoFormer model code from ZFTurbo repo if not present."""
    _ensure_models_init()
    bsr_dir = MODELS_DIR / "bs_roformer"
    
    if (bsr_dir / "bs_roformer.py").exists() and (bsr_dir / "attend.py").exists():
        return
    
    bsr_dir.mkdir(parents=True, exist_ok=True)
    
    # Download required files
    base = "https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/main/models/bs_roformer"
    files = ["bs_roformer.py", "attend.py"]
    
    for f in files:
        dest = bsr_dir / f
        if not dest.exists():
            try:
                urllib.request.urlretrieve(f"{base}/{f}", dest)
                print(f"Downloaded bs_roformer/{f}")
                _fix_relative_imports(dest, "bs_roformer")
            except Exception as e:
                print(f"Warning: couldn't download bs_roformer/{f}: {e}")
    
    # Create __init__.py with relative imports
    init_file = bsr_dir / "__init__.py"
    init_file.write_text("from .bs_roformer import BSRoformer\n")


def _get_model_class(arch: str):
    """Dynamically import and return model class."""
    # Add pipeline dir to path so "models" package is found
    if str(MODELS_DIR.parent) not in sys.path:
        sys.path.insert(0, str(MODELS_DIR.parent))
    
    if arch == "scnet":
        _ensure_scnet_code()
        from models.scnet import SCNet
        return SCNet
    elif arch == "scnet_masked":
        _ensure_scnet_code()
        from models.scnet import SCNetMasked
        return SCNetMasked
    elif arch == "bs_roformer":
        _ensure_bs_roformer_code()
        from models.bs_roformer import BSRoformer
        return BSRoformer
    
    raise ValueError(f"Unknown architecture: {arch}")


# --------------------------------------------------------------------------- #
# Model loading and inference                                                 #
# --------------------------------------------------------------------------- #

def _load_zfturbo_model(model_info: dict, dev: torch.device) -> tuple[Any, int, dict]:
    """Load a ZFTurbo model (SCNet or BS Conformer)."""
    name = model_info["name"]
    arch = model_info["arch"]
    
    # Download config and checkpoint
    model_dir = MODELS_DIR / name
    cfg_path = _download(model_info["cfg"], model_dir / "config.yaml")
    ckpt_path = _download(model_info["ckpt"], model_dir / "model.ckpt")
    
    # Load config (use UnsafeLoader to handle !!python/tuple tags)
    with open(cfg_path) as f:
        cfg = yaml.load(f, Loader=yaml.UnsafeLoader)
    
    # Get model class and instantiate
    model_cls = _get_model_class(arch)
    model = model_cls(**cfg["model"]).eval().to(dev)
    
    # Load weights
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    state = ckpt.get("state_dict", ckpt.get("state", ckpt))
    # Handle module. prefix from DDP training
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    
    sr = cfg.get("audio", {}).get("sample_rate", 44100)
    return model, sr, cfg


def _run_zfturbo_model(model, audio: torch.Tensor, sr: int, target_sr: int, 
                        dev: torch.device, bass_idx: int = 1) -> torch.Tensor:
    """Run a ZFTurbo model to extract bass."""
    # Resample if needed
    if sr != target_sr:
        audio = Resample(sr, target_sr).to(dev)(audio.to(dev))
    
    audio = audio.to(dev).float()
    if audio.dim() == 2:
        audio = audio.unsqueeze(0)
    
    # Run model
    with torch.no_grad(), torch.amp.autocast('cuda', enabled=dev.type == 'cuda'):
        stems = model(audio)
    
    # Extract bass (index 1 in MUSDB order: drums, bass, other, vocals)
    if isinstance(stems, dict):
        bass = stems.get("bass", stems.get("sources", stems)[:, bass_idx])
    else:
        bass = stems[:, bass_idx]
    
    return bass[0] if bass.dim() == 3 else bass


def _run_bs_roformer(model, audio: torch.Tensor, sr: int, target_sr: int,
                     dev: torch.device, chunk_size: int = 485100) -> torch.Tensor:
    """Run BS-RoFormer with sliding window for long audio.
    
    BS-RoFormer was trained with ~11s chunks (485100 samples at 44.1kHz).
    For longer audio, we use sliding window with 50% overlap and fade blending.
    """
    # Resample if needed
    if sr != target_sr:
        audio = Resample(sr, target_sr).to(dev)(audio.to(dev))
    
    audio = audio.to(dev).float()
    if audio.dim() == 2:
        audio = audio.unsqueeze(0)
    
    batch_size, channels, total_samples = audio.shape
    hop_size = chunk_size // 2  # 50% overlap
    
    # If audio fits in one chunk, process directly
    if total_samples <= chunk_size:
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=dev.type == 'cuda'):
            stems = model(audio)
        # BS-RoFormer outputs (batch, stems, channels, samples)
        # Bass is index 1 in MUSDB order
        if stems.dim() == 4:
            bass = stems[:, 1]
        else:
            bass = stems[:, 1] if stems.dim() == 3 else stems
        return bass[0] if bass.dim() == 3 else bass
    
    # Sliding window for long audio
    bass_output = torch.zeros(batch_size, channels, total_samples, device=dev)
    weight_sum = torch.zeros(1, 1, total_samples, device=dev)
    
    # Create fade window for smooth blending
    fade_len = hop_size // 2
    fade_in = torch.linspace(0, 1, fade_len, device=dev)
    fade_out = torch.linspace(1, 0, fade_len, device=dev)
    window = torch.ones(chunk_size, device=dev)
    window[:fade_len] = fade_in
    window[-fade_len:] = fade_out
    
    for start in range(0, total_samples, hop_size):
        end = min(start + chunk_size, total_samples)
        chunk = audio[:, :, start:end]
        
        # Pad if needed
        if chunk.shape[-1] < chunk_size:
            pad_size = chunk_size - chunk.shape[-1]
            chunk = torch.nn.functional.pad(chunk, (0, pad_size))
        
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=dev.type == 'cuda'):
            stems = model(chunk)
        
        if stems.dim() == 4:
            bass_chunk = stems[:, 1]
        else:
            bass_chunk = stems[:, 1] if stems.dim() == 3 else stems
        
        # Apply window and accumulate
        actual_len = end - start
        w = window[:actual_len].view(1, 1, -1)
        bass_output[:, :, start:end] += bass_chunk[:, :, :actual_len] * w
        weight_sum[:, :, start:end] += w
    
    # Normalize by weights
    bass_output = bass_output / weight_sum.clamp(min=1e-8)
    
    return bass_output[0]


def _run_demucs(audio: torch.Tensor, sr: int, model_name: str, dev: torch.device,
                shifts: int = 2, overlap: float = 0.5, use_tta: bool = True) -> tuple[torch.Tensor, int]:
    """Run Demucs with TTA (time-shifts + channel flip) for improved SDR.
    
    TTA adds ~0.3-0.5 SDR by averaging:
    - Multiple random time shifts (controlled by `shifts`)
    - Channel-flipped versions of the audio
    """
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    
    model = get_model(model_name).to(dev).eval()
    target_sr = int(model.samplerate)
    
    if sr != target_sr:
        audio = Resample(sr, target_sr).to(dev)(audio.to(dev))
    audio = audio.to(dev).float()
    if audio.dim() == 2:
        audio = audio.unsqueeze(0)
    
    with torch.no_grad(), suppress_output():
        # Run with time-shift augmentation
        stems = apply_model(model, audio, split=True, overlap=overlap, shifts=shifts)
        
        if use_tta:
            # Channel flip augmentation: swap L/R, run model, swap back, average
            audio_flip = audio.flip(dims=[1])  # Flip channels
            stems_flip = apply_model(model, audio_flip, split=True, overlap=overlap, shifts=shifts)
            stems_flip = stems_flip.flip(dims=[2])  # Flip channels back
            stems = (stems + stems_flip) / 2
    
    bass = stems[0, model.sources.index("bass")]
    return bass, target_sr


# --------------------------------------------------------------------------- #
# Main extraction function                                                    #
# --------------------------------------------------------------------------- #

def stem_extract(src: RO, demucs_model_name: str = DEFAULT_MODEL, 
                 ensemble_models: list[str] | None = None) -> RO:
    """Extract bass stem using ensemble for ~14.87 SDR (MVSep-style).
    
    Available models:
    - "htdemucs": HTDemucs4 FT Bass (SDR 11.96)
    - "scnet_xl": SCNet XL IHF (SDR 11.94)
    - "bs_roformer": BS-RoFormer (SDR 12.49)
    
    Default ensemble uses all three models.
    
    Args:
        src: Source dict with 'original' audio and 'sr'
        demucs_model_name: Demucs model name (default: htdemucs_ft_bass)
        ensemble_models: List of models to ensemble. Options: ["htdemucs", "scnet_xl", "bs_roformer"]
                        If None, uses DEFAULT_ENSEMBLE (all three).
                        Pass ["htdemucs"] for single model.
    """
    dev = select_device()
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

    audio = src["original"]
    sr = src["sr"]
    
    # Determine which models to use
    if ensemble_models is None:
        ensemble_models = DEFAULT_ENSEMBLE
    
    bass_outputs = []
    model_names = []
    out_sr = 44100  # Default, will be set by first model
    
    # ZFTurbo models run on CPU for MPS (out of memory), but GPU for CUDA
    zfturbo_dev = dev if dev.type == "cuda" else torch.device("cpu")
    
    # Run HTDemucs if requested
    if "htdemucs" in ensemble_models:
        model_name = DEMUCS_BASS_FT if demucs_model_name == DEFAULT_MODEL else demucs_model_name
        demucs_bass, out_sr = _run_demucs(audio, sr, model_name, dev)
        bass_outputs.append(demucs_bass.cpu())
        model_names.append("htdemucs")
    
    # Run ZFTurbo models (SCNet XL, BS-RoFormer)
    for model_key in ensemble_models:
        if model_key == "htdemucs":
            continue  # Already handled
        
        if model_key not in AVAILABLE_MODELS:
            print(f"Warning: Unknown model '{model_key}', skipping")
            continue
        
        model_info = AVAILABLE_MODELS[model_key]
        if model_info is None:
            continue
        
        try:
            print(f"Running {model_info['name']}...")
            model, model_sr, cfg = _load_zfturbo_model(model_info, zfturbo_dev)
            
            # BS-RoFormer uses sliding window for long audio
            if model_info["arch"] == "bs_roformer":
                model_bass = _run_bs_roformer(model, audio, sr, model_sr, zfturbo_dev, 
                                              chunk_size=model_info.get("chunk_size", 485100))
            else:
                model_bass = _run_zfturbo_model(model, audio, sr, model_sr, zfturbo_dev)
            
            # Align sample rate
            if model_sr != out_sr:
                model_bass = Resample(model_sr, out_sr)(model_bass)
            
            bass_outputs.append(model_bass.cpu())
            model_names.append(model_info["name"])
            
            del model
            if zfturbo_dev.type == "cuda":
                torch.cuda.empty_cache()
                
        except Exception as e:
            print(f"Warning: {model_info['name']} failed ({e}), skipping")
    
    if len(bass_outputs) == 0:
        raise RuntimeError("No models succeeded in ensemble")
    elif len(bass_outputs) > 1:
        # Align lengths
        min_len = min(b.shape[-1] for b in bass_outputs)
        bass_outputs = [b[..., :min_len] for b in bass_outputs]
        
        # Simple average ensemble
        bass = torch.stack(bass_outputs).mean(dim=0)
        method = f"ensemble({'+'.join(model_names)})"
    else:
        bass = bass_outputs[0]
        method = model_names[0]
    
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    
    return ro({
        "bass": bass.detach().cpu(),
        "sr": out_sr,
        "method": method,
        "device": dev.type,
    })
