#!/usr/bin/env python
"""Test script for stem_extraction module.

Run: .venv/bin/python tests/test_stem_extraction.py
"""

import sys
import tempfile
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def test_imports():
    """Test all module imports work."""
    print("Testing imports...")
    
    from pipeline.stem_extraction import (
        extract_bass,
        BassEnsemble,
        load_pretrained,
        BassSeparator,
        DemucsWrapper,
        SCNetWrapper,
        train,
        sdr_loss,
        CombinedLoss,
        tta_inference,
        StemDataset,
        create_dataloader,
    )
    
    print("✓ All imports successful")
    return True


def test_config():
    """Test config values."""
    print("\nTesting config...")
    
    from pipeline.stem_extraction.config import (
        SAMPLE_RATE,
        CHUNK_SECONDS,
        PRETRAINED,
        CHECKPOINTS_DIR,
        MODELS_DIR,
    )
    
    assert SAMPLE_RATE == 44100, f"Expected 44100, got {SAMPLE_RATE}"
    assert CHUNK_SECONDS == 10
    assert "htdemucs_ft_bass" in PRETRAINED
    assert "scnet_xl" in PRETRAINED
    assert "scnet_masked_xl" in PRETRAINED
    
    print(f"  SAMPLE_RATE: {SAMPLE_RATE}")
    print(f"  CHUNK_SECONDS: {CHUNK_SECONDS}")
    print(f"  PRETRAINED models: {list(PRETRAINED.keys())}")
    print(f"  CHECKPOINTS_DIR: {CHECKPOINTS_DIR}")
    print("✓ Config OK")
    return True


def test_loss_functions():
    """Test loss functions with dummy data."""
    print("\nTesting loss functions...")
    
    import torch
    from pipeline.stem_extraction.training import sdr_loss, CombinedLoss, MultiResolutionSTFTLoss
    
    # Create dummy data
    batch_size, channels, samples = 2, 2, 44100
    pred = torch.randn(batch_size, channels, samples)
    target = pred + 0.1 * torch.randn_like(pred)  # Similar but not identical
    
    # SDR loss
    sdr = sdr_loss(pred, target)
    print(f"  SDR loss: {sdr.item():.4f}")
    assert sdr.dim() == 0, "SDR should be scalar"
    
    # STFT loss
    stft_loss = MultiResolutionSTFTLoss()
    stft = stft_loss(pred, target)
    print(f"  STFT loss: {stft.item():.4f}")
    
    # Combined loss
    combined = CombinedLoss()
    total = combined(pred, target)
    print(f"  Combined loss: {total.item():.4f}")
    
    print("✓ Loss functions OK")
    return True


def test_dataset():
    """Test dataset class with mock data."""
    print("\nTesting dataset...")
    
    import tempfile
    import torch
    import torchaudio
    from pipeline.stem_extraction.dataset import StemDataset
    from pipeline.stem_extraction.config import SAMPLE_RATE
    
    # Create mock audio files
    with tempfile.TemporaryDirectory() as tmpdir:
        sources = []
        for i in range(3):
            mix_path = Path(tmpdir) / f"song{i}" / "mix.wav"
            bass_path = Path(tmpdir) / f"song{i}" / "bass.wav"
            mix_path.parent.mkdir(parents=True, exist_ok=True)
            
            # 30 seconds of audio
            mix_audio = torch.randn(2, SAMPLE_RATE * 30)
            bass_audio = torch.randn(2, SAMPLE_RATE * 30)
            
            torchaudio.save(str(mix_path), mix_audio, SAMPLE_RATE)
            torchaudio.save(str(bass_path), bass_audio, SAMPLE_RATE)
            
            sources.append({"mix": mix_path, "bass": bass_path})
        
        dataset = StemDataset(
            sources=sources,
            chunk_seconds=5,  # 5 second chunks
            augment=True,
        )
        
        print(f"  Dataset size: {len(dataset)}")
        assert len(dataset) == 3
        
        sample = dataset[0]
        print(f"  Mix shape: {sample['mix'].shape}")
        print(f"  Bass shape: {sample['bass'].shape}")
        
        assert sample["mix"].shape[0] == 2  # stereo
        assert sample["bass"].shape[0] == 2
    
    print("✓ Dataset OK")
    return True


def test_demucs_loading():
    """Test Demucs model loading (quick test, no inference)."""
    print("\nTesting Demucs loading...")
    
    try:
        from pipeline.stem_extraction.models import load_pretrained
        
        # This will download the model on first run (~300MB)
        model = load_pretrained("htdemucs_ft_bass", device="cpu")
        
        print(f"  Model loaded successfully")
        print(f"  Sample rate: {model.sample_rate}")
        print(f"  Sources: {model.model.sources}")
        
        print("✓ Demucs loading OK")
        return True
    except Exception as e:
        print(f"✗ Demucs loading failed: {e}")
        return False


def test_ensemble_init():
    """Test ensemble initialization (no model loading)."""
    print("\nTesting ensemble init...")
    
    from pipeline.stem_extraction.ensemble import BassEnsemble
    
    ensemble = BassEnsemble(
        model_names=["htdemucs_ft_bass"],  # Single model for quick test
        device="cpu",
        use_tta=False,
    )
    
    print(f"  Model names: {ensemble.model_names}")
    print(f"  Weights: {ensemble.weights}")
    print(f"  Sample rate: {ensemble.sample_rate}")
    
    print("✓ Ensemble init OK")
    return True


if __name__ == "__main__":
    results = []
    
    results.append(("imports", test_imports()))
    results.append(("config", test_config()))
    results.append(("loss_functions", test_loss_functions()))
    results.append(("dataset", test_dataset()))
    results.append(("ensemble_init", test_ensemble_init()))
    
    # Optional: test model loading (takes time on first run)
    if "--with-models" in sys.argv:
        results.append(("demucs_loading", test_demucs_loading()))
    
    print("\n" + "=" * 40)
    print("RESULTS")
    print("=" * 40)
    
    all_passed = True
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False
    
    print("=" * 40)
    if all_passed:
        print("All tests passed!")
        sys.exit(0)
    else:
        print("Some tests failed!")
        sys.exit(1)
