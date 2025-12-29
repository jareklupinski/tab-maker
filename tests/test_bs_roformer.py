#!/usr/bin/env python
"""Test BS-RoFormer model loading and the MVSep-style ensemble.

Run: .venv/bin/python tests/test_bs_roformer.py
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def test_config():
    """Test BS-RoFormer is in config."""
    print("Testing config...")
    
    from pipeline.stem_extraction.config import PRETRAINED, SLIDING_WINDOW_SECONDS
    
    assert "bs_roformer" in PRETRAINED
    assert PRETRAINED["bs_roformer"]["type"] == "bs_roformer"
    assert SLIDING_WINDOW_SECONDS == 11
    
    print(f"  BS Roformer config: {PRETRAINED['bs_roformer']}")
    print(f"  Sliding window: {SLIDING_WINDOW_SECONDS}s")
    print("✓ Config OK")
    return True


def test_bs_roformer_loading():
    """Test BS-RoFormer model loading."""
    print("\nTesting BS-RoFormer loading...")
    
    try:
        from pipeline.stem_extraction.models import load_pretrained
        
        # This will download model code and weights on first run (~500MB)
        print("  Loading BS-RoFormer (this may take a while on first run)...")
        model = load_pretrained("bs_roformer", device="cpu")
        
        print(f"  Model loaded successfully")
        print(f"  Sample rate: {model.sample_rate}")
        print(f"  Chunk size: {model._chunk_size}")
        
        print("✓ BS-RoFormer loading OK")
        return True
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"✗ BS-RoFormer loading failed: {e}")
        return False


def test_bs_roformer_inference():
    """Test BS-RoFormer inference with dummy audio."""
    print("\nTesting BS-RoFormer inference...")
    
    try:
        import torch
        from pipeline.stem_extraction.models import load_pretrained
        
        model = load_pretrained("bs_roformer", device="cpu")
        
        # Create 5 seconds of dummy audio (shorter than chunk size)
        sr = model.sample_rate
        audio = torch.randn(2, sr * 5)
        
        print(f"  Input shape: {audio.shape}")
        
        bass = model.separate_bass(audio)
        
        print(f"  Output shape: {bass.shape}")
        assert bass.shape[-1] == audio.shape[-1], "Output length should match input"
        
        print("✓ BS-RoFormer inference OK")
        return True
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"✗ BS-RoFormer inference failed: {e}")
        return False


def test_sliding_window_inference():
    """Test sliding window inference for long audio."""
    print("\nTesting sliding window inference...")
    
    try:
        import torch
        from pipeline.stem_extraction.models import load_pretrained
        
        model = load_pretrained("bs_roformer", device="cpu")
        
        # Create 20 seconds of audio (longer than chunk size ~11s)
        sr = model.sample_rate
        audio = torch.randn(2, sr * 20)
        
        print(f"  Input shape: {audio.shape} ({audio.shape[-1] / sr:.1f}s)")
        print(f"  Chunk size: {model._chunk_size} ({model._chunk_size / sr:.1f}s)")
        
        bass = model.separate_bass(audio)
        
        print(f"  Output shape: {bass.shape}")
        assert bass.shape[-1] == audio.shape[-1], "Output length should match input"
        
        print("✓ Sliding window inference OK")
        return True
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"✗ Sliding window inference failed: {e}")
        return False


def test_mvsep_ensemble():
    """Test MVSep-style ensemble (SCNet XL + BS Roformer)."""
    print("\nTesting MVSep-style ensemble...")
    
    try:
        from pipeline.stem_extraction.ensemble import BassEnsemble
        
        # Default should be SCNet XL + BS Roformer
        ensemble = BassEnsemble(device="cpu", use_tta=False)
        
        print(f"  Model names: {ensemble.model_names}")
        assert "scnet_xl" in ensemble.model_names
        assert "bs_roformer" in ensemble.model_names
        
        print("✓ MVSep ensemble config OK")
        return True
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"✗ MVSep ensemble failed: {e}")
        return False


if __name__ == "__main__":
    results = []
    
    results.append(("config", test_config()))
    results.append(("mvsep_ensemble", test_mvsep_ensemble()))
    
    # Optional: test model loading (takes time, downloads ~500MB)
    if "--with-models" in sys.argv:
        results.append(("bs_roformer_loading", test_bs_roformer_loading()))
        
        if "--with-inference" in sys.argv:
            results.append(("bs_roformer_inference", test_bs_roformer_inference()))
            results.append(("sliding_window", test_sliding_window_inference()))
    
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
