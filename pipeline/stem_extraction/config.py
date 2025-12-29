"""Configuration and constants for stem extraction."""

from pathlib import Path

# Paths
MODULE_DIR = Path(__file__).parent
MODELS_DIR = MODULE_DIR / "models"
CHECKPOINTS_DIR = MODULE_DIR / "checkpoints"

# Audio settings
SAMPLE_RATE = 44100
CHUNK_SECONDS = 10  # seconds per chunk for inference
OVERLAP_SECONDS = 2  # overlap between chunks

# Training defaults
TRAIN_CHUNK_SECONDS = 6
TRAIN_BATCH_SIZE = 4
TRAIN_LR = 1e-4
TRAIN_EPOCHS = 100

# Model URLs (ZFTurbo releases - best public bass models)
PRETRAINED = {
    "htdemucs_ft_bass": {
        "name": "d12395a8",
        "type": "demucs",
        "bass_sdr": 11.96,
    },
    "scnet_xl": {
        "type": "scnet",
        "cfg": "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.15/config_musdb18_scnet_xl_more_wide_v5.yaml",
        "ckpt": "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.15/model_scnet_ep_36_sdr_10.0891.ckpt",
        "bass_sdr": 11.94,
    },
    "scnet_masked_xl": {
        "type": "scnet_masked",
        "cfg": "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.17/config_musdb18_scnet_xl_ihf.yaml",
        "ckpt": "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.17/model_scnet_masked_ep_111_sdr_9.8286.ckpt",
        "bass_sdr": 11.58,
    },
    "bs_roformer": {
        "type": "bs_roformer",
        "cfg": "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.12/config_bs_roformer_384_8_2_485100.yaml",
        "ckpt": "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.12/model_bs_roformer_ep_17_sdr_9.6568.ckpt",
        "bass_sdr": 11.08,  # Multisong bass SDR
    },
}

# Sliding window inference settings (for high-quality long audio)
SLIDING_WINDOW_SECONDS = 11  # ~485100 samples at 44.1kHz
SLIDING_WINDOW_OVERLAP = 0.5  # 50% overlap for smooth transitions

# Bass frequency range (for specialized processing)
BASS_FMIN = 30.0   # Hz
BASS_FMAX = 500.0  # Hz
