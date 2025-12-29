"""Shared constants for the pipeline."""

from __future__ import annotations

import logging
import os

# Suppress TensorFlow warnings
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
logging.getLogger("tensorflow").setLevel(logging.ERROR)

MAX_NOTES = 20000

DEFAULT_PYIN_HOP = 512
DEFAULT_PYIN_FRAME = 8192
DEFAULT_FMIN = 20.0
DEFAULT_FMAX = 500.0
DEFAULT_POST_LOWPASS_HZ = 500.0
DEFAULT_POST_HIGHPASS_HZ = 20.0
DEFAULT_MODEL = "d12395a8"

MODEL_MIDI_OFFSET = 21
MODEL_ENERGY_TOL = 10
MODEL_MIN_NOTE_DUR = 0.04
DEFAULT_MIN_NOTE_DUR = 0.06
DEFAULT_BEAT_SEC = 0.250
EVAL_THRESHOLDS = [(0.25, 0.20), (0.50, 0.45), (0.95, 0.75)]

# Standard bass guitar strings (name, open MIDI note)
BASS_STRINGS = [("G", 43), ("D", 38), ("A", 33), ("E", 28)]
