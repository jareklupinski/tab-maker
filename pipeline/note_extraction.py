"""Note extraction stages: pYIN, BasicPitch, and CREPE model inference."""

from __future__ import annotations

import platform
from types import MappingProxyType as RO

import librosa
import numpy as np
import torch
import torchcrepe
from scipy.signal import medfilt

import basic_pitch.note_creation as infer
from basic_pitch import build_icassp_2022_model_path, FilenameSuffix
from basic_pitch.constants import ANNOT_N_FRAMES, AUDIO_N_SAMPLES, AUDIO_SAMPLE_RATE, FFT_HOP
from basic_pitch.inference import Model, unwrap_output, window_audio_file

# Use CoreML on macOS (faster with Apple Silicon), ONNX on Linux/Windows
if platform.system() == "Darwin":
    BASIC_PITCH_MODEL_PATH = build_icassp_2022_model_path(FilenameSuffix.coreml)
else:
    BASIC_PITCH_MODEL_PATH = build_icassp_2022_model_path(FilenameSuffix.onnx)

from pipeline.constants import (
    DEFAULT_FMIN,
    DEFAULT_FMAX,
    DEFAULT_MIN_NOTE_DUR,
    DEFAULT_BEAT_SEC,
    EVAL_THRESHOLDS,
    MODEL_MIDI_OFFSET,
    MODEL_ENERGY_TOL,
    MODEL_MIN_NOTE_DUR,
    MAX_NOTES,
    BASS_STRINGS,
)
from pipeline.utils import (
    ro,
    capture_stdout,
    count_non_overlapping_notes,
    refine_between_bounds,
    safe_percentile,
    clamp,
)


def pyin_note_extraction(post: RO) -> RO:
    """Extract notes using pYIN pitch tracking."""
    y, sr, hop, frame = post["analysis_audio"], post["analysis_sr"], post["pyin_hop"], post["pyin_frame"]
    
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=DEFAULT_FMIN,
        fmax=DEFAULT_FMAX,
        sr=sr,
        hop_length=hop,
        frame_length=frame,
        max_transition_rate=75.0,
        switch_prob=0.03,
        fill_na=0,
        center=True,
    )
    voiced_prob = medfilt(voiced_prob, kernel_size=5)
    f0 = medfilt(f0, kernel_size=5)
    frame_rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop, center=True)[0]
    if len(f0):
        frame_rms = np.pad(frame_rms, (0, max(0, len(f0) - frame_rms.shape[0])), mode="edge")[: len(f0)]

    onset_env = librosa.onset.onset_strength(
        y=y, sr=sr, hop_length=hop, aggregate=np.median, fmax=DEFAULT_FMAX, n_mels=24, lag=2, max_size=3, center=True
    )
    onset_frames = librosa.onset.onset_detect(
        y=y,
        sr=sr,
        onset_envelope=onset_env,
        units="frames",
        hop_length=hop,
        backtrack=True,
        normalize=True,
        pre_max=3,
        post_max=3,
        pre_avg=3,
        post_avg=3,
        delta=0.04,
        wait=8,
    )
    times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop)

    tempo = np.asarray(librosa.feature.tempo(onset_envelope=onset_env, sr=sr, hop_length=hop)).reshape(-1)
    bpm = float(tempo[0]) if tempo.size else 0.0
    if 60 <= bpm < 90:
        bpm *= 2
    elif 15 <= bpm < 60:
        bpm *= 4
    bpm = clamp(bpm, 90.0, 240.0)
    if len(onset_frames):
        onset_density = len(onset_frames) / max(float(times[-1]) if len(times) else 0.0, 1e-3)
        if onset_density < 0.6:
            bpm = min(240.0, max(bpm * 1.2, bpm + 10.0, 110.0))

    features = {
        "f0": f0.tolist(),
        "voiced_flag": voiced_flag.tolist(),
        "voiced_prob": voiced_prob.tolist(),
        "frame_rms": frame_rms.tolist(),
        "times": times.tolist(),
        "onset_frames": onset_frames.tolist(),
        "min_note_duration": DEFAULT_MIN_NOTE_DUR,
        "bpm": float(post.get("bpm", 0.0) or 0.0),
    }

    voiced_prob_arr = np.asarray(features["voiced_prob"], dtype=np.float32)
    frame_rms_arr = np.asarray(features["frame_rms"], dtype=np.float32)
    voiced_nonzero = voiced_prob_arr[voiced_prob_arr > 0]
    base_voiced = safe_percentile(voiced_nonzero, 75, 0.45) * 0.5
    base_silence = safe_percentile(frame_rms_arr, 20, 0.02) * 0.5
    thresholds = [
        (clamp(base_voiced * 0.8, 0.01, 0.95), clamp(base_silence * 0.7, 0.0, 0.4)),
        (clamp(base_voiced, 0.01, 0.95), clamp(base_silence, 0.0, 0.4)),
        (clamp(base_voiced * 1.2, 0.01, 0.95), clamp(base_silence * 1.3, 0.0, 0.4)),
    ]
    if any((not np.isfinite(a) or not np.isfinite(b)) for a, b in thresholds):
        thresholds = EVAL_THRESHOLDS

    def eval_pyin(voiced_thr: float, silence_thr: float) -> dict:
        f0l = features["f0"]
        vf = features["voiced_flag"]
        vp = features["voiced_prob"]
        rms = features["frame_rms"]
        tl = features["times"]
        on = features["onset_frames"]
        beat = DEFAULT_BEAT_SEC
        values = [("whole", 4.0), ("half", 2.0), ("quarter", 1.0), ("eighth", 0.5), ("sixteenth", 0.25)]
        strings = BASS_STRINGS

        def end_note(note, end_t: float, out: list):
            if note and (end_t - note["start"]) >= features["min_note_duration"]:
                dur = end_t - note["start"]
                note["duration"] = dur
                note["value"] = min(values, key=lambda kv: abs((dur / beat) - kv[1]))[0]
                out.append(note)
            return None

        events, current, ptr = [], None, 0
        onset_frame = on[ptr] if on else None
        for i, pitch in enumerate(f0l):
            t = float(tl[i]) if i < len(tl) else (float(i) * float(hop) / float(sr))
            if onset_frame is not None and i >= onset_frame:
                current = end_note(current, t, events)
                ptr += 1
                onset_frame = on[ptr] if ptr < len(on) else None
            is_voiced = bool(vf[i]) and pitch and pitch > 0 and float(vp[i]) >= voiced_thr and float(rms[i]) >= silence_thr
            if is_voiced:
                midi = int(round(12 * np.log2(float(pitch) / 440.0) + 69))
                if current and current.get("midi") != midi:
                    current = end_note(current, t, events)
                if not current:
                    eligible = [s for s in strings if midi >= s[1]]
                    if eligible:
                        name, open_m = eligible[0]
                        current = {"midi": midi, "start": float(t), "position": f"{name}{midi - open_m}"}
            else:
                current = end_note(current, t, events)
        current = end_note(current, float(tl[-1]) if tl else 0.0, events)
        non_overlap = count_non_overlapping_notes(events)
        return {"notes": events, "non_overlap": non_overlap, "overlaps": len(events) - non_overlap, "params": (float(voiced_thr), float(silence_thr))}

    candidates = [eval_pyin(a, b) for a, b in thresholds]
    best = refine_between_bounds(candidates, eval_pyin, rounds=10) or {"notes": [], "params": (0.0, 0.0), "non_overlap": 0, "overlaps": 0}
    return ro({"features": features, "best": best})


def model_note_extraction(post: RO) -> RO:
    """Extract notes using BasicPitch neural network model."""
    y, sr = post["analysis_audio"], post["analysis_sr"]
    # Use platform-appropriate model format (CoreML on macOS, ONNX on Linux)
    # Model auto-detects serialization from file extension
    model = Model(BASIC_PITCH_MODEL_PATH)
    n_overlap_frames = 30
    overlap_len = n_overlap_frames * FFT_HOP
    hop_size = AUDIO_N_SAMPLES - overlap_len

    if y.size:
        gate_frame, gate_hop = int(sr * 0.046), int(sr * 0.023)
        rms = librosa.feature.rms(y=y, frame_length=gate_frame, hop_length=gate_hop, center=True)[0]
        thr = float(np.percentile(rms, 25)) if rms.size else 0.0
        mask = np.repeat((rms >= thr).astype(np.float32), gate_hop)
        if mask.size:
            mask = np.pad(mask, (0, max(0, y.size - mask.size)), mode="edge")[: y.size]
        else:
            mask = np.ones_like(y)
        y_in = y * np.convolve(mask, np.ones(9, dtype=np.float32) / 9.0, mode="same")
    else:
        y_in = y

    pad = int(overlap_len / 2)
    audio = np.concatenate([np.zeros((pad,), np.float32), y_in.astype(np.float32), np.zeros((pad,), np.float32)])
    original_len = int(y_in.shape[0])
    out = {"note": [], "onset": [], "contour": []}
    with capture_stdout():
        for window, _ in window_audio_file(audio, hop_size):
            pred = model.predict(np.expand_dims(window, axis=0))
            for k in out:
                out[k].append(pred[k])
    unwrapped = {k: unwrap_output(np.concatenate(out[k]), original_len, n_overlap_frames) for k in out}

    min_bin = max(0, int(round(librosa.hz_to_midi(DEFAULT_FMIN) - infer.MIDI_OFFSET)))
    max_bin = min(unwrapped["note"].shape[1] - 1, int(round(librosa.hz_to_midi(DEFAULT_FMAX) - infer.MIDI_OFFSET)))
    downsample = 2
    raw = {}
    for k in ("note", "onset"):
        band = unwrapped[k][:, min_bin : max_bin + 1]
        raw[k] = np.round(np.where(band >= 0.2, band, 0.0)[::downsample], 3).tolist()

    n_frames = len(raw.get("note") or [])
    base_hop = (AUDIO_N_SAMPLES / float(ANNOT_N_FRAMES)) / float(AUDIO_SAMPLE_RATE) if AUDIO_SAMPLE_RATE and ANNOT_N_FRAMES else 0.0
    hop_seconds = float(base_hop * downsample)
    min_len = int(np.round(MODEL_MIN_NOTE_DUR / hop_seconds)) if hop_seconds > 0 else 0
    meta = {
        "times": (np.arange(n_frames) * hop_seconds).tolist(),
        "min_note_len": int(min_len),
        "min_note_dur": float(MODEL_MIN_NOTE_DUR),
        "min_midi": int(round(librosa.hz_to_midi(DEFAULT_FMIN))),
        "max_midi": int(round(librosa.hz_to_midi(DEFAULT_FMAX))),
        "hop_seconds": float(hop_seconds),
    }

    note_rows = raw.get("note") or []
    onset_rows = raw.get("onset") or []
    note_vals = np.asarray([v for row in note_rows for v in (row or [])], np.float32)
    onset_vals = np.asarray([v for row in onset_rows for v in (row or [])], np.float32)
    base_frame = safe_percentile(note_vals[note_vals > 0], 70, 0.25) * 0.5
    base_onset = safe_percentile(onset_vals[onset_vals > 0], 80, 0.35) * 0.5
    thresholds = [
        (clamp(base_onset * 0.8, 0.01, 0.95), clamp(base_frame * 0.8, 0.01, 0.95)),
        (clamp(base_onset, 0.01, 0.95), clamp(base_frame, 0.01, 0.95)),
        (clamp(base_onset * 1.2, 0.01, 0.95), clamp(base_frame * 1.2, 0.01, 0.95)),
    ]
    if any((not np.isfinite(a) or not np.isfinite(b)) for a, b in thresholds):
        thresholds = EVAL_THRESHOLDS

    def eval_model(onset_thr: float, frame_thr: float) -> dict:
        remaining = [list(r) if r is not None else [] for r in (raw.get("note") or [])]
        onsets = raw.get("onset") or []
        n = len(remaining)
        events = []
        for t in range(n - 2, -1, -1):
            row = onsets[t] if t < len(onsets) else []
            for f, onset_val in enumerate(row):
                if onset_val < onset_thr:
                    continue
                if f >= len(remaining[t]) or remaining[t][f] < frame_thr:
                    continue
                i, k = t + 1, 0
                while i < n - 1 and k < MODEL_ENERGY_TOL:
                    energy = remaining[i][f] if f < len(remaining[i]) else 0.0
                    k = 0 if energy >= frame_thr else (k + 1)
                    i += 1
                i -= k
                if i - t <= meta["min_note_len"]:
                    continue
                midi = MODEL_MIDI_OFFSET + f
                if midi < meta["min_midi"] or midi > meta["max_midi"]:
                    continue
                amp = max((remaining[j][f] if f < len(remaining[j]) else 0.0) for j in range(t, i)) if i > t else 0.0
                events.append((t, i, int(midi), float(amp)))
                for j in range(t, i):
                    if f < len(remaining[j]):
                        remaining[j][f] = 0.0
        events.sort(key=lambda e: e[0])

        if not events or len(events) > MAX_NOTES:
            notes = []
        else:
            times = meta["times"]
            hs = meta["hop_seconds"]
            mnd = meta["min_note_dur"]
            durations = [("whole", 32), ("half", 16), ("quarter", 8), ("eighth", 4), ("16th", 2), ("32nd", 1)]
            notes = []
            for idx, (s, e, midi, amp) in enumerate(events):
                if midi < 21 or midi > 108:
                    continue
                start = float(times[s]) if s < len(times) else float(s) * hs
                end = float(times[e]) if e < len(times) else float(e) * hs
                next_s = events[idx + 1][0] if idx + 1 < len(events) else None
                next_start = float(times[next_s]) if next_s is not None and next_s < len(times) else (float(next_s) * hs if next_s is not None else start + 10.0)
                gap, dur = float(next_start - start), float(end - start)
                string, open_m = ("G", 43) if midi >= 43 else (("D", 38) if midi >= 38 else (("A", 33) if midi >= 33 else ("E", 28)))
                value = next((name for name, mult in durations if (mult * mnd) <= gap + 0.005 and (mult * mnd) <= dur * 2.0 + 0.1), "32nd")
                notes.append({"midi": int(midi), "start": start, "duration": dur, "position": f"{string}{midi - open_m}", "value": value, "amplitude": float(amp)})

            notes = sorted(notes, key=lambda n: (n["midi"], n["start"]))
            merged = []
            for n0 in notes:
                if merged and merged[-1]["midi"] == n0["midi"]:
                    prev_end = merged[-1]["start"] + merged[-1]["duration"]
                    if n0["start"] - prev_end <= 0.05:
                        new_end = max(prev_end, n0["start"] + n0["duration"])
                        merged[-1] = {**merged[-1], "duration": float(new_end - merged[-1]["start"])}
                        continue
                merged.append(n0)

            resolved = []
            for n0 in sorted(merged, key=lambda x: x["start"]):
                if not resolved:
                    resolved.append(n0)
                    continue
                last = resolved[-1]
                last_end = last["start"] + last["duration"]
                n_end = n0["start"] + n0["duration"]
                if n0["start"] < last_end - 1e-4:
                    if (n0.get("amplitude", 0.0), n0["duration"]) > (last.get("amplitude", 0.0), last["duration"]):
                        resolved[-1] = n0
                    else:
                        resolved[-1] = {**last, "duration": float(max(last_end, n_end) - last["start"])}
                else:
                    resolved.append(n0)

            notes = sorted(
                [
                    {
                        "midi": n0["midi"],
                        "start": round(n0["start"], 3),
                        "duration": round(n0["duration"], 3),
                        "position": n0["position"],
                        "value": n0["value"],
                        "amplitude": round(float(n0.get("amplitude", 0.0)), 4),
                    }
                    for n0 in resolved
                ],
                key=lambda n0: n0["start"],
            )

        non_overlap = count_non_overlapping_notes(notes)
        return {"notes": notes, "non_overlap": non_overlap, "overlaps": len(notes) - non_overlap, "params": (float(onset_thr), float(frame_thr))}

    candidates = [eval_model(a, b) for a, b in thresholds]
    best = refine_between_bounds(candidates, eval_model, rounds=10) or {"notes": [], "params": (0.0, 0.0), "non_overlap": 0, "overlaps": 0}
    return ro({"model_data": {"output": raw, "meta": meta}, "best": best})


def crepe_note_extraction(post: RO) -> RO:
    """Extract notes using CREPE deep learning pitch tracker.
    
    CREPE is specifically designed for monophonic pitch estimation and is
    particularly good for bass frequencies where harmonic confusion can 
    affect simpler algorithms like pYIN.
    """
    y, sr = post["analysis_audio"], post["analysis_sr"]
    
    # CREPE expects 16kHz audio
    crepe_sr = 16000
    if sr != crepe_sr:
        y_crepe = librosa.resample(y, orig_sr=sr, target_sr=crepe_sr)
    else:
        y_crepe = y
    
    # Select device
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    
    # Convert to tensor and add batch dimension
    audio_tensor = torch.from_numpy(y_crepe).float().unsqueeze(0).to(device)
    
    # Run CREPE with 10ms hop (160 samples at 16kHz)
    hop_samples = 160  # 10ms at 16kHz
    
    # CREPE's model covers C1 (32.7 Hz) to B7 (3951 Hz) with 360 bins of 20 cents each
    # The fmin bug only occurs if you go BELOW the model's floor (32.7 Hz)
    # Bass guitar E0 = 41.2 Hz is safely above this threshold
    crepe_fmin = 32.65  # C1 - 0.05, CREPE's lowest bin
    
    # Get pitch with periodicity (confidence measure)
    # Viterbi decoder provides temporal smoothing, reducing pitch instability
    pitch, periodicity = torchcrepe.predict(
        audio_tensor,
        crepe_sr,
        hop_length=hop_samples,
        fmin=crepe_fmin,
        fmax=float(DEFAULT_FMAX),
        model='full',
        decoder=torchcrepe.decode.viterbi,
        return_periodicity=True,
        batch_size=2048,
        device=device,
    )
    
    # Move to CPU and convert to numpy
    pitch = pitch.squeeze(0).cpu().numpy()
    periodicity = periodicity.squeeze(0).cpu().numpy()
    
    # Use periodicity as confidence (0-1 range, indicates pitch reliability)
    confidence = periodicity
    
    # Also compute RMS for silence detection
    frame_len = int(crepe_sr * 0.025)  # 25ms frames
    rms_hop = hop_samples
    rms = librosa.feature.rms(y=y_crepe, frame_length=frame_len, hop_length=rms_hop, center=True)[0]
    if len(rms) < len(pitch):
        rms = np.pad(rms, (0, len(pitch) - len(rms)), mode='edge')
    elif len(rms) > len(pitch):
        rms = rms[:len(pitch)]
    
    # Normalize RMS to 0-1 range for silence detection
    rms_max = rms.max() if rms.max() > 0 else 1.0
    frame_rms = np.clip(rms / rms_max, 0, 1)
    
    # Apply median filter to smooth pitch (viterbi already smooths, but this helps edges)
    pitch = medfilt(pitch, kernel_size=3)
    
    # Generate times array
    hop_seconds = hop_samples / crepe_sr
    times = np.arange(len(pitch)) * hop_seconds
    
    # Compute onset envelope for note segmentation (in original sr, then downsample)
    onset_env = librosa.onset.onset_strength(
        y=y, sr=sr, hop_length=int(sr * hop_seconds), 
        aggregate=np.median, fmax=DEFAULT_FMAX, n_mels=24
    )
    onset_frames = librosa.onset.onset_detect(
        y=y, sr=sr, onset_envelope=onset_env, units="frames",
        hop_length=int(sr * hop_seconds), backtrack=True,
        normalize=True, pre_max=3, post_max=3, pre_avg=3, post_avg=3,
        delta=0.04, wait=8,
    )
    
    features = {
        "pitch": pitch.tolist(),
        "confidence": confidence.tolist(),  # periodicity from CREPE
        "frame_rms": frame_rms.tolist(),    # RMS energy for silence detection
        "times": times.tolist(),
        "onset_frames": onset_frames.tolist(),
        "hop_seconds": float(hop_seconds),
        "min_note_duration": DEFAULT_MIN_NOTE_DUR,
    }
    
    # Adaptive thresholds based on data
    # Periodicity-based confidence is better calibrated than RMS
    conf_nonzero = confidence[confidence > 0.1]
    base_conf = safe_percentile(conf_nonzero, 50, 0.5) * 0.7
    base_silence = safe_percentile(frame_rms, 20, 0.02) * 0.5
    
    thresholds = [
        (clamp(base_conf * 0.7, 0.1, 0.9), clamp(base_silence * 0.7, 0.0, 0.3)),
        (clamp(base_conf, 0.1, 0.9), clamp(base_silence, 0.0, 0.3)),
        (clamp(base_conf * 1.3, 0.1, 0.9), clamp(base_silence * 1.3, 0.0, 0.3)),
    ]
    if any((not np.isfinite(a) or not np.isfinite(b)) for a, b in thresholds):
        thresholds = [(0.4, 0.01), (0.5, 0.02), (0.6, 0.03)]
    
    def eval_crepe(conf_thr: float, silence_thr: float) -> dict:
        pitches = features["pitch"]
        confs = features["confidence"]
        rms = features["frame_rms"]
        tl = features["times"]
        on = features["onset_frames"]
        beat = DEFAULT_BEAT_SEC
        values = [("whole", 4.0), ("half", 2.0), ("quarter", 1.0), ("eighth", 0.5), ("sixteenth", 0.25)]
        strings = BASS_STRINGS
        
        def end_note(note, end_t: float, out: list):
            if note and (end_t - note["start"]) >= features["min_note_duration"]:
                dur = end_t - note["start"]
                note["duration"] = dur
                note["value"] = min(values, key=lambda kv: abs((dur / beat) - kv[1]))[0]
                out.append(note)
            return None
        
        events, current, ptr = [], None, 0
        onset_frame = on[ptr] if len(on) else None
        
        for i, freq in enumerate(pitches):
            t = float(tl[i]) if i < len(tl) else float(i) * features["hop_seconds"]
            
            # Check for onset
            if onset_frame is not None and i >= onset_frame:
                current = end_note(current, t, events)
                ptr += 1
                onset_frame = on[ptr] if ptr < len(on) else None
            
            # Check if voiced
            conf = float(confs[i]) if i < len(confs) else 0.0
            rms_val = float(rms[i]) if i < len(rms) else 0.0
            is_voiced = freq > 0 and conf >= conf_thr and rms_val >= silence_thr
            
            if is_voiced:
                midi = int(round(12 * np.log2(float(freq) / 440.0) + 69))
                if current and current.get("midi") != midi:
                    current = end_note(current, t, events)
                if not current:
                    eligible = [s for s in strings if midi >= s[1]]
                    if eligible:
                        name, open_m = eligible[0]
                        current = {
                            "midi": midi, 
                            "start": float(t), 
                            "position": f"{name}{midi - open_m}",
                            "confidence": float(conf),
                        }
            else:
                current = end_note(current, t, events)
        
        # End any remaining note
        current = end_note(current, float(tl[-1]) if tl else 0.0, events)
        
        non_overlap = count_non_overlapping_notes(events)
        return {
            "notes": events, 
            "non_overlap": non_overlap, 
            "overlaps": len(events) - non_overlap, 
            "params": (float(conf_thr), float(silence_thr))
        }
    
    candidates = [eval_crepe(a, b) for a, b in thresholds]
    best = refine_between_bounds(candidates, eval_crepe, rounds=10) or {
        "notes": [], "params": (0.0, 0.0), "non_overlap": 0, "overlaps": 0
    }
    
    return ro({"features": features, "best": best})
