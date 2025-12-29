"""Output creation stage: write audio and MIDI files."""

from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType as RO

import numpy as np
import pretty_midi
import torch
import torchaudio
from torchaudio.transforms import Resample

from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.inference import predict_and_save


@contextmanager
def _suppress_stdout():
    """Suppress stdout to hide basic_pitch debug output."""
    with open(os.devnull, 'w') as devnull:
        old_stdout = sys.stdout
        try:
            sys.stdout = devnull
            yield
        finally:
            sys.stdout = old_stdout

from pipeline.constants import BASS_STRINGS, MAX_NOTES
from pipeline.utils import (
    ro,
    write_wav_mono,
    analyze_midi_file,
    enforce_monophonic_lowest,
    filter_notes_by_silence_rms,
    notes_to_midi,
)


def output_creation(src: RO, post: RO, processed_dir: Path) -> RO:
    """Create output directory and write audio file."""
    target = processed_dir / src["stem"]
    target.mkdir(parents=True, exist_ok=True)
    bass_t = torch.from_numpy(post["bass_mono"]).unsqueeze(0)

    source_mono = post["source_mono"]
    if src["sr"] != post["bass_sr"]:
        source_mono = Resample(src["sr"], post["bass_sr"])(src["original"].sum(dim=0, keepdim=True).float())

    m = min(source_mono.shape[1], bass_t.shape[1])
    stereo = torch.cat([source_mono[:, :m], bass_t[:, :m]], dim=0)
    out_path = target / "output.mp3"
    torchaudio.save(str(out_path), stereo, int(post["bass_sr"]))
    return ro({
        "target": target,
        "output_mp3": out_path,
        "duration": float(m) / float(post["bass_sr"]) if post["bass_sr"] else 0.0,
    })


def basic_pitch_default_midi_transcription(audio_path: Path, output_directory: Path, output_stem: str) -> RO:
    """Run BasicPitch's default pipeline to write a MIDI file, then parse it to notes."""
    output_directory.mkdir(parents=True, exist_ok=True)
    before = {p.resolve() for p in output_directory.glob("*.mid")}
    
    config = {
        "onset_threshold": 0.60,
        "frame_threshold": 0.30,
        "minimum_note_length": 127.7,
        "minimum_frequency": 30.0,
        "maximum_frequency": 450.0,
        "multiple_pitch_bends": False,
        "melodia_trick": True,
        "midi_tempo": 120.0,
    }
    try:
        with _suppress_stdout():
            predict_and_save(
                [audio_path],
                output_directory,
                save_midi=True,
                sonify_midi=False,
                save_model_outputs=False,
                save_notes=False,
                model_or_model_path=ICASSP_2022_MODEL_PATH,
                onset_threshold=float(config["onset_threshold"]),
                frame_threshold=float(config["frame_threshold"]),
                minimum_note_length=float(config["minimum_note_length"]),
                minimum_frequency=float(config["minimum_frequency"]),
                maximum_frequency=float(config["maximum_frequency"]),
                multiple_pitch_bends=bool(config["multiple_pitch_bends"]),
                melodia_trick=bool(config["melodia_trick"]),
                midi_tempo=float(config["midi_tempo"]),
            )
    except Exception as exc:
        return ro({"midi_path": None, "notes": [], "error": str(exc)})

    after = {p.resolve() for p in output_directory.glob("*.mid")}
    new = [p for p in after - before if p.exists()]
    if len(new) == 1:
        midi_path = new[0]
    else:
        candidates = [p for p in sorted(after, key=lambda p: p.stat().st_mtime, reverse=True) if audio_path.stem in p.name]
        midi_path = (candidates[0] if candidates else (sorted(after, key=lambda p: p.stat().st_mtime, reverse=True)[0] if after else None))

    if not midi_path:
        return ro({"midi_path": None, "notes": [], "error": "BasicPitch did not produce a MIDI file"})

    # Normalize output filename so downstream paths are stable.
    final_midi = output_directory / f"{output_stem}_basic_pitch.mid"
    try:
        if Path(midi_path).resolve() != final_midi.resolve():
            if final_midi.exists():
                final_midi.unlink()
            Path(midi_path).rename(final_midi)
            midi_path = final_midi
    except Exception:
        midi_path = Path(midi_path)

    # Parse MIDI to note events.
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    strings = BASS_STRINGS
    notes: list[dict] = []
    for inst in pm.instruments:
        for n in inst.notes:
            start = float(n.start)
            end = float(n.end)
            dur = float(end - start)
            if dur <= 0:
                continue
            midi = int(n.pitch)
            eligible = [s for s in strings if midi >= s[1]]
            pos = None
            if eligible:
                name, open_m = eligible[0]
                pos = f"{name}{midi - open_m}"
            amp = float(getattr(n, "velocity", 0)) / 127.0 if getattr(n, "velocity", None) is not None else 0.0
            notes.append({
                "midi": midi,
                "start": start,
                "duration": dur,
                "position": pos,
                "value": None,
                "amplitude": amp,
            })

    notes.sort(key=lambda x: (float(x.get("start", 0.0)), int(x.get("midi", 0))))

    # Dump analysis to help debug artifacts.
    try:
        analysis_path = output_directory / f"{output_stem}_basic_pitch_midi_analysis.json"
        analysis = analyze_midi_file(Path(midi_path), dump_path=analysis_path)
        cleaned_notes = notes
        cleaning_applied = False
        if int(analysis.get("polyphony_max") or 0) > 1 or int(analysis.get("frames_poly_ge_2") or 0) > 0:
            cleaned_notes = enforce_monophonic_lowest(notes, overlap_tol=0.005)
            cleaning_applied = True

            pm2 = pretty_midi.PrettyMIDI(initial_tempo=float(config.get("midi_tempo") or 120.0))
            inst = pretty_midi.Instrument(program=33, is_drum=False, name="bass_mono")
            for n in cleaned_notes:
                pitch = int(n.get("midi") or 0)
                start = float(n.get("start") or 0.0)
                dur = float(n.get("duration") or 0.0)
                end = start + dur
                if dur <= 0 or end <= start:
                    continue
                vel = int(max(1, min(127, round(float(n.get("amplitude") or 0.0) * 127.0))))
                inst.notes.append(pretty_midi.Note(velocity=vel, pitch=pitch, start=start, end=end))
            pm2.instruments.append(inst)
            midi_mono_path = output_directory / f"{output_stem}_basic_pitch_mono.mid"
            pm2.write(str(midi_mono_path))
            an2_path = output_directory / f"{output_stem}_basic_pitch_mono_midi_analysis.json"
            _ = analyze_midi_file(midi_mono_path, dump_path=an2_path)

        debug_path = output_directory / f"{output_stem}_basic_pitch_run_debug.json"
        debug_path.write_text(
            json.dumps(
                {
                    "audio_path": str(audio_path),
                    "midi_path": str(midi_path),
                    "config": config,
                    "analysis": analysis,
                    "parsed_note_count": len(notes),
                    "mono_cleaning_applied": bool(cleaning_applied),
                    "mono_note_count": len(cleaned_notes),
                    "notes_sample_first": cleaned_notes[:40],
                },
                indent=2,
            )
        )
    except Exception:
        pass

    # Prefer cleaned notes when polyphony was detected.
    try:
        analysis = analyze_midi_file(Path(midi_path))
        if int(analysis.get("polyphony_max") or 0) > 1 or int(analysis.get("frames_poly_ge_2") or 0) > 0:
            notes = enforce_monophonic_lowest(notes, overlap_tol=0.005)
    except Exception:
        pass

    return ro({"midi_path": Path(midi_path), "notes": notes, "error": None, "config": config})


def final_save(
    src: RO,
    stem: RO,
    post: RO,
    pyin_res: RO,
    model_res: RO,
    tx: RO,
    out: RO,
    *,
    crepe_res: RO | None = None,
    midi_tx: RO | None = None,
    merge_notes: list[dict] | None = None,
    merge_meta: dict | None = None,
) -> None:
    """Save metadata.json and MIDI files for each transcription preset."""
    target = out["target"]
    
    # Extract raw model outputs for frontend fine-tuning
    pyin_features = dict(pyin_res.get("features", {}))
    model_data = dict(model_res.get("model_data", {})) if model_res.get("model_data") else {}
    crepe_features = dict(crepe_res.get("features", {})) if crepe_res else {}
    
    # Build metadata
    metadata = {
        "name": src["stem"],
        "bpm": float(pyin_features.get("bpm", 0.0)),
        "duration": float(out.get("duration", 0.0)),
        "demucs_model": stem.get("demucs_model"),
        "transcriptions": {},
        # Full pYIN output for frontend fine-tuning
        "pyin": {
            "f0": pyin_features.get("f0", []),
            "voiced_flag": pyin_features.get("voiced_flag", []),
            "voiced_prob": pyin_features.get("voiced_prob", []),
            "frame_rms": pyin_features.get("frame_rms", []),
            "times": pyin_features.get("times", []),
            "onset_frames": pyin_features.get("onset_frames", []),
            "min_note_duration": pyin_features.get("min_note_duration", 0.0),
            "tempo_bpm": pyin_features.get("bpm", 0.0),
        },
        # Full BasicPitch model output for frontend fine-tuning
        "model": {
            "output": model_data.get("output", {}),  # note/onset matrices
            "meta": model_data.get("meta", {}),      # timing metadata
        },
        # CREPE pitch tracking output for comparison
        "crepe": {
            "pitch": crepe_features.get("pitch", []),
            "confidence": crepe_features.get("confidence", []),
            "frame_rms": crepe_features.get("frame_rms", []),
            "times": crepe_features.get("times", []),
            "onset_frames": crepe_features.get("onset_frames", []),
            "hop_seconds": crepe_features.get("hop_seconds", 0.0),
        },
    }
    
    # Prepare transcriptions with their notes
    transcriptions = {}
    
    # pYIN transcription
    pyin_notes = (pyin_res["best"] or {}).get("notes") or []
    if pyin_notes:
        transcriptions["pyin"] = {
            "notes": pyin_notes[:MAX_NOTES],
            "midi_file": "pyin.mid",
        }
        notes_to_midi(pyin_notes[:MAX_NOTES], target / "pyin.mid", tempo=metadata["bpm"] or 120.0)
    
    # CREPE transcription
    if crepe_res:
        crepe_notes = (crepe_res["best"] or {}).get("notes") or []
        if crepe_notes:
            transcriptions["crepe"] = {
                "notes": crepe_notes[:MAX_NOTES],
                "midi_file": "crepe.mid",
            }
            notes_to_midi(crepe_notes[:MAX_NOTES], target / "crepe.mid", tempo=metadata["bpm"] or 120.0)
    
    # Model transcription (prefer BasicPitch MIDI if available)
    if midi_tx and (midi_tx.get("notes") or []):
        model_notes = list(midi_tx["notes"])[:MAX_NOTES]
        transcriptions["model"] = {
            "notes": model_notes,
            "midi_file": "model.mid",
        }
        notes_to_midi(model_notes, target / "model.mid", tempo=metadata["bpm"] or 120.0)
    elif (model_res["best"] or {}).get("notes"):
        model_notes = model_res["best"]["notes"][:MAX_NOTES]
        transcriptions["model"] = {
            "notes": model_notes,
            "midi_file": "model.mid",
        }
        notes_to_midi(model_notes, target / "model.mid", tempo=metadata["bpm"] or 120.0)
    
    # Merge transcription - prefer ensemble (tx["merged"]) over BasicPitch-only
    # The ensemble merges pYIN + BasicPitch + CREPE with voting
    if tx.get("merged"):
        merged_notes = tx["merged"][:MAX_NOTES]
        transcriptions["merge"] = {
            "notes": merged_notes,
            "midi_file": "merge.mid",
            "stats": tx.get("stats"),
        }
        notes_to_midi(merged_notes, target / "merge.mid", tempo=metadata["bpm"] or 120.0)
    elif merge_notes:
        # Fallback to silence-filtered BasicPitch if no ensemble
        merge_notes_limited = merge_notes[:MAX_NOTES]
        transcriptions["merge"] = {
            "notes": merge_notes_limited,
            "midi_file": "merge.mid",
            "silence_filter": merge_meta,
        }
        notes_to_midi(merge_notes_limited, target / "merge.mid", tempo=metadata["bpm"] or 120.0)
    
    # Consensus transcription (notes agreed by 2+ extractors)
    if tx.get("consensus"):
        consensus_notes = tx["consensus"][:MAX_NOTES]
        transcriptions["consensus"] = {
            "notes": consensus_notes,
            "midi_file": "consensus.mid",
        }
        notes_to_midi(consensus_notes, target / "consensus.mid", tempo=metadata["bpm"] or 120.0)
    
    # Add ensemble stats
    if tx.get("stats"):
        transcriptions["stats"] = tx["stats"]
    
    metadata["transcriptions"] = transcriptions
    
    # Write metadata.json
    metadata_path = target / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))
