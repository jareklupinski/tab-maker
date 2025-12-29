"""Main pipeline orchestrator."""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

# Allow running as script or as module
_PIPELINE_DIR = Path(__file__).resolve().parent
_ROOT = _PIPELINE_DIR.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pipeline.constants import DEFAULT_MODEL
from pipeline.source_preprocess import source_preprocess
from pipeline.stem_extract import stem_extract
from pipeline.stem_postprocess import stem_postprocess
from pipeline.note_extraction import pyin_note_extraction, model_note_extraction, crepe_note_extraction
from pipeline.transcription import transcription_creation
from pipeline.output import (
    output_creation,
    basic_pitch_default_midi_transcription,
    final_save,
)
from pipeline.utils import write_wav_mono, filter_notes_by_silence_rms


ROOT = _ROOT


def process_song(song: Path, processed_dir: Path, demucs_model_name: str = DEFAULT_MODEL) -> None:
    """Process a single song through all pipeline stages."""
    print(f"Processing {song.name}...")
    
    # Stage 1: Source preprocessing
    src = source_preprocess(song)
    
    # Stage 2: Stem extraction (Demucs)
    stem = stem_extract(src, demucs_model_name)
    
    # Stage 3: Stem postprocessing
    post = stem_postprocess(src, stem)
    
    # Stage 4: Note extraction (pYIN)
    pyin_res = pyin_note_extraction(post)
    print(f"Detected BPM: {float(pyin_res['features'].get('bpm', 0.0))}")
    
    # Stage 5: Note extraction (BasicPitch model)
    model_res = model_note_extraction(post)
    
    # Stage 6: Note extraction (CREPE - deep learning pitch tracker)
    crepe_res = crepe_note_extraction(post)
    print(f"CREPE detected {len(crepe_res['best']['notes'])} notes")
    
    # Stage 7: Transcription creation (merge all three extractors)
    tx = transcription_creation(pyin_res, model_res, crepe_res)
    print(f"Transcription: {tx['stats']['consensus_count']} consensus, {tx['stats']['merged_count']} total notes")
    
    # Stage 8: Output creation (audio file)
    out = output_creation(src, post, processed_dir)
    
    # Run BasicPitch on the isolated bass audio for cleaner MIDI
    bp_wav = out["target"] / f"{src['stem']}_basic_pitch_input_bass.wav"
    write_wav_mono(bp_wav, post["analysis_audio"], int(post["analysis_sr"]))
    midi_tx = basic_pitch_default_midi_transcription(bp_wav, out["target"], output_stem=str(src["stem"]))
    
    # Build merge transcription: keep model note density but remove silence artifacts
    merge_notes = None
    merge_meta = None
    if midi_tx and (midi_tx.get("notes") or []):
        merge_notes, merge_meta = filter_notes_by_silence_rms(
            list(midi_tx["notes"]),
            post["analysis_audio"],
            int(post["analysis_sr"]),
            floor_percentile=10.0,
            margin=8.0,
            offset=0.0005,
        )
        try:
            (out["target"] / f"{src['stem']}_merge_silence_filter_debug.json").write_text(json.dumps(merge_meta, indent=2))
        except Exception:
            pass
    
    # Stage 9: Final save (metadata.json and MIDI files)
    final_save(
        src, stem, post, pyin_res, model_res, tx, out,
        crepe_res=crepe_res,
        midi_tx=midi_tx,
        merge_notes=merge_notes,
        merge_meta=merge_meta,
    )
    
    print(f"Finished processing {song.name}")


def main() -> bool:
    """Main entry point for the pipeline."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", default=ROOT / "processed")
    parser.add_argument("--songs-dir", default=ROOT / "songs")
    parser.add_argument("--demucs-model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--only-song",
        default=None,
        help="Process only a single song (match by filename, stem, or full path).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocess even if outputs already exist in processed/.",
    )
    args, _ = parser.parse_known_args()

    processed_dir = Path(args.processed_dir)
    songs_dir = Path(args.songs_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    songs_dir.mkdir(parents=True, exist_ok=True)

    had_unprocessed = False
    for song in songs_dir.iterdir():
        if not song.is_file():
            continue
        if args.only_song:
            needle = str(args.only_song)
            if not (
                needle == song.name
                or needle == song.stem
                or needle == str(song)
                or needle in song.name
                or needle in song.stem
                or needle in str(song)
            ):
                continue
        target = processed_dir / song.stem
        # Check if already processed by looking for metadata.json
        if (not args.force) and target.exists() and (target / "metadata.json").exists():
            continue
        try:
            process_song(song, processed_dir, demucs_model_name=str(args.demucs_model))
            had_unprocessed = True
        except Exception as exc:
            print(f"error processing {song.name}: {exc}")
            traceback.print_exc()
    
    # If we're debugging a single track, do one pass and exit so logs stay clean.
    if args.only_song:
        return False
    if not had_unprocessed:
        time.sleep(5)
    return True


def cleanup_gpu():
    """Clean up GPU memory on exit."""
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


if __name__ == "__main__":
    import atexit
    import signal
    
    # Register cleanup for normal exit
    atexit.register(cleanup_gpu)
    
    # Handle SIGTERM (kill) gracefully
    def sigterm_handler(signum, frame):
        print("\nReceived SIGTERM, cleaning up...")
        cleanup_gpu()
        sys.exit(0)
    
    signal.signal(signal.SIGTERM, sigterm_handler)
    
    try:
        while True:
            should_continue = main()
            if not should_continue:
                break
    except KeyboardInterrupt:
        print("\npipeline exiting, cleaning up GPU...")
        cleanup_gpu()
        print("cleanup complete")
