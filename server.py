"""HTTP server for the tab-maker application.

This server reads song data from the file system.
Each processed song has a folder in processed/ containing:
- metadata.json: song metadata and transcription notes
- output.mp3: audio file with bass isolated
- pyin.mid, model.mid, merge.mid: MIDI files for each transcription preset
"""

import os
import json
import argparse
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

root = Path(__file__).resolve().parent
ASSETS_DIRECTORY = root / "assets"
PROCESSED_DIRECTORY = root / "processed"

app = FastAPI()


def get_song_folders() -> list[Path]:
    """Get all processed song folders."""
    if not PROCESSED_DIRECTORY.exists():
        return []
    return [
        p for p in PROCESSED_DIRECTORY.iterdir()
        if p.is_dir() and (p / "metadata.json").exists()
    ]


def load_song_metadata(song_folder: Path) -> Optional[dict]:
    """Load metadata for a song."""
    meta_path = song_folder / "metadata.json"
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text())
    except Exception:
        return None


def get_song_by_name(name: str) -> Optional[tuple[Path, dict]]:
    """Find a song folder by name."""
    folder = PROCESSED_DIRECTORY / name
    if folder.exists() and (folder / "metadata.json").exists():
        metadata = load_song_metadata(folder)
        if metadata:
            return folder, metadata
    return None


@app.get("/api/songs")
def get_songs():
    """List all processed songs (fast - just folder names)."""
    if not PROCESSED_DIRECTORY.exists():
        return []
    
    # Just list directories, skip metadata check for speed
    return [
        {"id": f.name, "name": f.name}
        for f in PROCESSED_DIRECTORY.iterdir()
        if f.is_dir() and not f.name.startswith('.')
    ]


@app.get("/api/songs/{song_id}/metadata")
def get_metadata(song_id: str):
    """Get metadata for a song."""
    result = get_song_by_name(song_id)
    if not result:
        return JSONResponse({"error": "song_not_found"}, status_code=404)
    folder, metadata = result
    
    return JSONResponse({
        "name": metadata.get("name"),
        "bpm": metadata.get("bpm"),
        "duration": metadata.get("duration"),
        "demucs_model": metadata.get("demucs_model"),
        "pyin": metadata.get("pyin"),
        "model": metadata.get("model"),
    })


@app.get("/api/songs/{song_id}/transcriptions")
def get_transcriptions(song_id: str):
    """Get all transcriptions for a song."""
    result = get_song_by_name(song_id)
    if not result:
        return JSONResponse({"error": "song_not_found"}, status_code=404)
    folder, metadata = result
    
    transcriptions = metadata.get("transcriptions", {})
    payload = []
    
    for preset_id, preset_data in transcriptions.items():
        if isinstance(preset_data, dict):
            payload.append({
                "id": f"auto_{preset_id}_{song_id}",
                "user_id": 0,
                "notes": preset_data.get("notes", []),
                "preset": preset_id,
            })
    
    return JSONResponse(payload)


@app.get("/api/songs/{song_id}/output.mp3")
def get_song_output_mp3(song_id: str, request: Request):
    """Get the output MP3 for a song."""
    result = get_song_by_name(song_id)
    if not result:
        return JSONResponse({"error": "song_not_found"}, status_code=404)
    folder, metadata = result
    
    song_path = folder / "output.mp3"
    if not song_path.exists():
        return JSONResponse({"error": "audio_not_found"}, status_code=404)
    
    return FileResponse(
        song_path,
        media_type="audio/mpeg",
        filename="output.mp3",
        headers={
            "Accept-Ranges": "bytes",
            "Cache-Control": "public, max-age=3600, immutable",
            "Content-Disposition": "inline; filename=output.mp3",
        },
    )


app.mount("/", StaticFiles(directory=ASSETS_DIRECTORY, html=True), name="static")


def main():
    global ASSETS_DIRECTORY, PROCESSED_DIRECTORY
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets-dir", default=ASSETS_DIRECTORY)
    parser.add_argument("--processed-dir", default=PROCESSED_DIRECTORY)
    args, _ = parser.parse_known_args()
    
    ASSETS_DIRECTORY = Path(args.assets_dir)
    PROCESSED_DIRECTORY = Path(args.processed_dir)
    
    uvicorn.run("server:app", host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", 8000)), reload=True)


if __name__ == "__main__":
    main()
