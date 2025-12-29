"""Transcription creation stage: merge notes from different sources."""

from __future__ import annotations

from types import MappingProxyType as RO
from typing import List, Dict, Any

import numpy as np

from pipeline.utils import ro


def _notes_overlap(n1: Dict, n2: Dict, tolerance: float = 0.05) -> bool:
    """Check if two notes overlap in time (within tolerance)."""
    start1, end1 = n1["start"], n1["start"] + n1["duration"]
    start2, end2 = n2["start"], n2["start"] + n2["duration"]
    return not (end1 + tolerance < start2 or end2 + tolerance < start1)


def _notes_agree_pitch(n1: Dict, n2: Dict, semitone_tolerance: int = 1) -> bool:
    """Check if two notes agree on pitch within tolerance."""
    return abs(n1["midi"] - n2["midi"]) <= semitone_tolerance


def _find_consensus_notes(
    notes_lists: List[List[Dict]], 
    min_votes: int = 2,
    time_tolerance: float = 0.1,
    pitch_tolerance: int = 1
) -> List[Dict]:
    """Find notes that appear in multiple sources (voting ensemble).
    
    Args:
        notes_lists: List of note lists from different extractors
        min_votes: Minimum number of sources that must agree
        time_tolerance: Max time difference to consider same note onset
        pitch_tolerance: Max semitone difference to consider same pitch
    
    Returns:
        List of consensus notes with averaged properties
    """
    if not notes_lists or all(len(nl) == 0 for nl in notes_lists):
        return []
    
    # Flatten all notes with source tracking
    all_notes = []
    for source_idx, notes in enumerate(notes_lists):
        for n in notes:
            all_notes.append({**n, "_source": source_idx})
    
    # Sort by start time
    all_notes.sort(key=lambda n: n["start"])
    
    consensus = []
    used = set()
    
    for i, note in enumerate(all_notes):
        if i in used:
            continue
        
        # Find all notes that agree with this one
        agreeing = [note]
        agreeing_indices = {i}
        sources = {note["_source"]}
        
        for j, other in enumerate(all_notes):
            if j in used or j == i:
                continue
            if other["_source"] in sources:
                continue  # Only one vote per source
            
            # Check time overlap
            time_diff = abs(note["start"] - other["start"])
            if time_diff > time_tolerance:
                continue
            
            # Check pitch agreement
            if not _notes_agree_pitch(note, other, pitch_tolerance):
                continue
            
            agreeing.append(other)
            agreeing_indices.add(j)
            sources.add(other["_source"])
        
        # If enough sources agree, create consensus note
        if len(sources) >= min_votes:
            # Average the properties, prefer CREPE pitch if available (source 2)
            crepe_notes = [n for n in agreeing if n.get("_source") == 2]
            if crepe_notes:
                # CREPE has best pitch accuracy for monophonic
                best_midi = crepe_notes[0]["midi"]
            else:
                # Otherwise average
                best_midi = int(round(np.mean([n["midi"] for n in agreeing])))
            
            avg_start = float(np.mean([n["start"] for n in agreeing]))
            max_duration = float(max(n["duration"] for n in agreeing))
            avg_amplitude = float(np.mean([n.get("amplitude", 0) for n in agreeing]))
            
            # Use position from highest-voted pitch
            position = agreeing[0].get("position", "")
            for n in agreeing:
                if n["midi"] == best_midi:
                    position = n.get("position", position)
                    break
            
            consensus.append({
                "midi": best_midi,
                "start": round(avg_start, 3),
                "duration": round(max_duration, 3),
                "position": position,
                "value": agreeing[0].get("value", "quarter"),
                "amplitude": round(avg_amplitude, 4),
                "votes": len(sources),
            })
            
            used.update(agreeing_indices)
    
    return sorted(consensus, key=lambda n: n["start"])


def _merge_with_priority(
    consensus: List[Dict],
    crepe_notes: List[Dict],
    model_notes: List[Dict],
    pyin_notes: List[Dict],
    time_tolerance: float = 0.1
) -> List[Dict]:
    """Merge consensus notes with unique notes from each source.
    
    Priority order for non-consensus notes:
    1. CREPE (best pitch accuracy and articulation detection)
    2. Model/BasicPitch (best onset detection) 
    3. pYIN (good continuity but may miss notes)
    
    Special handling: When CREPE detects repeated notes (double-strikes) that
    pYIN merges into one long note, prefer CREPE's articulation.
    """
    # First, detect where CREPE has better articulation than consensus
    # Look for cases where CREPE has 2+ short notes within a consensus note span
    result = []
    used_crepe_indices = set()
    
    for cons in consensus:
        cons_start = cons["start"]
        cons_end = cons["start"] + cons["duration"]
        cons_midi = cons["midi"]
        
        # Find CREPE notes within this consensus note's time span
        crepe_in_span = []
        for ci, cn in enumerate(crepe_notes):
            if ci in used_crepe_indices:
                continue
            if (cn["start"] >= cons_start - time_tolerance
                and cn["start"] < cons_end + time_tolerance
                and abs(cn["midi"] - cons_midi) <= 2):
                crepe_in_span.append((ci, cn))
        
        # If CREPE detected multiple notes where consensus has one, use CREPE's
        if len(crepe_in_span) >= 2:
            # CREPE detected repeated notes - use its articulation
            for ci, cn in crepe_in_span:
                result.append({
                    "midi": cn["midi"],
                    "start": round(cn["start"], 3),
                    "duration": round(cn["duration"], 3),
                    "position": cn.get("position", cons.get("position")),
                    "value": cn.get("value", "eighth"),
                    "amplitude": round(float(cn.get("amplitude", cn.get("confidence", 0))), 4),
                    "source": "crepe_articulation",
                })
                used_crepe_indices.add(ci)
        else:
            # Use consensus note as-is
            result.append(cons)
            # Mark any overlapping CREPE notes as used
            for ci, _ in crepe_in_span:
                used_crepe_indices.add(ci)
    
    def overlaps_existing(note: Dict, existing: List[Dict]) -> bool:
        for e in existing:
            if _notes_overlap(note, e, time_tolerance):
                return True
        return False
    
    # Add high-confidence CREPE notes not already added
    for ci, n in enumerate(crepe_notes):
        if ci in used_crepe_indices:
            continue
        if not overlaps_existing(n, result):
            if n.get("confidence", n.get("amplitude", 0)) > 0.3:
                result.append({**n, "source": "crepe"})
    
    # Add model notes with strong onset (amplitude > median)
    if model_notes:
        model_amps = [n.get("amplitude", 0) for n in model_notes]
        amp_threshold = np.median(model_amps) if model_amps else 0
        for n in model_notes:
            if not overlaps_existing(n, result):
                if n.get("amplitude", 0) >= amp_threshold:
                    result.append({**n, "source": "model"})
    
    # pYIN notes are lower priority - only add if clearly missing
    for n in pyin_notes:
        if not overlaps_existing(n, result):
            if n.get("duration", 0) > 0.2:
                result.append({**n, "source": "pyin"})
    
    # Final deduplication: remove notes that are too close together
    result = sorted(result, key=lambda n: n["start"])
    deduped = []
    for n in result:
        # Check if this note is essentially a duplicate of the previous
        if deduped:
            prev = deduped[-1]
            time_diff = abs(n["start"] - prev["start"])
            same_pitch = n["midi"] == prev["midi"]
            if time_diff < 0.03 and same_pitch:  # Within 30ms and same pitch = duplicate
                # Keep the one with longer duration
                if n.get("duration", 0) > prev.get("duration", 0):
                    deduped[-1] = n
                continue
        deduped.append(n)
    
    return deduped


def transcription_creation(pyin_res: RO, model_res: RO, crepe_res: RO = None) -> RO:
    """Create merged transcription from pYIN, BasicPitch, and CREPE results.
    
    Ensemble strategy:
    - CREPE: Best pitch accuracy for monophonic bass, trust its MIDI values
    - BasicPitch: Best onset detection, trained on polyphonic (may hallucinate)
    - pYIN: Good pitch continuity, better for held notes, may miss fast passages
    
    Merging approach:
    1. Find consensus notes (2+ sources agree on time and pitch)
    2. For consensus, prefer CREPE's pitch (most accurate)
    3. Add high-confidence unique notes from each source
    """
    features = pyin_res["features"]
    rms = np.asarray(features.get("frame_rms") or [], np.float32)

    def noise_floor(percentile: float = 15.0, minimum: float = 1e-4) -> float:
        a = rms[np.isfinite(rms)]
        return max(float(np.percentile(a, percentile)) if a.size else minimum, minimum)

    pyin_best = pyin_res["best"]
    model_best = model_res["best"]
    crepe_best = crepe_res["best"] if crepe_res else {"notes": []}

    pyin_notes = list((pyin_best.get("notes") or []))
    model_notes = list((model_best.get("notes") or []))
    crepe_notes = list((crepe_best.get("notes") or []))
    
    # Normalize note format
    def normalize_note(n: Dict) -> Dict:
        return {
            "midi": n.get("midi"),
            "start": float(n.get("start", 0.0)),
            "duration": float(n.get("duration", 0.0)),
            "position": n.get("position"),
            "value": n.get("value"),
            "amplitude": float(n.get("amplitude", 0.0)),
        }
    
    pyin_notes = [normalize_note(n) for n in pyin_notes if n.get("duration", 0) > 0]
    model_notes = [normalize_note(n) for n in model_notes if n.get("duration", 0) > 0]
    crepe_notes = [normalize_note(n) for n in crepe_notes if n.get("duration", 0) > 0]
    
    # Find consensus notes (at least 2 sources agree)
    # Order: pYIN=0, model=1, crepe=2 (CREPE last so its pitch is preferred)
    consensus = _find_consensus_notes(
        [pyin_notes, model_notes, crepe_notes],
        min_votes=2,
        time_tolerance=0.15,  # 150ms window for same onset
        pitch_tolerance=2,    # Allow 2 semitones difference
    )
    
    # Merge with priority
    merged = _merge_with_priority(
        consensus, crepe_notes, model_notes, pyin_notes,
        time_tolerance=0.1
    )
    
    # Clean up merged notes
    merged = sorted(
        [
            {
                "midi": n.get("midi"),
                "start": round(n["start"], 3),
                "duration": round(n["duration"], 3),
                "position": n.get("position"),
                "value": n.get("value"),
                "amplitude": round(float(n.get("amplitude", 0.0)), 4),
            }
            for n in merged
        ],
        key=lambda n: n["start"],
    )

    floor = noise_floor(percentile=15.0, minimum=0.001)
    return ro({
        "pyin": pyin_best, 
        "model": model_best, 
        "crepe": crepe_best,
        "consensus": consensus,  # Notes agreed by 2+ sources
        "merged": merged,        # Full merged result
        "noise_floor": float(floor),
        "stats": {
            "pyin_count": len(pyin_notes),
            "model_count": len(model_notes),
            "crepe_count": len(crepe_notes),
            "consensus_count": len(consensus),
            "merged_count": len(merged),
        }
    })
