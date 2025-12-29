/**
 * Note extraction from pYIN and BasicPitch model outputs
 */

import { clamp, MODEL_MIDI_OFFSET, MODEL_ENERGY_TOL } from './constants.js';

/**
 * Extract notes from pYIN metadata using threshold parameters
 * @param {Object} pyin - pYIN output data (f0, voiced_flag, voiced_prob, frame_rms, times, onset_frames)
 * @param {number} voicedThreshold - Minimum voiced probability
 * @param {number} silenceThreshold - Minimum RMS energy
 * @returns {Array} Array of note objects
 */
export function extractPyinNotes(pyin, voicedThreshold, silenceThreshold) {
	if (!pyin || !pyin.f0) return [];

	const { f0, voiced_flag, voiced_prob, frame_rms, times, onset_frames } = pyin;
	const tempoBpm = pyin.tempo_bpm || 120;
	const minNoteDuration = pyin.min_note_duration || ((60 / tempoBpm) / 8);
	const beat = 60 / tempoBpm;
	
	const values = [['whole', 4], ['half', 2], ['quarter', 1], ['eighth', 0.5], ['sixteenth', 0.25]];
	const stringProfiles = [
		{ name: 'G', openMidi: 43 },
		{ name: 'D', openMidi: 38 },
		{ name: 'A', openMidi: 33 },
		{ name: 'E', openMidi: 28 }
	];

	const events = [];
	let current = null;
	let onsetPointer = 0;
	let onsetFrame = onset_frames?.length ? onset_frames[0] : null;

	const endNote = (note, endTime) => {
		if (note && (endTime - note.start) >= minNoteDuration) {
			note.duration = endTime - note.start;
			const ratio = note.duration / beat;
			note.value = values.reduce((p, c) => 
				(Math.abs(ratio - c[1]) < Math.abs(ratio - p[1]) ? c : p)
			)[0];
			events.push(note);
		}
		return null;
	};

	for (let idx = 0; idx < f0.length; idx++) {
		const pitch = f0[idx];
		const voiced = voiced_flag[idx];
		const prob = voiced_prob[idx];
		const timeVal = times[idx];

		if (onsetFrame !== null && idx >= onsetFrame) {
			current = endNote(current, timeVal);
			onsetPointer++;
			onsetFrame = (onsetPointer < onset_frames.length) ? onset_frames[onsetPointer] : null;
		}

		const isVoiced = voiced && pitch > 0 && prob >= voicedThreshold && frame_rms[idx] >= silenceThreshold;

		if (isVoiced) {
			const midi = Math.round(12 * Math.log2(pitch / 440) + 69);
			if (current && current.midi !== midi) {
				current = endNote(current, timeVal);
			}
			if (!current) {
				const eligible = stringProfiles.filter((s) => midi >= s.openMidi);
				if (eligible.length) {
					const best = eligible[0];
					const fret = midi - best.openMidi;
					current = { midi, start: timeVal, position: `${best.name}${fret}` };
				}
			}
		} else {
			current = endNote(current, timeVal);
		}
	}

	endNote(current, times?.length ? times[times.length - 1] : 0);
	return events;
}

/**
 * Extract notes from BasicPitch model output using threshold parameters
 * @param {Object} modelOutput - Model output (note, onset matrices)
 * @param {Object} meta - Model metadata (times, hop_seconds, etc.)
 * @param {number} onsetThreshold - Minimum onset activation
 * @param {number} frameThreshold - Minimum frame activation
 * @returns {Array} Array of note objects
 */
export function extractModelNotes(modelOutput, meta, onsetThreshold, frameThreshold) {
	if (!modelOutput?.note || !modelOutput?.onset) return [];

	const minNoteLen = meta?.min_note_len || 11;
	const minMidi = meta?.min_midi || 21;
	const maxMidi = meta?.max_midi || 84;

	const remaining = modelOutput.note.map((r) => r.slice());
	const onsets = modelOutput.onset;
	const nFrames = remaining.length;
	const events = [];

	// Scan backwards to find note events
	for (let t = nFrames - 2; t >= 0; t--) {
		const row = onsets[t] || [];
		for (let f = 0; f < row.length; f++) {
			if (row[f] < onsetThreshold) continue;
			if ((remaining[t]?.[f] || 0) < frameThreshold) continue;

			let i = t + 1;
			let k = 0;
			while (i < nFrames - 1 && k < MODEL_ENERGY_TOL) {
				k = ((remaining[i]?.[f] || 0) >= frameThreshold) ? 0 : (k + 1);
				i++;
			}
			i -= k;

			if (i - t <= minNoteLen) continue;
			const pitchMidi = MODEL_MIDI_OFFSET + f;
			if (pitchMidi < minMidi || pitchMidi > maxMidi) continue;

			const ampWindow = remaining.slice(t, i).map((r) => r?.[f] || 0);
			const amplitude = ampWindow.length ? Math.max(...ampWindow) : 0;
			events.push([t, i, pitchMidi, amplitude]);

			// Zero out used frames
			for (let j = t; j < i; j++) {
				if (remaining[j]) remaining[j][f] = 0;
			}
		}
	}

	if (events.length > 8000 || !events.length) return [];
	events.sort((a, b) => a[0] - b[0]);

	const times = meta?.times || [];
	const hop = meta?.hop_seconds || 0;
	const minNoteDur = meta?.min_note_dur || 0.08;
	const noteDurations = [
		['whole', 32], ['half', 16], ['quarter', 8],
		['eighth', 4], ['16th', 2], ['32nd', 1]
	];
	const notes = [];

	for (let idx = 0; idx < events.length; idx++) {
		const [startIdx, endIdx, pitch] = events[idx];
		const midi = Math.round(pitch);
		if (midi < 21 || midi > 108) continue;

		const start = (times[startIdx] ?? startIdx * hop) || 0;
		const end = (times[endIdx] ?? endIdx * hop) || start;

		const nextStartIdx = events[idx + 1]?.[0];
		const nextStart = nextStartIdx !== undefined
			? ((times[nextStartIdx] ?? nextStartIdx * hop) || end)
			: (start + 10);

		const gap = nextStart - start;
		const dur = end - start;

		// Determine string position
		let string = 'E';
		if (midi >= 43) string = 'G';
		else if (midi >= 38) string = 'D';
		else if (midi >= 33) string = 'A';
		const fret = midi - (string === 'G' ? 43 : (string === 'D' ? 38 : (string === 'A' ? 33 : 28)));

		// Determine note value
		let value = '32nd';
		for (const [name, mult] of noteDurations) {
			const vd = mult * minNoteDur;
			if (vd <= gap + 0.005 && vd <= dur * 2 + 0.1) {
				value = name;
				break;
			}
		}

		notes.push({
			midi,
			start: +start.toFixed(3),
			duration: +dur.toFixed(3),
			position: `${string}${fret}`,
			value
		});
	}

	return notes.sort((a, b) => a.start - b.start);
}
