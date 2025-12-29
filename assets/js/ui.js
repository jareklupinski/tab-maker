/**
 * UI rendering and DOM manipulation
 */

import { PIXELS_PER_SECOND, FRET_COLORS, STRING_PROFILES, clamp } from './constants.js';
import { mixAudio, updateMix } from './audio.js';

// DOM element references
export const el = (id) => document.getElementById(id);

export const ui = {
	get main() { return document.querySelector('main'); },
	get playBtn() { return el('play-button'); },
	get crossfade() { return el('crossfade'); },
	get songList() { return el('song-list'); },
	get songFilter() { return el('song-filter-input'); },
	get songListContainer() { return el('song-list-container'); },
	get slidersContainer() { return el('sliders-container'); },
	get tabScroll() { return el('tab-scroll'); },
	get seekCursor() { return el('seek-cursor'); },
	get timeLabel() { return el('time-label'); },
	get chooseOverlay() { return el('choose-song-overlay'); },
	get voiced() { return el('voiced-threshold-slider'); },
	get silence() { return el('silence-threshold-slider'); },
	get onset() { return el('onset-threshold-slider'); },
	get frames() { return el('frames-threshold-slider'); },
};

/**
 * Update play button visual state
 */
export function setPlayButtonState(isPlaying) {
	ui.playBtn.textContent = isPlaying ? '❚❚' : '▶';
	ui.playBtn.setAttribute('aria-label', isPlaying ? 'Pause' : 'Play');
}

/**
 * Update playback position display
 * @param {number} currentTime - Current playback time
 * @param {number} duration - Total duration
 */
export function updatePlaybackDisplay(currentTime, duration) {
	const displayTime = clamp(currentTime, 0, duration);
	const ratio = duration ? clamp(displayTime / duration, 0, 1) : 0;
	const scrollPos = displayTime * PIXELS_PER_SECOND;
	
	ui.tabScroll.style.transform = `translate3d(${-scrollPos}px, 0, 0)`;
	ui.seekCursor.style.left = `${ratio * 100}%`;
	
	const m = Math.floor(currentTime / 60);
	const s = String(Math.floor(currentTime % 60)).padStart(2, '0');
	ui.timeLabel.textContent = `${m}:${s}`;
}

/**
 * Render notes to the tab display
 * @param {Array} notes - Array of note objects
 * @param {number} duration - Song duration
 */
export function renderNotes(notes, duration) {
	const width = duration * PIXELS_PER_SECOND;
	ui.tabScroll.style.width = `${width}px`;

	const tabTmpl = el('tab-note-template').content.firstElementChild;
	const seekTmpl = el('seek-note-template').content.firstElementChild;

	// Detect lowest E string fret to determine tuning
	let lowestEFret = 0;
	notes.forEach((note) => {
		const m = note.position?.match(/^E(-?\d+)$/);
		if (m) lowestEFret = Math.min(lowestEFret, Number(m[1]));
	});
	
	// Determine E string tuning: standard (E), drop-D, or drop-C
	const eOffset = lowestEFret < -1 ? -4 : lowestEFret < 0 ? -2 : 0;
	const eTuning = eOffset === -4 ? 'C' : eOffset === -2 ? 'D' : 'E';
	
	// Update E string label in DOM
	const eLabel = document.querySelector('.line-labels .line-label:last-child');
	if (eLabel) eLabel.textContent = eTuning;

	// Get string rows with adjusted offset for E string
	const stringRows = STRING_PROFILES.map((p) => {
		const row = ui.tabScroll.querySelector(`.line-row[data-string="${p.name}"]`);
		const offset = p.name === 'E' ? p.offset + eOffset : p.offset;
		return { ...p, offset, row, notesLayer: row.querySelector('.line-notes') };
	});

	// Clear existing notes
	stringRows.forEach((s) => (s.notesLayer.innerHTML = ''));

	// Render each note
	notes.forEach((note) => {
		const start = Number(note.start);
		const dur = Number(note.duration);
		const m = note.position?.match(/^([GDAE])(-?\d+)$/);
		if (!m) return;

		const [, stringName, fretRaw] = m;
		const origin = STRING_PROFILES.find((s) => s.name === stringName);
		if (!origin) return;

		const absoluteFret = Number(fretRaw) + origin.offset;

		// Find valid placements on all strings
		const placements = stringRows
			.map((s) => ({ s, fret: absoluteFret - s.offset }))
			.filter((p) => p.fret >= 0);

		placements.forEach(({ s, fret }) => {
			const block = tabTmpl.cloneNode(true);
			const isPrimary = s.name === stringName;
			
			block.className = isPrimary ? 'note-element' : 'note-element-ghost';
			block.textContent = String(fret);
			block.style.left = `${start * PIXELS_PER_SECOND}px`;
			block.style.width = `${Math.max(dur * PIXELS_PER_SECOND, 34)}px`;
			
			if (isPrimary) {
				block.style.backgroundColor = FRET_COLORS[fret % FRET_COLORS.length];
			}
			
			s.notesLayer.appendChild(block);
		});
	});

	// Render seek bar markers
	const seekLayer = el('seek-scroll')?.querySelector('.line-notes');
	if (seekLayer) {
		seekLayer.innerHTML = '';
		notes.forEach((note) => {
			const marker = seekTmpl.cloneNode(true);
			const start = Number(note.start);
			const pct = duration ? (start / duration) * 100 : 0;
			marker.style.left = `${pct}%`;
			marker.style.width = '2px';
			seekLayer.appendChild(marker);
		});
	}
}

/**
 * Hide the "choose a song" overlay
 */
export function hideChooseSongOverlay() {
	ui.chooseOverlay?.classList.add('hidden');
}

export function showLoadingOverlay() {
	ui.chooseOverlay.querySelector('.overlay-card').textContent = 'Loading…';
	ui.chooseOverlay.classList.remove('hidden');
}

/**
 * Toggle between song list and sliders panel
 * @param {boolean} showSliders - Whether to show sliders
 */
export function toggleSlidersPanel(showSliders) {
	if (ui.songListContainer) ui.songListContainer.hidden = showSliders;
	if (ui.slidersContainer) ui.slidersContainer.hidden = !showSliders;
	
	document.querySelectorAll('.overlay-toggle').forEach((btn) => {
		btn.disabled = false;
		btn.setAttribute('aria-pressed', showSliders ? 'true' : 'false');
	});
}

/**
 * Update threshold value displays
 */
export function updateThresholdDisplays(values) {
	const vv = el('voiced-value');
	const sv = el('silence-value');
	const ov = el('onset-value');
	const fv = el('frames-value');
	
	if (vv) vv.textContent = values.voiced.toFixed(2);
	if (sv) sv.textContent = values.silence.toFixed(2);
	if (ov) ov.textContent = values.onset.toFixed(2);
	if (fv) fv.textContent = values.frame.toFixed(2);
}

/**
 * Enable/disable threshold sliders
 */
export function enableSliders(hasPyin, hasModel) {
	if (ui.voiced) ui.voiced.disabled = !hasPyin;
	if (ui.silence) ui.silence.disabled = !hasPyin;
	if (ui.onset) ui.onset.disabled = !hasModel;
	if (ui.frames) ui.frames.disabled = !hasModel;
}

/**
 * Enable/disable playback controls
 */
export function enablePlayback(enabled) {
	ui.playBtn.disabled = !enabled;
	ui.crossfade.disabled = !enabled;
}
