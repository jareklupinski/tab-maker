/**
 * Main application entry point
 */

import { PIXELS_PER_SECOND, clamp } from './constants.js';
import { mixAudio, loadAudio, play, pause, seekTo, updateMix } from './audio.js';
import { extractPyinNotes, extractModelNotes } from './notes.js';
import {
	el, ui, setPlayButtonState,
	renderNotes, hideChooseSongOverlay, showLoadingOverlay, toggleSlidersPanel,
	updateThresholdDisplays, enableSliders, enablePlayback
} from './ui.js';

// Application state
const state = {
	songId: null,
	duration: 0,
	notes: [],
	
	// Raw model data for threshold tuning
	pyin: null,
	model: null,
	modelMeta: null,
	metadataLoaded: false,
	
	// Transcription presets
	transcriptions: [],
	activePreset: null,
	
	// UI state
	showingSliders: false,
	loadController: null,
	updateTimer: null,
	
	// Seek drag state
	seekDrag: { on: false, x: 0, t: 0, mode: 'relative', wasPlaying: false },
	scrollLockAxis: null,
	scrollLockTimeout: null,
};

// --- Threshold calculations ---

function getVoicedThreshold() {
	return parseFloat(ui.voiced?.value) || 0.35;
}

function getSilenceThreshold() {
	const voiced = getVoicedThreshold();
	const slider = clamp(parseFloat(ui.silence?.value) || 0, 0, 1);
	// Logarithmic mapping for silence threshold
	const nd = 1 - Math.log(1 + (1 - slider) * (Math.E - 1));
	return Math.max(0, voiced - voiced * nd);
}

function getOnsetThreshold() {
	const min = 0.2;
	return Math.max(parseFloat(ui.onset?.value) || 0.35, min);
}

function getFrameThreshold() {
	const onset = getOnsetThreshold();
	const slider = clamp(parseFloat(ui.frames?.value) || 0, 0, 1);
	const min = 0.2;
	// Logarithmic mapping for frame threshold
	const nd = 1 - Math.log(1 + (1 - slider) * (Math.E - 1));
	return clamp(Math.max(onset - onset * nd, min), min, onset);
}

function getCurrentThresholds() {
	return {
		voiced: getVoicedThreshold(),
		silence: getSilenceThreshold(),
		onset: getOnsetThreshold(),
		frame: getFrameThreshold()
	};
}

// --- Note regeneration ---

function regenerateNotes() {
	const thresholds = getCurrentThresholds();
	updateThresholdDisplays(thresholds);
	
	let notes = [];
	
	// Prefer model notes if available, fallback to pYIN
	if (state.model && state.modelMeta) {
		notes = extractModelNotes(state.model, state.modelMeta, thresholds.onset, thresholds.frame);
	} else if (state.pyin) {
		notes = extractPyinNotes(state.pyin, thresholds.voiced, thresholds.silence);
	}
	
	state.notes = notes;
	renderNotes(notes, state.duration);
}

function debounceRegenerate() {
	if (state.updateTimer) clearTimeout(state.updateTimer);
	state.updateTimer = setTimeout(regenerateNotes, 100);
}

// --- Transcription list ---

function renderTranscriptionList() {
	const list = document.getElementById('transcription-list');
	const template = document.getElementById('transcription-item-template');
	if (!list || !template) return;
	
	list.innerHTML = '';
	
	for (const tx of state.transcriptions) {
		const clone = template.content.cloneNode(true);
		const row = clone.querySelector('.transcription-row');
		const label = clone.querySelector('.list-title');
		
		row.dataset.preset = tx.preset;
		label.textContent = tx.preset;
		
		if (tx.preset === state.activePreset) {
			row.classList.add('active');
		}
		
		list.appendChild(clone);
	}
}

function selectTranscription(row) {
	const preset = row.dataset.preset;
	if (!preset || preset === state.activePreset) return;
	
	const tx = state.transcriptions.find((t) => t.preset === preset);
	if (!tx) return;
	
	state.activePreset = preset;
	state.notes = tx.notes || [];
	
	// Update active class
	document.querySelectorAll('.transcription-row').forEach((r) => {
		r.classList.toggle('active', r.dataset.preset === preset);
	});
	
	renderNotes(state.notes, state.duration);
}

// Expose to window for onclick
window.selectTranscription = selectTranscription;

// --- Playback ---

function effectiveDuration() {
	const audioDur = Number.isFinite(mixAudio.duration) ? mixAudio.duration : 0;
	return audioDur > 0 ? audioDur : state.duration;
}

function updatePlayback() {
	const duration = effectiveDuration();
	const currentTime = mixAudio.currentTime;
	const displayTime = clamp(currentTime, 0, duration);
	const ratio = duration ? clamp(displayTime / duration, 0, 1) : 0;
	const scrollPos = displayTime * PIXELS_PER_SECOND;
	
	ui.tabScroll.style.transform = `translate3d(${-scrollPos}px, 0, 0)`;
	ui.seekCursor.style.left = `${ratio * 100}%`;
	
	const m = Math.floor(currentTime / 60);
	const s = String(Math.floor(currentTime % 60)).padStart(2, '0');
	ui.timeLabel.textContent = `${m}:${s}`;
}

function handlePlay() {
	if (mixAudio.paused) {
		play();
		setPlayButtonState(true);
	} else {
		pause();
		setPlayButtonState(false);
	}
}

// --- Seek/scroll handling ---

function handleWheel(event) {
	event.preventDefault();
	
	if (!state.scrollLockAxis) {
		state.scrollLockAxis = Math.abs(event.deltaX) > Math.abs(event.deltaY) ? 'x' : 'y';
	}
	
	if (state.scrollLockTimeout) clearTimeout(state.scrollLockTimeout);
	state.scrollLockTimeout = setTimeout(() => (state.scrollLockAxis = null), 250);
	
	const raw = state.scrollLockAxis === 'x' ? event.deltaX : event.deltaY;
	const delta = (raw / 120) * 2 * (state.scrollLockAxis === 'x' ? 1 : -1);
	seekTo(mixAudio.currentTime + delta, effectiveDuration());
	updatePlayback();
}

function handleSeekStart(event, mode) {
	event.preventDefault();
	const wasPlaying = !mixAudio.paused;
	pause();
	setPlayButtonState(false);
	
	state.seekDrag = {
		on: true,
		x: event.touches ? event.touches[0].clientX : event.clientX,
		t: mixAudio.currentTime,
		mode,
		el: event.currentTarget,
		wasPlaying
	};
	
	if (mode === 'absolute') handleSeekMove(event);
	
	window.addEventListener('mousemove', handleSeekMove);
	window.addEventListener('mouseup', handleSeekEnd);
	window.addEventListener('touchmove', handleSeekMove, { passive: false });
	window.addEventListener('touchend', handleSeekEnd, { passive: false });
}

function handleSeekMove(event) {
	event.preventDefault();
	if (!state.seekDrag.on) return;
	
	const x = event.touches ? event.touches[0].clientX : event.clientX;
	const duration = effectiveDuration();
	
	if (state.seekDrag.mode === 'absolute') {
		const b = state.seekDrag.el.getBoundingClientRect();
		const ratio = clamp((x - b.left) / b.width, 0, 1);
		seekTo(duration * ratio, duration);
	} else {
		const dist = x - state.seekDrag.x;
		const newTime = state.seekDrag.t + (-dist / PIXELS_PER_SECOND);
		seekTo(clamp(newTime, 0, duration), duration);
	}
	updatePlayback();
}

function handleSeekEnd(event) {
	event.preventDefault();
	window.removeEventListener('mousemove', handleSeekMove);
	window.removeEventListener('mouseup', handleSeekEnd);
	window.removeEventListener('touchmove', handleSeekMove);
	window.removeEventListener('touchend', handleSeekEnd);
	
	const shouldResume = state.seekDrag.on && state.seekDrag.wasPlaying;
	state.seekDrag.on = false;
	
	if (shouldResume && mixAudio.currentTime < effectiveDuration()) {
		play();
		setPlayButtonState(true);
	}
}

// --- Song loading ---

async function loadSong(row) {
	state.showingSliders = false;
	toggleSlidersPanel(false);
	showLoadingOverlay();
	
	const songId = row.dataset.songId;
	state.songId = songId;
	
	// Update active state
	document.querySelectorAll('.list-row').forEach((r) => r.classList.remove('active'));
	row.classList.add('active');
	
	// Reset state
	state.pyin = null;
	state.model = null;
	state.modelMeta = null;
	state.metadataLoaded = false;
	state.notes = [];
	state.duration = 0;
	state.transcriptions = [];
	state.activePreset = null;
	
	// Disable controls during load
	enablePlayback(false);
	enableSliders(false, false);
	setPlayButtonState(false);
	
	// Abort previous load
	if (state.loadController) state.loadController.abort();
	state.loadController = new AbortController();
	const signal = state.loadController.signal;
	
	try {
		// Load audio
		await loadAudio(`/api/songs/${songId}/output.mp3`);
		
		if (signal.aborted) return;
		
		state.duration = effectiveDuration();
		
		// Load transcriptions
		const txResponse = await fetch(`/api/songs/${songId}/transcriptions`);
		const transcriptions = txResponse.ok ? await txResponse.json() : [];
		state.transcriptions = transcriptions;
		
		// Pick best preset: merge > model > pyin
		const presetPriority = ['merge', 'model', 'pyin'];
		let chosenNotes = [];
		let chosenPreset = null;
		for (const preset of presetPriority) {
			const tx = transcriptions.find((t) => t.preset === preset);
			if (tx?.notes?.length) {
				chosenNotes = tx.notes;
				chosenPreset = preset;
				break;
			}
		}
		
		// If no preset found, use first available
		if (!chosenPreset && transcriptions.length) {
			chosenNotes = transcriptions[0].notes || [];
			chosenPreset = transcriptions[0].preset;
		}
		
		state.notes = chosenNotes;
		state.activePreset = chosenPreset;
		
		// Render transcription list
		renderTranscriptionList();
		
		// Enable controls
		enablePlayback(true);
		enableSliders(false, false); // Sliders enabled when metadata overlay is opened
		
		// Update displays
		renderNotes(state.notes, state.duration);
		updatePlayback();
		updateMix(parseFloat(ui.crossfade?.value) || 0.6);
		hideChooseSongOverlay();
		
	} catch (err) {
		if (signal.aborted) return;
		console.error('Failed to load song:', err);
	}
}

// --- Slider handlers ---

function handleVoicedSlider() {
	if (!state.pyin) return;
	debounceRegenerate();
}

function handleSilenceSlider() {
	if (!state.pyin) return;
	debounceRegenerate();
}

function handleOnsetSlider() {
	if (!state.model) return;
	debounceRegenerate();
}

function handleFramesSlider() {
	if (!state.model) return;
	debounceRegenerate();
}

function handleCrossfade() {
	updateMix(parseFloat(ui.crossfade?.value) || 0.6);
}

// --- Song filter ---

function handleSongFilter(input) {
	const filter = (input.value || '').toLowerCase();
	const clearBtn = el('clear-song-filter-button');
	if (clearBtn) clearBtn.style.display = filter ? 'flex' : 'none';
	
	document.querySelectorAll('#song-list .list-row').forEach((row) => {
		row.style.display = row.textContent.toLowerCase().includes(filter) ? '' : 'none';
	});
}

function clearFilter(btn) {
	const input = btn.closest('.sidebar-header')?.querySelector('input');
	if (!input) return;
	input.value = '';
	input.dispatchEvent(new Event('input'));
	input.focus();
}

// --- Overlay toggle ---

async function toggleSlidersOverlay() {
	state.showingSliders = !state.showingSliders;
	toggleSlidersPanel(state.showingSliders);
	
	// Load metadata on first open if we have a song loaded
	if (state.showingSliders && state.songId && !state.metadataLoaded) {
		try {
			const metadata = await fetch(`/api/songs/${state.songId}/metadata`).then((r) => r.json());
			state.pyin = metadata.pyin || null;
			state.model = metadata.model?.output || null;
			state.modelMeta = metadata.model?.meta || null;
			state.metadataLoaded = true;
			
			// Update duration if we got one from metadata
			if (metadata.duration) {
				state.duration = metadata.duration;
			}
			
			// Enable sliders now that we have data
			enableSliders(!!state.pyin, !!state.model);
			updateThresholdDisplays(getCurrentThresholds());
		} catch (err) {
			console.error('Failed to load metadata:', err);
		}
	}
}

// --- Animation loop ---

let lastTickTime = 0;
const TICK_INTERVAL = 1000 / 60; // 120 Hz

function tick(timestamp) {
	if (timestamp - lastTickTime >= TICK_INTERVAL) {
		lastTickTime = timestamp;
		updatePlayback();
	}
	requestAnimationFrame(tick);
}

// --- Initialization ---

function init() {
	// Load song list
	fetch('/api/songs')
		.then((r) => r.json())
		.then((songs) => {
			ui.songList.innerHTML = '';
			songs.forEach((song) => {
				const template = el('list-item-template');
				const frag = template.content.cloneNode(true);
				const row = frag.firstElementChild;
				const title = frag.querySelector('.list-title');
				const artist = frag.querySelector('.list-subtitle');
				const folder = frag.querySelector('.list-folder');
				
				row.dataset.songId = song.id;
				folder.textContent = song.name;
				
				const parts = song.name.split(' - ');
				title.textContent = parts.length > 1 ? parts[1] : song.name;
				artist.textContent = parts.length > 1 ? parts[0] : '';
				
				ui.songList.appendChild(frag);
			});
			
			ui.songFilter.disabled = songs.length === 0;
			ui.songFilter.placeholder = songs.length ? 'Filter song list…' : 'No songs yet!';
		})
		.catch((err) => {
			console.error('Failed to load songs:', err);
			const tmpl = el('list-error-template');
			ui.songList.appendChild(tmpl.content.firstElementChild.cloneNode(true));
			ui.songFilter.placeholder = 'Error loading songs';
		});
	
	// Audio ended handler
	mixAudio.addEventListener('ended', () => {
		setPlayButtonState(false);
		seekTo(0, effectiveDuration());
		updatePlayback();
	});
	
	// Keyboard controls
	window.addEventListener('keydown', (e) => {
		// Ignore if typing in an input
		if (e.target.tagName === 'INPUT') return;
		
		const duration = effectiveDuration();
		const beatDuration = 0.5; // ~120 BPM, 2 beats = 1 second
		
		switch (e.code) {
			case 'Space':
				e.preventDefault();
				handlePlay();
				break;
			case 'ArrowLeft':
				e.preventDefault();
				pause();
				setPlayButtonState(false);
				seekTo(mixAudio.currentTime - beatDuration * 2, duration);
				updatePlayback();
				break;
			case 'ArrowRight':
				e.preventDefault();
				pause();
				setPlayButtonState(false);
				seekTo(mixAudio.currentTime + beatDuration * 2, duration);
				updatePlayback();
				break;
			case 'ArrowUp':
				e.preventDefault();
				if (ui.crossfade && !ui.crossfade.disabled) {
					ui.crossfade.value = clamp(parseFloat(ui.crossfade.value) + 0.1, 0, 1);
					handleCrossfade();
				}
				break;
			case 'ArrowDown':
				e.preventDefault();
				if (ui.crossfade && !ui.crossfade.disabled) {
					ui.crossfade.value = clamp(parseFloat(ui.crossfade.value) - 0.1, 0, 1);
					handleCrossfade();
				}
				break;
		}
	});
	
	// Start animation loop
	requestAnimationFrame(tick);
}

// --- Public API (for inline event handlers) ---

window.loadSong = loadSong;
window.handlePlayButton = handlePlay;
window.handleCrossfadeInput = handleCrossfade;
window.handleUnifiedWheel = handleWheel;
window.handleUnifiedSeekStart = handleSeekStart;
window.handleSongFilter = handleSongFilter;
window.clearFilter = clearFilter;
window.handleVoicedThresholdSliderInput = handleVoicedSlider;
window.handleSilencedThresholdInput = handleSilenceSlider;
window.handleOnsetThresholdSliderInput = handleOnsetSlider;
window.handleFramesThresholdInput = handleFramesSlider;
window.toggleSlidersOverlay = toggleSlidersOverlay;

// Initialize on load
window.addEventListener('load', init);
