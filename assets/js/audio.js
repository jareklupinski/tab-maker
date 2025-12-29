/**
 * Audio playback and mixing
 * 
 * The output.mp3 is stereo: left = original mix, right = bass stem
 * We use Web Audio to crossfade between channels.
 * 
 * Mobile Safari requirements:
 * - AudioContext must be created/resumed on user gesture
 * - MediaElementSource must be created before setting src
 */

import { clamp } from './constants.js';

// Create audio element immediately but don't set src yet
export const mixAudio = new Audio();
mixAudio.playsInline = true;
mixAudio.preload = 'auto';

// Audio graph state
let ctx = null;
let source = null;
let leftGain = null;
let rightGain = null;
let isSetup = false;

/**
 * Setup Web Audio graph - call on first user interaction
 */
function setupAudioGraph() {
	if (isSetup) return true;
	
	try {
		// Create context with playback hint for larger buffers
		ctx = new (window.AudioContext || window.webkitAudioContext)({ 
			latencyHint: 'playback',
			sampleRate: 44100
		});
		
		// Create source from audio element
		source = ctx.createMediaElementSource(mixAudio);
		
		// Split stereo into two channels
		const splitter = ctx.createChannelSplitter(2);
		
		// Gain nodes for each channel
		leftGain = ctx.createGain();
		rightGain = ctx.createGain();
		
		// Merge back to stereo (but both channels get the mixed signal)
		const merger = ctx.createChannelMerger(2);
		
		// Wire it up: source -> splitter -> gains -> merger -> output
		source.connect(splitter);
		splitter.connect(leftGain, 0);   // Left channel (mix)
		splitter.connect(rightGain, 1);  // Right channel (bass)
		
		// Both gains feed both output channels (mono mix to stereo out)
		leftGain.connect(merger, 0, 0);
		leftGain.connect(merger, 0, 1);
		rightGain.connect(merger, 0, 0);
		rightGain.connect(merger, 0, 1);
		
		merger.connect(ctx.destination);
		
		isSetup = true;
		return true;
	} catch (e) {
		console.error('Web Audio setup failed:', e);
		// Fallback: connect directly without mixing
		if (source && ctx) {
			source.connect(ctx.destination);
		}
		isSetup = true;
		return false;
	}
}

// Wake lock to prevent screen sleep during playback
let wakeLock = null;

async function requestWakeLock() {
	if (!('wakeLock' in navigator)) return;
	try {
		wakeLock = await navigator.wakeLock.request('screen');
	} catch (e) {
		// Wake lock request failed (e.g., low battery)
	}
}

function releaseWakeLock() {
	if (wakeLock) {
		wakeLock.release();
		wakeLock = null;
	}
}

/**
 * Update the bass/mix crossfade balance
 * @param {number} value - 0 = full mix, 1 = full bass
 */
export function updateMix(value) {
	if (!leftGain || !rightGain) return;
	const v = clamp(value, 0, 1);
	leftGain.gain.value = 1 - v;
	rightGain.gain.value = v;
}

/**
 * Start audio playback - must be called from user gesture
 */
export function play() {
	// Ensure audio graph is setup
	setupAudioGraph();
	
	// Resume context if suspended (required on iOS)
	if (ctx?.state === 'suspended') {
		ctx.resume();
	}
	
	// Request wake lock to prevent screen sleep
	requestWakeLock();
	
	return mixAudio.play();
}

/**
 * Pause audio playback
 */
export function pause() {
	mixAudio.pause();
	releaseWakeLock();
}

/**
 * Seek to a specific time
 */
export function seekTo(time, duration) {
	mixAudio.currentTime = clamp(time, 0, duration);
}

/**
 * Load audio from URL
 */
export function loadAudio(url) {
	return new Promise((resolve, reject) => {
		mixAudio.pause();
		mixAudio.src = url;
		
		const onReady = () => {
			mixAudio.removeEventListener('canplaythrough', onReady);
			mixAudio.removeEventListener('error', onError);
			resolve();
		};
		const onError = (e) => {
			mixAudio.removeEventListener('canplaythrough', onReady);
			mixAudio.removeEventListener('error', onError);
			reject(new Error('Failed to load audio'));
		};
		
		mixAudio.addEventListener('canplaythrough', onReady, { once: true });
		mixAudio.addEventListener('error', onError, { once: true });
		mixAudio.load();
	});
}
