/**
 * Application constants
 */

export const PIXELS_PER_SECOND = 180;

export const FRET_COLORS = [
	'#ff6b7a', '#ff9f43', '#f5d15f', '#40d388', '#4fa8ff',
	'#575fcf', '#b085f5', '#8d6e63', '#7f8c8d', '#ecf0f1',
	'#000000', '#bdc3c7', '#f1c40f'
];

export const STRING_PROFILES = [
	{ name: 'G', baseMidi: 43, offset: 15 },
	{ name: 'D', baseMidi: 38, offset: 10 },
	{ name: 'A', baseMidi: 33, offset: 5 },
	{ name: 'E', baseMidi: 28, offset: 0 }
];

export const MODEL_MIDI_OFFSET = 21;
export const MODEL_ENERGY_TOL = 6;

export const clamp = (v, a, b) => Math.min(Math.max(v, a), b);
