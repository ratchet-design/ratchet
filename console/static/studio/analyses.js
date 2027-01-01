// The analyses the page knows, in the order the picker shows them. on(setup): the part's setup asks for it now. update: when its numbers follow a change.
import { of } from './runs.js';
export const GROUPS = [['strength', 'Strength'], ['vibration', 'Vibration'], ['heat', 'Heat'], ['time', 'Time']];
const is = (id) => (s) => of(s) === id;
export const ANALYSES = [
  { id: 'static', group: 'strength', name: 'Static stress', icon: 'analysis', ask: 'Does it hold the load, and how far does it bend?', update: 'live', on: (s) => is('static')(s) },
  { id: 'fatigue', group: 'strength', name: 'Fatigue', icon: 'fatigue', ask: 'Does it survive the load coming and going?', update: 'release', on: (s) => !!s.fatigue },
  { id: 'buckle', group: 'strength', name: 'Buckling', icon: 'buckling', ask: 'Does it fold sideways before it breaks?', update: 'release', on: (s) => s.analysis === 'buckle' },
  { id: 'nonlinear', group: 'strength', name: 'Beyond yield', icon: 'deform', ask: 'How much stays bent when the load is too much?', update: 'check', on: is('nonlinear') },
  { id: 'modal', group: 'vibration', name: 'Natural frequencies', icon: 'wave', ask: 'At which frequencies does it ring?', update: 'release', on: (s) => s.analysis === 'modal' },
  { id: 'harmonic', group: 'vibration', name: 'Steady shaking', icon: 'peak', ask: 'How much stress does a motor at one speed cause?', update: 'check', on: is('harmonic') },
  { id: 'random', group: 'vibration', name: 'Random shaking', icon: 'noise', ask: 'Does it survive road or launch vibration?', update: 'check', on: is('random') },
  { id: 'shock', group: 'vibration', name: 'Shock', icon: 'shock', ask: 'Does it survive one hard knock?', update: 'check', on: is('shock') },
  { id: 'thermal', group: 'heat', name: 'Temperature', icon: 'heat', ask: 'How hot does it get, and where?', update: 'release', on: is('thermal') },
  { id: 'thermalstress', group: 'heat', name: 'Thermal stress', icon: 'heatstress', ask: 'What does the heat do to the stress?', update: 'release', on: is('thermal_stress') },
  { id: 'transient', group: 'time', name: 'Load over time', icon: 'step', ask: 'What happens while the load changes?', update: 'check', on: is('transient') },
];
export const known = (a) => !!a.on;                    // the server can solve it
export const FRAME = { id: 'frame', name: 'Frame of bars', icon: 'wire', ask: 'Do the bars and joints hold?', update: 'check' };
export function analysisOf(s) { if (!s) return ANALYSES[0]; if (s.analysis === 'frame') return FRAME; const k = s.analysis ?? 'static', id = k === 'thermal_stress' ? 'thermalstress' : k === 'static' && Object.values(s.nonlinear || {}).some(Boolean) ? 'nonlinear' : k; return ANALYSES.find((a) => a.id === id) || ANALYSES[0]; }
export const limitOf = (strength, need) => (strength > 0 && need > 0 ? strength / need : null);   // the top of the stress scale: more than this is too much
