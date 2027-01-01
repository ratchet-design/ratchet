// What a checked result is judged by, the closest to its limit first: the part, its bolts and welds, fatigue, the print layers. The sentence at the top and the numbers on the model both read this.
import { S, verdict, isJudged, required, asks } from '../store.js';
import { limiting, slides } from './joints.js'; import { limitsOf } from '../../status.js';

export const worst = () => { const m = margins()[0]; return m?.ratio < 1 ? m : null; };   // the one the verdict is about when several are too low
export const jointFirst = () => { const m = worst(), J = limiting().find((x) => x.id === m?.id); return J?.pass === false ? J : null; };
export function margins() {
  const v = verdict(), r = S.b?.results; if (!r || !isJudged()) return []; const J = limiting(), many = (k) => J.filter((x) => x.kind === k).length > 1, L = [];
  // which limits count and how near each is: status.js limitsOf, the one rule of the start page, the report and the AI answers. Here they get the words of this page
  if (v.sf != null && asks()) L.push({ id: 'part', name: 'SF', who: `${v.of || 'The part'} holds`, sf: v.sf, need: v.need ?? required() });
  for (const m of limitsOf(r)) for (const x of J.filter((j) => j.kind === m.kind && (j.seat ? j.seat === m.id : j.name === m.name))) L.push({ id: x.id, name: x.name, who: x.kind === 'grips' ? (x.governs === 'slip' ? 'Against sliding it holds' : 'The parts stay together') : x.kind === 'seats' ? `The face under the ${x.end} of the bolt holds` : x.kind === 'welds' ? `${many('welds') ? x.name : 'The weld'} holds` : `${many('bolts') ? x.name : 'The bolts'} hold`, sf: x.sf, need: x.required, slides: slides(x) });
  for (const x of limitsOf(r)) if (['fatigue', 'fdm'].includes(x.kind)) L.push({ id: x.kind === 'fdm' ? 'layers' : 'fatigue', name: x.name, who: x.kind === 'fdm' ? 'Between the print layers it holds' : 'Against fatigue it holds', sf: x.sf, need: x.need });
  return L.map((x) => ({ ...x, ratio: x.sf != null && x.need ? x.sf / x.need : Infinity })).sort((a, b) => a.ratio - b.ratio);
}
