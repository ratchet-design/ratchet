// The one name of the AI helper in every user-visible string (test_r19j.mjs checks nothing else spells it).
export const AI_NAME = 'your AI';
export const AI_NAME_CAP = 'Your AI';
export const pretty = (n) => { const t = String(n ?? '').replace(/_+/g, ' ').trim(), u = t === t.toUpperCase() ? t.toLowerCase() : t; return u && u[0].toUpperCase() + u.slice(1); };   // a name of the setup as words
let cadName = () => '';
export const cadNames = (f) => { cadName = f; };   // the page says where the names of the CAD are found
export const cadTitle = (n) => cadName(n) || '';
// A sentence of the engine calls a part and a joint by their names in the setup, 'UPRIGHT_1_TOP_PLATE'. The page says them as its own lists do: “Upright 1 on Top plate”
let titles = () => [];
export const setupNames = (f) => { titles = f; };   // the page says which names there are: [[name in the setup, name on the page]]
export const named = (t) => (/[A-Z]{3}/.test(t || '') ? titles().reduce((s, [n, to]) => (s.includes(n) ? s.replace(new RegExp(`(?<!\\w)('?)${n}(?!\\w)\\1`, 'g'), (_, q) => (q ? `“${to}”` : to)) : s), String(t)) : t);
export const bodyTitle = (n, p) => p?.title || cadName(n) || pretty(n);   // a body: as the CAD calls it (p: its result), else its name in the setup as words. contract.body_title is the same
