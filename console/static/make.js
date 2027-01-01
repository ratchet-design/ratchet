// What a file of the part is called once it leaves: a generic "part.step" goes out under the part's own name, so the shop sees brake-pedal.step (server.py has the same rule)
export const sendName = (part, f) => { const base = String(f).split('/').pop(); return /^part(-drawing)?\.[a-z0-9]+$/i.test(base) ? `${part}${base.slice(4)}` : base; };
