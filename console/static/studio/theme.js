// Runs before the first paint of every Studio page: the theme you chose (?theme=, then this browser, then the settings file), or the one of your system.
window.ratchetLook = (() => {
  const root = document.documentElement, light = matchMedia('(prefers-color-scheme: light)'), read = (k) => { try { return localStorage.getItem(k); } catch { return null; } }, write = (k, v) => { try { localStorage.setItem(k, v); } catch { /* a private window: until reload */ } };
  let want = new URLSearchParams(location.search).get('theme') || read('ratchet-studio-theme') || 'system';
  const show = () => { const t = want === 'light' || want === 'dark' ? want : light.matches ? 'light' : 'dark'; if (root.dataset.theme === t) return; root.dataset.theme = t; dispatchEvent(new Event('ratchet-theme')); };
  let last = null; const save = (body) => (last = Promise.resolve(last).then(() => fetch('/api/settings', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), keepalive: true })).catch(() => null));   // in the order of the clicks
  light.addEventListener('change', show); show();
  const look = { get theme() { return want; }, setTheme(t, by = save) { want = t; write('ratchet-studio-theme', t); show(); by({ theme: t }); }, saveUnits(k) { save({ units: { ips: 'inch_psi', ips_ksi: 'inch' }[k] || 'mm' }); }, onUnits: null };
  if (!read('ratchet-studio-theme') || !read('loop-units')) fetch('/api/settings').then((r) => r.json()).then(({ settings: s }) => {   // a new browser or a new window: what the settings file says
    if (!read('ratchet-studio-theme') && s.theme.source !== 'default' && !new URLSearchParams(location.search).get('theme')) { want = s.theme.value; write('ratchet-studio-theme', want); show(); }
    if (!read('loop-units')) { const k = { inch_psi: 'ips', inch: 'ips_ksi' }[s.units.value] || 'si'; write('loop-units', k); if (k !== 'si') look.onUnits?.(k); }
  }).catch(() => { /* an older server: this browser's own choice */ });
  return look;
})();
