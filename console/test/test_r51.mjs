// Round-51 console fixes: general rules behind the e2e findings. Run: node test_r51.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as M from '../static/fea-model.js';

// item 8: the one refusal lead
{
  const lim = M.nodeLimit({ state: 'failed', code: 'node_limit', limit: { level: 'fine', nodes: 873886, cap: 500000, size_mm: 2.5 } });
  assert.ok(lim.lead.startsWith(M.REFUSED_WORD), 'lead starts with the refusal word');
}

// item 9: the probe advisory's verdict flag follows criteria.stress_probe, not the key name
{
  const cant = JSON.parse(readFileSync(new URL('../../parts/cantilever-01/setup.json', new URL('../static/', import.meta.url)), 'utf8'));
  const vmProbe = cant.probes[cant.criteria.stress_probe];
  const probes = { vm_max: vmProbe, peak_copy: vmProbe };
  const base = { ...cant, probes, criteria: { ...cant.criteria, stress_probe: 'vm_max' } };
  // the verdict is criteria.stress_probe (vm_max here), so the copy's advisory says it measures the same as the Verdict stress
  const adv = M.validate(base).find((a) => a.nodeId === 'probe/peak_copy');
  assert.equal(adv.verdict, true, 'the copy of the verdict probe is flagged as the same measure');
  assert.match(adv.msg, /\(the Verdict stress\)/);
  // the key name vm_max does not make a probe the verdict: here the verdict is peak_copy, the earlier probe
  const rev = { ...base, probes: { peak_copy: probes.peak_copy, vm_max: probes.vm_max }, criteria: { stress_probe: 'peak_copy', sf_required: 1.5 } };
  const adv2 = M.validate(rev).find((a) => a.nodeId === 'probe/vm_max');
  assert.equal(adv2.verdict, true, 'the earlier same-measure probe is the verdict, whatever the later key is');
  assert.match(adv2.msg, /same as probe peak_copy \(the Verdict stress\)/);
  // and a same-measure probe that is not the criteria's stress probe is not flagged as the verdict
  const other = { ...base, probes: { vm_max: probes.vm_max, peak_copy: probes.peak_copy, third: probes.vm_max }, criteria: { stress_probe: 'peak_copy', sf_required: 1.5 } };
  const adv3 = M.validate(other).find((a) => a.nodeId === 'probe/third');
  assert.equal(adv3.verdict, false);
  assert.doesNotMatch(adv3.msg, /\(the Verdict stress\)/);
}
console.log('test_r51: all assertions passed');
