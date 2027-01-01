// Above the 3D view, only while the open part is a sample: says so, and offers the two ways to your own part.
import { S } from '../store.js';
import { $, put } from './dom.js';
export function strip() {
  const el = $('#strip'), on = !!S.b?.sample_geometry; el.hidden = !on; if (!on) return;
  put(el, '<span><b>The model is the sample bar, not your part.</b></span><button type="button" class="btn" data-do="replaceStep">Replace with your STEP file</button><button type="button" class="btn" data-do="openPop:block">Make a block by size</button>');
}
