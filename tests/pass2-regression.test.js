'use strict';
/* Regression tests for the second (adversarial) audit pass. Every test maps
 * to a reproduced finding; see the audit notes in the change history. */
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const E = require('../js/engine.js');
const R = require('../js/render.js');
const App = require('../js/app.js');

const ROOT = path.join(__dirname, '..');
const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');

const SMALL = { id: 'edge', modelId: 'atlas-8b', gpuId: 'h100', gpus: 8, tp: 1, pp: 1, weightPrecision: 'fp8', costPerGpuHour: 4.5 };
const REQ = { id: 'q1', inputTokens: 128, outputTokens: 32, complexity: 0.1, arrivalMs: 0 };

/* F1: unbounded GPU counts get clamped instead of hanging the router/export */
test('resolvePool clamps absurd GPU counts instead of allocating replicas', () => {
  const p = E.resolvePool(Object.assign({}, SMALL, { gpus: 1e6 }));
  assert.ok(p.replicas <= 1024, 'replicas bounded, got ' + p.replicas);
  assert.equal(p.gpusClamped, true);
  const inf = E.resolvePool(Object.assign({}, SMALL, { gpus: Infinity }));
  assert.equal(inf.usable, false);
  assert.equal(inf.replicas, 0);
  assert.match(inf.unusableReason, /finite/);
});

test('a million GPU pool still routes and exports in bounded time', () => {
  const r = E.routeWorkloadBatch([REQ], [Object.assign({}, SMALL, { gpus: 1e6 })]);
  assert.equal(r.decisions[0].status, 'routed');
  const m = E.exportClusterManifest([Object.assign({}, SMALL, { gpus: 1e6 })]);
  assert.ok(m.services.length <= 1024);
});

/* F2: a stalled stream honors the advertised timeout */
test('probeEndpoint resolves with a timeout error when the stream stalls', async () => {
  const reader = { read: () => new Promise(() => {}) }; // never resolves
  const res = await E.probeEndpoint({
    baseUrl: 'http://x/v1', model: 'm', timeoutMs: 200,
    fetchImpl: async () => ({ ok: true, status: 200, body: { getReader: () => reader } })
  });
  assert.equal(res.ok, false);
  assert.match(res.error, /did not finish/);
});

test('probeEndpoint resolves with a timeout error when the stream stalls after one chunk', async () => {
  let i = 0;
  const enc = new TextEncoder();
  const reader = { read: () => ++i === 1 ? Promise.resolve({ done: false, value: enc.encode('data: {"x":1}\n\n') }) : new Promise(() => {}) };
  const res = await E.probeEndpoint({
    baseUrl: 'http://x/v1', model: 'm', timeoutMs: 150,
    fetchImpl: async () => ({ ok: true, status: 200, body: { getReader: () => reader } })
  });
  assert.equal(res.ok, false);
});

/* F3: multi node exports annotate placement instead of emitting collisions */
test('a replica wider than one node is skipped instead of emitting broken device lists', () => {
  const span = { id: 'span', modelId: 'boreal-70b', gpuId: 'h100', gpus: 32, tp: 8, pp: 4, weightPrecision: 'fp16' };
  const m = E.exportClusterManifest([span]);
  assert.ok(!m.services.some((s) => s.poolId === 'span'), 'no services emitted for the oversize replica');
  assert.match(m.composeYaml, /SKIPPED span/);
});

test('replicas spanning nodes carry a node label and a multi node warning', () => {
  const m = E.exportClusterManifest([Object.assign({}, SMALL, { gpus: 16 })]);
  assert.equal(m.services.length, 16);
  assert.equal(m.services[8].host, 1);
  assert.match(m.composeYaml, /infergrid\.node=1/);
  assert.ok(m.warnings.some((w) => /spans 2 host groups/.test(w)), 'multi node warning present');
  assert.match(m.serveScript, /# edge-r8 on node 1/);
});

/* F4: negative prices are nonsense, not a routing win */
test('negative cost per GPU hour clamps to free instead of going negative', () => {
  const p = E.resolvePool(Object.assign({}, SMALL, { costPerGpuHour: -5 }));
  assert.equal(p.replicaCostPerSec, 0);
  const cheap = Object.assign({}, SMALL, { id: 'neg', costPerGpuHour: -5 });
  const normal = Object.assign({}, SMALL, { id: 'std', costPerGpuHour: 9 });
  const r = E.routeWorkloadBatch([REQ], [cheap, normal]);
  const d = r.decisions[0];
  assert.ok(d.cost >= 0, 'decision cost never negative, got ' + d.cost);
  assert.ok(r.summary.costPerMillionTokens >= 0, 'summary cost never negative');
});

/* F5: export sinks reject identifiers that would inject YAML or shell */
test('an unsafe pool id is skipped everywhere instead of injecting into exports', () => {
  const evil = Object.assign({}, SMALL, { id: 'x; touch /tmp/PWNED #' });
  const m = E.exportClusterManifest([evil]);
  assert.ok(!/touch \/tmp/.test(m.composeYaml + m.serveScript + m.trtllmScript), 'no injected command survived');
  assert.ok(!m.services.some((s) => /touch/.test(s.name)), 'no injected service names');
  assert.ok(m.warnings.some((w) => /not a safe name/.test(w)));
});

test('an unsafe image reference falls back to the placeholder with a warning', () => {
  const m = E.exportClusterManifest([SMALL], { image: 'img\n    privileged: true' });
  assert.ok(!/privileged: true/.test(m.composeYaml), 'no injected YAML key');
  assert.match(m.composeYaml, /image: "your-runtime-image:replace-tag"/);
  assert.ok(m.warnings.some((w) => /not a safe container reference/.test(w)));
});

test('a garbage base port is replaced by the default', () => {
  const m = E.exportClusterManifest([SMALL], { basePort: '8000; id #' });
  assert.equal(m.services[0].port, 8000);
  assert.ok(m.warnings.some((w) => /not a valid TCP port/.test(w)));
});

test('generated services bind loopback and keep model caches off the shared host cache', () => {
  const m = E.exportClusterManifest([SMALL]);
  assert.match(m.composeYaml, /"127\.0\.0\.1:8000:8000"/);
  assert.match(m.composeYaml, /infergrid-model-cache-edge-r0:/);
  assert.match(m.composeYaml, /^volumes:$/m);
  assert.match(m.serveScript, /--host 127\.0\.0\.1/);
  assert.match(m.trtllmScript, /--host 127\.0\.0\.1/);
  assert.doesNotMatch(m.composeYaml + m.serveScript + m.trtllmScript, /--host 0\.0\.0\.0|\$\{HOME\}\/\.cache/);
  assert.match(m.serveScript + m.trtllmScript, /HF_HOME/);
  assert.ok(m.warnings.some((w) => /firewall restricted private network/.test(w)));
  assert.ok(m.warnings.some((w) => /verifying checkpoint integrity/.test(w)));
});

/* F6: probe sizes are capped on both live and replay paths */
test('probe prompts and replay frames honor hard caps', async () => {
  const prompt = E.buildProbePrompt(1e9);
  assert.ok(prompt.length < 6e6, 'prompt bounded, got ' + prompt.length);
  const t = E.createReplayTransport({ modelId: 'atlas-8b', gpuId: 'h100', tp: 1, pp: 1 }, 7);
  const res = await t.fetchImpl('http://x/chat/completions', {
    body: JSON.stringify({ model: 'm', max_tokens: 2e7, messages: [{ role: 'user', content: 'hi' }] })
  });
  const reader = res.body.getReader();
  let chunks = 0;
  for (;;) { const s = await reader.read(); if (s.done) break; chunks++; if (chunks > 20000) break; }
  assert.ok(chunks <= 16400, 'frame count capped, got ' + chunks);
});

/* F7: non finite inputs never reach verdicts, steps or router state */
test('non finite config values fall back instead of producing NaN verdicts', () => {
  const base = { modelId: 'atlas-8b', gpuId: 'h100', tp: 4, pp: 1, weightPrecision: 'fp16' };
  const nanUtil = E.computeModelFootprint(Object.assign({}, base, { gpuMemoryUtilization: NaN }));
  assert.ok(Number.isFinite(nanUtil.bytes.budget), 'budget finite');
  assert.ok(nanUtil.verdict !== 'invalid', 'still a real verdict');
  const nanSeqs = E.computeModelFootprint(Object.assign({}, base, { concurrentSeqs: NaN }));
  assert.ok(Number.isFinite(nanSeqs.kv.utilization), 'utilization finite');
  assert.ok(!nanSeqs.reasons.join(' ').includes('NaN'), 'no NaN text in reasons');
  const infTp = E.computeModelFootprint(Object.assign({}, base, { tp: Infinity }));
  assert.ok(infTp.verdict === 'invalid' || Object.keys(infTp.bytes).every((k) => Number.isFinite(infTp.bytes[k])), 'no Infinity bytes');
  const zeroTp = E.computeModelFootprint(Object.assign({}, base, { tp: 0 }));
  assert.equal(zeroTp.verdict, 'invalid');
  assert.ok(!zeroTp.steps.some((s) => /Infinity/.test(s.value)), 'no Infinity in rendered steps');
  const negEff = E.computeRooflineMetrics(Object.assign({}, base, { promptTokens: 512, outputTokens: 64, efficiency: { memory: -1, compute: -1 } }));
  assert.ok(Number.isFinite(negEff.decode.singleStreamItlMs) && negEff.decode.singleStreamItlMs > 0, 'decode latency stays positive');
});

test('non finite pool fields resolve to unusable or proxied values', () => {
  const nanGpus = E.resolvePool(Object.assign({}, SMALL, { gpus: NaN }));
  assert.equal(nanGpus.usable, false);
  assert.equal(nanGpus.replicas, 0);
  const nanCap = E.resolvePool(Object.assign({}, SMALL, { capability: NaN }));
  assert.ok(Number.isFinite(nanCap.capability) && nanCap.capability >= 0 && nanCap.capability <= 1);
});

/* F8: joinUrl keeps the API path ahead of a pasted query string */
test('base URLs with query strings or fragments still hit the right endpoint', async () => {
  let seen = '';
  await E.listModels({ baseUrl: 'http://h/v1?token=abc', fetchImpl: async (url) => { seen = url; return { ok: true, status: 200, json: async () => ({ data: [] }) }; } });
  assert.equal(seen, 'http://h/v1/models?token=abc');
  let seen2 = '';
  await E.listModels({ baseUrl: 'http://h/v1/#frag', fetchImpl: async (url) => { seen2 = url; return { ok: true, status: 200, json: async () => ({ data: [] }) }; } });
  assert.equal(seen2, 'http://h/v1/models#frag');
});

/* F9: every pool editor attribute is escaped */
test('pool editor escapes values injected into input attributes', () => {
  const out = R.renderPoolEditor([{ id: 'p0', label: 'x', gpus: 'X"><img src=x onerror=alert(1)>', costPerGpuHour: "Y'><svg onload=alert(2)>", modelId: 'atlas-8b', gpuId: 'h100', tp: 1, weightPrecision: 'fp16' }]);
  assert.ok(!/"><(img|svg)/.test(out), 'no attribute breakout, got: ' + out.slice(0, 400));
  assert.ok(!/<(img|svg) /.test(out), 'no live markup tags');
});

/* F10: an emptied pool list cannot leak a stale manifest to Copy/Download */
test('emptying the pool list clears the last manifest', () => {
  const doc = makeDoc();
  const app = App.mount(doc, { requestAnimationFrame: (fn) => fn(), navigator: {} });
  app.state.exportSource = 'cluster';
  app.renderExport();
  assert.ok(app.state.last.manifest, 'manifest generated');
  app.state.pools.forEach((p) => { p.enabled = false; });
  app.renderExport();
  assert.equal(app.state.last.manifest, null, 'stale manifest cleared');
});

/* F11: unresolvable pools degrade instead of throwing away the whole run */
test('an unknown model or gpu marks one pool dead without killing the batch', () => {
  const bad = Object.assign({}, SMALL, { id: 'bad', modelId: 'nonexistent-model' });
  const r = E.routeWorkloadBatch([REQ], [bad, SMALL]);
  assert.equal(r.pools[0].usable, false);
  assert.match(r.pools[0].unusableReason, /Unknown model/);
  assert.equal(r.decisions[0].status, 'routed');
  const m = E.exportClusterManifest([bad, SMALL]);
  assert.ok(m.services.some((s) => s.poolId === 'edge'), 'good pool still exported');
  const fp = E.computeModelFootprint({ modelId: 'atlas-8b', gpuId: 'bogus', tp: 1, pp: 1 });
  assert.equal(fp.verdict, 'invalid');
});

/* F13: dead pools get no KV fraction and dtype downgrades warn */
test('tensorRtArgs gives dead pools zero KV and warns on dtype fallback', () => {
  const dead = { id: 'dead', modelId: 'boreal-70b', gpuId: 'l40s', gpus: 8, tp: 1, pp: 1, weightPrecision: 'fp16', kvPrecision: 'int8' };
  const t = E.tensorRtArgs(dead);
  assert.equal(t.kvFraction, 0);
  assert.ok(t.warnings.some((w) => /dtype.*auto|no .*KV cache dtype/i.test(w)), 'downgrade warning, got ' + JSON.stringify(t.warnings));
  const m = E.exportClusterManifest([dead]);
  assert.match(m.trtllmScript, /SKIPPED dead/);
});

/* F14: the roofline readout has a keyboard path */
test('the inspect slider drives the roofline readout for keyboard users', () => {
  const doc = makeDoc();
  const app = App.mount(doc, { requestAnimationFrame: (fn) => fn(), navigator: {} });
  const slider = doc.els['f-rf-inspect'];
  assert.ok(slider, 'slider exists in the page');
  slider.value = '80';
  slider.fire('input');
  assert.ok(doc.els['o-rf-inspect'].textContent.includes('FLOP/B gives'), 'readout text set, got: ' + doc.els['o-rf-inspect'].textContent);
  assert.ok(app.state.hoverAi > 0);
});

/* F15: SSE multi-line data events, listModels shapes, request sanitation */
test('multi data line SSE events reassemble, and listModels guards junk bodies', async () => {
  const p = E.parseSseLines('data: {"a":\ndata: 1}\n\ndata: {"b":2}\n\n');
  assert.deepEqual(p.events.map((e) => e.json), [{ a: 1 }, { b: 2 }]);
  const p2 = E.parseSseLines('data: {"a":1}\ndata: {"b":2}\n\n');
  assert.deepEqual(p2.events.map((e) => e.json), [{ a: 1 }, { b: 2 }], 'one object per line still works');
  await assert.rejects(
    E.listModels({ baseUrl: 'http://h/v1', fetchImpl: async () => ({ ok: true, status: 200, json: async () => ({ data: { notAnArray: true } }) }) }),
    /no data array/
  );
  const ids = await E.listModels({ baseUrl: 'http://h/v1', fetchImpl: async () => ({ ok: true, status: 200, json: async () => ({ data: [null, { id: 'ok-model' }] }) }) });
  assert.deepEqual(ids, ['ok-model']);
});

test('garbage request fields are sanitized before routing math', () => {
  const weird = [
    { id: 'neg', inputTokens: -5, outputTokens: 10, arrivalMs: 0 },
    { id: 'inf', inputTokens: 10, outputTokens: 10, arrivalMs: Infinity },
    { id: 'nan', inputTokens: NaN, outputTokens: 10, arrivalMs: 0 }
  ];
  const r = E.routeWorkloadBatch(weird, [SMALL]);
  r.decisions.forEach((d) => {
    assert.ok(Number.isFinite(d.e2eMs), 'finite e2e for ' + d.requestId);
    assert.ok(d.inputTokens >= 0, 'no negative token counts');
    assert.ok(Number.isFinite(d.arrivalMs), 'finite arrival');
  });
});

/* ---------- tiny fake DOM, same shape as dom-smoke.test.js ---------- */

class El {
  constructor(id, tag, attrs) {
    this.id = id; this.tag = tag; this.value = (attrs && attrs.value) || ''; this.checked = (attrs && attrs.checked) || false;
    this.innerHTML = ''; this.textContent = ''; this.attrs = {}; this.listeners = {};
  }
  addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k]; }
  fire(type, ev) { (this.listeners[type] || []).forEach((fn) => fn(Object.assign({ target: this }, ev || {}))); }
  closest() { return null; }
  querySelector() { return null; }
}

function controlFromHtml(markup, id) {
  const re = new RegExp('<(input|select)[^>]*id="' + id + '"[^>]*>');
  const m = markup.match(re);
  if (!m) return null;
  const attrs = {};
  const v = m[0].match(/ value="([^"]*)"/);
  if (v) attrs.value = v[1];
  attrs.checked = /\schecked(\s|>)/.test(m[0]);
  if (m[1] === 'select') {
    const after = markup.slice(markup.indexOf(m[0]));
    const sel = after.match(/<option value="([^"]*)" selected/);
    if (sel) attrs.value = sel[1];
  }
  return new El(id, m[1], attrs);
}

function makeDoc() {
  const els = {};
  [...html.matchAll(/\sid="([^"]+)"/g)].forEach((m) => {
    const tag = (html.slice(html.lastIndexOf('<', m.index), m.index).match(/<(\w+)/) || [])[1] || 'div';
    const attrs = {};
    const tagText = html.slice(html.lastIndexOf('<', m.index), html.indexOf('>', m.index) + 1);
    const v = tagText.match(/ value="([^"]*)"/);
    if (v) attrs.value = v[1];
    els[m[1]] = new El(m[1], tag, attrs);
  });
  return {
    els: els,
    readyState: 'complete',
    createElement: () => ({ click() {}, setAttribute() {} }),
    getElementById(id) {
      if (els[id]) return els[id];
      if (/^pool-\d+-/.test(id)) {
        const c = controlFromHtml(els['r-pools'].innerHTML, id);
        if (c) els[id] = c;
        return c;
      }
      return null;
    }
  };
}
