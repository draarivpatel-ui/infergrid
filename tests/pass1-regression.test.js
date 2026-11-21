'use strict';
/* Regression tests for the Pass 1 hardening fixes: pool resolution edges,
 * unpriced pools, missing request fields, published context limits, per stage
 * activation buffers and the probe prompt sizing. */
const test = require('node:test');
const assert = require('node:assert/strict');
const E = require('../js/engine.js');

const POOL_SMALL = { id: 'small', label: 'Small', modelId: 'atlas-8b', gpuId: 'l40s', gpus: 2, tp: 1, pp: 1, weightPrecision: 'fp8', kvPrecision: 'fp8', maxModelLen: 16384, costPerGpuHour: 1.55 };
const POOL_LARGE = { id: 'large', label: 'Large', modelId: 'boreal-70b', gpuId: 'h200', gpus: 4, tp: 4, pp: 1, weightPrecision: 'fp8', kvPrecision: 'fp8', maxModelLen: 32768, costPerGpuHour: 5.4 };
function req(id, extra) {
  return Object.assign({ id: id, inputTokens: 500, outputTokens: 100, complexity: 0.2, sloTtftMs: 5000, sloItlMs: 100, arrivalMs: 0 }, extra || {});
}

test('a pool with zero GPUs assigned is unusable, not silently sized for one replica', () => {
  const p = E.resolvePool(Object.assign({}, POOL_SMALL, { gpus: 0 }));
  assert.equal(p.replicas, 0);
  assert.equal(p.usable, false);
  assert.equal(p.unusableReason, 'No GPUs assigned.');
});

test('a pool with fewer GPUs than one replica says so', () => {
  const p = E.resolvePool(Object.assign({}, POOL_LARGE, { gpus: 2 }));
  assert.equal(p.gpusPerReplica, 4);
  assert.equal(p.replicas, 0);
  assert.equal(p.usable, false);
  assert.match(p.unusableReason, /fewer GPUs/i);
});

test('a pool with no price anywhere is never the cheapest', () => {
  const unpriced = Object.assign({}, POOL_SMALL, { id: 'free', gpuId: 'a100', costPerGpuHour: undefined, gpus: 4 });
  const p = E.resolvePool(unpriced);
  assert.equal(p.priced, false);
  assert.equal(p.replicaCostPerSec, Infinity);
  const r = E.routeWorkloadBatch([req('r1')], [unpriced, POOL_SMALL]);
  assert.equal(r.decisions[0].poolId, 'small', 'the priced pool wins on cost');
});

test('an explicitly zero cost pool is still treated as priced', () => {
  const free = Object.assign({}, POOL_SMALL, { costPerGpuHour: 0 });
  const p = E.resolvePool(free);
  assert.equal(p.priced, true);
  assert.equal(p.replicaCostPerSec, 0);
});

test('requests without complexity or SLO fields route instead of collapsing to NaN', () => {
  const r = E.routeWorkloadBatch([{ id: 'bare', inputTokens: 200, outputTokens: 50, arrivalMs: 0 }], [POOL_SMALL]);
  assert.equal(r.decisions[0].status, 'routed');
  assert.ok(Number.isFinite(r.decisions[0].ttftMs));
  assert.ok(Number.isFinite(r.decisions[0].itlMs));
});

test('a request without an SLO that cannot fit still reports kv_oom not a false SLO violation', () => {
  const tiny = Object.assign({}, POOL_SMALL, { gpuMemoryUtilization: 0.5, maxModelLen: 131072, weightPrecision: 'fp16', kvPrecision: 'fp16' });
  const r = E.routeWorkloadBatch([{ id: 'big', inputTokens: 60000, outputTokens: 100, complexity: 0.1, arrivalMs: 0 }], [tiny]);
  assert.equal(r.decisions[0].reason, 'kv_oom');
});

test('prompt plus output beyond published context is invalid, not just a warning', () => {
  const atlas = E.getModel('atlas-8b');
  const fp = E.computeModelFootprint({
    modelId: 'atlas-8b', gpuId: 'h100', tp: 1, pp: 1,
    promptTokens: atlas.contextMax - 10, outputTokens: 20, maxModelLen: atlas.contextMax + 4096,
    concurrentSeqs: 1
  });
  assert.equal(fp.ok, false);
  assert.ok(fp.errors.some((e) => /published for/.test(e)));
});

test('requests beyond published context are rejected even when maxModelLen is raised', () => {
  const stretched = Object.assign({}, POOL_SMALL, { maxModelLen: 200000, weightPrecision: 'fp8', kvPrecision: 'fp8' });
  const m = E.getModel(stretched.modelId);
  const r = E.routeWorkloadBatch([{ id: 'huge', inputTokens: m.contextMax + 100, outputTokens: 10, complexity: 0.1, arrivalMs: 0 }], [stretched]);
  assert.equal(r.decisions[0].status, 'rejected');
  assert.equal(r.decisions[0].reason, 'context_too_long');
});

test('activation buffers are invariant under pipeline parallelism', () => {
  const model = E.getModel('boreal-70b');
  const one = E.activationBytes(model, E.normalizeConfig({ modelId: 'boreal-70b', gpuId: 'h100', tp: 4, pp: 1 }));
  const two = E.activationBytes(model, E.normalizeConfig({ modelId: 'boreal-70b', gpuId: 'h100', tp: 4, pp: 2 }));
  // Live-layer buffers, not per-layer residency: every stage still holds
  // buffers for tokens in flight, so PP does not shrink the estimate.
  assert.equal(two, one);
});

test('probe prompt lands within a factor of two of the requested token count', () => {
  [64, 256, 1024].forEach((n) => {
    const prompt = E.buildProbePrompt(n);
    const estTokens = prompt.length / 4;
    assert.ok(estTokens > n * 0.5 && estTokens < n * 2, 'n=' + n + ' estimate ' + estTokens);
  });
});

test('exported manifest still serializes cleanly when a rate is missing', () => {
  const out = E.exportClusterManifest([Object.assign({}, POOL_SMALL, { gpuId: 'a100', costPerGpuHour: undefined })]);
  assert.ok(out.composeYaml.includes('services:'));
  const text = JSON.stringify(out);
  assert.ok(!/undefined|NaN/.test(text), 'no undefined or NaN leaks into the manifest');
});

test('pipeline serialized latency is documented as conservative, decode still finite', () => {
  const fp = E.computeModelFootprint({ modelId: 'boreal-70b', gpuId: 'h100', tp: 4, pp: 2, promptTokens: 512, outputTokens: 64, concurrentSeqs: 16 });
  assert.equal(fp.ok, true, fp.errors && fp.errors.join('; '));
  const ctx = E.makeContext(E.normalizeConfig({ modelId: 'boreal-70b', gpuId: 'h100', tp: 4, pp: 2, promptTokens: 512, outputTokens: 64, concurrentSeqs: 16 }));
  const step = E.decodeStep(ctx, 16, 512);
  assert.ok(Number.isFinite(step.ms) && step.ms > 0);
  const pre = E.prefillStep(ctx, 512, 1);
  assert.ok(Number.isFinite(pre.ms) && pre.ms > 0);
});

test('index.html ships a CSP meta and no smooth scrolling', () => {
  const fs = require('node:fs');
  const path = require('node:path');
  const root = path.join(__dirname, '..');
  const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
  assert.match(html, /http-equiv="Content-Security-Policy"[^>]*script-src 'self'/);
  const css = fs.readFileSync(path.join(root, 'styles.css'), 'utf8');
  assert.equal(/scroll-behavior:\s*smooth/.test(css), false);
});

test('shipped files contain no em dash or en dash bytes', () => {
  const fs = require('node:fs');
  const path = require('node:path');
  const root = path.join(__dirname, '..');
  ['index.html', 'styles.css', 'fonts.css', 'js/app.js', 'js/engine.js', 'js/render.js'].forEach((f) => {
    const buf = fs.readFileSync(path.join(root, f));
    assert.equal(buf.indexOf(Buffer.from([0xe2, 0x80, 0x94])), -1, f + ' em dash');
    assert.equal(buf.indexOf(Buffer.from([0xe2, 0x80, 0x93])), -1, f + ' en dash');
  });
});
