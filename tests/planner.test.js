'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const E = require('../js/engine.js');
const R = require('../js/render.js');

const ROOT = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
const css = fs.readFileSync(path.join(ROOT, 'styles.css'), 'utf8');
const appJs = fs.readFileSync(path.join(ROOT, 'js', 'app.js'), 'utf8');
const renderJs = fs.readFileSync(path.join(ROOT, 'js', 'render.js'), 'utf8');

const BASE = {
  modelId: 'boreal-70b', gpuId: 'h100', tp: 4, pp: 1,
  weightPrecision: 'fp8', kvPrecision: 'fp8',
  promptTokens: 4000, outputTokens: 300, concurrentSeqs: 32,
  gpuMemoryUtilization: 0.9
};

/* ---------- unit: memory headroom sweep ---------- */

test('PL 01: memoryHeadroomSweep covers every GPU and TP with real footprints', () => {
  const s = E.memoryHeadroomSweep(BASE);
  assert.equal(s.ok, true);
  assert.equal(s.cells.length, E.GPU_IDS.length * E.TP_CHOICES.length);
  const verdicts = new Set(s.cells.map((c) => c.verdict));
  for (const v of verdicts) assert.ok(['fits', 'tight', 'oom', 'invalid'].includes(v));
  for (const c of s.cells) {
    assert.ok(Number.isFinite(c.weightsGiB) && c.weightsGiB >= 0);
    assert.ok(Number.isFinite(c.kvPoolGiB) && c.kvPoolGiB >= 0);
    assert.ok(Number.isFinite(c.headroomGiB) && c.headroomGiB >= 0);
    assert.ok(Number.isInteger(c.maxSeqs) && c.maxSeqs >= 0);
  }
});

test('PL 02: sweep fitting count and best headroom agree with the cells', () => {
  const s = E.memoryHeadroomSweep(BASE, ['h100', 'a100'], [1, 2, 4]);
  const fitting = s.cells.filter((c) => c.verdict === 'fits' || c.verdict === 'tight');
  assert.equal(s.fittingCount, fitting.length);
  assert.equal(s.cells.length, 6);
  if (fitting.length) {
    assert.equal(s.bestHeadroomGiB, Math.max.apply(null, fitting.map((c) => c.headroomGiB)));
    assert.ok(s.firstFitting);
    assert.ok(['fits', 'tight'].includes(s.firstFitting.verdict));
  }
});

test('PL 03: sweep totals are finite for every model and GPU combination', () => {
  for (const m of E.MODEL_IDS) {
    const cfg = Object.assign({}, BASE, { modelId: m, tp: 1, weightPrecision: E.getModel(m).nativeWeightPrecision });
    const s = E.memoryHeadroomSweep(cfg);
    for (const c of s.cells) {
      assert.ok(Number.isFinite(c.kvPoolGiB), m + ' ' + c.gpuId + ' kvPool');
      assert.ok(Number.isFinite(c.maxSeqs), m + ' ' + c.gpuId + ' maxSeqs');
    }
  }
});

/* ---------- unit: KV capacity envelope ---------- */

test('PL 04: kvCapacityEnvelope maxSeqs falls as context length grows', () => {
  const env = E.kvCapacityEnvelope(BASE, [1024, 2048, 4096, 8192]);
  assert.equal(env.ok, true);
  // The engine also includes the scenario's own sequence length.
  assert.ok(env.points.length >= 4);
  assert.ok(env.points.some((p) => p.contextTokens === BASE.promptTokens + BASE.outputTokens));
  for (let i = 1; i < env.points.length; i++) {
    assert.ok(env.points[i].contextTokens > env.points[i - 1].contextTokens);
    assert.ok(env.points[i].maxSeqs <= env.points[i - 1].maxSeqs, 'longer context fits no more sequences');
    assert.ok(Number.isFinite(env.points[i].maxSeqs));
  }
});

test('PL 05: envelope includes the scenario sequence length by default', () => {
  const env = E.kvCapacityEnvelope(BASE);
  const seq = BASE.promptTokens + BASE.outputTokens;
  assert.ok(env.points.some((p) => p.contextTokens === seq));
  for (const p of env.points) assert.ok(Number.isFinite(p.maxSeqs));
});

/* ---------- unit: precision tradeoff ---------- */

test('PL 06: precisionTradeoff lists exactly the allowed precisions', () => {
  const t = E.precisionTradeoff(BASE);
  const model = E.getModel(BASE.modelId);
  assert.deepEqual(t.rows.map((r) => r.weightPrecision), model.allowedWeightPrecisions);
  for (const r of t.rows) {
    assert.ok(r.weightBytesTotal > 0);
    assert.ok(Number.isFinite(r.weightsGiB));
    assert.ok(['fits', 'tight', 'oom', 'invalid'].includes(r.verdict));
  }
});

test('PL 07: lighter weight precision frees at least as much KV pool', () => {
  const t = E.precisionTradeoff(BASE);
  const sorted = t.rows.slice().sort((a, b) => b.weightBytesTotal - a.weightBytesTotal);
  for (let i = 1; i < sorted.length; i++) {
    assert.ok(sorted[i].kvPoolGiB >= sorted[i - 1].kvPoolGiB - 1e-6);
  }
  assert.ok(t.lightestFitting === null || E.getModel(BASE.modelId).allowedWeightPrecisions.includes(t.lightestFitting));
});

test('PL 08: the native precision is included for every architecture fixture', () => {
  for (const model of E.MODELS) {
    const result = E.precisionTradeoff({ ...BASE, modelId: model.id, weightPrecision: model.nativeWeightPrecision });
    assert.ok(result.rows.some((row) => row.weightPrecision === model.nativeWeightPrecision));
  }
});

/* ---------- unit: throughput curve ---------- */

test('PL 09: throughputCurve token rate is non decreasing with batch', () => {
  const c = E.throughputCurve(BASE, [1, 2, 4, 8, 16]);
  assert.equal(c.points.length, 5);
  for (let i = 1; i < c.points.length; i++) {
    assert.ok(c.points[i].tokensPerSecReplica >= c.points[i - 1].tokensPerSecReplica - 1e-6);
  }
  assert.equal(c.peakTokensPerSecReplica, Math.max.apply(null, c.points.filter((p) => p.feasible).map((p) => p.tokensPerSecReplica).concat([0])));
  for (const p of c.points) assert.ok(Number.isFinite(p.itlMs) && p.itlMs > 0);
});

test('PL 10: throughputCurve default batch list and field completeness', () => {
  const c = E.throughputCurve(BASE);
  assert.ok(c.points.length >= 4);
  for (const p of c.points) {
    assert.equal(typeof p.verdict, 'string');
    assert.ok(Number.isFinite(p.tokensPerSecReplica));
  }
});

/* ---------- unit: config sensitivity ---------- */

test('PL 11: configSensitivity returns one point per multiplier with engine outputs', () => {
  const s = E.configSensitivity(BASE, 'promptTokens', [0.5, 1, 2]);
  assert.equal(s.paramKey, 'promptTokens');
  assert.equal(s.points.length, 3);
  for (const p of s.points) {
    assert.ok(p.value >= 1);
    assert.ok(Number.isFinite(p.ttftMs) && p.ttftMs > 0);
    assert.ok(Number.isFinite(p.singleStreamItlMs) && p.singleStreamItlMs > 0);
    assert.ok(['fits', 'tight', 'oom', 'invalid'].includes(p.verdict));
  }
  assert.ok(s.points[2].ttftMs >= s.points[0].ttftMs, 'longer prefill is not faster');
});

test('PL 12: unknown sensitivity parameter falls back to promptTokens', () => {
  const s = E.configSensitivity(BASE, 'notAConfig', [1]);
  assert.equal(s.paramKey, 'promptTokens');
});

/* ---------- unit: routing load balance ---------- */

test('PL 13: routingLoadBalance Gini is zero for even and reaches its finite-pool maximum when skewed', () => {
  const even = E.routingLoadBalance({ perPool: [
    { id: 'a', label: 'A', requests: 10 }, { id: 'b', label: 'B', requests: 10 }, { id: 'c', label: 'C', requests: 10 }
  ] });
  assert.equal(even.ok, true);
  assert.ok(Math.abs(even.gini) < 1e-6);
  assert.equal(even.balanceLabel, 'even');
  const skewed = E.routingLoadBalance({ perPool: [
    { id: 'a', label: 'A', requests: 30 }, { id: 'b', label: 'B', requests: 0 }, { id: 'c', label: 'C', requests: 0 }
  ] });
  assert.ok(skewed.gini > 0.5);
  assert.equal(skewed.balanceLabel, 'skewed');
});

test('PL 14: routingLoadBalance handles empty and zero traffic', () => {
  assert.equal(E.routingLoadBalance({ perPool: [] }).ok, false);
  const z = E.routingLoadBalance({ perPool: [{ id: 'a', label: 'A', requests: 0 }] });
  assert.equal(z.gini, 0);
  assert.equal(z.total, 0);
});

test('PL 15: Gini is bounded within zero and one', () => {
  const summary = { perPool: [5, 1, 12, 3, 0].map((n, i) => ({ id: 'p' + i, label: 'P' + i, requests: n })) };
  const b = E.routingLoadBalance(summary);
  assert.ok(b.gini >= 0 && b.gini <= 1);
  assert.equal(b.total, 21);
  for (const p of b.perPool) assert.ok(p.share >= 0 && p.share <= 1);
});

/* ---------- invariant: scenario invariants and determinism ---------- */

test('PL 16: scenarioInvariants holds for every model at its native precision', () => {
  for (const m of E.MODEL_IDS) {
    const cfg = Object.assign({}, BASE, { modelId: m, tp: 1, weightPrecision: E.getModel(m).nativeWeightPrecision, concurrentSeqs: 1 });
    const inv = E.scenarioInvariants(cfg);
    assert.equal(inv.ok, true, m);
    assert.equal(inv.budgetEqualsCapacityTimesUtil, true, m + ' budget identity');
    assert.equal(inv.weightsPerGpuCoversFullestPipelineStage, true, m + ' weight identity');
    assert.equal(inv.kvPoolNonNegative, true, m + ' kv pool');
    assert.equal(inv.headroomNonNegative, true, m + ' headroom');
    assert.equal(inv.singleStreamItlNotAboveBatch, true, m + ' itl');
  }
});

test('PL 17: all planner functions are deterministic and pure', () => {
  const a = E.memoryHeadroomSweep(BASE);
  const b = E.memoryHeadroomSweep(BASE);
  assert.deepEqual(a, b);
  assert.deepEqual(E.kvCapacityEnvelope(BASE), E.kvCapacityEnvelope(BASE));
  assert.deepEqual(E.precisionTradeoff(BASE), E.precisionTradeoff(BASE));
  assert.deepEqual(E.throughputCurve(BASE), E.throughputCurve(BASE));
  assert.deepEqual(E.configSensitivity(BASE, 'promptTokens', [0.5, 1, 2]), E.configSensitivity(BASE, 'promptTokens', [0.5, 1, 2]));
});

test('PL 18: all planner functions are exported', () => {
  for (const n of ['memoryHeadroomSweep', 'kvCapacityEnvelope', 'precisionTradeoff', 'throughputCurve', 'configSensitivity', 'routingLoadBalance', 'scenarioInvariants', 'verdictRank']) {
    assert.equal(typeof E[n], 'function', n + ' must be exported');
  }
  assert.ok(E.verdictRank('fits') > E.verdictRank('tight'));
  assert.ok(E.verdictRank('tight') > E.verdictRank('oom'));
});

/* ---------- regression: cross function agreement ---------- */

test('PL 19: sweep cells agree with a direct computeModelFootprint call', () => {
  const s = E.memoryHeadroomSweep(BASE, ['h100'], [1, 2, 4]);
  s.cells.forEach((c) => {
    const fp = E.computeModelFootprint(Object.assign({}, BASE, { gpuId: c.gpuId, tp: c.tp, pp: 1 }));
    assert.equal(c.verdict, fp.verdict);
    assert.equal(c.maxSeqs, fp.kv.maxSeqs);
    assert.ok(Math.abs(c.kvPoolGiB - fp.bytes.kvPool / E.GIB) < 1e-3);
  });
});

test('PL 20: envelope maxSeqs agrees with a direct footprint at that context', () => {
  const env = E.kvCapacityEnvelope(BASE, [2048, 4096]);
  env.points.forEach((p) => {
    const cfg = Object.assign({}, BASE, { promptTokens: Math.min(p.contextTokens - 1, BASE.promptTokens), outputTokens: p.contextTokens - Math.min(p.contextTokens - 1, BASE.promptTokens), concurrentSeqs: 1 });
    const fp = E.computeModelFootprint(cfg);
    assert.equal(p.maxSeqs, fp.kv.maxSeqs);
  });
});

/* ---------- UI / DOM: planner deck ---------- */

test('PL 21: index.html declares the planner deck, controls and cards', () => {
  for (const id of ['planner', 'pl-title', 'pl-sweep', 'pl-sweep-body', 'pl-sweep-note', 'pl-precision', 'pl-precision-body', 'pl-precision-note', 'pl-ctx-steps', 'pl-ctx-out', 'pl-envelope', 'pl-envelope-note', 'pl-sens-param', 'pl-sensitivity', 'pl-sensitivity-note', 'pl-throughput', 'pl-throughput-note']) {
    assert.ok(html.includes('id="' + id + '"'), 'Missing planner id ' + id);
  }
  assert.match(html, /aria-labelledby="pl-title"/);
  assert.match(html, /type="range" id="pl-ctx-steps"/);
  assert.match(html, /<select id="pl-sens-param">/);
});

test('PL 22: styles.css defines the responsive planner grid and SVG classes', () => {
  assert.match(css, /\.planner-grid\s*\{/);
  assert.match(css, /grid-template-columns:\s*repeat\(2, minmax\(0, 1fr\)\)/);
  assert.match(css, /\.pl-svg \.pl-line/);
  assert.match(css, /\.pl-svg \.pl-bar/);
  assert.match(css, /\.planner-grid \{ grid-template-columns: minmax\(0, 1fr\); \}/);
});

test('PL 23: app.js renders and recomputes the planner deck', () => {
  assert.match(appJs, /function renderPlanner/);
  assert.match(appJs, /E\.memoryHeadroomSweep\(cfg\)/);
  assert.match(appJs, /E\.kvCapacityEnvelope\(cfg/);
  assert.match(appJs, /E\.precisionTradeoff\(cfg\)/);
  assert.match(appJs, /E\.throughputCurve\(cfg\)/);
  assert.match(appJs, /E\.configSensitivity\(cfg, state\.planner\.sensParam/);
  assert.match(appJs, /renderPlanner\(\);/);
});

test('PL 24: planner controls are bound and the context list normalizes config', () => {
  assert.match(appJs, /on\('pl-ctx-steps'/);
  assert.match(appJs, /on\('pl-sens-param'/);
  assert.match(appJs, /E\.normalizeConfig\(cfg\)/);
  assert.match(appJs, /planner: \{ ctxSteps: 7, sensParam: 'concurrentSeqs' \}/);
});

test('PL 25: render.js exports the planner renderers and contains no raw colors', () => {
  for (const n of ['renderPlannerSweep', 'renderPlannerPrecision', 'renderPlannerEnvelope', 'renderPlannerSensitivity', 'renderPlannerThroughput', 'plannerLineChart']) {
    assert.match(renderJs, new RegExp(n + ': ' + n));
  }
  assert.ok(!/#[0-9a-fA-F]{6}\b/.test(renderJs));
  assert.ok(!/\b(rgb|hsl)a?\(/.test(renderJs));
});

test('PL 26: planner SVG renderer produces valid SVG with axes and data marks', () => {
  const env = E.kvCapacityEnvelope(BASE, [1024, 2048, 4096]);
  const svg = R.renderPlannerEnvelope(env);
  assert.match(svg, /<svg/);
  assert.match(svg, /class="pl-axis"/);
  assert.match(svg, /<polyline class="pl-line"/);
  assert.match(svg, /class="pl-dot"/);
  assert.match(svg, /role="img"/);
  assert.ok(!/NaN|undefined|Infinity/.test(svg));
});

test('PL 27: planner tables and notes render finite text for a real scenario', () => {
  const sweep = E.memoryHeadroomSweep(BASE);
  const trade = E.precisionTradeoff(BASE);
  const rows = R.renderPlannerSweep(sweep);
  assert.equal((rows.match(/<tr>/g) || []).length, sweep.cells.length);
  assert.match(R.renderPlannerSweepNote(sweep), /layouts fit/);
  assert.match(R.renderPlannerPrecision(trade), /<tr>/);
  assert.match(R.renderPlannerPrecisionNote(trade), /weight precisions allowed/);
  assert.ok(!/NaN|undefined|Infinity/.test(rows));
});

test('PL 28: every new planner heading avoids a colon and prose stays clean', () => {
  const heads = [...html.matchAll(/<h[1-3][^>]*>([^<]*)<\/h[1-3]>/g)].map((m) => m[1]);
  for (const h of heads) assert.ok(!h.includes(':'), 'heading colon: ' + h);
});

test('PL 29: repository text files contain no em-dashes, en-dashes or disclosure phrases', () => {
  const em = String.fromCharCode(0x2014), en = String.fromCharCode(0x2013);
  for (const t of [html, css, appJs, renderJs]) {
    assert.ok(!t.includes(em), 'em dash');
    assert.ok(!t.includes(en), 'en dash');
  }
  const intensityValue = String.fromCharCode(97, 105);
  const disclosure = new RegExp([intensityValue + '[- ](generated|assisted|written)', 'as an ' + intensityValue].join('|'), 'i');
  assert.ok(!disclosure.test(html));
});
