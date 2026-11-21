'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const E = require('../js/engine.js');
const R = require('../js/render.js');
const BASE = { modelId: 'atlas-8b', gpuId: 'h100', tp: 1, pp: 1,
  promptTokens: 128, outputTokens: 32, concurrentSeqs: 1, gpuMemoryUtilization: 0.9 };

test('Context labels describe the exact sequence length used by the footprint', () => {
  const envelope = E.kvCapacityEnvelope(BASE, [2, 16, 32, 64, 160]);
  for (const point of envelope.points) {
    const prompt = Math.min(BASE.promptTokens, point.contextTokens - 1);
    const footprint = E.computeModelFootprint({ ...BASE, promptTokens: prompt,
      outputTokens: point.contextTokens - prompt, concurrentSeqs: 1 });
    assert.equal(footprint.kv.seqTokens, point.contextTokens);
    assert.equal(footprint.kv.blocksPerSeq, point.blocksPerSeq);
    assert.equal(footprint.kv.maxSeqs, point.maxSeqs);
  }
});

test('Context sweep removes nonfinite lengths and repeated samples', () => {
  const points = E.kvCapacityEnvelope(BASE, [NaN, Infinity, -1, 0, 1, 32, 32]).points;
  assert.ok(points.every((p) => Number.isInteger(p.contextTokens) && p.contextTokens >= 2));
  assert.equal(new Set(points.map((p) => p.contextTokens)).size, points.length);
});

test('Throughput peak excludes batches that cannot fit in memory', () => {
  const curve = E.throughputCurve(BASE, [1, 1000000]);
  assert.equal(curve.points[1].feasible, false);
  assert.equal(curve.peakTokensPerSecReplica, curve.points[0].tokensPerSecReplica);
  assert.match(R.renderPlannerThroughputNote(curve), /excluded/);
  assert.equal((R.renderPlannerThroughput(curve).match(/class="pl-bar"/g) || []).length, 1);
});

test('Manifest exports label fixture placeholders and accept an explicit checkpoint', () => {
  const pool = { ...BASE, id: 'fixture', label: 'Fixture', gpus: 1 };
  const placeholder = E.exportClusterManifest([pool]);
  assert.ok(placeholder.warnings.some((w) => /reference architecture fixture/.test(w)));
  const real = { ...pool, modelRepository: 'sample-org/sample-checkpoint' };
  assert.equal(E.vllmArgs(real).repo, real.modelRepository);
  assert.equal(E.tensorRtArgs(real).repo, real.modelRepository);
  assert.throws(() => E.vllmArgs({ ...pool, modelRepository: 'bad\ncommand' }), /owner\/name/);
});

test('Sensitivity reports the normalized utilization used by the solver', () => {
  const result = E.configSensitivity(BASE, 'gpuMemoryUtilization', [0.1, 5]);
  assert.equal(result.points[0].value, 0.3);
  assert.equal(result.points[1].value, 0.98);
});

test('Zero traffic retains every pool with zero shares', () => {
  const result = E.routingLoadBalance({ perPool: [{ id: 'a', requests: 0 }, { id: 'b', requests: 0 }] });
  assert.equal(result.perPool.length, 2);
  assert.ok(result.perPool.every((p) => p.share === 0));
  assert.equal(result.gini, 0);
});

test('Discrete throughput batches have nonoverlapping bars inside the plotted area', () => {
  const chart = R.plannerLineChart([1, 2, 4, 128].map((x) => ({ x, y: x * 10, label: 'batch ' + x })),
    { bars: true, xLabel: 'sampled batch', yLabel: 'tokens/s' });
  const bars = Array.from(chart.matchAll(/class="pl-bar" x="([\d.]+)"[^>]+width="([\d.]+)"/g), (match) => ({ x: Number(match[1]), width: Number(match[2]) }));
  assert.equal(bars.length, 4);
  for (let i = 0; i < bars.length; i++) {
    assert.ok(bars[i].x >= 56);
    assert.ok(bars[i].x + bars[i].width <= 408);
    if (i) assert.ok(bars[i].x >= bars[i - 1].x + bars[i - 1].width);
  }
});

test('Planner charts give empty finite-data output rather than invalid coordinates', () => {
  assert.match(R.plannerLineChart([{ x: NaN, y: 1 }, { x: 1, y: Infinity }], {}), /No finite chart points/);
});
