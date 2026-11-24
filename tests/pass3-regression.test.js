'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const E = require('../js/engine.js');
const SL = require('../js/serving-lab.js');

const near = (a, b, tol) => assert.ok(Math.abs(a - b) <= (tol || 1e-9), a + ' vs ' + b);

function expectedStageWeightBytes(model, weightPrecisionId, tp, pp) {
  const p = E.getPrecision(weightPrecisionId);
  const weightBytes = p.id === 'fp16' ? 2 : p.weightBytes;
  const qWidth = model.nQ * model.headDim;
  const kvWidth = model.nKv * model.headDim;
  const attn = model.dModel * qWidth + 2 * model.dModel * kvWidth + qWidth * model.dModel;
  const mlp = (model.gatedMlp ? 3 : 2) * model.dModel * model.ffn;
  const perLayer = attn + mlp + 2 * model.dModel;
  const baseLayers = Math.floor(model.layers / pp);
  const remainder = model.layers % pp;
  const embeddingMatrixBytes = model.vocab * model.dModel * 2;
  let max = 0;
  for (let stage = 0; stage < pp; stage++) {
    const layers = baseLayers + (stage < remainder ? 1 : 0);
    let bytes = (layers * perLayer + (stage === pp - 1 ? model.dModel : 0)) * weightBytes / tp;
    const embeddingCopies = (stage === 0 ? 1 : 0) + (stage === pp - 1 && !(model.tiedEmbeddings && pp === 1) ? 1 : 0);
    bytes += embeddingCopies * embeddingMatrixBytes / tp;
    max = Math.max(max, bytes);
  }
  return max;
}

test('pipeline weight memory uses the fullest pipeline stage, not the cluster average', () => {
  const model = E.getModel('atlas-8b');
  const input = { modelId: model.id, gpuId: 'h100', tp: 1, pp: 4, weightPrecision: 'fp16', kvPrecision: 'fp16', promptTokens: 128, outputTokens: 32, concurrentSeqs: 1 };
  const fp = E.computeModelFootprint(input);
  const expected = expectedStageWeightBytes(model, 'fp16', 1, 4);
  near(fp.bytes.weights, expected, 1);
  assert.ok(fp.bytes.weights > fp.bytes.weightsTotal / fp.gpusPerReplica, 'localized embeddings make the fullest stage heavier than the average');
});

test('pipeline weight memory reduces exactly to the total at PP 1', () => {
  for (const id of E.MODEL_IDS) {
    const model = E.getModel(id);
    const fp = E.computeModelFootprint({ modelId: id, gpuId: 'h100', tp: 1, pp: 1, weightPrecision: model.nativeWeightPrecision, promptTokens: 128, outputTokens: 32, concurrentSeqs: 1 });
    near(fp.bytes.weights, fp.bytes.weightsTotal, 1, id);
  }
});

test('normalizeConfig caps extreme token, batch and block counts before arithmetic', () => {
  const cfg = E.normalizeConfig({
    modelId: 'atlas-8b', gpuId: 'h100', promptTokens: 1e15, outputTokens: 1e15,
    concurrentSeqs: 1e9, maxNumSeqs: 1e9, maxNumBatchedTokens: 1e12,
    blockSize: 1e9, maxModelLen: 1e12
  });
  assert.equal(cfg.promptTokens, 1048576);
  assert.equal(cfg.outputTokens, 1048576);
  assert.equal(cfg.concurrentSeqs, 2048);
  assert.equal(cfg.maxNumSeqs, 2048);
  assert.equal(cfg.maxNumBatchedTokens, 262144);
  assert.equal(cfg.blockSize, 1024);
  assert.equal(cfg.maxModelLen, 1048576);
  const metrics = E.computeRooflineMetrics(cfg);
  assert.ok(Number.isFinite(metrics.prefill.ttftMs), 'prefill finite at the cap');
  assert.ok(Number.isFinite(metrics.decode.itlMs), 'decode finite at the cap');
});

test('malformed and empty requests reject honestly and duplicate ids keep input order', () => {
  const pool = { id: 'small', modelId: 'atlas-8b', gpuId: 'h100', gpus: 1, tp: 1, pp: 1, weightPrecision: 'fp16', kvPrecision: 'fp16', maxModelLen: 8192 };
  const requests = [
    null,
    { id: 'empty', inputTokens: 0, outputTokens: 0, arrivalMs: 0 },
    { id: 'dup', inputTokens: 128, outputTokens: 16, complexity: 0, arrivalMs: 0 },
    { id: 'dup', inputTokens: 64, outputTokens: 16, complexity: 0, arrivalMs: 1 }
  ];
  const r = E.routeWorkloadBatch(requests, [pool]);
  assert.equal(r.decisions.length, 4);
  assert.equal(r.decisions[0].reason, 'malformed_request');
  assert.equal(r.decisions[1].reason, 'empty_request');
  assert.deepEqual(r.decisions.slice(2).map((d) => d.inputTokens), [128, 64]);
  assert.ok(!r.decisions.some((d) => Object.prototype.hasOwnProperty.call(d, '_order')), 'internal order key is not exported');
});

test('probe max_tokens is rounded before it is sent to the endpoint', async () => {
  const sse = 'data: ' + JSON.stringify({ choices: [{ delta: { content: 'ok' } }] }) + '\n\n' +
    'data: ' + JSON.stringify({ choices: [], usage: { prompt_tokens: 4, completion_tokens: 1 } }) + '\n\ndata: [DONE]\n\n';
  let sent = null;
  const fetchImpl = async (url, init) => {
    sent = JSON.parse(init.body);
    let used = false;
    return {
      ok: true, status: 200,
      body: { getReader: () => ({ read: async () => used ? { done: true } : (used = true, { done: false, value: sse }) }) }
    };
  };
  const out = await E.probeEndpoint({ baseUrl: 'http://unit.test/v1', model: 'm', maxTokens: 3.9, fetchImpl, now: (() => { let t = 0; return () => (t += 5); })() });
  assert.equal(out.ok, true);
  assert.equal(sent.max_tokens, 4);
  assert.ok(Number.isInteger(sent.max_tokens));
});

test('numeric maxModelLen strings normalize instead of collapsing to sequence length', () => {
  const input = { modelId: 'atlas-8b', gpuId: 'h100', promptTokens: 1, outputTokens: 1, maxModelLen: '8192' };
  const cfg = E.normalizeConfig(input);
  assert.equal(cfg.maxModelLen, 8192);
  const pool = E.resolvePool({ id: 'p', modelId: 'atlas-8b', gpuId: 'h100', gpus: 1, tp: 1, pp: 1, maxModelLen: '8192' });
  assert.equal(pool.cfg.maxModelLen, 8192);
});

test('throughput sweep refuses batches outside the normalized concurrency domain', () => {
  const input = { modelId: 'atlas-8b', gpuId: 'h100', tp: 1, pp: 1, promptTokens: 128, outputTokens: 32, concurrentSeqs: 1 };
  const curve = E.throughputCurve(input, [1, 2048, 2049]);
  assert.equal(curve.points.length, 3);
  assert.equal(curve.points[1].batch, 2048);
  assert.equal(curve.points[2].batch, 2049);
  assert.equal(curve.points[2].verdict, 'invalid');
  assert.equal(curve.points[2].feasible, false);
  assert.equal(curve.points[2].tokensPerSecReplica, 0);
});

test('batch pareto sweep drops batch sizes outside the normalized concurrency domain', () => {
  const input = { modelId: 'atlas-8b', gpuId: 'h100', tp: 1, pp: 1, promptTokens: 128, outputTokens: 32, concurrentSeqs: 1 };
  const curve = SL.batchParetoCurve(input, { batches: [1, 2048, 2049] });
  assert.deepEqual(curve.points.map((p) => p.batch), [1, 2048]);
});

test('strict bookmarks reject non canonical base64url padding bits', () => {
  const scenario = {
    modelId: 'atlas-8b', gpuId: 'h100', tp: 1, pp: 1, weightPrecision: 'fp16', kvPrecision: 'fp16',
    promptTokens: 128, outputTokens: 32, concurrentSeqs: 1, gpuMemoryUtilization: 0.9,
    maxNumSeqs: 256, maxNumBatchedTokens: 8192
  };
  const encoded = SL.encodeBookmark(scenario);
  const body = encoded.slice(SL.BOOKMARK_PREFIX.length);
  const canonicalBytes = Array.from(SL.b64urlDecode(body));
  const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_';
  let mutant = null;
  for (const ch of alphabet) {
    if (ch === body[body.length - 1]) continue;
    const candidate = body.slice(0, -1) + ch;
    const decoded = SL.b64urlDecode(candidate);
    if (decoded && Array.from(decoded).join(',') === canonicalBytes.join(',')) {
      mutant = candidate;
      break;
    }
  }
  assert.ok(mutant, 'test fixture could not construct a non canonical alias');
  assert.equal(SL.decodeBookmark('#' + SL.BOOKMARK_PREFIX + mutant).ok, false);
});

test('negative latency targets cannot invert the router violation ordering', () => {
  const pools = [
    { id: 'fast-cheap', modelId: 'atlas-8b', gpuId: 'h100', gpus: 1, tp: 1, pp: 1, weightPrecision: 'fp16', kvPrecision: 'fp16', costPerGpuHour: 1, maxModelLen: 8192 },
    { id: 'slow-pricey', modelId: 'atlas-8b', gpuId: 'l40s', gpus: 1, tp: 1, pp: 1, weightPrecision: 'fp16', kvPrecision: 'fp16', costPerGpuHour: 10, maxModelLen: 8192 }
  ];
  const request = { id: 'x', inputTokens: 2048, outputTokens: 128, arrivalMs: 0, sloTtftMs: -100, sloItlMs: -100 };
  const result = E.routeWorkloadBatch([request], pools);
  assert.equal(result.decisions[0].status, 'slo_violated');
  assert.equal(result.decisions[0].poolId, 'fast-cheap');
});

test('skip link target is focusable for keyboard users', () => {
  const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
  assert.match(html, /<section class="workbench wrap" id="workbench" tabindex="-1"/);
});
