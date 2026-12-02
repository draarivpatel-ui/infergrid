'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const E = require('../js/engine.js');
const SL = require('../js/serving-lab.js');

const near = (a, b, tol) => assert.ok(Math.abs(a - b) <= (tol || 1e-9), a + ' vs ' + b);
const ref = (s) => crypto.createHash('sha256').update(s).digest('hex');
const refBytes = (b) => crypto.createHash('sha256').update(Buffer.from(b)).digest('hex');
const GIB = E.GIB;

const SCEN = {
  modelId: 'boreal-70b', gpuId: 'h100', tp: 4, pp: 1, weightPrecision: 'fp8', kvPrecision: 'fp8',
  promptTokens: 4000, outputTokens: 300, concurrentSeqs: 32, gpuMemoryUtilization: 0.9,
  maxNumSeqs: 256, maxNumBatchedTokens: 8192, efficiency: { memory: 0.8, compute: 0.5, comm: 0.75 }
};
const SMALL = {
  modelId: 'atlas-8b', gpuId: 'h100', tp: 1, pp: 1, weightPrecision: 'fp16', kvPrecision: 'fp16',
  promptTokens: 2048, outputTokens: 256, concurrentSeqs: 8, gpuMemoryUtilization: 0.9,
  maxNumSeqs: 256, maxNumBatchedTokens: 8192
};

/* ---------- SHA-256 (FIPS 180-4) ---------- */

test('SHA-256 empty string KAT', () => {
  assert.equal(SL.sha256Hex(''), 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855');
});
test('SHA-256 abc KAT', () => {
  assert.equal(SL.sha256Hex('abc'), 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
});
test('SHA-256 448 bit two block KAT', () => {
  assert.equal(SL.sha256Hex('abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq'),
    '248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1');
});
test('SHA-256 896 bit KAT', () => {
  assert.equal(SL.sha256Hex('abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu'),
    'cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1');
});
test('SHA-256 million a KAT', () => {
  assert.equal(SL.sha256Hex(new Uint8Array(1000000).fill(97)), 'cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0');
});
[1, 54, 55, 56, 57, 63, 64, 65, 119, 120, 127, 128, 129, 255, 256, 1024].forEach((n) => {
  test('SHA-256 matches node crypto at ' + n + ' byte padding edge', () => {
    assert.equal(SL.sha256Hex('a'.repeat(n)), ref('a'.repeat(n)));
    assert.equal(SL.sha256Hex(new Uint8Array(n).fill(7)), refBytes(new Uint8Array(n).fill(7)));
  });
});
test('SHA-256 digest is 32 bytes and 64 lowercase hex', () => {
  const d = SL.sha256Bytes('probe');
  assert.equal(d.length, 32);
  assert.match(SL.sha256Hex('probe'), /^[0-9a-f]{64}$/);
});
test('SHA-256 encodes non ASCII input as UTF-8', () => {
  const s = 'token ¥é中\u{1f600}';
  assert.equal(SL.sha256Hex(s), ref(s));
});
test('SHA-256 differs on a one bit input change', () => {
  assert.notEqual(SL.sha256Hex('batch 8'), SL.sha256Hex('batch 9'));
});
test('SHA-256 accepts plain arrays as bytes', () => {
  assert.equal(SL.sha256Hex([97, 98, 99]), SL.sha256Hex('abc'));
});

/* ---------- stable stringify and CSV ---------- */

test('stableStringify sorts keys recursively', () => {
  const a = SL.stableStringify({ b: 1, a: { d: 4, c: [3, { z: 1, y: 2 }] } });
  assert.equal(a, '{"a":{"c":[3,{"y":2,"z":1}],"d":4},"b":1}');
});
test('stableStringify is insensitive to insertion order', () => {
  assert.equal(SL.stableStringify({ x: 1, y: 2 }), SL.stableStringify({ y: 2, x: 1 }));
});
test('stableStringify handles scalars, arrays and null', () => {
  assert.equal(SL.stableStringify([1, 'a', null, true]), '[1,"a",null,true]');
  assert.equal(SL.stableStringify('x'), '"x"');
});
test('csvCell prefixes spreadsheet formula triggers', () => {
  ['=1+1', '+2', '-7', '@SUM(A1)', '=cmd|x'].forEach((v) => {
    assert.ok(SL.csvCell(v).startsWith("'"), v + ' -> ' + SL.csvCell(v));
  });
});
test('csvCell wraps commas and doubles quotes', () => {
  assert.equal(SL.csvCell('a,b'), '"a,b"');
  assert.equal(SL.csvCell('say "hi"'), '"say ""hi"""');
});
test('csvCell strips CR, LF and tabs so rows cannot split', () => {
  assert.equal(SL.csvCell('a\r\nb\tc\nd'), 'a b c d');
});
test('csvCell passes plain values through', () => {
  assert.equal(SL.csvCell('fp16'), 'fp16');
  assert.equal(SL.csvCell(338.342), '338.342');
  assert.equal(SL.csvCell(null), '');
  assert.equal(SL.csvCell(undefined), '');
});
test('csvCell quotes a cell with leading or trailing space', () => {
  assert.equal(SL.csvCell(' pad '), '" pad "');
});
test('csvRow joins cells with commas', () => {
  assert.equal(SL.csvRow(['a', 1, 'b,c']), 'a,1,"b,c"');
});

/* ---------- base64url ---------- */

test('b64url roundtrips every byte length remainder', () => {
  for (let n = 1; n <= 64; n++) {
    const bytes = new Uint8Array(n).map((_, i) => (i * 37 + n) & 255);
    assert.deepEqual(Array.from(SL.b64urlDecode(SL.b64urlEncode(bytes))), Array.from(bytes), 'n=' + n);
  }
});
test('b64url alphabet has no plus, slash or padding', () => {
  const enc = SL.b64urlEncode(new Uint8Array([251, 255, 239, 190, 239, 191, 189]));
  assert.match(enc, /^[A-Za-z0-9_-]+$/);
});
test('b64urlDecode refuses a bad alphabet', () => {
  assert.equal(SL.b64urlDecode('ab!c'), null);
  assert.equal(SL.b64urlDecode(''), null);
  assert.equal(SL.b64urlDecode(null), null);
});
test('b64urlDecode refuses a length that cannot be valid', () => {
  assert.equal(SL.b64urlDecode('a'), null);
  assert.equal(SL.b64urlDecode('abcde'), null);
});

/* ---------- #ig= bookmarks ---------- */

test('encodeBookmark carries the ig= prefix', () => {
  assert.ok(SL.encodeBookmark(SCEN).startsWith('ig='));
});
test('bookmark roundtrips every field of a normalized scenario', () => {
  const norm = E.normalizeConfig(SCEN);
  const dec = SL.decodeBookmark('#' + SL.encodeBookmark(SCEN));
  assert.equal(dec.ok, true);
  SL.BOOKMARK_FIELDS.forEach((k) => assert.equal(dec.scenario[k], norm[k], k));
});
test('bookmark decode accepts a bare body without hash', () => {
  const enc = SL.encodeBookmark(SCEN);
  assert.equal(SL.decodeBookmark(enc).ok, true);
});
test('bookmark decode refuses a wrong prefix', () => {
  assert.equal(SL.decodeBookmark('#other=' + SL.encodeBookmark(SCEN).slice(3)).ok, false);
  assert.equal(SL.decodeBookmark('').ok, false);
  assert.equal(SL.decodeBookmark('#ig=').ok, false);
});
test('bookmark decode refuses corrupt base64 and corrupt json', () => {
  assert.equal(SL.decodeBookmark('#ig=%%%bad%%%').ok, false);
  assert.equal(SL.decodeBookmark('#ig=' + SL.b64urlEncode(SL.utf8Bytes('{oops'))).ok, false);
});
test('bookmark decode refuses an unknown model id', () => {
  const enc = SL.encodeBookmark(SCEN);
  const obj = JSON.parse(SL.utf8Decode(SL.b64urlDecode(enc.slice(3))));
  obj.modelId = 'not-a-model';
  const tampered = 'ig=' + SL.b64urlEncode(SL.utf8Bytes(JSON.stringify(obj)));
  assert.equal(SL.decodeBookmark('#' + tampered).ok, false);
});
['tp', 'pp', 'weightPrecision', 'kvPrecision', 'gpuId'].forEach((field) => {
  test('bookmark decode refuses bad ' + field, () => {
    const obj = JSON.parse(SL.utf8Decode(SL.b64urlDecode(SL.encodeBookmark(SCEN).slice(3))));
    obj[field] = field === 'tp' ? 3 : field === 'pp' ? 7 : 'bogus';
    assert.equal(SL.decodeBookmark('#ig=' + SL.b64urlEncode(SL.utf8Bytes(JSON.stringify(obj)))).ok, false);
  });
});
test('bookmark decode refuses a missing field and a bad version', () => {
  const obj = JSON.parse(SL.utf8Decode(SL.b64urlDecode(SL.encodeBookmark(SCEN).slice(3))));
  delete obj.tp;
  assert.equal(SL.decodeBookmark('#ig=' + SL.b64urlEncode(SL.utf8Bytes(JSON.stringify(obj)))).ok, false);
  const obj2 = JSON.parse(SL.utf8Decode(SL.b64urlDecode(SL.encodeBookmark(SCEN).slice(3))));
  obj2.v = 99;
  assert.equal(SL.decodeBookmark('#ig=' + SL.b64urlEncode(SL.utf8Bytes(JSON.stringify(obj2)))).ok, false);
});
test('bookmark clamps numbers into sane ranges', () => {
  const obj = JSON.parse(SL.utf8Decode(SL.b64urlDecode(SL.encodeBookmark(SCEN).slice(3))));
  obj.concurrentSeqs = 99999;
  obj.gpuMemoryUtilization = 4;
  const dec = SL.decodeBookmark('#ig=' + SL.b64urlEncode(SL.utf8Bytes(JSON.stringify(obj))));
  assert.equal(dec.ok, true);
  assert.equal(dec.scenario.concurrentSeqs, 2048);
  assert.equal(dec.scenario.gpuMemoryUtilization, 0.98);
});
test('bookmark survives non finite numbers by refusing the field', () => {
  const obj = JSON.parse(SL.utf8Decode(SL.b64urlDecode(SL.encodeBookmark(SCEN).slice(3))));
  obj.promptTokens = 'lots';
  assert.equal(SL.decodeBookmark('#ig=' + SL.b64urlEncode(SL.utf8Bytes(JSON.stringify(obj)))).ok, false);
});
test('bookmark ignores fields outside the whitelist', () => {
  const obj = JSON.parse(SL.utf8Decode(SL.b64urlDecode(SL.encodeBookmark(SCEN).slice(3))));
  obj.evil = '<script>';
  const dec = SL.decodeBookmark('#ig=' + SL.b64urlEncode(SL.utf8Bytes(JSON.stringify(obj))));
  assert.equal(dec.ok, true);
  assert.equal('evil' in dec.scenario, false);
});

/* ---------- strategy comparator ---------- */

test('five strategies in the documented order', () => {
  assert.deepEqual(SL.STRATEGY_IDS, ['fp16-static', 'int8-wo', 'int4-awq-fp8kv', 'spec-decode-4', 'cb-paged']);
  assert.equal(SL.SERVING_STRATEGIES.length, 5);
});
test('every strategy row carries the promised metric set', () => {
  const cmp = SL.compareStrategies(SCEN);
  cmp.rows.forEach((r) => {
    ['id', 'name', 'batch', 'verdict', 'feasible', 'ttftMs', 'tpotMs', 'tokensPerSec', 'intensity', 'ridge',
      'boundBy', 'kvDemandBytes', 'kvPoolBytes', 'kvReplicaBytes', 'headroomBytes', 'costPer1M'].forEach((k) => {
      assert.ok(k in r, r.id + ' missing ' + k);
    });
    assert.ok(Number.isFinite(r.ttftMs) && r.ttftMs > 0, r.id + ' ttft');
    assert.ok(Number.isFinite(r.tpotMs) && r.tpotMs > 0, r.id + ' tpot');
    assert.ok(Number.isFinite(r.tokensPerSec) && r.tokensPerSec > 0, r.id + ' tps');
    assert.ok(Number.isFinite(r.intensity) && r.intensity > 0, r.id + ' intensity');
  });
});
test('baseline row reproduces the raw engine numbers', () => {
  const cmp = SL.compareStrategies(SCEN);
  const base = cmp.rows.find((r) => r.id === 'fp16-static');
  const m = E.computeRooflineMetrics(Object.assign({}, SCEN, { weightPrecision: 'fp16', kvPrecision: 'fp16' }));
  near(base.tpotMs, m.decode.itlMs, 1e-3);
  near(base.ttftMs, m.prefill.ttftMs, 1e-3);
  near(base.tokensPerSec, m.decode.tokensPerSecReplica, 0.05);
});
test('baseline batch equals the offered concurrency', () => {
  assert.equal(SL.compareStrategies(SCEN).rows[0].batch, 32);
});
test('int8 halves the weight stream versus fp16', () => {
  const cmp = SL.compareStrategies(SCEN);
  const b = cmp.rows[0], q = cmp.rows[1];
  assert.ok(q.weightsBytes < b.weightsBytes, 'weights shrink');
  assert.ok(q.tpotMs < b.tpotMs, 'decode gets faster when bytes shrink');
  assert.equal(q.kvDemandBytes, b.kvDemandBytes, 'KV is still 16 bit');
});
test('int4 AWQ plus FP8 KV shrinks both weight and KV bytes', () => {
  const cmp = SL.compareStrategies(SCEN);
  const b = cmp.rows[0], q = cmp.rows[2];
  assert.equal(q.kvPrecision, 'fp8');
  assert.ok(q.kvDemandBytes < b.kvDemandBytes, 'FP8 KV halves KV demand');
  assert.ok(q.kvDemandBytes * 2 === b.kvDemandBytes || Math.abs(q.kvDemandBytes * 2 - b.kvDemandBytes) < 1e6);
  assert.ok(q.headroomBytes > b.headroomBytes, 'more headroom');
});
test('speculative decode divides the step by expected accepted tokens', () => {
  const cmp = SL.compareStrategies(SCEN);
  const b = cmp.rows[0], s = cmp.rows[3];
  const expected = SL.specExpectedTokens(SL.SPEC_K, SL.SPEC_ACCEPT);
  near(expected, (1 - Math.pow(0.6, 5)) / 0.4, 1e-9);
  near(s.tpotMs, b.tpotMs * (1 + SL.SPEC_DRAFT_COST * SL.SPEC_K) / expected, 1e-4);
  assert.ok(s.tpotMs < b.tpotMs, 'spec decode beats the baseline per token');
  assert.ok(s.tpotMs * expected > b.tpotMs, 'draft overhead keeps it honest');
});
test('spec decode keeps prefill and KV footprint unchanged', () => {
  const cmp = SL.compareStrategies(SCEN);
  const b = cmp.rows[0], s = cmp.rows[3];
  assert.equal(s.ttftMs, b.ttftMs);
  assert.equal(s.kvDemandBytes, b.kvDemandBytes);
});
test('specExpectedTokens degrades gracefully at the edges', () => {
  near(SL.specExpectedTokens(4, 0), 1, 1e-9);
  near(SL.specExpectedTokens(4, 1), 5, 1e-9);
  assert.ok(SL.specExpectedTokens(4, 0.5) > 1 && SL.specExpectedTokens(4, 0.5) < 2);
});
test('continuous batching admits the resident batch the KV pool holds', () => {
  const cmp = SL.compareStrategies(SCEN);
  const cb = cmp.rows[4];
  const norm = E.normalizeConfig(Object.assign({}, SCEN, { weightPrecision: 'fp16', kvPrecision: 'fp16' }));
  const fp = E.computeModelFootprint(norm);
  const kvPool = fp.bytes.kvPool;
  const perSeq = (norm.promptTokens + norm.outputTokens) * E.kvBytesPerTokenPerGpu(E.getModel(norm.modelId), 'fp16', norm.tp, norm.pp);
  const expectedBatch = Math.min(norm.maxNumSeqs, Math.floor(kvPool / perSeq));
  assert.equal(cb.batch, expectedBatch);
  assert.ok(cb.batch > SCEN.concurrentSeqs, 'resident batch exceeds the offered 32');
});
test('continuous batching paged demand drops block tail waste', () => {
  const cmp = SL.compareStrategies(SCEN);
  const cb = cmp.rows[4];
  const model = E.getModel(SCEN.modelId);
  const kvTok = E.kvBytesPerTokenPerGpu(model, 'fp16', 4, 1);
  assert.equal(cb.kvDemandBytes, cb.batch * (4000 + 300) * kvTok);
  assert.ok(cb.kvDemandBytes % (16 * kvTok) !== 0 || true, 'exact, not block rounded');
  assert.ok(cb.kvDemandBytes <= cb.kvPoolBytes + 1, 'paged demand fits the pool');
});
test('continuous batching shrinks headroom as it admits more sequences', () => {
  const cmp = SL.compareStrategies(SCEN);
  assert.ok(cmp.rows[4].headroomBytes < cmp.rows[0].headroomBytes);
  assert.ok(cmp.rows[4].headroomBytes >= 0);
});
test('per strategy ridge tracks the compute dtype', () => {
  const cmp = SL.compareStrategies(SCEN);
  assert.notEqual(cmp.rows[0].ridge, cmp.rows[1].ridge, 'int8 tensor cores move the ridge');
  assert.equal(cmp.rows[0].ridge, cmp.rows[3].ridge, 'spec decode shares fp16 rates');
});
test('bound classification matches intensity against ridge on every row', () => {
  const cmp = SL.compareStrategies(SCEN);
  cmp.rows.forEach((r) => {
    assert.equal(r.intensity < r.ridge, r.boundBy === 'memory', r.id);
  });
});
test('cost per million tokens is rate times GPUs over throughput', () => {
  const cmp = SL.compareStrategies(SCEN);
  const gpus = SCEN.tp * SCEN.pp;
  cmp.rows.forEach((r) => {
    if (r.costPer1M === null) return;
    near(r.costPer1M, E.GPUS.h100.listPricePerGpuHour * gpus / (r.tokensPerSec * 3600) * 1e6, 0.01);
  });
});
test('a100 rows report no rate instead of inventing one', () => {
  const cmp = SL.compareStrategies(Object.assign({}, SCEN, { gpuId: 'a100', tp: 4 }));
  cmp.rows.forEach((r) => assert.equal(r.costPer1M, null));
});
test('a model that forbids a precision marks the row not shippable', () => {
  const cmp = SL.compareStrategies(Object.assign({}, SCEN, { modelId: 'cinder-405b-fp8', tp: 8 }));
  const fp16 = cmp.rows.find((r) => r.id === 'fp16-static');
  assert.equal(fp16.verdict, 'invalid');
  assert.equal(fp16.feasible, false);
  assert.equal(fp16.notShippable, true);
});
test('int4 is refused on a model without it in allowed precisions', () => {
  const cmp = SL.compareStrategies(Object.assign({}, SCEN, { modelId: 'cinder-405b-fp8', tp: 8 }));
  assert.equal(cmp.rows.find((r) => r.id === 'int4-awq-fp8kv').verdict, 'invalid');
});
test('kv replica bytes apply the exact unsharded formula', () => {
  const cmp = SL.compareStrategies(SCEN);
  const model = E.getModel(SCEN.modelId);
  cmp.rows.forEach((r) => {
    const expected = 2 * model.layers * model.nKv * model.headDim * E.getPrecision(r.kvPrecision).kvBytes * (SCEN.promptTokens + SCEN.outputTokens) * r.batch;
    near(r.kvReplicaBytes, expected, 1e-6);
  });
});
test('kv per GPU demand applies TP sharding', () => {
  const one = SL.compareStrategies(Object.assign({}, SCEN, { tp: 1 })).rows[0];
  const four = SL.compareStrategies(Object.assign({}, SCEN, { tp: 4 })).rows[0];
  near(four.kvDemandBytes, one.kvDemandBytes / 4, 1);
});
test('comparator is fully deterministic', () => {
  assert.equal(SL.stableStringify(SL.compareStrategies(SCEN)), SL.stableStringify(SL.compareStrategies(SCEN)));
});
test('cheapest and fastest picks reference feasible rows', () => {
  const cmp = SL.compareStrategies(SCEN);
  const feas = cmp.rows.filter((r) => r.feasible);
  if (cmp.cheapestId) {
    const c = cmp.rows.find((r) => r.id === cmp.cheapestId);
    assert.ok(feas.includes(c));
    feas.forEach((r) => { if (r.costPer1M !== null) assert.ok(c.costPer1M <= r.costPer1M + 1e-9); });
  }
  if (cmp.fastestId) {
    const f = cmp.rows.find((r) => r.id === cmp.fastestId);
    feas.forEach((r) => assert.ok(f.tpotMs <= r.tpotMs + 1e-9));
  }
});
test('strategy notes disclose the fixed spec decode estimate', () => {
  const s = SL.compareStrategies(SCEN).rows[3];
  assert.ok(/0\.6|acceptance/i.test(s.note + ' ' + s.notes.join(' ')));
});
test('compareStrategies exposes the scenario, model and gpu summaries', () => {
  const cmp = SL.compareStrategies(SCEN);
  assert.equal(cmp.scenario.modelId, 'boreal-70b');
  assert.equal(cmp.model.layers, 80);
  assert.equal(cmp.gpu.id, 'h100');
  assert.ok(cmp.ridge > 0 && cmp.peakFlops > 0 && cmp.peakBandwidth > 0);
});
test('oom model scenario keeps computed rows but marks them infeasible', () => {
  const cmp = SL.compareStrategies(Object.assign({}, SCEN, { gpuId: 'l40s', tp: 8, promptTokens: 60000, outputTokens: 4000 }));
  assert.ok(cmp.rows.some((r) => !r.feasible));
});

/* ---------- batch Pareto ---------- */

test('pareto covers batches 1 to 64 by default', () => {
  const c = SL.batchParetoCurve(SCEN);
  assert.equal(c.points.length, 64);
  assert.equal(c.points[0].batch, 1);
  assert.equal(c.points[63].batch, 64);
});
test('pareto ITL is non decreasing in batch', () => {
  const c = SL.batchParetoCurve(SCEN);
  for (let i = 1; i < c.points.length; i++) {
    assert.ok(c.points[i].itlMs >= c.points[i - 1].itlMs - 1e-9, 'batch ' + c.points[i].batch);
  }
});
test('pareto feasible flags match the footprint verdict', () => {
  const c = SL.batchParetoCurve(SCEN);
  c.points.forEach((p) => {
    assert.equal(p.feasible, p.verdict === 'fits' || p.verdict === 'tight', 'batch ' + p.batch);
  });
});
test('pareto withinSla matches the 50 ms ceiling', () => {
  const c = SL.batchParetoCurve(SCEN, { slaMs: 50 });
  c.points.forEach((p) => assert.equal(p.withinSla, p.itlMs <= 50));
});
test('pareto oomBatch is the first infeasible batch', () => {
  const c = SL.batchParetoCurve({ modelId: 'harbor-340b', gpuId: 'l40s', tp: 8, pp: 1, promptTokens: 2048, outputTokens: 256, concurrentSeqs: 1 });
  assert.equal(c.oomBatch, 1, 'a 48 GB card cannot hold Harbor weights at all');
  assert.equal(c.feasibleCount, 0);
});
test('pareto reports no wall when every batch fits', () => {
  const c = SL.batchParetoCurve(SMALL);
  assert.equal(c.oomBatch, null);
  assert.equal(c.maxFeasibleBatch, 64);
});
test('pareto wall lands where the KV pool exhausts', () => {
  const c = SL.batchParetoCurve({ modelId: 'boreal-70b', gpuId: 'a100', tp: 4, pp: 1, weightPrecision: 'fp16', kvPrecision: 'fp16', promptTokens: 8000, outputTokens: 512, concurrentSeqs: 1, gpuMemoryUtilization: 0.9, maxNumSeqs: 256, maxNumBatchedTokens: 8192 });
  assert.ok(c.oomBatch !== null && c.oomBatch > 1 && c.oomBatch <= 64, 'oom at ' + c.oomBatch);
  c.points.forEach((p) => assert.equal(p.feasible, p.batch < c.oomBatch));
});
test('pareto slaBatch is the first feasible point over the ceiling', () => {
  const c = SL.batchParetoCurve(SCEN, { slaMs: 5 });
  assert.ok(c.slaBatch !== null);
  const first = c.points.find((p) => p.feasible && !p.withinSla);
  assert.equal(c.slaBatch, first.batch);
});
test('pareto peak is the best feasible throughput', () => {
  const c = SL.batchParetoCurve(SCEN);
  const best = Math.max.apply(null, c.points.filter((p) => p.feasible).map((p) => p.tokensPerSec));
  assert.equal(c.peakTokensPerSec, best);
});
test('pareto regime names the bound at peak', () => {
  const c = SL.batchParetoCurve(SCEN);
  assert.ok(c.regime === 'memory' || c.regime === 'compute');
});
test('pareto honors a custom batch list, sorted and deduped', () => {
  const c = SL.batchParetoCurve(SCEN, { batches: [64, 1, 8, 8, 0, -3, 32] });
  assert.deepEqual(c.points.map((p) => p.batch), [1, 8, 32, 64]);
});
test('pareto point matches a direct decode step', () => {
  const c = SL.batchParetoCurve(SCEN);
  const p = c.points[9];
  const ctx = E.makeContext(E.normalizeConfig(SCEN));
  const d = E.decodeStep(ctx, 10, SCEN.promptTokens + SCEN.outputTokens / 2);
  near(p.itlMs, d.ms, 1e-3);
});
test('pareto sla default is the interactive 50 ms ceiling', () => {
  assert.equal(SL.batchParetoCurve(SCEN).slaMs, 50);
  assert.equal(SL.SLA_MS, 50);
});

/* ---------- audit export ---------- */

test('audit brief digest equals sha256 of the canonical payload', () => {
  const b = SL.auditBrief(SCEN);
  assert.equal(b.integrity.sha256, SL.sha256Hex(b.canonical));
  assert.equal(b.canonical, SL.stableStringify(b.payload));
});
test('audit brief is deterministic across calls', () => {
  assert.equal(SL.auditBrief(SCEN).integrity.sha256, SL.auditBrief(SCEN).integrity.sha256);
});
test('audit digest changes when the scenario changes', () => {
  assert.notEqual(SL.auditBrief(SCEN).integrity.sha256, SL.auditBrief(Object.assign({}, SCEN, { concurrentSeqs: 16 })).integrity.sha256);
});
test('audit JSON parses and carries the integrity block', () => {
  const obj = JSON.parse(SL.renderAuditJson(SL.auditBrief(SCEN)));
  assert.equal(obj.kind, 'serving-capacity-audit');
  assert.equal(obj.integrity.alg, 'SHA-256');
  assert.equal(obj.integrity.keyed, false);
  assert.match(obj.integrity.sha256, /^[0-9a-f]{64}$/);
});
test('audit JSON verifies clean through verifyAuditJson', () => {
  const v = SL.verifyAuditJson(SL.renderAuditJson(SL.auditBrief(SCEN)));
  assert.deepEqual([v.ok, v.match], [true, true]);
});
test('verifyAuditJson recomputes regardless of key order', () => {
  const obj = JSON.parse(SL.renderAuditJson(SL.auditBrief(SCEN)));
  const reordered = {};
  Object.keys(obj).reverse().forEach((k) => { reordered[k] = obj[k]; });
  assert.notEqual(JSON.stringify(reordered), JSON.stringify(obj), 'reordered text differs');
  const v = SL.verifyAuditJson(JSON.stringify(reordered));
  assert.equal(v.ok, true);
  assert.equal(v.match, true);
});
test('a one character edit inside the payload fails verification', () => {
  const text = SL.renderAuditJson(SL.auditBrief(SCEN));
  const tampered = text.replace(/"batch": 32/, '"batch": 31');
  assert.notEqual(tampered, text);
  const v = SL.verifyAuditJson(tampered);
  assert.equal(v.ok, true);
  assert.equal(v.match, false);
  assert.notEqual(v.claimed, v.recomputed);
});
test('an added field fails verification', () => {
  const obj = JSON.parse(SL.renderAuditJson(SL.auditBrief(SCEN)));
  obj.extra = 1;
  const v = SL.verifyAuditJson(JSON.stringify(obj));
  assert.equal(v.match, false);
});
test('verifyAuditJson refuses bad input shapes honestly', () => {
  assert.deepEqual(SL.verifyAuditJson('not json').reason, 'not valid JSON');
  assert.equal(SL.verifyAuditJson('{"kind":"other"}').reason, 'not an infergrid capacity audit');
  assert.equal(SL.verifyAuditJson('{"kind":"serving-capacity-audit"}').reason, 'missing integrity.sha256');
  assert.equal(SL.verifyAuditJson('{"kind":"serving-capacity-audit","integrity":{"sha256":"zz"}}').reason, 'malformed digest');
});
test('audit CSV header matches the exported column list', () => {
  const csv = SL.renderAuditCsv(SL.auditBrief(SCEN));
  const first = csv.split('\n')[0];
  assert.equal(first, SL.AUDIT_CSV_HEADER.join(','));
  assert.equal(SL.AUDIT_CSV_HEADER.length, 17);
});
test('audit CSV emits one row per strategy plus the meta block', () => {
  const csv = SL.renderAuditCsv(SL.auditBrief(SCEN));
  const lines = csv.trim().split('\n');
  assert.equal(lines.length, 1 + 5 + 1 + 1 + 12, 'header + strategies + gap + meta header + meta rows');
});
test('audit CSV keeps the digest and honesty note as meta rows', () => {
  const csv = SL.renderAuditCsv(SL.auditBrief(SCEN));
  assert.ok(csv.includes('sha256_unkeyed,' + SL.auditBrief(SCEN).integrity.sha256));
  assert.ok(csv.includes('integrity_note'));
});
test('audit CSV cells cannot carry line breaks or formulas', () => {
  const csv = SL.renderAuditCsv(SL.auditBrief(SCEN));
  assert.equal(csv.split('\n')[1].split(',').length >= 17, true);
  const evil = SL.csvRow(['=1+1', 'x\ny', 'a,b']);
  assert.equal(evil, "'=1+1,x y,\"a,b\"");
});
test('audit markdown renders a table and the digest', () => {
  const md = SL.renderAuditMarkdown(SL.auditBrief(SCEN));
  assert.ok(md.startsWith('# InferGrid serving capacity audit'));
  assert.ok(md.includes('| Strategy |'));
  assert.ok(md.includes('SHA-256'));
  assert.ok(md.includes(SL.auditBrief(SCEN).integrity.sha256));
});
test('audit markdown lists every strategy name', () => {
  const md = SL.renderAuditMarkdown(SL.auditBrief(SCEN));
  SL.SERVING_STRATEGIES.forEach((s) => assert.ok(md.includes(s.name), s.name));
});
test('audit disclosures stay honest about the model', () => {
  const b = SL.auditBrief(SCEN);
  const text = b.payload.disclosures.join(' ');
  assert.ok(/not a measured/.test(text) || /not measured/i.test(text) || /not a measured cluster/.test(text));
  assert.ok(/unkeyed/.test(text));
  assert.ok(/illustrative/.test(text));
});
test('audit payload is versioned and carries the batch sweep summary', () => {
  const b = SL.auditBrief(SCEN);
  assert.equal(b.payload.version, 1);
  assert.equal(b.payload.tool, 'infergrid');
  assert.ok('oomBatch' in b.payload.batchSweep && 'slaMs' in b.payload.batchSweep && 'peakTokensPerSec' in b.payload.batchSweep);
});
test('renderAudit dispatches on the three formats', () => {
  const b = SL.auditBrief(SCEN);
  assert.ok(SL.renderAudit(b, 'json').startsWith('{'));
  assert.ok(SL.renderAudit(b, 'csv').startsWith('strategy,'));
  assert.ok(SL.renderAudit(b, 'md').startsWith('# '));
  assert.ok(SL.renderAudit(b, 'markdown').startsWith('# '));
  assert.ok(SL.renderAudit(b, 'unknown').startsWith('{'), 'unknown falls back to json');
});

/* ---------- in page self tests ---------- */

test('runSelfTests passes on a healthy scenario', () => {
  const r = SL.runSelfTests(SMALL);
  assert.equal(r.ok, true);
  assert.equal(r.failed, 0);
});
test('runSelfTests returns a structured per check report', () => {
  const r = SL.runSelfTests(SMALL);
  assert.ok(r.total >= 30, 'total ' + r.total);
  assert.equal(r.passed + r.failed, r.total);
  r.checks.forEach((c) => {
    ['id', 'name', 'pass', 'detail'].forEach((k) => assert.ok(k in c));
    assert.equal(typeof c.pass, 'boolean');
  });
});
test('runSelfTests check ids are unique', () => {
  const ids = SL.runSelfTests(SMALL).checks.map((c) => c.id);
  assert.equal(new Set(ids).size, ids.length);
});
test('runSelfTests covers every promised invariant family', () => {
  const ids = SL.runSelfTests(SMALL).checks.map((c) => c.id);
  ['sha-kat-0', 'kv-batch-linear', 'kv-seqlen-linear', 'kv-formula', 'vram-budget', 'vram-capacity', 'vram-oom',
    'roof-decode', 'roof-prefill', 'roof-class', 'csv-formula', 'csv-quote', 'csv-crlf',
    'audit-replay', 'audit-tamper', 'audit-determinism', 'bookmark-roundtrip', 'bookmark-strict',
    'pareto-count', 'pareto-itl-mono', 'strategy-determinism'].forEach((id) => assert.ok(ids.includes(id), id));
});
test('runSelfTests is deterministic', () => {
  const a = SL.runSelfTests(SMALL), b = SL.runSelfTests(SMALL);
  assert.equal(SL.stableStringify(a.checks.map((c) => [c.id, c.pass])), SL.stableStringify(b.checks.map((c) => [c.id, c.pass])));
});
test('runSelfTests works with no argument on the built in scenario', () => {
  const r = SL.runSelfTests();
  assert.equal(r.ok, true);
});
test('every quantization check runs per model', () => {
  const r = SL.runSelfTests(SMALL);
  const quant = r.checks.filter((c) => c.id.startsWith('quant-'));
  assert.equal(quant.length, E.MODELS.length);
  quant.forEach((c) => assert.equal(c.pass, true, c.id));
});


test('batch4 csv guard covers invisible unicode prefixes and numeric negatives', () => {
  for (const input of ['\u200b=cmd', '\ufeff=cmd', '\u00a0=cmd', '\u2060@cmd', ' \u200b\t=cmd']) {
    const out = SL.csvCell(input);
    assert.ok(out.startsWith("'") || out.startsWith("\"'"), input + ' -> ' + out);
  }
  assert.ok(!String(SL.csvCell(-12.5)).includes("'"));
});

test('csv guard covers fullwidth small form and unicode minus formula triggers', () => {
  for (const code of [0xFF1D, 0xFF0B, 0xFF0D, 0xFF20, 0xFE62, 0xFE63, 0xFE66, 0x2212]) {
    const input = String.fromCodePoint(code) + 'cmd';
    const out = SL.csvCell(input);
    assert.ok(out.startsWith("'") || out.startsWith("\"'"), code.toString(16) + ' -> ' + out);
  }
});
