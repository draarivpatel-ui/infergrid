/*
 * InferGrid serving lab. Replays five deterministic serving configurations
 * through the same footprint and roofline engine, draws the batch size
 * throughput versus latency tradeoff, and emits integrity digested capacity
 * audit exports plus strict URL hash bookmarks. The SHA-256 below is a from
 * scratch FIPS 180-4 implementation so the page keeps its zero dependency
 * offline rule. It is an unkeyed digest for tamper evidence only, never a
 * signature or a keyed authentication code.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./engine.js'));
  else root.InferGridServingLab = factory(root.InferGridEngine);
}(typeof self !== 'undefined' ? self : this, function (E) {
  'use strict';

  const GIB = E.GIB;
  const SLA_MS = 50;             // interactive inter token latency ceiling on the Pareto chart
  const SPEC_ACCEPT = 0.6;       // fixed per draft token acceptance estimate, labelled on the page
  const SPEC_DRAFT_COST = 0.06;  // drafter forward cost per draft token, fraction of a target step
  const SPEC_K = 4;              // draft tokens proposed per step
  const PARETO_BATCH_MAX = 64;
  const BOOKMARK_PREFIX = 'ig=';
  const AUDIT_KIND = 'serving-capacity-audit';
  const AUDIT_VERSION = 1;

  /* ---------- FIPS 180-4 SHA-256 ---------- */

  const SHA256_K = Object.freeze([
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
  ]);
  const SHA256_H0 = Object.freeze([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);

  function rotr(x, n) { return ((x >>> n) | (x << (32 - n))) >>> 0; }

  /* Digest a Uint8Array (or plain byte array) into a 32 byte Uint8Array.
   * Pads per FIPS 180-4 section 5.1.1 with a 64 bit big endian bit length. */
  function sha256Bytes(input) {
    const bytes = input instanceof Uint8Array ? input : Uint8Array.from(input);
    const len = bytes.length;
    const bitLen = len * 8;
    const paddedLen = len + 1 + ((56 - ((len + 1) % 64) + 64) % 64) + 8;
    const buf = new Uint8Array(paddedLen);
    buf.set(bytes);
    buf[len] = 0x80;
    const dv = new DataView(buf.buffer);
    dv.setUint32(paddedLen - 8, Math.floor(bitLen / 4294967296));
    dv.setUint32(paddedLen - 4, bitLen >>> 0);
    const h = Uint32Array.from(SHA256_H0);
    const w = new Uint32Array(64);
    for (let off = 0; off < paddedLen; off += 64) {
      for (let t = 0; t < 16; t++) w[t] = dv.getUint32(off + t * 4);
      for (let t = 16; t < 64; t++) {
        const s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >>> 3);
        const s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >>> 10);
        w[t] = (w[t - 16] + s0 + w[t - 7] + s1) >>> 0;
      }
      let a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
      for (let t = 0; t < 64; t++) {
        const s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const ch = (e & f) ^ (~e & g);
        const t1 = (hh + s1 + ch + SHA256_K[t] + w[t]) >>> 0;
        const s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const maj = (a & b) ^ (a & c) ^ (b & c);
        const t2 = (s0 + maj) >>> 0;
        hh = g; g = f; f = e; e = (d + t1) >>> 0;
        d = c; c = b; b = a; a = (t1 + t2) >>> 0;
      }
      h[0] = (h[0] + a) >>> 0; h[1] = (h[1] + b) >>> 0; h[2] = (h[2] + c) >>> 0; h[3] = (h[3] + d) >>> 0;
      h[4] = (h[4] + e) >>> 0; h[5] = (h[5] + f) >>> 0; h[6] = (h[6] + g) >>> 0; h[7] = (h[7] + hh) >>> 0;
    }
    const out = new Uint8Array(32);
    const odv = new DataView(out.buffer);
    for (let i = 0; i < 8; i++) odv.setUint32(i * 4, h[i]);
    return out;
  }

  function utf8Bytes(str) {
    if (typeof TextEncoder === 'function') return new TextEncoder().encode(String(str));
    const s = unescape(encodeURIComponent(String(str)));
    const out = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
    return out;
  }

  function utf8Decode(bytes) {
    if (typeof TextDecoder === 'function') return new TextDecoder('utf-8').decode(bytes);
    let s = '';
    for (let i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
    return decodeURIComponent(escape(s));
  }

  function hexOf(bytes) {
    let out = '';
    for (let i = 0; i < bytes.length; i++) out += (bytes[i] >>> 4).toString(16) + (bytes[i] & 15).toString(16);
    return out;
  }

  function sha256Hex(input) {
    return hexOf(sha256Bytes(typeof input === 'string' ? utf8Bytes(input) : input));
  }

  /* ---------- deterministic JSON and CSV ---------- */

  /* Stable key order so a digest can be recomputed from a parsed object. */
  function stableStringify(v) {
    if (v === null || typeof v !== 'object') return JSON.stringify(v);
    if (Array.isArray(v)) return '[' + v.map(stableStringify).join(',') + ']';
    return '{' + Object.keys(v).sort().map(function (k) { return JSON.stringify(k) + ':' + stableStringify(v[k]); }).join(',') + '}';
  }

  /* CSV injection safe cell: strips line breaks and tabs, prefixes a single
   * quote on spreadsheet formula triggers, doubles and wraps quotes. */
  function csvCell(v) {
    const numeric = typeof v === 'number' && Number.isFinite(v);
    let s = v === null || v === undefined ? '' : String(v);
    const formula = /^[\s\p{Cf}\p{Cc}]*[=+\-@\t\r\uFF1D\uFF0B\uFF0D\uFF20\uFE62\uFE63\uFE66\u2212]/u.test(s);
    s = s.replace(/[\r\n]+/g, ' ').replace(/\t/g, ' ');
    if (!numeric && formula) s = "'" + s;
    if (/[",]/.test(s) || s !== s.trim()) s = '"' + s.replace(/"/g, '""') + '"';
    return s;
  }
  function csvRow(cells) { return cells.map(csvCell).join(','); }

  /* ---------- base64url and strict #ig= bookmarks ---------- */

  const B64_ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_';
  function b64urlEncode(bytes) {
    let out = '';
    for (let i = 0; i < bytes.length; i += 3) {
      const b0 = bytes[i];
      const b1 = i + 1 < bytes.length ? bytes[i + 1] : 0;
      const b2 = i + 2 < bytes.length ? bytes[i + 2] : 0;
      out += B64_ALPHABET[b0 >> 2] + B64_ALPHABET[((b0 & 3) << 4) | (b1 >> 4)];
      if (i + 1 < bytes.length) out += B64_ALPHABET[((b1 & 15) << 2) | (b2 >> 6)];
      if (i + 2 < bytes.length) out += B64_ALPHABET[b2 & 63];
    }
    return out;
  }
  function b64urlDecode(str) {
    if (typeof str !== 'string' || !/^[A-Za-z0-9_-]+$/.test(str) || str.length % 4 === 1) return null;
    const idx = {};
    for (let i = 0; i < 64; i++) idx[B64_ALPHABET[i]] = i;
    const bytes = [];
    let acc = 0, bits = 0;
    for (let i = 0; i < str.length; i++) {
      acc = (acc << 6) | idx[str[i]];
      bits += 6;
      if (bits >= 8) { bits -= 8; bytes.push((acc >> bits) & 255); }
    }
    return Uint8Array.from(bytes);
  }

  const BOOKMARK_NUMERIC = Object.freeze({
    promptTokens: [1, 1048576], outputTokens: [1, 1048576], concurrentSeqs: [1, 2048],
    maxNumSeqs: [1, 2048], maxNumBatchedTokens: [256, 262144]
  });
  const BOOKMARK_FIELDS = Object.freeze(['modelId', 'gpuId', 'tp', 'pp', 'weightPrecision', 'kvPrecision',
    'promptTokens', 'outputTokens', 'concurrentSeqs', 'gpuMemoryUtilization', 'maxNumSeqs', 'maxNumBatchedTokens']);

  function encodeBookmark(scenario) {
    const norm = E.normalizeConfig(scenario);
    const obj = { v: 1 };
    BOOKMARK_FIELDS.forEach(function (k) { obj[k] = norm[k]; });
    return BOOKMARK_PREFIX + b64urlEncode(utf8Bytes(JSON.stringify(obj)));
  }

  /* Strict decode: every whitelisted field must be present and inside its
   * domain, otherwise the whole bookmark is refused. Never throws. */
  function decodeBookmark(hash) {
    const raw = String(hash === null || hash === undefined ? '' : hash).replace(/^#/, '');
    if (raw.indexOf(BOOKMARK_PREFIX) !== 0) return { ok: false, reason: 'missing ' + BOOKMARK_PREFIX + ' prefix' };
    const body = raw.slice(BOOKMARK_PREFIX.length);
    const bytes = b64urlDecode(body);
    if (!bytes || b64urlEncode(bytes) !== body) return { ok: false, reason: 'bad base64url body' };
    let obj;
    try { obj = JSON.parse(utf8Decode(bytes)); } catch (err) { return { ok: false, reason: 'bad json' }; }
    if (!obj || typeof obj !== 'object' || obj.v !== 1) return { ok: false, reason: 'unsupported version' };
    for (let i = 0; i < BOOKMARK_FIELDS.length; i++) {
      if (obj[BOOKMARK_FIELDS[i]] === undefined || obj[BOOKMARK_FIELDS[i]] === null) return { ok: false, reason: 'missing field ' + BOOKMARK_FIELDS[i] };
    }
    const scenario = {};
    try {
      if (E.MODEL_IDS.indexOf(obj.modelId) === -1) return { ok: false, reason: 'unknown model' };
      scenario.modelId = obj.modelId;
      if (E.GPU_IDS.indexOf(obj.gpuId) === -1) return { ok: false, reason: 'unknown gpu' };
      scenario.gpuId = obj.gpuId;
      if (E.TP_CHOICES.indexOf(obj.tp) === -1) return { ok: false, reason: 'bad tp' };
      scenario.tp = obj.tp;
      if (E.PP_CHOICES.indexOf(obj.pp) === -1) return { ok: false, reason: 'bad pp' };
      scenario.pp = obj.pp;
      if (E.PRECISION_IDS.indexOf(obj.weightPrecision) === -1) return { ok: false, reason: 'bad weight precision' };
      scenario.weightPrecision = obj.weightPrecision;
      if (E.PRECISION_IDS.indexOf(obj.kvPrecision) === -1) return { ok: false, reason: 'bad kv precision' };
      scenario.kvPrecision = obj.kvPrecision;
      Object.keys(BOOKMARK_NUMERIC).forEach(function (k) {
        const range = BOOKMARK_NUMERIC[k];
        const n = Number(obj[k]);
        if (!Number.isFinite(n)) throw new Error('bad ' + k);
        scenario[k] = Math.round(E.clamp(n, range[0], range[1]));
      });
      const u = Number(obj.gpuMemoryUtilization);
      if (!Number.isFinite(u)) return { ok: false, reason: 'bad utilization' };
      scenario.gpuMemoryUtilization = E.round(E.clamp(u, 0.3, 0.98), 4);
    } catch (err) {
      return { ok: false, reason: err && err.message ? err.message : 'bad field' };
    }
    return { ok: true, scenario: scenario };
  }

  /* ---------- serving strategies ---------- */

  /* Five deterministic serving configurations. Every row is a real engine
   * recomputation on the current scenario; spec decode and paged batching add
   * their documented fixed assumptions on top. */
  const SERVING_STRATEGIES = Object.freeze([
    {
      id: 'fp16-static', name: 'FP16 baseline, static batching', short: 'FP16',
      weightPrecision: 'fp16', kvPrecision: 'fp16', kind: 'static',
      note: 'Weights and KV at 16 bit, block rounded KV demand, the configured concurrency.'
    },
    {
      id: 'int8-wo', name: 'INT8 weight-only', short: 'INT8 W',
      weightPrecision: 'int8', kvPrecision: 'fp16', kind: 'quant',
      note: 'Halves the weight stream per decode step; KV cache stays at 16 bit.'
    },
    {
      id: 'int4-awq-fp8kv', name: 'INT4 AWQ + FP8 KV', short: 'INT4+FP8KV',
      weightPrecision: 'int4', kvPrecision: 'fp8', kind: 'quant',
      note: 'Group quantized weights with the scale and zero overhead priced in, plus 8 bit KV.'
    },
    {
      id: 'spec-decode-4', name: 'Speculative decoding, 4 drafts', short: 'Spec x4',
      weightPrecision: 'fp16', kvPrecision: 'fp16', kind: 'speculative',
      note: 'Fixed estimate: acceptance ' + SPEC_ACCEPT + ' per draft, ' + SPEC_K + ' drafts, drafter cost ' + SPEC_DRAFT_COST + ' of a target step each. Not a measured acceptance curve.'
    },
    {
      id: 'cb-paged', name: 'Continuous batching + paged KV', short: 'CB+Paged',
      weightPrecision: 'fp16', kvPrecision: 'fp16', kind: 'continuous',
      note: 'Keeps the resident batch at the largest whole set of sequences the KV pool admits, capped by max num seqs. Paged allocation drops the per sequence block tail waste.'
    }
  ]);
  const STRATEGY_IDS = Object.freeze(SERVING_STRATEGIES.map(function (s) { return s.id; }));

  function getStrategy(id) {
    const s = SERVING_STRATEGIES.find(function (x) { return x.id === id; });
    if (!s) throw new Error('Unknown serving strategy ' + id);
    return s;
  }

  function meanCtx(cfg) { return cfg.promptTokens + cfg.outputTokens / 2; }

  /* Expected tokens per speculative step with independent per draft
   * acceptance a and k drafts: 1 + a + a^2 + ... + a^k = (1 - a^(k+1))/(1 - a). */
  function specExpectedTokens(k, a) { return a >= 1 ? k + 1 : (1 - Math.pow(a, k + 1)) / (1 - a); }

  /* Row of the comparator: one strategy replayed on the scenario. All memory
   * figures are per GPU bytes; kvReplicaBytes applies the brief formula
   * 2 x layers x kv heads x head dim x seq x batch x bytes without sharding. */
  function strategyRow(strategy, base) {
    const model = E.getModel(base.modelId);
    const gpu = E.getGpu(base.gpuId);
    const gpusPerReplica = Math.max(1, base.tp * base.pp);
    const cfgS = Object.assign({}, base, {
      weightPrecision: strategy.weightPrecision || base.weightPrecision,
      kvPrecision: strategy.kvPrecision || base.kvPrecision
    });
    const seqTokens = cfgS.promptTokens + cfgS.outputTokens;
    const kvTokGpu = E.kvBytesPerTokenPerGpu(model, cfgS.kvPrecision, cfgS.tp, cfgS.pp);
    const notes = [];

    let batch = base.concurrentSeqs;
    let paged = false;
    let kvPoolBytes = 0;
    let fixedBytes = 0;
    let fpBase = null;
    if (strategy.kind === 'continuous') {
      fpBase = E.computeModelFootprint(cfgS);
      fixedBytes = fpBase.bytes.weights + fpBase.bytes.activation + fpBase.bytes.runtime;
      kvPoolBytes = Math.max(0, fpBase.bytes.budget - fixedBytes);
      const perSeq = seqTokens * kvTokGpu;
      const maxPagedSeqs = perSeq > 0 ? Math.floor(kvPoolBytes / perSeq) : 0;
      batch = Math.max(0, Math.min(cfgS.maxNumSeqs, maxPagedSeqs));
      paged = true;
      if (batch > base.concurrentSeqs) notes.push('Admits ' + batch + ' resident sequences against ' + base.concurrentSeqs + ' offered.');
      else if (batch < base.concurrentSeqs) notes.push('Only ' + batch + ' of the ' + base.concurrentSeqs + ' offered sequences fit at once.');
    }

    const cfgRun = Object.assign({}, cfgS, { concurrentSeqs: Math.max(1, batch) });
    const fp = E.computeModelFootprint(cfgRun);
    const ctx = E.makeContext(cfgRun);
    const prefill = E.prefillStep(ctx, cfgRun.promptTokens, 1);
    const decode = E.decodeStep(ctx, Math.max(1, batch), meanCtx(cfgRun));
    const ridge = (ctx.rate.tflops * 1e12) / (ctx.gpu.bwGBs * 1e9);

    let tpotMs = decode.ms;
    let tokensPerSec = batch * 1000 / decode.ms;
    let spec = null;
    if (strategy.kind === 'speculative') {
      const expected = specExpectedTokens(SPEC_K, SPEC_ACCEPT);
      const effStep = decode.ms * (1 + SPEC_DRAFT_COST * SPEC_K);
      spec = { draftTokens: SPEC_K, acceptRate: SPEC_ACCEPT, expectedTokensPerStep: E.round(expected, 4), effStepMs: E.round(effStep, 4) };
      tpotMs = effStep / expected;
      tokensPerSec = batch * 1000 / tpotMs;
      notes.push('Expected ' + E.round(expected, 2) + ' tokens per step at acceptance ' + SPEC_ACCEPT + '.');
    }

    let verdict, kvDemandBytes, headroomBytes;
    if (paged) {
      kvDemandBytes = seqTokens * batch * kvTokGpu;
      const fixedOk = fixedBytes <= fpBase.bytes.budget;
      verdict = fp.errors.length || fpBase.errors.length ? 'invalid'
        : !fixedOk || batch < 1 ? 'oom'
        : kvDemandBytes / Math.max(1, kvPoolBytes) > 0.85 ? 'tight' : 'fits';
      headroomBytes = Math.max(0, fpBase.bytes.capacity - fixedBytes - Math.min(kvDemandBytes, kvPoolBytes));
      notes.push('Paged demand skips the up to ' + (cfgS.blockSize - 1) + ' token block tail per sequence.');
    } else {
      verdict = fp.verdict;
      kvDemandBytes = fp.bytes.kvDemand;
      headroomBytes = fp.bytes.headroom;
      kvPoolBytes = fp.bytes.kvPool;
      fixedBytes = fp.bytes.weights + fp.bytes.activation + fp.bytes.runtime;
    }
    const feasible = verdict === 'fits' || verdict === 'tight';
    const notShippable = fp.errors.length > 0;
    if (notShippable) notes.push('Fails engine validation for this model; numbers shown for reference.');
    fp.warnings.forEach(function (w) { if (notes.indexOf(w) === -1 && notes.length < 4) notes.push(w); });

    const kvReplicaBytes = E.kvBytesPerToken(model, cfgS.kvPrecision) * seqTokens * batch;
    const price = gpu.listPricePerGpuHour;
    const costPer1M = price !== null && price !== undefined && tokensPerSec > 0
      ? E.round(price * gpusPerReplica / (tokensPerSec * 3600) * 1e6, 4)
      : null;

    return {
      id: strategy.id, name: strategy.name, short: strategy.short, kind: strategy.kind, note: strategy.note,
      weightPrecision: cfgS.weightPrecision, kvPrecision: cfgS.kvPrecision,
      batch: batch, verdict: verdict, feasible: feasible, notShippable: notShippable,
      ttftMs: E.round(prefill.ms, 3), tpotMs: E.round(tpotMs, 4),
      tokensPerSec: E.round(tokensPerSec, 2),
      intensity: E.round(decode.intensity, 4), ridge: E.round(ridge, 4),
      boundBy: decode.boundBy,
      achievedTflops: E.round(decode.achievedTflops, 3),
      kvDemandBytes: kvDemandBytes, kvPoolBytes: kvPoolBytes, kvReplicaBytes: kvReplicaBytes,
      kvBytesPerToken: E.kvBytesPerToken(model, cfgS.kvPrecision),
      weightsBytes: fp.bytes.weights, headroomBytes: headroomBytes,
      fixedBytes: fixedBytes, budgetBytes: fp.bytes.budget, capacityBytes: fp.bytes.capacity,
      costPer1M: costPer1M, currencyNote: gpu.priceSource,
      spec: spec, paged: paged, notes: notes, warnings: fp.warnings, errors: fp.errors
    };
  }

  /* The five strategies on one scenario. OOM rows keep their computed fields
   * so the table can show exactly where each configuration breaks. */
  function compareStrategies(input) {
    const base = E.normalizeConfig(input);
    const model = E.getModel(base.modelId);
    const gpu = E.getGpu(base.gpuId);
    const ctx = E.makeContext(base);
    const rows = SERVING_STRATEGIES.map(function (s) { return strategyRow(s, base); });
    const feasibleRows = rows.filter(function (r) { return r.feasible; });
    const cheapest = feasibleRows.filter(function (r) { return r.costPer1M !== null; })
      .sort(function (a, b) { return a.costPer1M - b.costPer1M || a.tpotMs - b.tpotMs; })[0] || null;
    const fastest = feasibleRows.slice().sort(function (a, b) { return a.tpotMs - b.tpotMs; })[0] || null;
    return {
      ok: true,
      scenario: {
        modelId: base.modelId, gpuId: base.gpuId, tp: base.tp, pp: base.pp,
        promptTokens: base.promptTokens, outputTokens: base.outputTokens, concurrentSeqs: base.concurrentSeqs,
        gpuMemoryUtilization: base.gpuMemoryUtilization, maxNumSeqs: base.maxNumSeqs, maxNumBatchedTokens: base.maxNumBatchedTokens
      },
      model: { id: model.id, name: model.name, layers: model.layers, nQ: model.nQ, nKv: model.nKv, headDim: model.headDim, params: model.params, contextMax: model.contextMax },
      gpu: { id: gpu.id, name: gpu.name, short: gpu.short, memGiB: gpu.memGiB, bwGBs: gpu.bwGBs, tflops: gpu.tflops, listPricePerGpuHour: gpu.listPricePerGpuHour, priceSource: gpu.priceSource },
      ridge: E.round(ctx.rate.tflops * 1e12 / (ctx.gpu.bwGBs * 1e9), 4),
      peakFlops: ctx.rate.tflops * 1e12, peakBandwidth: ctx.gpu.bwGBs * 1e9,
      rows: rows, cheapestId: cheapest ? cheapest.id : null, fastestId: fastest ? fastest.id : null,
      feasibleCount: feasibleRows.length
    };
  }

  /* ---------- batch size Pareto: throughput versus inter token latency ---------- */

  /* Decode replayed at every batch size. Feasible flags come from the real
   * footprint verdict so the OOM wall is the actual memory boundary. */
  function batchParetoCurve(input, opts) {
    const cfg = E.normalizeConfig(input);
    const slaMs = opts && Number.isFinite(opts.slaMs) ? opts.slaMs : SLA_MS;
    let batches = opts && Array.isArray(opts.batches) && opts.batches.length ? opts.batches.slice() : null;
    if (!batches) {
      batches = [];
      for (let b = 1; b <= PARETO_BATCH_MAX; b++) batches.push(b);
    }
    batches = Array.from(new Set(batches.map(function (b) { return Math.round(b); }).filter(function (b) { return Number.isFinite(b) && b >= 1 && b <= BOOKMARK_NUMERIC.concurrentSeqs[1]; })));
    batches.sort(function (a, b) { return a - b; });
    const ctx = E.makeContext(cfg);
    const ctxTokens = meanCtx(cfg);
    const points = batches.map(function (b) {
      const fp = E.computeModelFootprint(Object.assign({}, cfg, { concurrentSeqs: b }));
      const d = E.decodeStep(ctx, b, ctxTokens);
      return {
        batch: b, verdict: fp.verdict,
        feasible: fp.verdict === 'fits' || fp.verdict === 'tight',
        itlMs: E.round(d.ms, 4), tokensPerSec: E.round(b * 1000 / d.ms, 2),
        boundBy: d.boundBy, intensity: E.round(d.intensity, 3),
        headroomGiB: E.round(fp.bytes.headroom / GIB, 3),
        withinSla: d.ms <= slaMs
      };
    });
    const feasible = points.filter(function (p) { return p.feasible; });
    const firstOom = points.find(function (p) { return !p.feasible; }) || null;
    const firstSlaBreach = feasible.find(function (p) { return !p.withinSla; }) || null;
    const peak = feasible.slice().sort(function (a, b) { return b.tokensPerSec - a.tokensPerSec; })[0] || null;
    return {
      ok: true, slaMs: slaMs, points: points,
      ridge: E.round(ctx.rate.tflops * 1e12 / (ctx.gpu.bwGBs * 1e9), 4),
      oomBatch: firstOom ? firstOom.batch : null,
      slaBatch: firstSlaBreach ? firstSlaBreach.batch : null,
      maxFeasibleBatch: feasible.length ? feasible[feasible.length - 1].batch : 0,
      feasibleCount: feasible.length,
      peakTokensPerSec: peak ? peak.tokensPerSec : 0,
      regime: peak ? peak.boundBy : (points.length ? points[0].boundBy : 'memory')
    };
  }

  /* ---------- integrity digested capacity audit ---------- */

  function auditRow(r) {
    return {
      strategy: r.name, weightPrecision: r.weightPrecision, kvPrecision: r.kvPrecision,
      batch: r.batch, verdict: r.verdict, feasible: r.feasible,
      ttftMs: r.ttftMs, tpotMs: r.tpotMs, tokensPerSec: r.tokensPerSec,
      arithmeticIntensityFlopPerByte: r.intensity, ridgePointFlopPerByte: r.ridge, boundBy: r.boundBy,
      kvDemandBytesPerGpu: r.kvDemandBytes, kvPoolBytesPerGpu: r.kvPoolBytes,
      kvReplicaBytesTotal: r.kvReplicaBytes, headroomBytes: r.headroomBytes,
      costPer1MOutputTokensUsd: r.costPer1M
    };
  }

  /* Deterministic brief: no wall clock, no randomness, so the digest replays. */
  function auditBrief(input, opts) {
    const cmp = compareStrategies(input);
    const curve = batchParetoCurve(input, opts);
    const payload = {
      tool: 'infergrid', kind: AUDIT_KIND, version: AUDIT_VERSION,
      scenario: cmp.scenario,
      model: cmp.model,
      gpu: {
        id: cmp.gpu.id, name: cmp.gpu.name, memGiB: cmp.gpu.memGiB, bwGBs: cmp.gpu.bwGBs,
        tflops: cmp.gpu.tflops, listPricePerGpuHour: cmp.gpu.listPricePerGpuHour, priceSource: cmp.gpu.priceSource
      },
      strategies: cmp.rows.map(auditRow),
      batchSweep: {
        slaMs: curve.slaMs, batchMax: PARETO_BATCH_MAX, oomBatch: curve.oomBatch,
        slaBatch: curve.slaBatch, maxFeasibleBatch: curve.maxFeasibleBatch,
        peakTokensPerSec: curve.peakTokensPerSec, regimeAtPeak: curve.regime
      },
      disclosures: [
        'Analytical roofline capacity estimate, not a measured cluster benchmark.',
        'Hourly rates are illustrative editable inputs, not vendor quotes.',
        'The SHA-256 digest is unkeyed tamper evidence, not a signature.',
        'Speculative decoding uses a fixed acceptance estimate, not a measured acceptance curve.',
        'Paged KV removes per sequence block tail waste; allocator fragmentation is not modelled.'
      ]
    };
    const canonical = stableStringify(payload);
    return {
      ok: true, payload: payload, canonical: canonical, cmp: cmp, curve: curve,
      integrity: {
        alg: 'SHA-256', keyed: false, sha256: sha256Hex(canonical),
        note: 'Unkeyed FIPS 180-4 digest over the canonical payload, for tamper evidence only.'
      }
    };
  }

  function renderAuditJson(brief) {
    const obj = {};
    Object.keys(brief.payload).forEach(function (k) { obj[k] = brief.payload[k]; });
    obj.integrity = brief.integrity;
    return JSON.stringify(obj, null, 2) + '\n';
  }

  const AUDIT_CSV_HEADER = ['strategy', 'weight_precision', 'kv_precision', 'batch', 'verdict', 'feasible',
    'ttft_ms', 'tpot_ms', 'tokens_per_s', 'intensity_flop_per_byte', 'ridge_flop_per_byte', 'bound_by',
    'kv_demand_bytes_per_gpu', 'kv_pool_bytes_per_gpu', 'kv_replica_bytes_total', 'headroom_bytes', 'cost_per_1m_output_usd'];

  function renderAuditCsv(brief) {
    const lines = [csvRow(AUDIT_CSV_HEADER)];
    brief.cmp.rows.forEach(function (r) {
      lines.push(csvRow([r.name, r.weightPrecision, r.kvPrecision, r.batch, r.verdict, r.feasible,
        r.ttftMs, r.tpotMs, r.tokensPerSec, r.intensity, r.ridge, r.boundBy,
        r.kvDemandBytes, r.kvPoolBytes, r.kvReplicaBytes, r.headroomBytes,
        r.costPer1M === null ? 'rate not set' : r.costPer1M]));
    });
    lines.push('');
    lines.push(csvRow(['field', 'value']));
    const s = brief.payload.scenario;
    lines.push(csvRow(['model', s.modelId]));
    lines.push(csvRow(['gpu', s.gpuId]));
    lines.push(csvRow(['tp', s.tp]));
    lines.push(csvRow(['pp', s.pp]));
    lines.push(csvRow(['prompt_tokens', s.promptTokens]));
    lines.push(csvRow(['output_tokens', s.outputTokens]));
    lines.push(csvRow(['offered_concurrency', s.concurrentSeqs]));
    lines.push(csvRow(['gpu_memory_utilization', s.gpuMemoryUtilization]));
    lines.push(csvRow(['oom_batch_wall', brief.payload.batchSweep.oomBatch === null ? 'beyond ' + PARETO_BATCH_MAX : brief.payload.batchSweep.oomBatch]));
    lines.push(csvRow(['sla_ms', brief.payload.batchSweep.slaMs]));
    lines.push(csvRow(['sha256_unkeyed', brief.integrity.sha256]));
    lines.push(csvRow(['integrity_note', brief.integrity.note]));
    return lines.join('\n') + '\n';
  }

  function renderAuditMarkdown(brief) {
    const s = brief.payload.scenario;
    let out = '# InferGrid serving capacity audit\n\n';
    out += 'Scenario: ' + s.modelId + ' on ' + s.tp + ' x ' + s.pp + ' ' + s.gpuId +
      ', prompt ' + s.promptTokens + ' + output ' + s.outputTokens + ' tokens, ' + s.concurrentSeqs + ' offered sequences.\n\n';
    out += '| Strategy | Weights/KV | Batch | Verdict | TTFT ms | TPOT ms | Tok/s | Bound | KV per GPU (B) | Headroom (B) | $/1M out |\n';
    out += '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n';
    brief.cmp.rows.forEach(function (r) {
      out += '| ' + r.name + ' | ' + r.weightPrecision + '/' + r.kvPrecision + ' | ' + r.batch + ' | ' + r.verdict +
        ' | ' + r.ttftMs + ' | ' + r.tpotMs + ' | ' + r.tokensPerSec + ' | ' + r.boundBy +
        ' | ' + r.kvDemandBytes + ' | ' + r.headroomBytes + ' | ' + (r.costPer1M === null ? 'rate not set' : r.costPer1M) + ' |\n';
    });
    out += '\nBatch sweep: OOM wall at batch ' + (brief.payload.batchSweep.oomBatch === null ? 'beyond ' + PARETO_BATCH_MAX : brief.payload.batchSweep.oomBatch) +
      ', ' + brief.payload.batchSweep.slaMs + ' ms SLA first crossed at batch ' + (brief.payload.batchSweep.slaBatch === null ? 'never' : brief.payload.batchSweep.slaBatch) +
      ', peak ' + brief.payload.batchSweep.peakTokensPerSec + ' tok/s (' + brief.payload.batchSweep.regimeAtPeak + ' bound).\n\n';
    out += 'SHA-256 (unkeyed, tamper evidence only): `' + brief.integrity.sha256 + '`\n\n';
    out += 'Disclosures:\n';
    brief.payload.disclosures.forEach(function (d) { out += '- ' + d + '\n'; });
    return out;
  }

  function renderAudit(brief, format) {
    if (format === 'csv') return renderAuditCsv(brief);
    if (format === 'markdown' || format === 'md') return renderAuditMarkdown(brief);
    return renderAuditJson(brief);
  }

  /* Recompute the digest over a pasted JSON brief. Constant work comparison,
   * honest failure reasons, never throws on bad input. */
  function verifyAuditJson(text) {
    let obj;
    try { obj = JSON.parse(text); } catch (err) { return { ok: false, match: false, reason: 'not valid JSON' }; }
    if (!obj || typeof obj !== 'object' || obj.kind !== AUDIT_KIND) return { ok: false, match: false, reason: 'not an infergrid capacity audit' };
    if (!obj.integrity || typeof obj.integrity.sha256 !== 'string') return { ok: false, match: false, reason: 'missing integrity.sha256' };
    const claimed = obj.integrity.sha256.toLowerCase();
    if (!/^[0-9a-f]{64}$/.test(claimed)) return { ok: false, match: false, reason: 'malformed digest' };
    const rest = {};
    Object.keys(obj).forEach(function (k) { if (k !== 'integrity') rest[k] = obj[k]; });
    const recomputed = sha256Hex(stableStringify(rest));
    return { ok: true, match: recomputed === claimed, recomputed: recomputed, claimed: claimed };
  }

  /* ---------- in page self tests ---------- */

  function check(id, name, pass, detail) { return { id: id, name: name, pass: !!pass, detail: detail || '' }; }

  /* Replays the invariants the page claims, live in the browser. Every entry
   * is one check so the summary count is honest. */
  function runSelfTests(input) {
    const cfg = E.normalizeConfig(input || {
      modelId: 'atlas-8b', gpuId: 'h100', tp: 1, pp: 1, weightPrecision: 'fp16', kvPrecision: 'fp16',
      promptTokens: 2048, outputTokens: 256, concurrentSeqs: 8, gpuMemoryUtilization: 0.9,
      maxNumSeqs: 256, maxNumBatchedTokens: 8192
    });
    const checks = [];

    // SHA-256 known answer tests, FIPS 180-4 and project owned vectors.
    const KATS = [
      ['', 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'],
      ['abc', 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'],
      ['abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq', '248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1'],
      ['abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu', 'cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1']
    ];
    KATS.forEach(function (kat, i) {
      checks.push(check('sha-kat-' + i, 'SHA-256 known answer ' + i, sha256Hex(kat[0]) === kat[1], sha256Hex(kat[0]).slice(0, 16) + '...'));
    });
    const longInput = new Uint8Array(1000000).fill(97);
    checks.push(check('sha-kat-million', 'SHA-256 million byte vector',
      sha256Hex(longInput) === 'cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0', '1e6 x 0x61'));
    checks.push(check('sha-pad-55', 'SHA-256 padding edge at 55 bytes',
      sha256Hex(new Array(55).fill('a').join('')) === '9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318', '55 x a'));
    checks.push(check('sha-pad-64', 'SHA-256 padding edge at 64 bytes',
      sha256Hex(new Array(64).fill('a').join('')) === 'ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb', '64 x a'));
    checks.push(check('sha-pad-119', 'SHA-256 padding edge at 119 bytes',
      sha256Hex(new Array(119).fill('a').join('')) === '31eba51c313a5c08226adf18d4a359cfdfd8d2e816b13f4af952f7ea6584dcfb', '119 x a'));

    // KV cache linearity in batch and in sequence length, exact bytes.
    const kvTok = E.kvBytesPerTokenPerGpu(E.getModel(cfg.modelId), cfg.kvPrecision, cfg.tp, cfg.pp);
    const seq = cfg.promptTokens + cfg.outputTokens;
    const d1 = E.computeModelFootprint(Object.assign({}, cfg, { concurrentSeqs: 8 }));
    const d2 = E.computeModelFootprint(Object.assign({}, cfg, { concurrentSeqs: 16 }));
    checks.push(check('kv-batch-linear', 'KV demand doubles with batch',
      d2.bytes.kvDemand === 2 * d1.bytes.kvDemand, d1.bytes.kvDemand + ' -> ' + d2.bytes.kvDemand));
    const s1 = E.computeModelFootprint(Object.assign({}, cfg, { promptTokens: 512, outputTokens: 256, concurrentSeqs: 8 }));
    const s2 = E.computeModelFootprint(Object.assign({}, cfg, { promptTokens: 1024, outputTokens: 512, concurrentSeqs: 8 }));
    checks.push(check('kv-seqlen-linear', 'KV demand doubles with sequence length',
      s2.bytes.kvDemand === 2 * s1.bytes.kvDemand, s1.bytes.kvDemand + ' -> ' + s2.bytes.kvDemand));
    checks.push(check('kv-formula', 'KV bytes per token matches the documented formula',
      kvTok === 2 * Math.ceil(E.getModel(cfg.modelId).layers / cfg.pp) * Math.ceil(E.getModel(cfg.modelId).nKv / cfg.tp) * E.getModel(cfg.modelId).headDim * E.getPrecision(cfg.kvPrecision).kvBytes,
      kvTok + ' B per token per GPU'));

    // VRAM conservation: budget splits exactly into fixed plus pool, and the
    // live sum never exceeds capacity.
    const fp = E.computeModelFootprint(cfg);
    const fixed = fp.bytes.weights + fp.bytes.activation + fp.bytes.runtime;
    checks.push(check('vram-budget', 'KV pool is the clamped remainder of the budget',
      fp.bytes.kvPool === Math.max(0, fp.bytes.budget - fixed) &&
      (fixed > fp.bytes.budget || Math.abs(fp.bytes.budget - (fixed + fp.bytes.kvPool)) < 1),
      'pool ' + Math.round(fp.bytes.kvPool / GIB * 100) / 100 + ' GiB, verdict ' + fp.verdict));
    checks.push(check('vram-capacity', 'Fixed plus live KV stays inside capacity on admitted batches',
      fp.bytes.budget <= fp.bytes.capacity + 1e-6 &&
      (fp.verdict === 'oom' || fp.verdict === 'invalid' || fixed + fp.bytes.kvLive <= fp.bytes.capacity + 1e-6),
      Math.round((fixed + fp.bytes.kvLive) / GIB * 100) / 100 + ' GiB of ' + Math.round(fp.bytes.capacity / GIB) + ' GiB, verdict ' + fp.verdict));
    const starved = E.computeModelFootprint(E.normalizeConfig({
      modelId: 'harbor-340b', gpuId: 'l40s', tp: 8, pp: 1, weightPrecision: 'fp16', kvPrecision: 'fp16',
      promptTokens: 2048, outputTokens: 256, concurrentSeqs: 8, gpuMemoryUtilization: 0.9,
      maxNumSeqs: 256, maxNumBatchedTokens: 8192
    }));
    checks.push(check('vram-oom', 'OOM verdict when fixed exceeds the budget',
      starved.verdict === 'oom', 'harbor-340b on 8 x l40s verdict ' + starved.verdict));

    // Quantization byte reduction is monotone on every fixture model.
    E.MODELS.forEach(function (m) {
      const w16 = E.weightBytes(m, 'fp16'), w8 = E.weightBytes(m, 'int8'), w4 = E.weightBytes(m, 'int4');
      checks.push(check('quant-' + m.id, 'Weight bytes FP16 > INT8 > INT4 for ' + m.name,
        w16 > w8 && w8 > w4, Math.round(w16 / GIB) + ' > ' + Math.round(w8 / GIB) + ' > ' + E.round(w4 / GIB, 1) + ' GiB'));
    });

    // Roofline bound: achieved throughput stays under min(peak, bandwidth x intensity).
    const ctx = E.makeContext(cfg);
    const dec = E.decodeStep(ctx, cfg.concurrentSeqs, meanCtx(cfg));
    const bound = Math.min(ctx.rate.tflops * 1e12, ctx.gpu.bwGBs * 1e9 * dec.intensity);
    checks.push(check('roof-decode', 'Decode achieved rate under the roofline bound',
      dec.achievedTflops * 1e12 <= bound * (1 + 1e-9), E.round(dec.achievedTflops, 1) + ' <= ' + E.round(bound / 1e12, 1) + ' TFLOPS'));
    const pre = E.prefillStep(ctx, cfg.promptTokens, 1);
    const boundP = Math.min(ctx.rate.tflops * 1e12, ctx.gpu.bwGBs * 1e9 * pre.intensity);
    checks.push(check('roof-prefill', 'Prefill achieved rate under the roofline bound',
      pre.achievedTflops * 1e12 <= boundP * (1 + 1e-9), E.round(pre.achievedTflops, 1) + ' <= ' + E.round(boundP / 1e12, 1) + ' TFLOPS'));
    checks.push(check('roof-class', 'Bound classification matches intensity versus ridge',
      (dec.intensity < (ctx.rate.tflops * 1e12) / (ctx.gpu.bwGBs * 1e9)) === (dec.boundBy === 'memory'), dec.boundBy + ' at ' + E.round(dec.intensity, 1) + ' FLOP/B'));

    // CSV escaping and injection neutralization.
    checks.push(check('csv-formula', 'CSV formula cell is prefixed',
      csvCell('=1+1') === "'=1+1" && csvCell('@sum') === "'@sum" && csvCell('-2') === "'-2" &&
      csvCell(String.fromCodePoint(0xFF1D) + '2').startsWith("'") && csvCell(String.fromCodePoint(0x2212) + '2').startsWith("'"),
      'ascii and unicode triggers'));
    checks.push(check('csv-quote', 'CSV commas and quotes are wrapped and doubled',
      csvCell('a,"b"') === '"a,""b"""', csvCell('a,"b"')));
    checks.push(check('csv-crlf', 'CSV line breaks and tabs are stripped',
      csvCell('a\r\nb\tc') === 'a b c', csvCell('a\r\nb\tc')));

    // Audit export replay and tamper detection.
    const brief = auditBrief(cfg);
    const verifyClean = verifyAuditJson(renderAuditJson(brief));
    checks.push(check('audit-replay', 'Exported JSON digest verifies clean',
      verifyClean.ok && verifyClean.match, verifyClean.recomputed ? verifyClean.recomputed.slice(0, 16) + '...' : 'no digest'));
    const tampered = renderAuditJson(brief).replace(/"batch": \d+/, '"batch": 999');
    const verifyTampered = verifyAuditJson(tampered);
    checks.push(check('audit-tamper', 'Tampered JSON brief fails verification',
      verifyTampered.ok && verifyTampered.match === false, 'claim ' + (verifyTampered.claimed || '').slice(0, 12) + ' vs real ' + (verifyTampered.recomputed || '').slice(0, 12)));
    checks.push(check('audit-determinism', 'Audit brief is deterministic',
      auditBrief(cfg).integrity.sha256 === brief.integrity.sha256, brief.integrity.sha256.slice(0, 16) + '...'));

    // Bookmark roundtrip and strict rejection.
    const decoded = decodeBookmark('#' + encodeBookmark(cfg));
    const roundTrip = decoded.ok && BOOKMARK_FIELDS.every(function (k) {
      return decoded.scenario[k] === E.normalizeConfig(cfg)[k];
    });
    checks.push(check('bookmark-roundtrip', 'Bookmark encodes and decodes losslessly', roundTrip, encodeBookmark(cfg).slice(0, 24) + '...'));
    checks.push(check('bookmark-strict', 'Malformed bookmarks are refused',
      !decodeBookmark('#ig=%%%').ok && !decodeBookmark('#other=abc').ok && !decodeBookmark('').ok, 'three bad inputs refused'));

    // Pareto sweep consistency and strategy determinism.
    const curve = batchParetoCurve(cfg);
    const feas = curve.points.filter(function (p) { return p.feasible; });
    checks.push(check('pareto-count', 'Pareto sweep covers batches 1 to ' + PARETO_BATCH_MAX,
      curve.points.length === PARETO_BATCH_MAX && feas.length + (curve.oomBatch === null ? 0 : PARETO_BATCH_MAX - curve.oomBatch + 1) === PARETO_BATCH_MAX,
      feas.length + ' feasible'));
    let itlMono = true;
    for (let i = 1; i < curve.points.length; i++) if (curve.points[i].itlMs < curve.points[i - 1].itlMs - 1e-9) itlMono = false;
    checks.push(check('pareto-itl-mono', 'Inter token latency is non decreasing in batch', itlMono,
      curve.points[0].itlMs + ' -> ' + curve.points[curve.points.length - 1].itlMs + ' ms'));
    const cmpA = stableStringify(compareStrategies(cfg).rows), cmpB = stableStringify(compareStrategies(cfg).rows);
    checks.push(check('strategy-determinism', 'Strategy comparator is deterministic', cmpA === cmpB, cmpA.length + ' chars'));

    const passed = checks.filter(function (c) { return c.pass; }).length;
    return { ok: passed === checks.length, total: checks.length, passed: passed, failed: checks.length - passed, checks: checks };
  }

  return {
    SLA_MS: SLA_MS, SPEC_ACCEPT: SPEC_ACCEPT, SPEC_DRAFT_COST: SPEC_DRAFT_COST, SPEC_K: SPEC_K,
    PARETO_BATCH_MAX: PARETO_BATCH_MAX, BOOKMARK_PREFIX: BOOKMARK_PREFIX, BOOKMARK_FIELDS: BOOKMARK_FIELDS,
    AUDIT_KIND: AUDIT_KIND, AUDIT_CSV_HEADER: AUDIT_CSV_HEADER,
    SERVING_STRATEGIES: SERVING_STRATEGIES, STRATEGY_IDS: STRATEGY_IDS, getStrategy: getStrategy,
    sha256Bytes: sha256Bytes, sha256Hex: sha256Hex, utf8Bytes: utf8Bytes, utf8Decode: utf8Decode,
    stableStringify: stableStringify, csvCell: csvCell, csvRow: csvRow,
    b64urlEncode: b64urlEncode, b64urlDecode: b64urlDecode,
    encodeBookmark: encodeBookmark, decodeBookmark: decodeBookmark,
    specExpectedTokens: specExpectedTokens, compareStrategies: compareStrategies, strategyRow: strategyRow,
    batchParetoCurve: batchParetoCurve,
    auditBrief: auditBrief, renderAudit: renderAudit, renderAuditJson: renderAuditJson,
    renderAuditCsv: renderAuditCsv, renderAuditMarkdown: renderAuditMarkdown, verifyAuditJson: verifyAuditJson,
    runSelfTests: runSelfTests
  };
}));
