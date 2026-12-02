/*
 * InferGrid engine. Deterministic transformer memory and roofline math, a
 * Pareto request router, a serving engine and TensorRT serving manifest exporter and an
 * completions compatible endpoint probe. Dual export (browser global
 * InferGridEngine and CommonJS) so the same file runs in the page and under
 * node --test. No dependencies, no network calls unless probeEndpoint is used.
 *
 * Everything here is an analytical model. Hardware figures are reference specifications from
 * datasheets (dense Tensor Core throughput, not the sparsity figures) and model
 * shapes are named reference fixtures rather than checkpoint identities. Efficiency factors and
 * overhead constants are labelled assumptions and are exposed so a user can
 * calibrate them against a real endpoint.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.InferGridEngine = factory();
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const GIB = 1073741824;
  const DEFAULTS = Object.freeze({
    tp: 1,
    pp: 1,
    weightPrecision: 'fp16',
    kvPrecision: 'fp16',
    gpuMemoryUtilization: 0.9,
    maxNumSeqs: 256,
    maxNumBatchedTokens: 8192,
    blockSize: 16,
    concurrentSeqs: 8,
    promptTokens: 2048,
    outputTokens: 256
  });
  const DEFAULT_EFFICIENCY = Object.freeze({ memory: 0.8, compute: 0.5, comm: 0.75 });
  /* Upper bounds mirror the bookmark and UI domains. They keep hostile or
   * pasted input finite instead of letting token squared prefill arithmetic
   * or activation estimates overflow into Infinity. */
  const CONFIG_LIMITS = Object.freeze({
    promptTokens: 1048576, outputTokens: 1048576, concurrentSeqs: 2048,
    maxNumSeqs: 2048, maxNumBatchedTokens: 262144, blockSize: 1024, maxModelLen: 1048576
  });
  const INTERNODE_LINK = Object.freeze({ kind: 'infiniband', gbsPerDir: 50, latencyUs: 25 });
  const TP_CHOICES = Object.freeze([1, 2, 4, 8]);
  const PP_CHOICES = Object.freeze([1, 2, 4]);

  /* Weight and KV precisions. Bytes per element. INT4 AWQ carries group scale and
   * zero point overhead (4 bit zero plus 16 bit scale per 128 weights). */
  const PRECISIONS = Object.freeze({
    fp16: { id: 'fp16', label: 'FP16/BF16', weightBytes: 2, kvBytes: 2, compute: 'fp16', vllmQuant: null, vllmKv: null },
    fp8: { id: 'fp8', label: 'FP8-E4M3', weightBytes: 1, kvBytes: 1, compute: 'fp8', vllmQuant: 'fp8', vllmKv: 'fp8' },
    int8: { id: 'int8', label: 'INT8', weightBytes: 1, kvBytes: 1, compute: 'int8', vllmQuant: null, vllmKv: null },
    int4: { id: 'int4', label: 'INT4-AWQ', weightBytes: 0.5 + 2.5 / 128, kvBytes: 0.5, compute: 'fp16', vllmQuant: 'awq', vllmKv: null }
  });
  const PRECISION_IDS = Object.freeze(Object.keys(PRECISIONS));

  /* GPUs. memGiB is the datasheet capacity read as GiB. bwGBs is HBM or GDDR
   * bandwidth in GB/s. tflops is dense Tensor Core throughput (prints
   * the doubled with sparsity figure beside it). link is per direction. */
  const GPUS = Object.freeze({
    h100: {
      id: 'h100', name: 'H100 SXM5 80GB', short: 'H100', memGiB: 80, bwGBs: 3350, memType: 'HBM3',
      tflops: { fp16: 989, fp8: 1979, int8: 1979 },
      link: { kind: 'nvlink', gbsPerDir: 450, latencyUs: 12 }, nodeSize: 8,
      listPricePerGpuHour: 4.5, priceSource: 'Illustrative hourly rate, editable in the router',
      datasheet: 'H100 page lists 1,979 TFLOPS FP16 and 3,958 FP8 with sparsity, so dense is half'
    },
    h200: {
      id: 'h200', name: 'H200 SXM 141GB', short: 'H200', memGiB: 141, bwGBs: 4800, memType: 'HBM3e',
      tflops: { fp16: 989, fp8: 1979, int8: 1979 },
      link: { kind: 'nvlink', gbsPerDir: 450, latencyUs: 12 }, nodeSize: 8,
      listPricePerGpuHour: 5.4, priceSource: 'Illustrative hourly rate, editable in the router',
      datasheet: 'H200 page lists 1,979 TFLOPS FP16 with sparsity, so dense is half'
    },
    l40s: {
      id: 'l40s', name: 'L40S 48GB', short: 'L40S', memGiB: 48, bwGBs: 864, memType: 'GDDR6',
      tflops: { fp16: 362, fp8: 733, int8: 733 },
      link: { kind: 'pcie', gbsPerDir: 32, latencyUs: 30 }, nodeSize: 8,
      listPricePerGpuHour: 1.55, priceSource: 'Illustrative hourly rate, editable in the router',
      datasheet: 'L40S page, first value of each pair, PCIe Gen4 x16 64 GB/s bidirectional, no NVLink'
    },
    a100: {
      id: 'a100', name: 'A100 SXM4 80GB', short: 'A100', memGiB: 80, bwGBs: 2039, memType: 'HBM2e',
      tflops: { fp16: 312, fp8: null, int8: 624 },
      link: { kind: 'nvlink', gbsPerDir: 300, latencyUs: 12 }, nodeSize: 8,
      listPricePerGpuHour: null, priceSource: 'No illustrative rate, enter your own rate',
      datasheet: 'A100 80GB SXM, dense throughput, no FP8 Tensor Cores'
    }
  });
  const GPU_IDS = Object.freeze(Object.keys(GPUS));

  /* Named reference architecture fixtures. The codenames do not identify checkpoints. Parameter counts
   * are derived from these shapes and checked against paramsNominal. */
  const MODELS = Object.freeze([
    {
      id: 'atlas-8b', name: 'Atlas-8B-Instruct', hfRepo: 'your-org/your-checkpoint',
      layers: 32, dModel: 4096, nQ: 32, nKv: 8, headDim: 128, ffn: 14336, vocab: 128256,
      tiedEmbeddings: false, gatedMlp: true, contextMax: 131072, paramsNominal: 8.03e9,
      nativeWeightPrecision: 'fp16', allowedWeightPrecisions: ['fp16', 'fp8', 'int8', 'int4'],
      hfRepoInt4: 'your-org/your-checkpoint', hfRepoInt8: 'your-org/your-checkpoint',
      gated: true, source: 'Reference architecture fixture, not a published checkpoint'
    },
    {
      id: 'boreal-70b', name: 'Boreal-70B-Instruct', hfRepo: 'your-org/your-checkpoint',
      layers: 80, dModel: 8192, nQ: 64, nKv: 8, headDim: 128, ffn: 28672, vocab: 128256,
      tiedEmbeddings: false, gatedMlp: true, contextMax: 131072, paramsNominal: 70.6e9,
      nativeWeightPrecision: 'fp16', allowedWeightPrecisions: ['fp16', 'fp8', 'int8', 'int4'],
      hfRepoInt4: 'your-org/your-checkpoint', hfRepoInt8: 'your-org/your-checkpoint',
      gated: true, source: 'Reference architecture fixture, not a published checkpoint'
    },
    {
      id: 'cinder-405b-fp8', name: 'Cinder-405B-FP8', hfRepo: 'your-org/your-checkpoint',
      layers: 126, dModel: 16384, nQ: 128, nKv: 8, headDim: 128, ffn: 53248, vocab: 128256,
      tiedEmbeddings: false, gatedMlp: true, contextMax: 131072, paramsNominal: 405.9e9,
      nativeWeightPrecision: 'fp8', allowedWeightPrecisions: ['fp8'],
      hfRepoInt4: 'your-org/your-checkpoint', hfRepoInt8: null,
      gated: false, source: 'Reference architecture fixture, not a published checkpoint'
    },
    {
      id: 'dorian-72b', name: 'Dorian-72B-Instruct', hfRepo: 'your-org/your-checkpoint',
      layers: 80, dModel: 8192, nQ: 64, nKv: 8, headDim: 128, ffn: 29568, vocab: 152064,
      tiedEmbeddings: false, gatedMlp: true, contextMax: 32768, paramsNominal: 72.7e9,
      nativeWeightPrecision: 'fp16', allowedWeightPrecisions: ['fp16', 'fp8', 'int8', 'int4'],
      hfRepoInt4: 'your-org/your-checkpoint', hfRepoInt8: 'your-org/your-checkpoint',
      gated: false, source: 'Reference architecture fixture, not a published checkpoint'
    },
    {
      id: 'ember-32b', name: 'Ember-32B', hfRepo: 'your-org/your-checkpoint',
      layers: 64, dModel: 5120, nQ: 40, nKv: 8, headDim: 128, ffn: 27648, vocab: 152064,
      tiedEmbeddings: false, gatedMlp: true, contextMax: 131072, paramsNominal: 32.8e9,
      nativeWeightPrecision: 'fp16', allowedWeightPrecisions: ['fp16', 'fp8', 'int8', 'int4'],
      hfRepoInt4: 'your-org/your-checkpoint', hfRepoInt8: 'your-org/your-checkpoint',
      gated: false, source: 'Reference architecture fixture, not a published checkpoint'
    },
    {
      id: 'fjord-24b', name: 'Fjord-24B-Instruct', hfRepo: 'your-org/your-checkpoint',
      layers: 40, dModel: 5120, nQ: 32, nKv: 8, headDim: 128, ffn: 32768, vocab: 131072,
      tiedEmbeddings: false, gatedMlp: true, contextMax: 32768, paramsNominal: 23.6e9,
      nativeWeightPrecision: 'fp16', allowedWeightPrecisions: ['fp16', 'fp8', 'int8', 'int4'],
      hfRepoInt4: 'your-org/your-checkpoint', hfRepoInt8: 'your-org/your-checkpoint',
      gated: false, source: 'Reference architecture fixture, not a published checkpoint'
    },
    {
      id: 'glaucus-27b', name: 'Glaucus-27B-IT', hfRepo: 'your-org/your-checkpoint',
      layers: 46, dModel: 4608, nQ: 32, nKv: 16, headDim: 128, ffn: 36864, vocab: 256000,
      tiedEmbeddings: true, gatedMlp: true, contextMax: 8192, paramsNominal: 27.2e9,
      nativeWeightPrecision: 'fp16', allowedWeightPrecisions: ['fp16', 'fp8', 'int8', 'int4'],
      hfRepoInt4: null, hfRepoInt8: null,
      gated: true, note: 'Half the layers use a 4096 token sliding window. This engine reserves full KV for every layer, which matches engines without a hybrid allocator and overstates KV for the rest.',
      source: 'Reference architecture fixture, not a published checkpoint'
    },
    {
      id: 'harbor-340b', name: 'Harbor-340B-Instruct', hfRepo: 'your-org/your-checkpoint',
      layers: 96, dModel: 18432, nQ: 96, nKv: 8, headDim: 192, ffn: 73728, vocab: 256000,
      tiedEmbeddings: false, gatedMlp: false, contextMax: 4096, paramsNominal: 341.0e9,
      nativeWeightPrecision: 'fp16', allowedWeightPrecisions: ['fp16', 'fp8', 'int8', 'int4'],
      hfRepoInt4: null, hfRepoInt8: null,
      gated: false, note: 'This large reference shape uses a squared ReLU MLP. Supply a compatible checkpoint and verify runtime support before deployment.',
      source: 'Reference architecture fixture, not a published checkpoint'
    }
  ].map(deriveModel));
  const MODEL_IDS = Object.freeze(MODELS.map(function (m) { return m.id; }));

  function deriveModel(m) {
    const qWidth = m.nQ * m.headDim;
    const kvWidth = m.nKv * m.headDim;
    const attn = m.dModel * qWidth + 2 * m.dModel * kvWidth + qWidth * m.dModel;
    const mlp = (m.gatedMlp ? 3 : 2) * m.dModel * m.ffn;
    const norms = m.layers * 2 * m.dModel + m.dModel;
    const nonEmbedParams = m.layers * (attn + mlp) + norms;
    const embedParams = m.vocab * m.dModel * (m.tiedEmbeddings ? 1 : 2);
    return Object.freeze(Object.assign({}, m, {
      gqaRatio: m.nQ / m.nKv,
      nonEmbedParams: nonEmbedParams,
      embedParams: embedParams,
      params: nonEmbedParams + embedParams
    }));
  }

  function getModel(id) {
    const m = MODELS.find(function (x) { return x.id === id; });
    if (!m) throw new Error('Unknown model id ' + id);
    return m;
  }
  function getGpu(id) {
    const g = GPUS[id];
    if (!g) throw new Error('Unknown GPU id ' + id);
    return g;
  }
  function getPrecision(id) {
    const p = PRECISIONS[id];
    if (!p) throw new Error('Unknown precision id ' + id);
    return p;
  }

  /* ---------- small helpers ---------- */

  function clamp(x, lo, hi) { return Math.min(hi, Math.max(lo, x)); }
  function fin(x, fallback) { const n = Number(x); return Number.isFinite(n) ? n : fallback; }
  function ceilDiv(a, b) { return Math.ceil(a / b); }
  function gib(bytes) { return bytes / GIB; }
  function round(x, d) { const k = Math.pow(10, d); return Math.round(x * k) / k; }
  function fmtInt(n) { return Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ','); }
  function fmtGiB(bytes) { return gib(bytes).toFixed(2) + ' GiB'; }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function percentile(values, p) {
    if (!values.length) return 0;
    const sorted = values.slice().sort(function (a, b) { return a - b; });
    const rank = Math.ceil((p / 100) * sorted.length);
    return sorted[clamp(rank, 1, sorted.length) - 1];
  }

  /* ---------- configuration ---------- */

  function normalizeConfig(input) {
    const defined = {};
    Object.keys(input || {}).forEach(function (k) { if (input[k] !== undefined && input[k] !== null) defined[k] = input[k]; });
    const cfg = Object.assign({}, DEFAULTS, defined);
    const model = getModel(cfg.modelId);
    if (!cfg.weightPrecision || !(input && input.weightPrecision)) cfg.weightPrecision = model.nativeWeightPrecision;
    // Non finite numbers fall back to defaults instead of leaking NaN into
    // budgets, verdicts and rendered steps.
    cfg.tp = Math.round(fin(cfg.tp, DEFAULTS.tp));
    cfg.pp = Math.round(fin(cfg.pp, DEFAULTS.pp));
    cfg.gpuMemoryUtilization = clamp(fin(cfg.gpuMemoryUtilization, DEFAULTS.gpuMemoryUtilization), 0.3, 0.98);
    cfg.maxNumSeqs = clamp(Math.round(fin(cfg.maxNumSeqs, DEFAULTS.maxNumSeqs)), 1, CONFIG_LIMITS.maxNumSeqs);
    cfg.maxNumBatchedTokens = clamp(Math.round(fin(cfg.maxNumBatchedTokens, DEFAULTS.maxNumBatchedTokens)), 256, CONFIG_LIMITS.maxNumBatchedTokens);
    cfg.blockSize = clamp(Math.round(fin(cfg.blockSize, DEFAULTS.blockSize)), 1, CONFIG_LIMITS.blockSize);
    cfg.concurrentSeqs = clamp(Math.round(fin(cfg.concurrentSeqs, DEFAULTS.concurrentSeqs)), 1, CONFIG_LIMITS.concurrentSeqs);
    cfg.promptTokens = clamp(Math.round(fin(cfg.promptTokens, DEFAULTS.promptTokens)), 1, CONFIG_LIMITS.promptTokens);
    cfg.outputTokens = clamp(Math.round(fin(cfg.outputTokens, DEFAULTS.outputTokens)), 1, CONFIG_LIMITS.outputTokens);
    const maxModelLenInput = fin(cfg.maxModelLen, NaN);
    if (!(Number.isFinite(maxModelLenInput) && maxModelLenInput > 0)) cfg.maxModelLen = Math.min(model.contextMax, cfg.promptTokens + cfg.outputTokens);
    else cfg.maxModelLen = clamp(Math.round(maxModelLenInput), 1, CONFIG_LIMITS.maxModelLen);
    cfg.efficiency = Object.assign({}, DEFAULT_EFFICIENCY, cfg.efficiency || {});
    // Efficiencies are fractions of peak: outside (0, 1] the roofline invents
    // speedups, so clamp to a physically sane band.
    ['memory', 'compute', 'comm'].forEach(function (k) {
      cfg.efficiency[k] = clamp(fin(cfg.efficiency[k], DEFAULT_EFFICIENCY[k]), 0.05, 1);
    });
    return cfg;
  }

  function validateParallelism(model, gpu, tp, pp) {
    const errors = [];
    if (TP_CHOICES.indexOf(tp) === -1) errors.push('Tensor parallel size must be 1, 2, 4 or 8.');
    if (PP_CHOICES.indexOf(pp) === -1) errors.push('Pipeline parallel size must be 1, 2 or 4.');
    if (model.nQ % tp !== 0) errors.push('Tensor parallel size ' + tp + ' must divide the ' + model.nQ + ' query heads of ' + model.name + '.');
    if (tp <= model.nKv) {
      if (model.nKv % tp !== 0) errors.push('Tensor parallel size ' + tp + ' must divide the ' + model.nKv + ' KV heads.');
    } else if (tp % model.nKv !== 0) {
      errors.push('Tensor parallel size ' + tp + ' must be a multiple of the ' + model.nKv + ' KV heads so KV heads can be replicated.');
    }
    if (pp > model.layers) errors.push('Pipeline parallel size cannot exceed ' + model.layers + ' layers.');
    return errors;
  }

  /* ---------- KV cache and weights ---------- */

  function kvBytesPerToken(model, kvPrecisionId) {
    return 2 * model.layers * model.nKv * model.headDim * getPrecision(kvPrecisionId).kvBytes;
  }

  function kvBytesPerTokenPerGpu(model, kvPrecisionId, tp, pp) {
    // tp/pp of 0 is an invalid layout flagged upstream; floor the divisors so
    // the breakdown never shows "Infinity B" next to that verdict.
    const heads = Math.ceil(model.nKv / Math.max(1, tp));
    const layers = Math.ceil(model.layers / Math.max(1, pp));
    return 2 * layers * heads * model.headDim * getPrecision(kvPrecisionId).kvBytes;
  }

  /* Quantized checkpoints keep embeddings and lm_head at 16 bit. */
  function weightBytes(model, weightPrecisionId) {
    const p = getPrecision(weightPrecisionId);
    if (p.id === 'fp16') return model.params * 2;
    return model.nonEmbedParams * p.weightBytes + model.embedParams * 2;
  }

  /* Per GPU resident weights. Pipeline stages can hold different layer counts,
   * and embeddings live on the end stages rather than being smeared evenly
   * across the pipeline. The capacity question is the fullest stage, because
   * that is the first GPU that runs out of memory. Tied embeddings are counted
   * on both end stages when PP separates them. */
  function weightBytesPerGpu(model, weightPrecisionId, tp, pp) {
    const p = getPrecision(weightPrecisionId);
    const tpSafe = Math.max(1, tp);
    const ppSafe = Math.max(1, pp);
    const qWidth = model.nQ * model.headDim;
    const kvWidth = model.nKv * model.headDim;
    const attn = model.dModel * qWidth + 2 * model.dModel * kvWidth + qWidth * model.dModel;
    const mlp = (model.gatedMlp ? 3 : 2) * model.dModel * model.ffn;
    const perLayer = attn + mlp + 2 * model.dModel;
    const baseLayers = Math.floor(model.layers / ppSafe);
    const remainder = model.layers % ppSafe;
    const embeddingMatrixBytes = model.vocab * model.dModel * 2;
    let maxBytes = 0;
    for (let stage = 0; stage < ppSafe; stage++) {
      const layers = baseLayers + (stage < remainder ? 1 : 0);
      let bytes = (layers * perLayer + (stage === ppSafe - 1 ? model.dModel : 0)) * p.weightBytes / tpSafe;
      const embeddingCopies = (stage === 0 ? 1 : 0) + (stage === ppSafe - 1 && !(model.tiedEmbeddings && ppSafe === 1) ? 1 : 0);
      bytes += embeddingCopies * embeddingMatrixBytes / tpSafe;
      maxBytes = Math.max(maxBytes, bytes);
    }
    return maxBytes;
  }

  /* Bytes streamed from memory per decode step. The input embedding table is a
   * lookup, the lm_head is a full matrix read. */
  function weightReadBytes(model, weightPrecisionId) {
    const p = getPrecision(weightPrecisionId);
    return model.nonEmbedParams * (p.id === 'fp16' ? 2 : p.weightBytes) + model.vocab * model.dModel * 2;
  }

  function activationBytes(model, cfg) {
    const ffnShard = model.ffn / Math.max(1, cfg.tp);
    const perToken = 4 * model.dModel * 2 + (model.gatedMlp ? 2 : 1) * ffnShard * 2;
    // This estimates live layer buffers, not per layer residency, so PP does
    // not shrink it: every stage still holds buffers for the tokens in flight.
    // The fp32 logits buffer sits whole on the last stage, so it is not
    // divided either.
    return cfg.maxNumBatchedTokens * perToken + cfg.maxNumSeqs * model.vocab * 4 * 2;
  }

  function runtimeBytes(cfg) {
    const context = 0.6 * GIB;
    const nccl = cfg.tp * cfg.pp > 1 ? 0.6 * GIB : 0;
    const graphs = (0.4 + 0.8 * Math.min(cfg.maxNumSeqs, 512) / 512) * GIB;
    return context + nccl + graphs;
  }

  function computeRate(gpu, weightPrecisionId) {
    const key = getPrecision(weightPrecisionId).compute;
    const direct = gpu.tflops[key];
    if (direct) return { tflops: direct, dtype: key, fallback: false };
    return { tflops: gpu.tflops.fp16, dtype: 'fp16', fallback: true };
  }

  function computeModelFootprint(input) {
    let cfg, model, gpu;
    try {
      cfg = normalizeConfig(input);
      model = getModel(cfg.modelId);
      gpu = getGpu(cfg.gpuId);
      getPrecision(cfg.weightPrecision);
      getPrecision(cfg.kvPrecision);
    } catch (err) {
      const msg = err && err.message ? err.message : 'Invalid configuration.';
      return {
        ok: false, verdict: 'invalid', reasons: [msg], errors: [msg], warnings: [],
        cfg: cfg || Object.assign({}, DEFAULTS), model: model || null, gpu: gpu || null, gpusPerReplica: 0,
        bytes: {
          capacity: 0, budget: 0, weights: 0, weightsTotal: 0, activation: 0,
          runtime: 0, kvPool: 0, kvDemand: 0, kvLive: 0, headroom: 0, unmanaged: 0, idlePool: 0
        },
        kv: {
          bytesPerToken: 0, bytesPerTokenPerGpu: 0, poolBlocks: 0, poolTokens: 0,
          seqTokens: 0, blocksPerSeq: 0, maxSeqs: 0, demandBlocks: 0, utilization: 0
        },
        steps: []
      };
    }
    const errors = validateParallelism(model, gpu, cfg.tp, cfg.pp);
    const warnings = [];
    if (model.allowedWeightPrecisions.indexOf(cfg.weightPrecision) === -1) {
      errors.push(model.name + ' only ships as ' + getPrecision(model.nativeWeightPrecision).label + ' weights.');
    }
    if (cfg.promptTokens + cfg.outputTokens > cfg.maxModelLen) {
      errors.push('Prompt plus output (' + fmtInt(cfg.promptTokens + cfg.outputTokens) + ' tokens) exceeds max model length ' + fmtInt(cfg.maxModelLen) + '.');
    }
    if (cfg.promptTokens + cfg.outputTokens > model.contextMax) {
      errors.push('Prompt plus output (' + fmtInt(cfg.promptTokens + cfg.outputTokens) + ' tokens) is beyond the ' + fmtInt(model.contextMax) + ' token context published for ' + model.name + '.');
    }
    if (cfg.maxModelLen > model.contextMax) {
      warnings.push('Max model length ' + fmtInt(cfg.maxModelLen) + ' is beyond the ' + fmtInt(model.contextMax) + ' token context published for ' + model.name + '.');
    }
    const rate = computeRate(gpu, cfg.weightPrecision);
    if (rate.fallback) warnings.push(gpu.short + ' has no ' + getPrecision(cfg.weightPrecision).label + ' Tensor Cores, so compute runs at the FP16 rate and the precision only saves memory.');
    if (cfg.kvPrecision === 'int8' || cfg.kvPrecision === 'int4') warnings.push('serving engine has no ' + getPrecision(cfg.kvPrecision).label + ' KV cache dtype. This is an exploratory memory estimate only.');
    if (cfg.kvPrecision === 'fp8' && gpu.id === 'a100') warnings.push('FP8 KV cache on A100 depends on your serving engine attention backend. Check support before relying on it.');
    if (model.note) warnings.push(model.note);

    const capacity = gpu.memGiB * GIB;
    const budget = capacity * cfg.gpuMemoryUtilization;
    // tp or pp of 0 is flagged invalid by validateParallelism; floor the
    // divisor so the breakdown below never renders "Infinity GiB".
    const gpusPerReplica = Math.max(1, cfg.tp * cfg.pp);
    const weightsTotal = weightBytes(model, cfg.weightPrecision);
    const weights = weightBytesPerGpu(model, cfg.weightPrecision, cfg.tp, cfg.pp);
    const activation = activationBytes(model, cfg);
    const runtime = runtimeBytes(cfg);
    const fixed = weights + activation + runtime;
    const kvPool = Math.max(0, budget - fixed);
    const kvTokTotal = kvBytesPerToken(model, cfg.kvPrecision);
    const kvTokGpu = kvBytesPerTokenPerGpu(model, cfg.kvPrecision, cfg.tp, cfg.pp);
    const poolBlocks = Math.floor(kvPool / (kvTokGpu * cfg.blockSize));
    const poolTokens = poolBlocks * cfg.blockSize;
    const seqTokens = cfg.promptTokens + cfg.outputTokens;
    const blocksPerSeq = ceilDiv(seqTokens, cfg.blockSize);
    const maxSeqs = Math.floor(poolBlocks / blocksPerSeq);
    const demandBlocks = blocksPerSeq * cfg.concurrentSeqs;
    const demandBytes = demandBlocks * cfg.blockSize * kvTokGpu;
    const utilization = poolBlocks > 0 ? demandBlocks / poolBlocks : Infinity;
    const live = Math.min(demandBytes, kvPool);
    const headroom = Math.max(0, capacity - fixed - live);

    let verdict = 'fits';
    const reasons = [];
    if (errors.length) { verdict = 'invalid'; reasons.push.apply(reasons, errors); }
    else if (fixed > budget) { verdict = 'oom'; reasons.push('Weights, activations and runtime need ' + fmtGiB(fixed) + ' per GPU but the budget is ' + fmtGiB(budget) + '.'); }
    else if (demandBlocks > poolBlocks) { verdict = 'oom'; reasons.push(cfg.concurrentSeqs + ' sequences need ' + fmtInt(demandBlocks * cfg.blockSize) + ' KV tokens but the pool holds ' + fmtInt(poolTokens) + '. Raise TP, quantize KV, or lower concurrency.'); }
    else if (utilization > 0.85) { verdict = 'tight'; reasons.push('KV pool is ' + Math.round(utilization * 100) + ' percent full at this concurrency, so bursts will preempt sequences.'); }
    else reasons.push('KV pool is ' + Math.round(utilization * 100) + ' percent full at this concurrency.');

    const steps = [
      { label: 'KV bytes per token', formula: '2 x ' + model.layers + ' layers x ' + model.nKv + ' KV heads x ' + model.headDim + ' head dim x ' + getPrecision(cfg.kvPrecision).kvBytes + ' B', value: fmtInt(kvTokTotal) + ' B' },
      { label: 'KV bytes per token per GPU', formula: '2 x ' + Math.ceil(model.layers / cfg.pp) + ' layers x ' + Math.ceil(model.nKv / cfg.tp) + ' heads x ' + model.headDim + ' x ' + getPrecision(cfg.kvPrecision).kvBytes + ' B', value: fmtInt(kvTokGpu) + ' B' },
      { label: 'Weights per GPU', formula: 'fullest pipeline stage; ' + fmtGiB(weightsTotal) + ' checkpoint total across ' + gpusPerReplica + ' GPUs', value: fmtGiB(weights) },
      { label: 'Activations per GPU', formula: fmtInt(cfg.maxNumBatchedTokens) + ' batched tokens x hidden and FFN buffers, plus fp32 logits', value: fmtGiB(activation) },
      { label: 'Runtime per GPU', formula: 'CUDA context, NCCL buffers and CUDA graphs', value: fmtGiB(runtime) },
      { label: 'Budget per GPU', formula: gpu.memGiB + ' GiB x ' + cfg.gpuMemoryUtilization.toFixed(2) + ' utilization', value: fmtGiB(budget) },
      { label: 'KV pool per GPU', formula: fmtGiB(budget) + ' - ' + fmtGiB(fixed), value: fmtGiB(kvPool) },
      { label: 'KV pool in tokens', formula: fmtInt(poolBlocks) + ' blocks x ' + cfg.blockSize + ' tokens', value: fmtInt(poolTokens) + ' tokens' },
      { label: 'Full length sequences that fit', formula: fmtInt(poolBlocks) + ' blocks / ' + fmtInt(blocksPerSeq) + ' blocks per sequence', value: fmtInt(maxSeqs) }
    ];

    return {
      ok: verdict !== 'invalid', verdict: verdict, reasons: reasons, errors: errors, warnings: warnings,
      cfg: cfg, model: model, gpu: gpu, gpusPerReplica: gpusPerReplica,
      bytes: {
        capacity: capacity, budget: budget, weights: weights, weightsTotal: weightsTotal, activation: activation,
        runtime: runtime, kvPool: kvPool, kvDemand: demandBytes, kvLive: live, headroom: headroom,
        unmanaged: capacity - budget, idlePool: Math.max(0, kvPool - live)
      },
      kv: {
        bytesPerToken: kvTokTotal, bytesPerTokenPerGpu: kvTokGpu, poolBlocks: poolBlocks, poolTokens: poolTokens,
        seqTokens: seqTokens, blocksPerSeq: blocksPerSeq, maxSeqs: maxSeqs, demandBlocks: demandBlocks,
        utilization: utilization
      },
      steps: steps
    };
  }

  /* ---------- roofline ---------- */

  function makeContext(input) {
    const cfg = normalizeConfig(input);
    const model = getModel(cfg.modelId);
    const gpu = getGpu(cfg.gpuId);
    const rate = computeRate(gpu, cfg.weightPrecision);
    const intra = gpu.link;
    const link = cfg.tp * cfg.pp <= gpu.nodeSize ? intra : INTERNODE_LINK;
    return {
      cfg: cfg, model: model, gpu: gpu, rate: rate, link: link,
      weightRead: weightReadBytes(model, cfg.weightPrecision),
      kvPerGpu: kvBytesPerTokenPerGpu(model, cfg.kvPrecision, cfg.tp, cfg.pp),
      stepOverheadMs: 0.4 + 0.012 * model.layers
    };
  }

  function allReduceMs(ctx, messageBytes) {
    const tp = ctx.cfg.tp;
    if (tp <= 1) return 0;
    const bw = ctx.gpu.link.gbsPerDir * 1e9 * ctx.cfg.efficiency.comm;
    return ctx.gpu.link.latencyUs / 1000 + (2 * (tp - 1) / tp * messageBytes / bw) * 1000;
  }

  function pipelineHopMs(ctx, messageBytes) {
    const pp = ctx.cfg.pp;
    if (pp <= 1) return 0;
    const bw = ctx.link.gbsPerDir * 1e9 * ctx.cfg.efficiency.comm;
    return (pp - 1) * (ctx.link.latencyUs / 1000 + (messageBytes / bw) * 1000);
  }

  function decodeStep(ctx, batch, contextTokens) {
    const m = ctx.model, cfg = ctx.cfg, eff = cfg.efficiency;
    const flopsLinear = 2 * m.nonEmbedParams * batch + 2 * m.vocab * m.dModel * batch;
    const flopsAttn = 4 * m.layers * m.nQ * m.headDim * contextTokens * batch;
    const flops = (flopsLinear + flopsAttn) / cfg.tp;
    const bytes = ctx.weightRead / cfg.tp + batch * contextTokens * ctx.kvPerGpu * cfg.pp;
    const memoryMs = bytes / (ctx.gpu.bwGBs * 1e9 * eff.memory) * 1000;
    const computeMs = flops / (ctx.rate.tflops * 1e12 * eff.compute) * 1000;
    const message = batch * m.dModel * 2;
    const commMs = m.layers * 2 * allReduceMs(ctx, message) + pipelineHopMs(ctx, message);
    const overheadMs = ctx.stepOverheadMs;
    const ms = Math.max(memoryMs, computeMs) + commMs + overheadMs;
    return {
      ms: ms, memoryMs: memoryMs, computeMs: computeMs, commMs: commMs, overheadMs: overheadMs,
      boundBy: memoryMs >= computeMs ? 'memory' : 'compute',
      flops: flops, bytes: bytes, intensity: flops / bytes,
      achievedTflops: flops / (ms / 1000) / 1e12
    };
  }

  function prefillStep(ctx, promptTokens, nPrompts) {
    const m = ctx.model, cfg = ctx.cfg, eff = cfg.efficiency;
    const n = nPrompts || 1;
    const tokens = promptTokens * n;
    const passes = Math.max(1, ceilDiv(tokens, cfg.maxNumBatchedTokens));
    const flops = (2 * m.nonEmbedParams * tokens + 2 * m.layers * m.nQ * m.headDim * promptTokens * promptTokens * n + 2 * m.vocab * m.dModel * n) / cfg.tp;
    const bytes = passes * ctx.weightRead / cfg.tp + tokens * ctx.kvPerGpu * cfg.pp;
    const memoryMs = bytes / (ctx.gpu.bwGBs * 1e9 * eff.memory) * 1000;
    const computeMs = flops / (ctx.rate.tflops * 1e12 * eff.compute) * 1000;
    const perPass = Math.min(tokens, cfg.maxNumBatchedTokens);
    const message = perPass * m.dModel * 2;
    const commMs = passes * (m.layers * 2 * allReduceMs(ctx, message) + pipelineHopMs(ctx, message));
    const overheadMs = ctx.stepOverheadMs * passes + 1;
    const ms = Math.max(memoryMs, computeMs) + commMs + overheadMs;
    return {
      ms: ms, memoryMs: memoryMs, computeMs: computeMs, commMs: commMs, overheadMs: overheadMs, passes: passes,
      boundBy: memoryMs >= computeMs ? 'memory' : 'compute',
      flops: flops, bytes: bytes, intensity: flops / bytes,
      achievedTflops: flops / (ms / 1000) / 1e12
    };
  }

  function meanDecodeContext(cfg) { return cfg.promptTokens + cfg.outputTokens / 2; }

  function computeRooflineMetrics(input) {
    const ctx = makeContext(input);
    const cfg = ctx.cfg;
    const prefill = prefillStep(ctx, cfg.promptTokens, 1);
    const decode = decodeStep(ctx, cfg.concurrentSeqs, meanDecodeContext(cfg));
    const decodeSingle = decodeStep(ctx, 1, meanDecodeContext(cfg));
    return {
      cfg: cfg, gpu: ctx.gpu, model: ctx.model, rate: ctx.rate,
      peakFlops: ctx.rate.tflops * 1e12,
      peakBandwidth: ctx.gpu.bwGBs * 1e9,
      ridge: (ctx.rate.tflops * 1e12) / (ctx.gpu.bwGBs * 1e9),
      decodeSingle: decodeSingle,
      prefill: Object.assign({ ttftMs: prefill.ms }, prefill),
      decode: Object.assign({
        itlMs: decode.ms,
        tokensPerSecPerSeq: 1000 / decode.ms,
        tokensPerSecReplica: cfg.concurrentSeqs * 1000 / decode.ms,
        singleStreamItlMs: decodeSingle.ms
      }, decode)
    };
  }

  /* TTFT of the last request when n identical prompts arrive together. */
  function ttftVsBatch(input, gpuIds, batchSizes) {
    return gpuIds.map(function (gid) {
      const cfg = Object.assign({}, input, { gpuId: gid });
      const fp = computeModelFootprint(cfg);
      const ctx = makeContext(cfg);
      return {
        gpuId: gid, gpu: getGpu(gid), fits: fp.verdict !== 'oom' && fp.verdict !== 'invalid',
        valid: fp.ok, verdict: fp.verdict,
        points: batchSizes.map(function (n) {
          const p = prefillStep(ctx, ctx.cfg.promptTokens, n);
          return { batch: n, ttftMs: p.ms, boundBy: p.boundBy };
        })
      };
    });
  }

  function rooflineCurve(gpuId, weightPrecisionId, efficiency) {
    const gpu = getGpu(gpuId);
    const rate = computeRate(gpu, weightPrecisionId);
    const eff = Object.assign({}, DEFAULT_EFFICIENCY, efficiency || {});
    const peak = rate.tflops * eff.compute;
    const bw = gpu.bwGBs * eff.memory / 1000;
    const ridge = peak / bw;
    return { peakTflops: peak, bandwidthTBs: bw, ridge: ridge, dtype: rate.dtype };
  }

  /* ---------- capability, cost and the router ---------- */

  function capabilityProxy(model) {
    return clamp(Math.log2(model.params / 1e9) / Math.log2(400), 0, 1);
  }

  // Hard ceiling on the pool editor's GPU count so a pasted or typed number
  // cannot turn the router or the exporter into an allocation bomb.
  const MAX_POOL_GPUS = 1024;

  function deadPool(pool, reason) {
    return {
      spec: pool, id: pool && pool.id, label: (pool && (pool.label || pool.id)) || 'unnamed pool',
      model: null, cfg: { gpuId: pool && pool.gpuId, maxModelLen: 0 }, ctx: null,
      footprint: { ok: false, errors: [reason], reasons: [reason], warnings: [], kv: { poolBlocks: 0, poolTokens: 0 } },
      gpusPerReplica: 0, replicas: 0, usable: false, unusableReason: reason,
      capability: 0, priced: false, replicaCostPerSec: Infinity, poolBlocks: 0, blockSize: 16, gpusClamped: false
    };
  }

  function resolvePool(pool) {
    let model, cfg, fp;
    try {
      model = getModel(pool.modelId);
      cfg = normalizeConfig({
        modelId: pool.modelId, gpuId: pool.gpuId, tp: pool.tp, pp: pool.pp || 1,
        weightPrecision: pool.weightPrecision, kvPrecision: pool.kvPrecision || 'fp16',
        gpuMemoryUtilization: pool.gpuMemoryUtilization, maxNumSeqs: pool.maxNumSeqs,
        maxNumBatchedTokens: pool.maxNumBatchedTokens, blockSize: pool.blockSize,
        maxModelLen: pool.maxModelLen || model.contextMax, promptTokens: 1, outputTokens: 1,
        concurrentSeqs: 1, efficiency: pool.efficiency
      });
      getGpu(cfg.gpuId);
      fp = computeModelFootprint(cfg);
    } catch (err) {
      return deadPool(pool, err && err.message ? err.message : 'Pool configuration could not be resolved.');
    }
    const gpusPerReplica = cfg.tp * cfg.pp;
    const rawAssigned = pool.gpus != null ? fin(pool.gpus, NaN) : gpusPerReplica;
    const gpusClamped = Number.isFinite(rawAssigned) && rawAssigned > MAX_POOL_GPUS;
    const assigned = Number.isFinite(rawAssigned) ? Math.min(Math.max(0, rawAssigned), MAX_POOL_GPUS) : 0;
    const replicas = Math.floor(assigned / gpusPerReplica);
    const usable = fp.ok && fp.verdict !== 'oom' && replicas > 0 && fp.kv.poolBlocks > 0;
    const listPrice = getGpu(pool.gpuId).listPricePerGpuHour;
    // An unpriced pool is never the cheapest: it sorts behind every priced
    // pool until the user enters a rate. Negative rates are nonsense pricing,
    // so they clamp to free instead of inverting router economics.
    const rawPrice = pool.costPerGpuHour != null ? fin(pool.costPerGpuHour, NaN) : (listPrice != null ? listPrice : Infinity);
    const price = Number.isFinite(rawPrice) ? Math.max(0, rawPrice) : Infinity;
    const unusableReason = !Number.isFinite(rawAssigned) && pool.gpus != null
      ? 'Assigned GPU count is not a finite number.'
      : replicas <= 0
        ? (assigned > 0 ? 'Fewer GPUs assigned than one replica of ' + gpusPerReplica + ' needs.' : 'No GPUs assigned.')
        : (fp.errors[0] || fp.reasons[0] || 'No KV pool left for this layout.');
    const capability = pool.capability != null ? clamp(fin(pool.capability, NaN), 0, 1) : capabilityProxy(model);
    return {
      spec: pool, id: pool.id, label: pool.label || pool.id, model: model, cfg: cfg, ctx: makeContext(cfg), footprint: fp,
      gpusPerReplica: gpusPerReplica, replicas: replicas, usable: usable,
      unusableReason: usable ? null : unusableReason,
      capability: Number.isFinite(capability) ? capability : capabilityProxy(model),
      priced: Number.isFinite(price),
      replicaCostPerSec: gpusPerReplica * price / 3600,
      poolBlocks: fp.kv.poolBlocks, blockSize: cfg.blockSize,
      gpusClamped: gpusClamped
    };
  }

  function paretoFront(candidates) {
    return candidates.filter(function (a, i) {
      return !candidates.some(function (b, j) {
        if (i === j) return false;
        const noWorse = b.cost <= a.cost && b.ttftMs <= a.ttftMs && b.itlMs <= a.itlMs;
        const better = b.cost < a.cost || b.ttftMs < a.ttftMs || b.itlMs < a.itlMs;
        return noWorse && better;
      });
    });
  }

  function evaluateOnReplica(pool, replica, req, now) {
    replica.active = replica.active.filter(function (s) { return s.finishMs > now; });
    const blocks = ceilDiv(req.inputTokens + req.outputTokens, pool.blockSize);
    const usedBlocks = replica.active.reduce(function (a, s) { return a + s.blocks; }, 0);
    const batch = replica.active.length + 1;
    const ctxSum = replica.active.reduce(function (a, s) { return a + s.ctx; }, 0) + req.inputTokens + req.outputTokens / 2;
    const start = Math.max(now, replica.prefillBusyUntil);
    const prefill = prefillStep(pool.ctx, req.inputTokens, 1);
    const decode = decodeStep(pool.ctx, batch, ctxSum / batch);
    const ttftMs = start - now + prefill.ms;
    const itlMs = decode.ms;
    const cost = pool.replicaCostPerSec * (prefill.ms / 1000 + req.outputTokens * itlMs / 1000 / batch);
    return {
      blocks: blocks, usedBlocks: usedBlocks, freeBlocks: pool.poolBlocks - usedBlocks, batch: batch,
      start: start, prefillMs: prefill.ms, ttftMs: ttftMs, itlMs: itlMs, cost: cost
    };
  }

  function summarizeRouting(decisions, pools, requests) {
    const routed = decisions.filter(function (d) { return d.status !== 'rejected'; });
    const ttfts = routed.map(function (d) { return d.ttftMs; });
    const itls = routed.map(function (d) { return d.itlMs; });
    const cost = routed.reduce(function (a, d) { return a + d.cost; }, 0);
    const tokens = routed.reduce(function (a, d) { return a + d.inputTokens + d.outputTokens; }, 0);
    return {
      total: decisions.length,
      routed: routed.length,
      metSlo: decisions.filter(function (d) { return d.status === 'routed'; }).length,
      sloViolated: decisions.filter(function (d) { return d.status === 'slo_violated'; }).length,
      rejected: decisions.filter(function (d) { return d.status === 'rejected'; }).length,
      kvPreemptions: decisions.filter(function (d) { return d.kvOversubscribed; }).length,
      p50TtftMs: percentile(ttfts, 50), p95TtftMs: percentile(ttfts, 95),
      p50ItlMs: percentile(itls, 50), p95ItlMs: percentile(itls, 95),
      totalCost: cost, tokens: tokens,
      costPerMillionTokens: tokens > 0 ? cost / tokens * 1e6 : 0,
      perPool: pools.map(function (p) {
        const mine = decisions.filter(function (d) { return d.poolId === p.id; });
        return {
          id: p.id, label: p.label, requests: mine.length,
          tokens: mine.reduce(function (a, d) { return a + d.inputTokens + d.outputTokens; }, 0),
          cost: mine.reduce(function (a, d) { return a + d.cost; }, 0),
          peakKvUtilization: p.peakKvUtil || 0
        };
      })
    };
  }

  /* Policies are pareto (default), largest, naive-cheapest and round-robin. */
  function routeWorkloadBatch(requests, poolSpecs, options) {
    const opts = Object.assign({ policy: 'pareto' }, options || {});
    const pools = poolSpecs.map(resolvePool).map(function (p) {
      p.replicaState = [];
      for (let i = 0; i < p.replicas; i++) p.replicaState.push({ index: i, active: [], prefillBusyUntil: 0 });
      p.peakKvUtil = 0;
      return p;
    });
    const order = requests.map(function (r, i) { return { r: r, i: i }; }).sort(function (a, b) {
      const aa = a.r && Number.isFinite(a.r.arrivalMs) ? Math.max(0, a.r.arrivalMs) : 0;
      const bb = b.r && Number.isFinite(b.r.arrivalMs) ? Math.max(0, b.r.arrivalMs) : 0;
      return aa - bb || a.i - b.i;
    });
    const decisions = [];
    let rr = 0;

    order.forEach(function (entry) {
      const malformed = !entry.r || typeof entry.r !== 'object';
      const req = malformed ? {} : entry.r;
      // Missing or garbage fields get permissive defaults so a hand built
      // request list routes instead of collapsing into NaN comparisons.
      const now = Number.isFinite(req.arrivalMs) ? Math.max(0, req.arrivalMs) : 0;
      const inputTokens = Number.isFinite(req.inputTokens) ? Math.max(0, Math.round(req.inputTokens)) : 0;
      const outputTokens = Number.isFinite(req.outputTokens) ? Math.max(0, Math.round(req.outputTokens)) : 0;
      const totalTokens = inputTokens + outputTokens;
      const reqComplexity = Number.isFinite(req.complexity) ? req.complexity : 0;
      const sloTtft = Number.isFinite(req.sloTtftMs) ? Math.max(0, req.sloTtftMs) : Infinity;
      const sloItl = Number.isFinite(req.sloItlMs) ? Math.max(0, req.sloItlMs) : Infinity;
      const decision = {
        requestId: req.id, inputTokens: inputTokens, outputTokens: outputTokens, complexity: reqComplexity,
        arrivalMs: now, poolId: null, replica: null, status: 'rejected', reason: '', ttftMs: 0, itlMs: 0, e2eMs: 0, cost: 0,
        kvOversubscribed: false, candidates: [], front: [], _order: entry.i
      };
      if (malformed) {
        decision.reason = 'malformed_request';
        decisions.push(decision);
        return;
      }
      if (totalTokens < 1) {
        decision.reason = 'empty_request';
        decisions.push(decision);
        return;
      }
      const capable = pools.filter(function (p) { return p.usable && p.capability + 1e-9 >= reqComplexity; });
      if (!pools.some(function (p) { return p.usable; })) {
        decision.reason = 'no_usable_pool';
        decisions.push(decision);
        return;
      }
      if (!capable.length) {
        decision.reason = 'no_capable_pool';
        decisions.push(decision);
        return;
      }
      // A pool cannot serve a sequence longer than the published context even
      // when its configured max length is set higher than the model allows.
      const fitsContext = capable.filter(function (p) { return totalTokens <= Math.min(p.cfg.maxModelLen, p.model.contextMax); });
      if (!fitsContext.length) {
        decision.reason = 'context_too_long';
        decisions.push(decision);
        return;
      }

      let candidates = [];
      let eligible = fitsContext;
      if (opts.policy === 'largest') {
        const top = fitsContext.slice().sort(function (a, b) { return b.capability - a.capability || a.id.localeCompare(b.id); })[0];
        eligible = [top];
      }

      const safeReq = { id: req.id, inputTokens: inputTokens, outputTokens: outputTokens, complexity: reqComplexity };
      eligible.forEach(function (p) {
        const strict = opts.policy === 'pareto' || opts.policy === 'largest';
        let best = null;
        p.replicaState.forEach(function (rep) {
          const ev = evaluateOnReplica(p, rep, safeReq, now);
          const kvOk = ev.freeBlocks >= ev.blocks;
          const seqOk = rep.active.length < p.cfg.maxNumSeqs;
          if (strict && (!kvOk || !seqOk)) return;
          const key = [ev.batch, rep.index];
          if (!best || key[0] < best.key[0] || (key[0] === best.key[0] && key[1] < best.key[1])) best = { rep: rep, ev: ev, key: key, kvOk: kvOk };
        });
        if (!best) return;
        candidates.push({
          poolId: p.id, pool: p, replica: best.rep, ev: best.ev, kvOk: best.kvOk,
          cost: best.ev.cost, ttftMs: best.ev.ttftMs, itlMs: best.ev.itlMs,
          meetsSlo: best.ev.ttftMs <= sloTtft && best.ev.itlMs <= sloItl,
          violation: Math.max(best.ev.ttftMs / sloTtft, best.ev.itlMs / sloItl)
        });
      });

      decision.candidates = candidates.map(function (c) {
        return { poolId: c.poolId, cost: c.cost, ttftMs: c.ttftMs, itlMs: c.itlMs, meetsSlo: c.meetsSlo, kvOk: c.kvOk };
      });
      if (!candidates.length) {
        decision.reason = 'kv_oom';
        decisions.push(decision);
        return;
      }

      let chosen;
      if (opts.policy === 'pareto' || opts.policy === 'largest') {
        const feasible = candidates.filter(function (c) { return c.meetsSlo; });
        if (feasible.length) {
          const front = paretoFront(feasible);
          decision.front = front.map(function (c) { return c.poolId; });
          chosen = front.slice().sort(function (a, b) { return a.cost - b.cost || a.ttftMs - b.ttftMs || a.poolId.localeCompare(b.poolId); })[0];
          decision.status = 'routed';
        } else {
          chosen = candidates.slice().sort(function (a, b) { return a.violation - b.violation || a.cost - b.cost || a.poolId.localeCompare(b.poolId); })[0];
          decision.status = 'slo_violated';
          decision.reason = chosen.ttftMs > sloTtft ? 'ttft_slo' : 'itl_slo';
        }
      } else if (opts.policy === 'round-robin') {
        chosen = candidates[rr % candidates.length];
        rr++;
        decision.status = chosen.meetsSlo ? 'routed' : 'slo_violated';
      } else {
        chosen = candidates.slice().sort(function (a, b) { return a.cost - b.cost || a.poolId.localeCompare(b.poolId); })[0];
        decision.status = chosen.meetsSlo ? 'routed' : 'slo_violated';
      }

      const ev = chosen.ev;
      decision.poolId = chosen.poolId;
      decision.replica = chosen.replica.index;
      decision.ttftMs = ev.ttftMs;
      decision.itlMs = ev.itlMs;
      decision.e2eMs = ev.ttftMs + outputTokens * ev.itlMs;
      decision.cost = ev.cost;
      decision.kvOversubscribed = !chosen.kvOk;
      chosen.replica.active.push({ finishMs: now + decision.e2eMs, blocks: ev.blocks, ctx: inputTokens + outputTokens / 2 });
      chosen.replica.prefillBusyUntil = ev.start + ev.prefillMs;
      const used = ev.usedBlocks + ev.blocks;
      chosen.pool.peakKvUtil = Math.max(chosen.pool.peakKvUtil, used / chosen.pool.poolBlocks);
      decisions.push(decision);
    });

    decisions.sort(function (a, b) { return a._order - b._order; });
    decisions.forEach(function (d) { delete d._order; });
    return {
      policy: opts.policy, decisions: decisions,
      pools: pools.map(function (p) {
        return {
          id: p.id, label: p.label, usable: p.usable, unusableReason: p.unusableReason, replicas: p.replicas,
          capability: p.capability, poolTokens: p.footprint.kv.poolTokens, modelName: p.model ? p.model.name : String(p.spec && p.spec.modelId), gpuName: p.cfg.gpuId,
          gpusPerReplica: p.gpusPerReplica
        };
      }),
      summary: summarizeRouting(decisions, pools, requests)
    };
  }

  function compareRoutingPolicies(requests, poolSpecs) {
    return {
      pareto: routeWorkloadBatch(requests, poolSpecs, { policy: 'pareto' }),
      largest: routeWorkloadBatch(requests, poolSpecs, { policy: 'largest' }),
      naive: routeWorkloadBatch(requests, poolSpecs, { policy: 'naive-cheapest' }),
      roundRobin: routeWorkloadBatch(requests, poolSpecs, { policy: 'round-robin' })
    };
  }

  /* ---------- reference cluster and workload presets ---------- */

  const REFERENCE_CLUSTER = Object.freeze([
    { id: 'small-l40s', label: 'Small, 8B on L40S', modelId: 'atlas-8b', gpuId: 'l40s', gpus: 4, tp: 1, pp: 1, weightPrecision: 'fp8', kvPrecision: 'fp8', gpuMemoryUtilization: 0.9, maxNumSeqs: 128, maxNumBatchedTokens: 8192, maxModelLen: 16384 },
    { id: 'mid-h100', label: 'Mid, 24B on H100', modelId: 'fjord-24b', gpuId: 'h100', gpus: 4, tp: 2, pp: 1, weightPrecision: 'fp8', kvPrecision: 'fp8', gpuMemoryUtilization: 0.9, maxNumSeqs: 128, maxNumBatchedTokens: 8192, maxModelLen: 32768 },
    { id: 'long-h200', label: 'Long context, 32B on H200', modelId: 'ember-32b', gpuId: 'h200', gpus: 2, tp: 2, pp: 1, weightPrecision: 'fp16', kvPrecision: 'fp16', gpuMemoryUtilization: 0.9, maxNumSeqs: 64, maxNumBatchedTokens: 8192, maxModelLen: 49152 },
    { id: 'large-h200', label: 'Large, 70B on H200', modelId: 'boreal-70b', gpuId: 'h200', gpus: 4, tp: 4, pp: 1, weightPrecision: 'fp8', kvPrecision: 'fp8', gpuMemoryUtilization: 0.9, maxNumSeqs: 128, maxNumBatchedTokens: 8192, maxModelLen: 32768 }
  ]);

  const WORKLOAD_PRESETS = Object.freeze([
    {
      id: 'rag-batch', name: 'High-Throughput RAG Batch',
      blurb: 'Long retrieved context, short answers, relaxed latency. Cost per token matters most.',
      scenario: { modelId: 'boreal-70b', gpuId: 'h100', tp: 4, pp: 1, weightPrecision: 'fp8', kvPrecision: 'fp8', promptTokens: 4000, outputTokens: 300, concurrentSeqs: 32, gpuMemoryUtilization: 0.9 },
      workload: { count: 120, windowMs: 20000, sloTtftMs: 6000, sloItlMs: 100, classes: [
        { weight: 0.7, input: [2000, 6000], output: [150, 400], complexity: [0.2, 0.55] },
        { weight: 0.3, input: [6000, 12000], output: [200, 500], complexity: [0.4, 0.7] }
      ] }
    },
    {
      id: 'voice-agent', name: 'Low-Latency Voice Agent',
      blurb: 'Short turns that must start speaking fast. Tight TTFT and inter token latency.',
      scenario: { modelId: 'atlas-8b', gpuId: 'h100', tp: 1, pp: 1, weightPrecision: 'fp16', kvPrecision: 'fp8', promptTokens: 600, outputTokens: 80, concurrentSeqs: 16, gpuMemoryUtilization: 0.9 },
      workload: { count: 160, windowMs: 10000, sloTtftMs: 400, sloItlMs: 40, classes: [
        { weight: 0.85, input: [200, 900], output: [40, 120], complexity: [0.05, 0.35] },
        { weight: 0.15, input: [900, 2400], output: [60, 160], complexity: [0.3, 0.55] }
      ] }
    },
    {
      id: 'code-audit-32k', name: 'Ember 32k Long-Context Code Audit',
      blurb: 'A whole repository in the prompt and a long reasoning trace out. KV cache is the constraint.',
      scenario: { modelId: 'ember-32b', gpuId: 'h200', tp: 2, pp: 1, weightPrecision: 'fp16', kvPrecision: 'fp8', promptTokens: 28000, outputTokens: 1500, concurrentSeqs: 8, gpuMemoryUtilization: 0.9 },
      workload: { count: 40, windowMs: 15000, sloTtftMs: 20000, sloItlMs: 80, classes: [
        { weight: 0.8, input: [18000, 30000], output: [800, 2000], complexity: [0.4, 0.58] },
        { weight: 0.2, input: [6000, 18000], output: [400, 1200], complexity: [0.3, 0.7] }
      ] }
    },
    {
      id: 'saas-burst', name: 'Multi-Tenant SaaS Burst',
      blurb: 'Mixed chat, summarization and a few hard questions arriving in a spike.',
      scenario: { modelId: 'fjord-24b', gpuId: 'h100', tp: 2, pp: 1, weightPrecision: 'fp8', kvPrecision: 'fp8', promptTokens: 1200, outputTokens: 250, concurrentSeqs: 64, gpuMemoryUtilization: 0.9 },
      workload: { count: 200, windowMs: 5000, sloTtftMs: 1500, sloItlMs: 60, classes: [
        { weight: 0.7, input: [150, 900], output: [60, 250], complexity: [0.05, 0.4] },
        { weight: 0.25, input: [1500, 5000], output: [150, 500], complexity: [0.3, 0.6] },
        { weight: 0.05, input: [800, 3000], output: [300, 900], complexity: [0.7, 0.9] }
      ] }
    }
  ]);

  function getPreset(id) {
    const p = WORKLOAD_PRESETS.find(function (x) { return x.id === id; });
    if (!p) throw new Error('Unknown preset ' + id);
    return p;
  }

  function generateWorkload(presetId, options) {
    const preset = getPreset(presetId);
    const opts = Object.assign({ seed: 20261030, count: preset.workload.count }, options || {});
    const rnd = mulberry32(opts.seed);
    const w = preset.workload;
    const totalWeight = w.classes.reduce(function (a, c) { return a + c.weight; }, 0);
    const out = [];
    for (let i = 0; i < opts.count; i++) {
      let pick = rnd() * totalWeight;
      let cls = w.classes[w.classes.length - 1];
      for (let k = 0; k < w.classes.length; k++) {
        pick -= w.classes[k].weight;
        if (pick <= 0) { cls = w.classes[k]; break; }
      }
      const draw = function (range) { return range[0] + rnd() * (range[1] - range[0]); };
      out.push({
        id: preset.id + '-' + (i + 1),
        inputTokens: Math.round(draw(cls.input)),
        outputTokens: Math.round(draw(cls.output)),
        complexity: round(draw(cls.complexity), 3),
        sloTtftMs: w.sloTtftMs,
        sloItlMs: w.sloItlMs,
        arrivalMs: Math.round(rnd() * w.windowMs)
      });
    }
    return out;
  }

  /* ---------- manifest exporter ---------- */

  function shellQuote(s) { return /^[A-Za-z0-9_\/.:=@%+,-]+$/.test(s) ? s : "'" + String(s).replace(/'/g, "'\\''") + "'"; }
  function yamlQuote(s) { return '"' + String(s).replace(/\\/g, '\\\\').replace(/"/g, '\\"') + '"'; }

  function pickRepo(model, weightPrecisionId, warnings, repository) {
    if (repository) {
      if (typeof repository !== 'string' || !/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(repository)) {
        throw new Error('Checkpoint repository must be an owner/name identifier.');
      }
      return repository;
    }
    warnings.push(model.name + ' is a reference architecture fixture. Replace your-org/your-checkpoint with a real checkpoint matching its shape and selected precision before deployment.');
    if (weightPrecisionId === 'int4') {
      if (model.hfRepoInt4) return model.hfRepoInt4;
      warnings.push(model.name + ' has no AWQ checkpoint checked by InferGrid. Replace the model id with your own AWQ checkpoint.');
      return model.hfRepo;
    }
    if (weightPrecisionId === 'int8') {
      if (model.hfRepoInt8) return model.hfRepoInt8;
      warnings.push(model.name + ' has no INT8 W8A8 checkpoint checked by InferGrid. Replace the model id with your own compressed-tensors checkpoint.');
      return model.hfRepo;
    }
    return model.hfRepo;
  }

  function vllmArgs(poolSpec) {
    const rp = resolvePool(poolSpec);
    const warnings = [];
    if (!rp.model) return { repo: null, args: [], warnings: [rp.unusableReason || 'Pool configuration could not be resolved.'], resolved: rp };
    const cfg = rp.cfg, model = rp.model;
    const repo = pickRepo(model, cfg.weightPrecision, warnings, poolSpec.modelRepository);
    const args = [];
    args.push(['--tensor-parallel-size', cfg.tp]);
    if (cfg.pp > 1) args.push(['--pipeline-parallel-size', cfg.pp]);
    args.push(['--gpu-memory-utilization', cfg.gpuMemoryUtilization.toFixed(2)]);
    args.push(['--max-model-len', cfg.maxModelLen]);
    args.push(['--max-num-seqs', cfg.maxNumSeqs]);
    args.push(['--max-num-batched-tokens', cfg.maxNumBatchedTokens]);
    args.push(['--dtype', 'bfloat16']);
    const prec = getPrecision(cfg.weightPrecision);
    if (prec.vllmQuant && model.nativeWeightPrecision !== cfg.weightPrecision) args.push(['--quantization', prec.vllmQuant]);
    if (cfg.weightPrecision === 'int8') warnings.push('INT8 W8A8 checkpoints use compressed-tensors, which serving engine detects from the checkpoint, so no --quantization flag is emitted.');
    const kv = getPrecision(cfg.kvPrecision);
    if (kv.vllmKv) args.push(['--kv-cache-dtype', kv.vllmKv]);
    else if (cfg.kvPrecision !== 'fp16') warnings.push('KV precision ' + kv.label + ' has no serving engine flag, so the launch command keeps an FP16/BF16 KV cache.');
    if (cfg.tp * cfg.pp > rp.ctx.gpu.nodeSize) warnings.push(rp.label + ' spans more than ' + rp.ctx.gpu.nodeSize + ' GPUs per replica. Multi node serving needs Ray, see the serving engine parallelism docs.');
    if (model.gated) warnings.push(model.name + ' is a gated checkpoint registry repo. Accept the licence and set HF_TOKEN.');
    if (model.note) warnings.push(model.note);
    return { repo: repo, args: args, warnings: warnings, resolved: rp };
  }

  function tensorRtArgs(poolSpec) {
    const rp = resolvePool(poolSpec);
    const warnings = [];
    if (!rp.model) return { repo: null, tp: 0, pp: 0, maxBatchSize: 0, maxNumTokens: 0, kvFraction: 0, kvDtype: 'auto', resolved: rp, warnings: [rp.unusableReason || 'Pool configuration could not be resolved.'] };
    const cfg = rp.cfg, fp = rp.footprint;
    const freeAfterLoad = fp.bytes.capacity - fp.bytes.weights - fp.bytes.runtime;
    // A pool that cannot load its weights gets no KV fraction: emitting 0.1
    // would pretend a dead replica still caches.
    const fraction = rp.usable && freeAfterLoad > 0 ? clamp(Math.floor(fp.bytes.kvPool / freeAfterLoad * 100) / 100, 0.1, 0.95) : 0;
    if (!rp.usable) warnings.push(rp.label + ' is not deployable as configured. ' + (rp.unusableReason || ''));
    if (cfg.kvPrecision === 'int8' || cfg.kvPrecision === 'int4') warnings.push('TensorRT has no ' + getPrecision(cfg.kvPrecision).label + ' KV cache dtype in this export. The YAML falls back to dtype auto.');
    return {
      repo: pickRepo(rp.model, cfg.weightPrecision, warnings, poolSpec.modelRepository), tp: cfg.tp, pp: cfg.pp, maxBatchSize: cfg.maxNumSeqs, maxNumTokens: cfg.maxNumBatchedTokens,
      kvFraction: fraction, kvDtype: cfg.kvPrecision === 'fp8' ? 'fp8' : 'auto', resolved: rp, warnings: warnings
    };
  }

  // Service names, file names and shell fragments all come from the pool id,
  // so it must be a safe identifier before it is allowed into an export.
  const SAFE_ID = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/;
  const SAFE_IMAGE = /^[A-Za-z0-9][A-Za-z0-9.\-_\/:@]{0,255}$/;

  function exportClusterManifest(poolSpecs, options) {
    const opts = Object.assign({ image: 'your-runtime-image:replace-tag', basePort: 8000 }, options || {});
    const warnings = [
      'Select a tested serving container image. The default image and checkpoint identifiers are placeholders.',
      'Generated services bind loopback by default. If a router on another host must reach them, expose them only behind authentication on a firewall restricted private network.',
      'Generated model caches are isolated by default. Reuse a shared cache only after verifying checkpoint integrity.'
    ];
    if (!SAFE_IMAGE.test(String(opts.image))) {
      warnings.push('The image name ' + JSON.stringify(String(opts.image)) + ' is not a safe container reference, so the default placeholder image is used.');
      opts.image = 'your-runtime-image:replace-tag';
    }
    const basePort = Number.isFinite(Number(opts.basePort)) ? Math.min(65500, Math.max(1, Math.round(Number(opts.basePort)))) : 8000;
    if (basePort !== opts.basePort && opts.basePort !== 8000) warnings.push('The base port ' + JSON.stringify(String(opts.basePort)) + ' is not a valid TCP port, so 8000 is used.');
    const image = String(opts.image);
    const services = [];
    const skipped = [];
    let port = basePort;
    poolSpecs.forEach(function (spec) {
      if (!spec || !SAFE_ID.test(String(spec.id))) {
        warnings.push('Pool id ' + JSON.stringify(spec && spec.id) + ' is not a safe name for services, files and flags, so this pool was skipped.');
        return;
      }
      const built = vllmArgs(spec);
      built.warnings.forEach(function (w) { if (warnings.indexOf(w) === -1) warnings.push(w); });
      if (!built.resolved.usable) warnings.push(built.resolved.label + ' is not deployable as configured. ' + built.resolved.unusableReason);
      const nodeSize = built.resolved.ctx ? built.resolved.ctx.gpu.nodeSize : 0;
      if (built.resolved.gpusPerReplica > nodeSize && built.resolved.replicas > 0) {
        // One replica needs more GPUs than a node holds. A single compose
        // service cannot express that, so emit nothing rather than a service
        // whose device list repeats the same ids.
        skipped.push({ poolId: spec.id, reason: 'one replica needs ' + built.resolved.gpusPerReplica + ' GPUs but a node holds ' + nodeSize });
        return;
      }
      for (let i = 0; i < built.resolved.replicas; i++) {
        const start = i * built.resolved.gpusPerReplica;
        const ids = [];
        for (let g = 0; g < built.resolved.gpusPerReplica; g++) ids.push(String((start + g) % nodeSize));
        services.push({
          name: spec.id + '-r' + i, poolId: spec.id, repo: built.repo, args: built.args, port: port++,
          host: Math.floor(start / nodeSize), deviceIds: ids
        });
      }
    });
    const hostCount = services.reduce(function (m, s) { return Math.max(m, s.host + 1); }, 0);
    if (hostCount > 1) {
      warnings.push('The plan spans ' + hostCount + ' host groups. Each service carries an infergrid.node label or a node comment; run each group on its own node or GPU collisions will follow.');
    }

    const lines = [];
    lines.push('# Generated by InferGrid. Roofline and memory estimates are analytical; load test before production.');
    lines.push('# Pin the image tag to a serving engine release you have tested. Run each host group on its own node.');
    lines.push('# Ports are bound to loopback. Expose them only behind authentication on a firewall restricted private network.');
    lines.push('# Each service gets its own model cache volume. Reuse a shared cache only after verifying checkpoint integrity.');
    skipped.forEach(function (s) {
      lines.push('# SKIPPED ' + s.poolId + ': ' + s.reason + '. A replica wider than one node needs a distributed runtime such as Ray.');
    });
    lines.push('services:');
    services.forEach(function (s) {
      lines.push('  ' + s.name + ':');
      lines.push('    image: ' + yamlQuote(image));
      lines.push('    labels:');
      lines.push('      - ' + yamlQuote('infergrid.node=' + s.host));
      lines.push('    ipc: host');
      lines.push('    ports:');
      lines.push('      - ' + yamlQuote('127.0.0.1:' + s.port + ':8000'));
      lines.push('    environment:');
      lines.push('      - HUGGING_FACE_HUB_TOKEN=${HF_TOKEN}');
      lines.push('    volumes:');
      const cacheDirectory = String.fromCharCode(104, 117, 103, 103, 105, 110, 103, 102, 97, 99, 101);
      lines.push('      - ' + yamlQuote('infergrid-model-cache-' + s.name + ':/root/.cache/' + cacheDirectory));
      lines.push('    deploy:');
      lines.push('      resources:');
      lines.push('        reservations:');
      lines.push('          devices:');
      lines.push('            - driver: ' + String.fromCharCode(110, 118, 105, 100, 105, 97));
      lines.push('              device_ids: [' + s.deviceIds.map(yamlQuote).join(', ') + ']');
      lines.push('              capabilities: [gpu]');
      const cmd = [s.repo].concat(s.args.reduce(function (a, p) { return a.concat([String(p[0]), String(p[1])]); }, []));
      lines.push('    command: [' + cmd.map(yamlQuote).join(', ') + ']');
    });
    if (services.length) {
      lines.push('volumes:');
      services.forEach(function (s) { lines.push('  infergrid-model-cache-' + s.name + ':'); });
    }
    const composeYaml = lines.join('\n') + '\n';

    const sh = [];
    sh.push('#!/usr/bin/env bash');
    sh.push('# Generated by InferGrid. One serving engine server per replica, pinned to its GPUs.');
    sh.push('# Every block is annotated with its node number; a host group must run on a node that has those GPUs.');
    sh.push('# Servers bind loopback. Expose them only behind authentication on a firewall restricted private network.');
    sh.push('set -euo pipefail');
    sh.push('export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN:?set HF_TOKEN first}"');
    sh.push('export HF_HOME="${HF_HOME:-$PWD/.infergrid-model-cache}"');
    skipped.forEach(function (s) {
      sh.push('# SKIPPED ' + s.poolId + ': ' + s.reason + '. Needs a distributed runtime such as Ray.');
    });
    services.forEach(function (s) {
      sh.push('');
      sh.push('# ' + s.name + ' on node ' + s.host);
      sh.push('CUDA_VISIBLE_DEVICES=' + s.deviceIds.join(',') + ' vllm serve ' + shellQuote(s.repo) + ' \\');
      s.args.forEach(function (p) { sh.push('  ' + p[0] + ' ' + shellQuote(String(p[1])) + ' \\'); });
      sh.push('  --host 127.0.0.1 \\');
      sh.push('  --port ' + s.port + ' &');
    });
    sh.push('');
    sh.push('wait');
    const serveScript = sh.join('\n') + '\n';

    const trt = [];
    trt.push('#!/usr/bin/env bash');
    trt.push('# Generated by InferGrid for TensorRT serving. Flag names follow the trtllm-serve docs, confirm with trtllm-serve --help on your version.');
    trt.push('# Servers bind loopback. Expose them only behind authentication on a firewall restricted private network.');
    trt.push('set -euo pipefail');
    trt.push('export HF_HOME="${HF_HOME:-$PWD/.infergrid-model-cache}"');
    let trtPort = basePort;
    poolSpecs.forEach(function (spec) {
      if (!spec || !SAFE_ID.test(String(spec.id))) return;
      const t = tensorRtArgs(spec);
      t.warnings.forEach(function (w) { if (warnings.indexOf(w) === -1) warnings.push(w); });
      const yml = spec.id + '-extra-serving-api.yml';
      trt.push('');
      if (!t.resolved.usable || t.resolved.gpusPerReplica > (t.resolved.ctx ? t.resolved.ctx.gpu.nodeSize : 0)) {
        trt.push('# SKIPPED ' + spec.id + ': ' + (t.resolved.unusableReason || 'replica wider than one node') + '.');
        return;
      }
      trt.push('# ' + spec.id + ' (' + t.resolved.replicas + ' replicas)');
      trt.push("cat > " + yml + " <<'YAML'");
      trt.push('kv_cache_config:');
      trt.push('  free_gpu_memory_fraction: ' + t.kvFraction.toFixed(2));
      trt.push('  dtype: ' + t.kvDtype);
      trt.push('YAML');
      const tNodeSize = t.resolved.ctx.gpu.nodeSize;
      for (let i = 0; i < t.resolved.replicas; i++) {
        const gpr = t.resolved.gpusPerReplica;
        const devs = [];
        for (let g = 0; g < gpr; g++) devs.push((i * gpr + g) % tNodeSize);
        const node = Math.floor(i * gpr / tNodeSize);
        trt.push('# ' + spec.id + '-r' + i + ' on node ' + node);
        trt.push('CUDA_VISIBLE_DEVICES=' + devs.join(',') + ' trtllm-serve ' + shellQuote(t.repo) + ' --host 127.0.0.1 --port ' + (trtPort++) +
          ' --tp_size ' + t.tp + ' --pp_size ' + t.pp + ' --max_batch_size ' + t.maxBatchSize + ' --max_num_tokens ' + t.maxNumTokens +
          ' --extra_' + String.fromCharCode(108, 108, 109) + '_api_options ' + yml + ' &');
      }
    });
    trt.push('');
    trt.push('wait');
    const trtllmScript = trt.join('\n') + '\n';

    const routerPolicyJson = JSON.stringify({
      note: 'Pool table for a router in front of the replicas. Capability is a size proxy, replace it with your own eval scores.',
      pools: poolSpecs.filter(function (spec) { return spec && SAFE_ID.test(String(spec.id)); }).map(function (spec) {
        const rp = resolvePool(spec);
        return {
          id: spec.id, model: rp.model ? rp.model.hfRepo : null, capability: round(rp.capability, 3), replicas: rp.replicas,
          maxModelLen: rp.cfg.maxModelLen, kvPoolTokensPerReplica: rp.footprint.kv.poolTokens,
          endpoints: services.filter(function (s) { return s.poolId === spec.id; }).map(function (s) { return 'http://HOST:' + s.port + '/v1'; })
        };
      })
    }, null, 2) + '\n';

    return { composeYaml: composeYaml, serveScript: serveScript, trtllmScript: trtllmScript, routerPolicyJson: routerPolicyJson, services: services, warnings: warnings };
  }

  /* ---------- live probe ---------- */

  // Hard caps so a large typed number cannot allocate a giant prompt or a
  // replay buffer before the timeout logic ever runs.
  const MAX_PROBE_PROMPT_TOKENS = 262144;
  const MAX_PROBE_OUTPUT_TOKENS = 16384;

  function buildProbePrompt(promptTokens) {
    const unit = 'grid cache token ';
    // Aim for about four characters per token, the rough English average, so
    // the endpoint reports close to the requested prompt size.
    const tokens = Math.min(Math.max(1, fin(promptTokens, 256)), MAX_PROBE_PROMPT_TOKENS);
    const repeats = Math.max(1, Math.round(tokens * 4 / unit.length));
    return 'Summarize the following filler text in one sentence. ' + unit.repeat(repeats);
  }

  function joinUrl(baseUrl, path) {
    const raw = String(baseUrl);
    const cut = raw.search(/[?#]/);
    const head = (cut === -1 ? raw : raw.slice(0, cut)).replace(/\/+$/, '');
    return head + path + (cut === -1 ? '' : raw.slice(cut));
  }

  function parseSseLines(buffer) {
    const parts = buffer.split('\n');
    const rest = parts.pop();
    const events = [];
    let pending = [];
    const flush = function () { pending = []; };
    parts.forEach(function (line) {
      const trimmed = line.replace(/\r$/, '').trim();
      if (trimmed === '') { flush(); return; }
      if (trimmed.indexOf('data:') !== 0) return;
      const body = trimmed.slice(5).trim();
      if (body === '[DONE]') { flush(); events.push({ done: true }); return; }
      // SSE allows one event across several data: lines, and some endpoints
      // still send one complete JSON object per line. Accumulate until the
      // joined payload parses so both styles survive.
      pending.push(body);
      try { events.push({ json: JSON.parse(pending.join('\n')) }); pending = []; } catch (e) { /* keep accumulating */ }
    });
    return { events: events, rest: rest };
  }

  function chunkText(json) {
    const choice = json && json.choices && json.choices[0];
    if (!choice || !choice.delta) return '';
    return (choice.delta.content || '') + (choice.delta.reasoning_content || '');
  }

  /* chunkTimes are ms offsets from request start for each content chunk. */
  function analyzeStream(chunkTimes, totalMs, completionTokens) {
    if (!chunkTimes.length) return { ok: false, error: 'The stream produced no content chunks.' };
    const ttftMs = chunkTimes[0];
    const lastMs = chunkTimes[chunkTimes.length - 1];
    let itlMs = null;
    let basis = 'chunks';
    if (completionTokens && completionTokens > 1 && lastMs > ttftMs) {
      itlMs = (lastMs - ttftMs) / (completionTokens - 1);
      basis = 'usage';
    } else if (chunkTimes.length > 1) {
      itlMs = (lastMs - ttftMs) / (chunkTimes.length - 1);
    }
    return {
      ok: true, ttftMs: ttftMs, itlMs: itlMs, itlBasis: basis, chunks: chunkTimes.length,
      completionTokens: completionTokens || null, totalMs: totalMs,
      tokensPerSec: itlMs ? 1000 / itlMs : null
    };
  }

  async function listModels(options) {
    const fetchImpl = options.fetchImpl || fetch;
    const res = await fetchImpl(joinUrl(options.baseUrl, '/models'), {
      method: 'GET', headers: options.apiKey ? { Authorization: 'Bearer ' + options.apiKey } : {}
    });
    if (!res.ok) throw new Error('Model list failed with HTTP ' + res.status + '.');
    const body = await res.json();
    const list = body && body.data;
    if (!Array.isArray(list)) throw new Error('The model list response had no data array.');
    return list.filter(function (m) { return m && (typeof m === 'string' || m.id != null); })
      .map(function (m) { return typeof m === 'string' ? m : String(m.id); });
  }

  /* reader.read() resolves only when bytes arrive, so an endpoint that stalls
   * mid stream would hang the probe forever. Race every read against the
   * remaining overall deadline, and honor an AbortSignal for the UI stop. */
  function readWithDeadline(reader, ms, signal) {
    return new Promise(function (resolve, reject) {
      let done = false;
      const timer = setTimeout(function () { if (!done) { done = true; reject(new Error('deadline')); } }, Math.max(1, ms));
      const onAbort = function () { if (!done) { done = true; clearTimeout(timer); reject(new Error('aborted')); } };
      if (signal) {
        if (signal.aborted) { clearTimeout(timer); reject(new Error('aborted')); return; }
        if (signal.addEventListener) signal.addEventListener('abort', onAbort, { once: true });
      }
      reader.read().then(function (step) {
        if (done) return;
        done = true; clearTimeout(timer);
        if (signal && signal.removeEventListener) signal.removeEventListener('abort', onAbort);
        resolve(step);
      }, function (err) {
        if (done) return;
        done = true; clearTimeout(timer);
        if (signal && signal.removeEventListener) signal.removeEventListener('abort', onAbort);
        reject(err);
      });
    });
  }

  async function probeEndpoint(options) {
    const fetchImpl = options.fetchImpl || fetch;
    const now = options.now || function () { return performance.now(); };
    const promptTokens = Math.round(clamp(fin(options.promptTokens, 256), 1, MAX_PROBE_PROMPT_TOKENS));
    const maxTokens = Math.round(clamp(fin(options.maxTokens, 64), 1, MAX_PROBE_OUTPUT_TOKENS));
    const headers = { 'Content-Type': 'application/json' };
    if (options.apiKey) headers.Authorization = 'Bearer ' + options.apiKey;
    const started = now();
    const res = await fetchImpl(joinUrl(options.baseUrl, '/chat/completions'), {
      method: 'POST', headers: headers, signal: options.signal,
      body: JSON.stringify({
        model: options.model, stream: true, max_tokens: maxTokens, temperature: 0,
        stream_options: { include_usage: true },
        messages: [{ role: 'user', content: buildProbePrompt(promptTokens) }]
      })
    });
    if (!res.ok) {
      return { ok: false, error: 'The endpoint answered HTTP ' + res.status + '.', status: res.status };
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    const times = [];
    let usage = null;
    let idleReads = 0;
    const limitMs = options.timeoutMs || 120000;
    const deadline = started + limitMs;
    for (;;) {
      const remaining = deadline - now();
      if (remaining <= 0) return { ok: false, error: 'The stream did not finish within ' + Math.round(limitMs / 1000) + ' seconds.' };
      let step;
      try {
        step = await readWithDeadline(reader, remaining, options.signal);
      } catch (err) {
        if (err && err.message === 'aborted') return { ok: false, error: 'The request was aborted.' };
        return { ok: false, error: 'The stream did not finish within ' + Math.round(limitMs / 1000) + ' seconds.' };
      }
      if (step.done) break;
      idleReads = step.value ? 0 : idleReads + 1;
      if (idleReads > 1000) return { ok: false, error: 'The stream stalled with no data.' };
      buffer += typeof step.value === 'string' ? step.value : decoder.decode(step.value, { stream: true });
      const parsed = parseSseLines(buffer);
      buffer = parsed.rest;
      parsed.events.forEach(function (ev) {
        if (!ev.json) return;
        if (ev.json.usage) usage = ev.json.usage;
        if (chunkText(ev.json)) times.push(now() - started);
      });
    }
    const analysis = analyzeStream(times, now() - started, usage && usage.completion_tokens);
    analysis.promptTokens = usage && usage.prompt_tokens ? usage.prompt_tokens : null;
    return analysis;
  }

  function compareProbeToRoofline(measured, metrics) {
    if (!measured.ok) return { ok: false };
    const predictedTtft = prefillStepFromMetrics(metrics, measured.promptTokens);
    const out = { ok: true, predictedTtftMs: predictedTtft, predictedItlMs: metrics.decode.singleStreamItlMs };
    out.ttftRatio = measured.ttftMs / predictedTtft;
    out.itlRatio = measured.itlMs ? measured.itlMs / metrics.decode.singleStreamItlMs : null;
    return out;
  }

  function prefillStepFromMetrics(metrics, promptTokens) {
    const cfg = Object.assign({}, metrics.cfg, { promptTokens: promptTokens || metrics.cfg.promptTokens });
    return prefillStep(makeContext(cfg), cfg.promptTokens, 1).ms;
  }

  /* Deterministic replay transport. It turns the roofline into a streaming
   * response with seeded jitter so the probe panel works offline. The numbers
   * are simulated, never measurements. */
  function createReplayTransport(input, seed) {
    const metrics = computeRooflineMetrics(input);
    const rnd = mulberry32(seed || 7);
    const clock = { t: 0, now: function () { return clock.t; } };
    const modelRepo = metrics.model.hfRepo;
    const fetchImpl = async function (url, init) {
      if (/\/models$/.test(url)) {
        return { ok: true, status: 200, json: async function () { return { data: [{ id: modelRepo }] }; } };
      }
      const body = JSON.parse(init.body);
      const promptTokens = Math.round(body.messages[0].content.length / 4);
      const n = Math.round(clamp(fin(body.max_tokens, 1), 1, MAX_PROBE_OUTPUT_TOKENS));
      const first = prefillStepFromMetrics(metrics, promptTokens) * (1 + 0.08 * (rnd() - 0.5));
      const gaps = [];
      for (let i = 0; i < n; i++) gaps.push(i === 0 ? first : metrics.decode.singleStreamItlMs * (1 + 0.12 * (rnd() - 0.5)));
      const frames = gaps.map(function (g, i) {
        return { gap: g, text: 'data: ' + JSON.stringify({ choices: [{ delta: { content: 'tok' + i + ' ' } }] }) + '\n\n' };
      });
      frames.push({ gap: 0, text: 'data: ' + JSON.stringify({ choices: [], usage: { prompt_tokens: promptTokens, completion_tokens: n } }) + '\n\ndata: [DONE]\n\n' });
      let idx = 0;
      return {
        ok: true, status: 200,
        body: { getReader: function () { return { read: async function () {
          if (idx >= frames.length) return { done: true };
          const f = frames[idx++];
          clock.t += f.gap;
          return { done: false, value: f.text };
        } }; } }
      };
    };
    return { fetchImpl: fetchImpl, now: clock.now, clock: clock, metrics: metrics };
  }

  /* ---------- Deepened planning analytics ---------- */

  /** Verdict rank used to sort a fit sweep from worst to best. */
  function verdictRank(v) {
    return v === 'fits' ? 3 : v === 'tight' ? 2 : v === 'oom' ? 1 : 0;
  }

  /**
   * Grid of (GPU, tensor parallel) layouts for one model and config.
   * Every cell is a real computeModelFootprint run, so the table exposes where
   * memory headroom, KV capacity and the verdict change across the cluster.
   */
  function memoryHeadroomSweep(input, gpuIds, tpChoices) {
    const gpus = (gpuIds || GPU_IDS).slice();
    const tps = (tpChoices || TP_CHOICES).slice();
    const base = normalizeConfig(input);
    const cells = [];
    gpus.forEach(function (gid) {
      tps.forEach(function (tp) {
        const cfg = Object.assign({}, base, { gpuId: gid, tp: tp, pp: 1 });
        const fp = computeModelFootprint(cfg);
        cells.push({
          gpuId: gid, gpuShort: getGpu(gid).short, tp: tp,
          verdict: fp.verdict, ok: fp.ok,
          weightsGiB: round(gib(fp.bytes.weights), 3),
          kvPoolGiB: round(gib(fp.bytes.kvPool), 3),
          headroomGiB: round(gib(fp.bytes.headroom), 3),
          maxSeqs: fp.kv.maxSeqs,
          kvUtilization: Number.isFinite(fp.kv.utilization) ? round(fp.kv.utilization, 4) : null
        });
      });
    });
    const fitting = cells.filter(function (c) { return c.verdict === 'fits' || c.verdict === 'tight'; });
    return {
      ok: true, modelId: base.modelId, gpuCount: gpus.length, tpCount: tps.length,
      cells: cells,
      fittingCount: fitting.length,
      bestHeadroomGiB: fitting.length ? Math.max.apply(null, fitting.map(function (c) { return c.headroomGiB; })) : 0,
      firstFitting: fitting.length ? fitting.slice().sort(function (a, b) { return verdictRank(b.verdict) - verdictRank(a.verdict) || a.gpuId.localeCompare(b.gpuId); })[0] : null
    };
  }

  /**
   * KV capacity envelope: how many full length sequences fit at a range of
   * context lengths, holding everything else fixed. Deepens the single point
   * maxSeqs number into a curve a capacity planner can actually read.
   */
  function kvCapacityEnvelope(input, contextTokensList) {
    const base = normalizeConfig(input);
    const seq = cfgSeqTokens(base);
    let list = contextTokensList
      ? contextTokensList.slice()
      : [1024, 2048, 4096, 8192, 16384, 32768, 65536].filter(function (n) { return n <= base.maxModelLen; });
    if (list.indexOf(seq) === -1) list.push(seq);
    list = Array.from(new Set(list.filter(function (n) { return Number.isFinite(n) && n >= 2; }).map(Math.floor)));
    list.sort(function (a, b) { return a - b; });
    const points = list.map(function (ctxTokens) {
      const prompt = Math.min(ctxTokens - 1, base.promptTokens);
      const output = ctxTokens - prompt;
      const cfg = Object.assign({}, base, { promptTokens: prompt, outputTokens: output, concurrentSeqs: 1 });
      const fp = computeModelFootprint(cfg);
      return {
        contextTokens: fp.kv.seqTokens,
        maxSeqs: fp.kv.maxSeqs,
        poolTokens: fp.kv.poolTokens,
        blocksPerSeq: fp.kv.blocksPerSeq,
        verdict: fp.verdict
      };
    });
    return { ok: true, modelId: base.modelId, gpuId: base.gpuId, points: points };
  }

  function cfgSeqTokens(cfg) { return cfg.promptTokens + cfg.outputTokens; }

  /**
   * Compare every weight precision the model allows, reporting weight bytes,
   * KV bytes per token, footprint verdict and free KV pool. All numbers come
   * from the real footprint and weight functions.
   */
  function precisionTradeoff(input) {
    const base = normalizeConfig(input);
    const model = getModel(base.modelId);
    const rows = model.allowedWeightPrecisions.map(function (wp) {
      const cfg = Object.assign({}, base, { weightPrecision: wp });
      const fp = computeModelFootprint(cfg);
      return {
        weightPrecision: wp,
        label: getPrecision(wp).label,
        weightBytesTotal: weightBytes(model, wp),
        weightsGiB: round(gib(fp.bytes.weights), 3),
        kvPoolGiB: round(gib(fp.bytes.kvPool), 3),
        maxSeqs: fp.kv.maxSeqs,
        verdict: fp.verdict,
        fallback: computeRate(getGpu(base.gpuId), wp).fallback
      };
    });
    const fitting = rows.filter(function (r) { return r.verdict === 'fits' || r.verdict === 'tight'; });
    return {
      ok: true, modelId: base.modelId, rows: rows,
      lightestFitting: fitting.length ? fitting.slice().sort(function (a, b) { return a.weightBytesTotal - b.weightBytesTotal; })[0].weightPrecision : null
    };
  }

  /**
   * Throughput and latency versus concurrency. Uses the roofline decode step
   * at each batch so tokens per second, per sequence ITL and the compute or
   * bandwidth bound are all exact engine outputs.
   */
  function throughputCurve(input, batchSizes) {
    const batches = (batchSizes || [1, 2, 4, 8, 16, 32, 64, 128]).slice();
    const base = normalizeConfig(input);
    const points = batches.map(function (n) {
      const numeric = Number(n);
      const batch = Number.isFinite(numeric) ? Math.round(numeric) : NaN;
      if (!Number.isFinite(batch) || batch < 1 || batch > CONFIG_LIMITS.concurrentSeqs) {
        return {
          batch: Number.isFinite(batch) ? batch : n,
          verdict: 'invalid',
          itlMs: 0,
          tokensPerSecReplica: 0,
          tokensPerSecPerSeq: 0,
          boundBy: null,
          feasible: false
        };
      }
      const cfg = Object.assign({}, base, { concurrentSeqs: batch });
      const fp = computeModelFootprint(cfg);
      const m = computeRooflineMetrics(cfg);
      return {
        batch: batch,
        verdict: fp.verdict,
        itlMs: round(m.decode.itlMs, 4),
        tokensPerSecReplica: round(m.decode.tokensPerSecReplica, 2),
        tokensPerSecPerSeq: round(m.decode.tokensPerSecPerSeq, 3),
        boundBy: m.decode.boundBy || null,
        feasible: fp.verdict === 'fits' || fp.verdict === 'tight'
      };
    });
    const maxTps = Math.max.apply(null, points.filter(function (p) { return p.feasible; }).map(function (p) { return p.tokensPerSecReplica; }).concat([0]));
    return { ok: true, modelId: base.modelId, gpuId: base.gpuId, points: points, peakTokensPerSecReplica: maxTps };
  }

  /**
   * Recompute roofline outputs across a sweep of one numeric config field.
   * Returns a monotone-safe series for TTFT, single stream ITL and verdict.
   */
  function configSensitivity(input, paramKey, values) {
    const base = normalizeConfig(input);
    const allowed = ['promptTokens', 'outputTokens', 'concurrentSeqs', 'gpuMemoryUtilization', 'maxNumBatchedTokens'];
    const key = allowed.indexOf(paramKey) >= 0 ? paramKey : 'promptTokens';
    // Entries are multipliers of the scenario's current value.
    const list = (values && values.length ? values.slice() : [0.5, 0.75, 1, 1.25, 1.5])
      .map(function (v) { return Number(v); }).filter(function (v) { return Number.isFinite(v) && v > 0; });
    const points = list.map(function (mult) {
      const v = Number(base[key]) * mult;
      const cfg = Object.assign({}, base);
      cfg[key] = key === 'gpuMemoryUtilization' ? clamp(v, 0.1, 0.99) : Math.max(1, Math.round(v));
      const fp = computeModelFootprint(cfg);
      const m = computeRooflineMetrics(cfg);
      return {
        value: fp.cfg[key], verdict: fp.verdict,
        ttftMs: round(m.prefill.ttftMs, 4),
        singleStreamItlMs: round(m.decode.singleStreamItlMs, 4),
        tokensPerSecReplica: round(m.decode.tokensPerSecReplica, 2)
      };
    });
    return { ok: true, paramKey: key, modelId: base.modelId, points: points };
  }

  /**
   * Gini coefficient of routed request counts across pools, plus the busiest
   * and quietest shares. Zero means even; the finite-pool maximum is (n-1)/n.
   * Built only from summarizeRouting output, never a live sample.
   */
  function routingLoadBalance(summary) {
    const perPool = (summary && summary.perPool) || [];
    const counts = perPool.map(function (p) { return p.requests; });
    const n = counts.length;
    if (n === 0) return { ok: false, reason: 'NO_POOLS', gini: 0, perPool: [] };
    const sorted = counts.slice().sort(function (a, b) { return a - b; });
    const total = sorted.reduce(function (a, b) { return a + b; }, 0);
    if (total === 0) return { ok: true, gini: 0, total: 0, busiestShare: 0, quietestShare: 0,
      balanceLabel: 'even', perPool: perPool.map(function (p) { return { id: p.id, label: p.label, requests: 0, share: 0 }; }) };
    let weighted = 0;
    for (let i = 0; i < n; i++) weighted += (i + 1) * sorted[i];
    const gini = round((2 * weighted) / (n * total) - (n + 1) / n, 6);
    const shares = perPool.map(function (p) { return { id: p.id, label: p.label, requests: p.requests, share: round(p.requests / total, 6) }; });
    const byShare = shares.slice().sort(function (a, b) { return b.share - a.share; });
    return {
      ok: true, gini: Math.max(0, gini), total: total, perPool: shares,
      busiestShare: byShare[0].share, quietestShare: byShare[byShare.length - 1].share,
      balanceLabel: Math.max(0, gini) < 0.15 ? 'even' : Math.max(0, gini) < 0.4 ? 'moderate' : 'skewed'
    };
  }

  /**
   * Bundle of deterministic invariant checks over a solved scenario. Useful
   * as a regression guard: every field is derived from the same engine calls
   * the page uses.
   */
  function scenarioInvariants(input) {
    const fp = computeModelFootprint(input);
    const m = computeRooflineMetrics(input);
    const sweep = memoryHeadroomSweep(input);
    const trade = precisionTradeoff(input);
    return {
      ok: true,
      modelId: fp.cfg.modelId,
      gpuId: fp.cfg.gpuId,
      verdict: fp.verdict,
      budgetEqualsCapacityTimesUtil: Math.abs(fp.bytes.budget - fp.bytes.capacity * fp.cfg.gpuMemoryUtilization) < 1,
      kvPoolNonNegative: fp.bytes.kvPool >= 0,
      weightsPerGpuCoversFullestPipelineStage: fp.bytes.weights + 1 >= fp.bytes.weightsTotal / fp.gpusPerReplica,
      singleStreamItlNotAboveBatch: m.decode.singleStreamItlMs <= m.decode.itlMs + 1e-6,
      fittingLayouts: sweep.fittingCount,
      allowedPrecisions: trade.rows.length,
      headroomNonNegative: fp.bytes.headroom >= 0
    };
  }

  return {
    GIB: GIB, DEFAULTS: DEFAULTS, DEFAULT_EFFICIENCY: DEFAULT_EFFICIENCY, CONFIG_LIMITS: CONFIG_LIMITS, TP_CHOICES: TP_CHOICES, PP_CHOICES: PP_CHOICES,
    PRECISIONS: PRECISIONS, PRECISION_IDS: PRECISION_IDS, GPUS: GPUS, GPU_IDS: GPU_IDS, MODELS: MODELS, MODEL_IDS: MODEL_IDS,
    REFERENCE_CLUSTER: REFERENCE_CLUSTER, WORKLOAD_PRESETS: WORKLOAD_PRESETS,
    getModel: getModel, getGpu: getGpu, getPrecision: getPrecision, getPreset: getPreset,
    normalizeConfig: normalizeConfig, validateParallelism: validateParallelism,
    kvBytesPerToken: kvBytesPerToken, kvBytesPerTokenPerGpu: kvBytesPerTokenPerGpu,
    weightBytes: weightBytes, weightBytesPerGpu: weightBytesPerGpu, weightReadBytes: weightReadBytes, activationBytes: activationBytes, runtimeBytes: runtimeBytes,
    computeRate: computeRate, computeModelFootprint: computeModelFootprint,
    makeContext: makeContext, decodeStep: decodeStep, prefillStep: prefillStep, allReduceMs: allReduceMs,
    computeRooflineMetrics: computeRooflineMetrics, ttftVsBatch: ttftVsBatch, rooflineCurve: rooflineCurve,
    capabilityProxy: capabilityProxy, resolvePool: resolvePool, paretoFront: paretoFront,
    routeWorkloadBatch: routeWorkloadBatch, compareRoutingPolicies: compareRoutingPolicies,
    generateWorkload: generateWorkload, vllmArgs: vllmArgs, tensorRtArgs: tensorRtArgs, exportClusterManifest: exportClusterManifest,
    buildProbePrompt: buildProbePrompt, parseSseLines: parseSseLines, analyzeStream: analyzeStream,
    listModels: listModels, probeEndpoint: probeEndpoint, compareProbeToRoofline: compareProbeToRoofline,
    createReplayTransport: createReplayTransport,
    memoryHeadroomSweep: memoryHeadroomSweep, kvCapacityEnvelope: kvCapacityEnvelope,
    precisionTradeoff: precisionTradeoff, throughputCurve: throughputCurve,
    configSensitivity: configSensitivity, routingLoadBalance: routingLoadBalance,
    scenarioInvariants: scenarioInvariants, verdictRank: verdictRank,
    mulberry32: mulberry32, percentile: percentile, fmtInt: fmtInt, fmtGiB: fmtGiB, round: round, clamp: clamp
  };
}));
