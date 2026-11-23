'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const E = require('../js/engine.js');
const SL = require('../js/serving-lab.js');
const R = require('../js/render.js');
const App = require('../js/app.js');

const ROOT = path.join(__dirname, '..');
const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');

class El {
  constructor(id, tag, attrs) {
    this.id = id; this.tag = tag; this.value = attrs.value || ''; this.checked = attrs.checked || false;
    this.innerHTML = ''; this.textContent = ''; this.attrs = {}; this.listeners = {};
  }
  addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k]; }
  fire(type, ev) { (this.listeners[type] || []).forEach((fn) => fn(Object.assign({ target: this }, ev || {}))); }
  closest() { return null; }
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
    getElementById(id) { return els[id] || null; }
  };
}

function makeWin(overrides) {
  const listeners = {};
  const historyCalls = [];
  const win = {
    requestAnimationFrame: (fn) => fn(),
    navigator: {},
    location: { hash: '', href: 'https://aariv.me/infergrid/' },
    history: { replaceState: (a, b, url) => historyCalls.push(url) },
    addEventListener: (t, fn) => { listeners[t] = fn; },
    innerWidth: 1400
  };
  Object.assign(win, overrides || {});
  return { win: win, listeners: listeners, historyCalls: historyCalls };
}

function mountApp(winOverrides) {
  const doc = makeDoc();
  const w = makeWin(winOverrides);
  const app = App.mount(doc, w.win);
  return { doc: doc, app: app, win: w.win, listeners: w.listeners, historyCalls: w.historyCalls };
}

/* ---------- section structure ---------- */

test('serving lab section exists with all panels and a nav link', () => {
  assert.ok(html.includes('id="serving"'), 'section');
  assert.ok(html.includes('href="#serving"'), 'nav link');
  ['sv-strategies', 'sv-pareto', 'sv-pareto-readout', 'sv-code', 'sv-digest', 'sv-verify-text', 'sv-test-list', 'f-sv-inspect', 'o-sv-inspect', 'sv-why'].forEach((id) => {
    assert.ok(html.includes('id="' + id + '"'), id);
  });
});

test('serving lab script loads after engine and before render', () => {
  const ie = html.indexOf('js/engine.js');
  const is = html.indexOf('js/serving-lab.js');
  const ir = html.indexOf('js/render.js');
  const ia = html.indexOf('js/app.js');
  assert.ok(ie > -1 && is > ie && ir > is && ia > ir);
});

/* ---------- mounted rendering ---------- */

test('mount renders five strategy rows with badges and verdicts', () => {
  const { doc } = mountApp();
  const t = doc.els['sv-strategies'].innerHTML;
  assert.equal((t.match(/<tr/g) || []).length, 6, 'header + 5 strategy rows');
  assert.ok(t.includes('memory bound'), 'regime badge');
  assert.ok(t.includes('FP16'), 'baseline short name');
  SL.STRATEGY_IDS.forEach(() => {});
  assert.ok((t.match(/sl-badge/g) || []).length >= 5);
});

test('mount fills the why list with one entry per strategy', () => {
  const { doc } = mountApp();
  const items = doc.els['sv-why'].innerHTML.match(/<li>/g) || [];
  assert.equal(items.length, 5);
  assert.ok(doc.els['sv-why'].innerHTML.includes('acceptance'), 'spec estimate disclosed');
});

test('mount renders the pareto chart with the SLA line and regime badge', () => {
  const { doc } = mountApp();
  const svg = doc.els['sv-pareto'].innerHTML;
  assert.ok(svg.includes('<svg'), 'svg');
  assert.ok(svg.includes('slo-line'), 'SLA line');
  assert.ok(svg.includes('px-badge'), 'regime badge');
  assert.ok(svg.includes('px-line'), 'trace');
  assert.ok(svg.includes('data-plot'), 'pointer mapping');
});

test('mount renders the pareto readout for the default inspected batch', () => {
  const { doc } = mountApp();
  assert.ok(doc.els['sv-pareto-readout'].innerHTML.includes('<table'));
  assert.match(doc.els['o-sv-inspect'].textContent, /Batch \d+/);
});

test('inspect slider re-renders the readout to the chosen batch', () => {
  const { doc } = mountApp();
  doc.els['f-sv-inspect'].value = '41';
  doc.els['f-sv-inspect'].fire('input');
  assert.match(doc.els['o-sv-inspect'].textContent, /Batch 42/);
  assert.ok(doc.els['sv-pareto-readout'].innerHTML.includes('>42<'));
});

test('pareto note mentions the memory wall and the SLA', () => {
  const { doc } = mountApp();
  assert.ok(/fit|OOM|wall/i.test(doc.els['sv-pareto-note'].textContent));
  assert.ok(doc.els['sv-pareto-note'].textContent.includes('50'));
});

test('mount fills the digest code line and JSON audit text', () => {
  const { doc } = mountApp();
  assert.match(doc.els['sv-digest'].textContent, /^[0-9a-f]{64}$/);
  const obj = JSON.parse(doc.els['sv-code'].textContent);
  assert.equal(obj.kind, 'serving-capacity-audit');
  assert.equal(obj.integrity.sha256, doc.els['sv-digest'].textContent);
});

test('audit tab switch changes the panel text and tab state', () => {
  const { doc, app } = mountApp();
  app.selectAuditTab('csv');
  assert.ok(doc.els['sv-code'].textContent.startsWith('strategy,'));
  assert.equal(doc.els['sv-tab-csv'].attrs['aria-selected'], 'true');
  assert.equal(doc.els['sv-tab-json'].attrs['aria-selected'], 'false');
  app.selectAuditTab('md');
  assert.ok(doc.els['sv-code'].textContent.startsWith('# '));
});

test('audit tab click delegates through data-tab', () => {
  const { doc } = mountApp();
  doc.els['sv-tabs'].fire('click', { target: { closest: (sel) => ({ getAttribute: () => 'csv' }) } });
  assert.ok(doc.els['sv-code'].textContent.startsWith('strategy,'));
});

test('audit tab arrow keys rotate the selection', () => {
  const { doc } = mountApp();
  doc.els['sv-tabs'].fire('keydown', { key: 'ArrowRight' });
  assert.equal(doc.els['sv-tab-csv'].attrs['aria-selected'], 'true');
  doc.els['sv-tabs'].fire('keydown', { key: 'End' });
  assert.equal(doc.els['sv-tab-md'].attrs['aria-selected'], 'true');
  doc.els['sv-tabs'].fire('keydown', { key: 'Home' });
  assert.equal(doc.els['sv-tab-json'].attrs['aria-selected'], 'true');
});

test('verify current brief reports a verified digest', () => {
  const { doc } = mountApp();
  doc.els['sv-verify-current'].fire('click');
  assert.match(doc.els['sv-verify-result'].textContent, /Digest verified/);
});

test('verify pasted tampered brief reports a mismatch', () => {
  const { doc } = mountApp();
  const clean = doc.els['sv-code'].textContent;
  doc.els['sv-verify-text'].value = clean.replace(/"tp": 4/, '"tp": 8');
  doc.els['sv-verify-btn'].fire('click');
  assert.match(doc.els['sv-verify-result'].textContent, /mismatch/i);
});

test('verify empty and non brief text gives honest reasons', () => {
  const { doc } = mountApp();
  doc.els['sv-verify-text'].value = '';
  doc.els['sv-verify-btn'].fire('click');
  assert.match(doc.els['sv-verify-result'].textContent, /Cannot verify/);
  doc.els['sv-verify-text'].value = '{"hello":1}';
  doc.els['sv-verify-btn'].fire('click');
  assert.match(doc.els['sv-verify-result'].textContent, /not an infergrid capacity audit/);
});

test('run self tests fills the summary and the check list', () => {
  const { doc } = mountApp();
  doc.els['sv-run-tests'].fire('click');
  assert.match(doc.els['sv-test-summary'].textContent, /of \d+ checks passed/);
  const marks = doc.els['sv-test-list'].innerHTML.match(/selftest-mark pass/g) || [];
  const fails = doc.els['sv-test-list'].innerHTML.match(/selftest-mark fail/g) || [];
  assert.ok(marks.length >= 30, marks.length + ' passes');
  assert.equal(fails.length, 0);
});

test('copy audit falls back honestly without a clipboard', () => {
  const { doc } = mountApp();
  doc.els['sv-copy'].fire('click');
  assert.match(doc.els['sv-status'].textContent, /blocked by the browser/);
});

test('copy scenario link falls back honestly without a clipboard', () => {
  const { doc } = mountApp();
  doc.els['sv-copy-link'].fire('click');
  assert.match(doc.els['sv-status'].textContent, /address bar hash|Copy was blocked/);
});

test('copy audit uses the clipboard when present', () => {
  let copied = null;
  const doc = makeDoc();
  const w = makeWin({ navigator: { clipboard: { writeText: (t) => { copied = t; return Promise.resolve(); } } } });
  App.mount(doc, w.win);
  doc.els['sv-copy'].fire('click');
  return Promise.resolve().then(() => {
    assert.ok(copied && copied.includes('serving-capacity-audit'), 'json text copied');
    assert.match(doc.els['sv-status'].textContent, /Copied infergrid-capacity-audit\.json/);
  });
});

test('scenario link embeds an ig= bookmark of the live scenario', () => {
  const { app } = mountApp();
  const link = app.scenarioLink();
  assert.ok(link.includes('#ig='));
  const dec = SL.decodeBookmark(link.slice(link.indexOf('#')));
  assert.equal(dec.ok, true);
  assert.equal(dec.scenario.modelId, app.state.scenario.modelId);
});

test('recompute writes the scenario into the hash via replaceState', () => {
  const { historyCalls } = mountApp();
  assert.ok(historyCalls.some((u) => typeof u === 'string' && u.startsWith('#ig=')));
});

test('mount applies a valid ig= bookmark over the preset', () => {
  const enc = SL.encodeBookmark({ modelId: 'ember-32b', gpuId: 'l40s', tp: 2, pp: 1, weightPrecision: 'int8', kvPrecision: 'fp8', promptTokens: 1024, outputTokens: 128, concurrentSeqs: 24, gpuMemoryUtilization: 0.8, maxNumSeqs: 128, maxNumBatchedTokens: 4096 });
  const { app } = mountApp({ location: { hash: '#' + enc, href: 'https://aariv.me/infergrid/#x' } });
  assert.equal(app.state.scenario.modelId, 'ember-32b');
  assert.equal(app.state.scenario.gpuId, 'l40s');
  assert.equal(app.state.scenario.concurrentSeqs, 24);
  assert.equal(app.state.scenario.weightPrecision, 'int8');
});

test('a bookmarked weight precision outside the model list resets to native', () => {
  const enc = SL.encodeBookmark({ modelId: 'cinder-405b-fp8', gpuId: 'h200', tp: 8, pp: 1, weightPrecision: 'int4', kvPrecision: 'fp8', promptTokens: 512, outputTokens: 64, concurrentSeqs: 4, gpuMemoryUtilization: 0.9, maxNumSeqs: 64, maxNumBatchedTokens: 8192 });
  const { app } = mountApp({ location: { hash: '#' + enc, href: 'https://aariv.me/infergrid/' } });
  assert.equal(app.state.scenario.weightPrecision, 'fp8');
});

test('a corrupt bookmark leaves the preset scenario intact', () => {
  const { app } = mountApp({ location: { hash: '#ig=corrupt$$$', href: 'https://aariv.me/infergrid/' } });
  assert.equal(app.state.scenario.modelId, E.WORKLOAD_PRESETS[0].scenario.modelId);
});

test('hashchange reapplies a new bookmark', () => {
  const { app, win, listeners } = mountApp();
  const enc = SL.encodeBookmark({ modelId: 'fjord-24b', gpuId: 'a100', tp: 4, pp: 1, weightPrecision: 'int8', kvPrecision: 'fp16', promptTokens: 512, outputTokens: 64, concurrentSeqs: 6, gpuMemoryUtilization: 0.9, maxNumSeqs: 64, maxNumBatchedTokens: 8192 });
  win.location.hash = '#' + enc;
  assert.ok(listeners.hashchange, 'handler bound');
  listeners.hashchange();
  assert.equal(app.state.scenario.modelId, 'fjord-24b');
  assert.equal(app.state.scenario.gpuId, 'a100');
});

test('mount without location or history still renders the lab', () => {
  const doc = makeDoc();
  const app = App.mount(doc, { requestAnimationFrame: (fn) => fn(), navigator: {} });
  assert.ok(doc.els['sv-strategies'].innerHTML.includes('<tr'));
  assert.ok(app.state.last.brief.integrity.sha256.length === 64);
});

test('strategy table marks infeasible rows with the nofit class', () => {
  const doc = makeDoc();
  const w = makeWin();
  const app = App.mount(doc, w.win);
  app.state.scenario.modelId = 'cinder-405b-fp8';
  app.state.scenario.weightPrecision = 'fp8';
  app.recomputeServing();
  assert.ok(doc.els['sv-strategies'].innerHTML.includes('row-nofit'));
  assert.ok(doc.els['sv-strategies'].innerHTML.includes('rate not set') || doc.els['sv-strategies'].innerHTML.includes('$'));
});

test('pareto readout flags a batch beyond the SLA', () => {
  const doc = makeDoc();
  const app = App.mount(doc, makeWin().win);
  app.state.scenario = Object.assign({}, app.state.scenario, { gpuId: 'l40s', modelId: 'boreal-70b', weightPrecision: 'fp16', kvPrecision: 'fp16', tp: 8, concurrentSeqs: 1 });
  app.recomputeServing();
  const curve = app.state.last.pareto;
  const over = curve.points.findIndex((p) => !p.withinSla && p.feasible);
  assert.ok(over >= 0, 'some batch breaks the SLA on this hardware');
  app.state.serving.inspectIdx = over;
  doc.els['f-sv-inspect'].value = String(over);
  doc.els['f-sv-inspect'].fire('input');
  assert.ok(doc.els['sv-pareto-readout'].innerHTML.includes('>over<'));
});

test('paretoNearestIdx maps an x view position to a batch index', () => {
  const curve = SL.batchParetoCurve({ modelId: 'atlas-8b', gpuId: 'h100', tp: 1, pp: 1, promptTokens: 2048, outputTokens: 256, concurrentSeqs: 8 });
  const sc = R.paretoScales(curve, false);
  const idx = R.paretoNearestIdx(curve, sc.x(curve.points[0].itlMs), false);
  assert.equal(idx, 0);
  const idxLast = R.paretoNearestIdx(curve, sc.x(curve.points[63].itlMs), false);
  assert.equal(idxLast, 63);
});

test('renderParetoChart survives an all OOM curve', () => {
  const curve = SL.batchParetoCurve({ modelId: 'harbor-340b', gpuId: 'l40s', tp: 8, pp: 1, promptTokens: 2048, outputTokens: 256, concurrentSeqs: 1 });
  const svg = R.renderParetoChart(curve, 0, false);
  assert.ok(svg.includes('is-oom'));
  assert.ok(svg.includes('OOM at batch 1'));
});

test('renderStrategyTable renders every strategy and honesty price note', () => {
  const cmp = SL.compareStrategies({ modelId: 'atlas-8b', gpuId: 'a100', tp: 1, pp: 1, promptTokens: 2048, outputTokens: 256, concurrentSeqs: 8 });
  const t = R.renderStrategyTable(cmp);
  assert.equal((t.match(/<tr/g) || []).length, 6, 'header + 5 strategy rows');
  assert.ok(t.includes('rate not set'));
  assert.ok(R.renderStrategyNote(cmp).includes('rate'));
});

test('renderSelfTestList marks pass and fail distinctly', () => {
  const htmlOut = R.renderSelfTestList({ checks: [{ id: 'a', name: 'x', pass: true, detail: 'd' }, { id: 'b', name: 'y', pass: false, detail: 'e' }] });
  assert.ok(htmlOut.includes('selftest-mark pass') && htmlOut.includes('selftest-mark fail'));
  assert.ok(R.renderSelfTestSummary({ total: 2, passed: 1, failed: 1 }).includes('1 of 2'));
});

test('audit digest line in the page matches the exported JSON', () => {
  const { doc } = mountApp();
  const obj = JSON.parse(doc.els['sv-code'].textContent);
  const v = SL.verifyAuditJson(doc.els['sv-code'].textContent);
  assert.equal(v.match, true);
  assert.equal(obj.integrity.sha256, doc.els['sv-digest'].textContent);
});

test('scenario edits refresh the serving tables', () => {
  const { doc, app } = mountApp();
  const before = doc.els['sv-digest'].textContent;
  app.state.scenario.concurrentSeqs = 64;
  app.recomputeServing();
  assert.notEqual(doc.els['sv-digest'].textContent, before, 'digest tracks the scenario');
});

test('strategy table escapes nothing dangerous from engine notes', () => {
  const cmp = SL.compareStrategies({ modelId: 'atlas-8b', gpuId: 'h100', tp: 1, pp: 1, promptTokens: 128, outputTokens: 64, concurrentSeqs: 2 });
  const t = R.renderStrategyTable(cmp);
  assert.ok(!/<script/i.test(t));
});
