'use strict';
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const H = s => ({h: s}), cell = c => (c && c.h !== undefined ? c.h : esc(c));
const n = (v, d = 4) => v == null ? '–' : Math.abs(v) >= 1e4 ? (+v).toLocaleString(undefined, {maximumFractionDigits: 0}) : (+v).toFixed(d);
const LABEL = {linear_regression: 'Linear Regression', logistic_regression: 'Logistic Regression', neural_network: 'Neural Network'};
const S = {datasets: [], models: [], cur: null, pm: null, pmeta: null, prof: null, view: 'dashboard', preModel: null};

const stat = (a, b) => `<div class="stat"><span>${esc(a)}</span><b>${esc(b)}</b></div>`;
const go = (v, l) => `<button class="btn primary" data-act="go" data-v="${v}">${esc(l)}</button>`;
const empty = (t, m, b = '') => `<div class="empty"><h3>${esc(t)}</h3><p>${esc(m)}</p>${b}</div>`;
const table = (h, rows) => `<div class="tw"><table><thead><tr>${h.map(x => `<th>${esc(x)}</th>`).join('')}</tr></thead><tbody>${rows.map(r => `<tr>${r.map(c => `<td>${cell(c)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
const bars = a => { const m = Math.max(...a.map(x => x.importance || 0)) || 1; return a.map(x => `<div class="bar"><span title="${esc(x.feature)}">${esc(x.feature)}</span><i style="width:${(x.importance || 0) / m * 100}%"></i><em>${n(x.importance, 3)}</em></div>`).join(''); };

async function api(url, o = {}) {
  const r = await fetch(url, o); let d = {};
  try { d = await r.json(); } catch {}
  if (!r.ok) throw new Error(d.error || `Request failed (${r.status})`);
  return d;
}
const post = (u, b, m = 'POST') => api(u, {method: m, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(b)});
function toast(m, t = 'ok') { const e = document.createElement('div'); e.className = 'toast ' + t; e.textContent = m; $('#toasts').append(e); setTimeout(() => e.remove(), 4500); }
async function busy(btn, fn) {
  const t = btn.textContent; btn.disabled = true; btn.innerHTML = '<span class="spin"></span> Working…';
  try { return await fn(); } catch (e) { toast(e.message, 'err'); } finally { btn.disabled = false; btn.textContent = t; }
}
async function load() {
  const [d, m] = await Promise.all([api('/api/datasets'), api('/api/models')]);
  S.datasets = d.datasets; S.models = m.models;
}

/* ---------- charts (canvas) ---------- */
const PAL = ['#4f46e5', '#0ea5e9', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#14b8a6', '#ec4899'];
const ext = a => { let lo = Infinity, hi = -Infinity; for (const v of a) { if (v < lo) lo = v; if (v > hi) hi = v; } return [lo, hi]; };
const tick = v => Math.abs(v) >= 1000 ? v.toLocaleString(undefined, {maximumFractionDigits: 0}) : +v.toFixed(2);
function plot(el, series, o = {}) {
  const h = o.h || 300, w = el.clientWidth || 480, d = window.devicePixelRatio || 1;
  const pts = series.flatMap(s => s.x.map((x, i) => [x, s.y[i]])).filter(p => p[0] != null && p[1] != null);
  if (!pts.length) { el.innerHTML = '<p class="muted">No data.</p>'; return; }
  el.innerHTML = '<canvas></canvas>'; const c = el.firstChild;
  c.width = w * d; c.height = h * d; c.style.width = w + 'px'; c.style.height = h + 'px';
  const g = c.getContext('2d'); g.scale(d, d);
  let [x0, x1] = ext(pts.map(p => p[0])), [y0, y1] = ext(pts.map(p => p[1]));
  if (o.diag) { x0 = y0 = Math.min(x0, y0); x1 = y1 = Math.max(x1, y1); }
  if (x0 === x1) { x0 -= 1; x1 += 1; } if (y0 === y1) { y0 -= 1; y1 += 1; }
  const L = 58, R = 12, T = 10, B = 38, px = x => L + (x - x0) / (x1 - x0) * (w - L - R), py = y => h - B - (y - y0) / (y1 - y0) * (h - T - B);
  g.font = '11px system-ui';
  for (let i = 0; i <= 4; i++) {
    const xv = x0 + (x1 - x0) * i / 4, yv = y0 + (y1 - y0) * i / 4;
    g.strokeStyle = css('--bd'); g.beginPath(); g.moveTo(L, py(yv)); g.lineTo(w - R, py(yv)); g.stroke();
    g.fillStyle = css('--mu'); g.textAlign = 'right'; g.fillText(tick(yv), L - 6, py(yv) + 4);
    g.textAlign = 'center'; g.fillText(tick(xv), px(xv), h - B + 16);
  }
  g.textAlign = 'center'; g.fillText(o.xl || '', (L + w - R) / 2, h - 5);
  g.save(); g.translate(12, (T + h - B) / 2); g.rotate(-Math.PI / 2); g.fillText(o.yl || '', 0, 0); g.restore();
  g.setLineDash([5, 4]); g.strokeStyle = '#94a3b8';
  if (o.diag) { g.beginPath(); g.moveTo(px(x0), py(y0)); g.lineTo(px(x1), py(y1)); g.stroke(); }
  if (o.zero && y0 < 0 && y1 > 0) { g.beginPath(); g.moveTo(L, py(0)); g.lineTo(w - R, py(0)); g.stroke(); }
  g.setLineDash([]);
  series.forEach((s, k) => {
    const col = PAL[k % PAL.length]; g.strokeStyle = g.fillStyle = col;
    if (o.dot) { g.globalAlpha = .55; s.x.forEach((x, i) => { if (x == null || s.y[i] == null) return; g.beginPath(); g.arc(px(x), py(s.y[i]), 3, 0, 7); g.fill(); }); g.globalAlpha = 1; }
    else { g.lineWidth = 2; g.beginPath(); s.x.forEach((x, i) => i ? g.lineTo(px(x), py(s.y[i])) : g.moveTo(px(x), py(s.y[i]))); g.stroke(); g.lineWidth = 1; }
    if (series.length > 1 && s.label) { g.textAlign = 'left'; g.fillRect(L + 10, T + 6 + k * 14, 8, 8); g.fillStyle = css('--tx'); g.fillText(s.label, L + 22, T + 14 + k * 14); }
  });
}

/* ---------- navigation ---------- */
const VIEWS = {dashboard: rDash, datasets: rDatasets, train: rTrainInit, evaluation: rEval, predict: rPredInit, models: rModels, history: rHist};
function show(v) {
  S.view = v;
  $$('.view').forEach(e => e.classList.toggle('hidden', e.id !== 'v-' + v));
  $$('#nav button').forEach(b => b.classList.toggle('on', b.dataset.v === v));
  const r = VIEWS[v] && VIEWS[v]();
  if (r && r.catch) r.catch(e => toast(e.message, 'err'));
}

/* ---------- dashboard ---------- */
async function rDash() {
  await load(); const h = (await api('/api/history')).history;
  $('#d-stats').innerHTML = stat('Datasets', S.datasets.length) + stat('Saved models', S.models.length) + stat('Predictions made', h.length);
  $('#d-recent').innerHTML = h.length ? table(['Time', 'Model', 'Result'], h.slice(0, 5).map(x => [x.time, x.model_name, x.summary]))
    : empty('No predictions yet', 'Train and save a model, then make a prediction.');
}

/* ---------- datasets ---------- */
async function rDatasets() {
  await load();
  $('#ds-list').innerHTML = S.datasets.length ? table(['Name', 'Rows', 'Columns', 'Uploaded', ''], S.datasets.map(d =>
    [d.name, d.rows, d.columns, d.uploaded_at.replace('T', ' '),
     H(`<button class="btn sm" data-act="inspect" data-id="${d.id}">Inspect</button> <button class="btn sm danger" data-act="delds" data-id="${d.id}">Delete</button>`)]))
    : empty('No datasets yet', 'Upload a CSV file to get started.');
}

/* ---------- training ---------- */
function syncModel() { const m = $('#t-model').value; $$('[data-for]').forEach(e => e.classList.toggle('hidden', !e.dataset.for.split(' ').includes(m))); }
function renderFeats(all) {
  const t = $('#t-target').value, prev = new Set($$('#t-feats input:checked').map(i => i.value));
  $('#t-feats').innerHTML = S.prof.columns.filter(c => c.name !== t).map(c =>
    `<label class="chip"><input type="checkbox" value="${esc(c.name)}" ${all || prev.has(c.name) ? 'checked' : ''}> ${esc(c.name)} <small>${c.kind === 'numeric' ? '#' : 'Aa'}</small></label>`).join('');
}
async function loadCols() {
  const id = $('#t-ds').value; if (!id) return;
  S.prof = await api('/api/datasets/' + id);
  $('#t-target').innerHTML = S.prof.columns.map(c => `<option value="${esc(c.name)}">${esc(c.name)}</option>`).join('');
  $('#t-target').value = S.prof.columns[S.prof.columns.length - 1].name; renderFeats(true);
}
async function rTrainInit() {
  await load(); const has = S.datasets.length > 0, sel = $('#t-ds'), prev = sel.value;
  $('#t-empty').classList.toggle('hidden', has); $('#t-form').classList.toggle('hidden', !has);
  $('#t-empty').innerHTML = empty('No dataset available', 'Upload a CSV before training.', go('datasets', 'Go to Datasets'));
  if (!has) return;
  sel.innerHTML = S.datasets.map(d => `<option value="${d.id}">${esc(d.name)} (${d.rows}×${d.columns})</option>`).join('');
  if (prev && S.datasets.some(d => d.id === prev)) sel.value = prev;
  if (S.preModel) { $('#t-model').value = S.preModel; S.preModel = null; }
  syncModel(); await loadCols();
}

/* ---------- evaluation ---------- */
const confusion = R => { const m = R.confusion_matrix, mx = Math.max(1, ...m.flat());
  return `<div class="tw"><table class="cm"><tr><th>actual ↓ / predicted →</th>${R.classes.map(c => `<th>${esc(c)}</th>`).join('')}</tr>${m.map((r, i) => `<tr><th>${esc(R.classes[i])}</th>${r.map(v => `<td style="background:rgba(79,70,229,${(v / mx * .85).toFixed(2)});color:${v / mx > .5 ? '#fff' : 'inherit'}">${v}</td>`).join('')}</tr>`).join('')}</table></div>`; };
const report = R => table(['Class', 'Precision', 'Recall', 'F1', 'Support'], [...R.classes, 'macro avg', 'weighted avg'].filter(k => R.classification_report[k]).map(k => { const v = R.classification_report[k]; return [k, n(v.precision, 3), n(v.recall, 3), n(v['f1-score'], 3), v.support]; }));
const prepSummary = R => { const p = R.preprocessing, c = R.cleaning;
  return `<ul class="list"><li>Numeric (${p.numeric_columns.length}): ${esc(p.numeric_columns.join(', ') || '–')}<br><small class="muted">${esc(p.numeric_steps.join(' → '))}</small></li><li>Categorical (${p.categorical_columns.length}): ${esc(p.categorical_columns.join(', ') || '–')}<br><small class="muted">${esc(p.categorical_steps.join(' → '))}</small></li><li>Fitted on: ${esc(p.fitted_on)}</li><li>Rows dropped (missing target): ${c.rows_dropped_missing_target} · duplicates removed: ${c.duplicates_dropped}</li></ul>`; };

function rEval() {
  const el = $('#eval'), c = S.cur;
  if (!c) { el.innerHTML = empty('No model to evaluate', 'Train a model or open a saved one to see its evaluation.', go('train', 'Go to Training')); return; }
  const R = c.results, cf = c.config, reg = R.task === 'regression';
  const keys = reg ? [['mae', 'MAE'], ['mse', 'MSE'], ['rmse', 'RMSE'], ['r2', 'R²']] : [['accuracy', 'Accuracy'], ['precision', 'Precision'], ['recall', 'Recall'], ['f1', 'F1'], ['auc', 'AUC']];
  const mets = (o, cls) => `<div class="grid stats ${cls}">${keys.filter(([k]) => k in o).map(([k, l]) => stat(l, n(o[k]))).join('')}</div>`;
  const save = c.saved ? `<div class="card row"><span><b>Saved</b> as “${esc(c.name || '')}”</span><button class="btn" data-act="predict_with" data-id="${c.model_id}">Make predictions</button></div>`
    : `<div class="card row"><input id="sv-name" style="max-width:320px" maxlength="60" placeholder="Model name" value="${esc(LABEL[cf.model_type] + ' – ' + cf.target)}"><button class="btn primary" data-act="save">Save model</button><span class="muted small">Unsaved runs are lost when the server restarts.</span></div>`;
  el.innerHTML = `<h1>${esc(c.name || LABEL[cf.model_type])}</h1>
<p class="muted">${esc(LABEL[cf.model_type])} · ${R.task} · target <b>${esc(cf.target)}</b> · ${cf.features.length} features · ${R.split.train_rows} train / ${R.split.test_rows} test rows</p>${save}
<h2>Test performance <span class="badge ok">held-out data</span></h2>${mets(R.metrics.test, '')}
${R.averaging ? `<p class="muted small">Averaging: ${esc(R.averaging)}${R.threshold ? ` · threshold ${R.threshold}` : ''}</p>` : ''}
<h2>Training performance <span class="badge">reference only – not independent</span></h2>${mets(R.metrics.train, 'dim')}
<h2>Charts &amp; details</h2><div class="grid2">
${reg ? `<div class="card"><h3>Actual vs predicted (test)</h3><div id="ch1"></div></div><div class="card"><h3>Residuals (test)</h3><div id="ch2"></div></div>`
  : `<div class="card"><h3>Confusion matrix (test)</h3>${confusion(R)}</div><div class="card"><h3>ROC curve${R.metrics.test.auc != null ? ' · AUC ' + n(R.metrics.test.auc, 3) : ''}</h3><div id="ch2"></div></div>`}
${R.loss_curve ? `<div class="card"><h3>Training loss</h3><div id="ch3"></div></div>` : ''}
${R.feature_importance?.length ? `<div class="card"><h3>Feature importance</h3>${bars(R.feature_importance)}</div>` : ''}
${R.coefficients?.length ? `<div class="card"><h3>Coefficients</h3>${table(['Feature', 'Coefficient'], R.coefficients.map(x => [x.feature, n(x.value)]))}<p class="muted small">Intercept: ${n(R.intercept)} (on preprocessed features)</p></div>` : ''}
${!reg ? `<div class="card"><h3>Classification report (test)</h3>${report(R)}</div>` : ''}
<div class="card"><h3>Preprocessing</h3>${prepSummary(R)}</div></div>`;
  const ch = (id, f) => { const e = $('#' + id); if (e) f(e); };
  if (reg) { const a = R.actual_vs_predicted;
    ch('ch1', e => plot(e, [{x: a.actual, y: a.predicted}], {dot: true, diag: true, xl: 'Actual', yl: 'Predicted'}));
    ch('ch2', e => plot(e, [{x: a.predicted, y: R.residuals}], {dot: true, zero: true, xl: 'Predicted', yl: 'Residual'}));
  } else ch('ch2', e => R.roc.length ? plot(e, R.roc.map(r => ({label: r.label, x: r.fpr, y: r.tpr})), {diag: true, xl: 'False positive rate', yl: 'True positive rate'}) : e.innerHTML = '<p class="muted">ROC unavailable (test set lacks some classes).</p>');
  if (R.loss_curve) ch('ch3', e => plot(e, [{x: R.loss_curve.map((_, i) => i + 1), y: R.loss_curve}], {xl: 'Epoch', yl: 'Loss'}));
}

/* ---------- predictions ---------- */
async function rPredInit() {
  await load(); const has = S.models.length > 0;
  $('#p-empty').classList.toggle('hidden', has); $('#p-main').classList.toggle('hidden', !has); $('#p-result').innerHTML = '';
  $('#p-empty').innerHTML = empty('No saved models', 'Train a model and save it to make predictions.', go('train', 'Go to Training'));
  if (!has) return;
  const sel = $('#p-model');
  sel.innerHTML = S.models.map(m => `<option value="${m.id}">${esc(m.name)} — ${esc(LABEL[m.model_type])}</option>`).join('');
  if (S.pm && S.models.some(m => m.id === S.pm)) sel.value = S.pm;
  await buildForm();
}
async function buildForm() {
  const id = $('#p-model').value; S.pm = id; $('#p-result').innerHTML = '';
  const m = S.pmeta = await api('/api/models/' + id), bin = m.task === 'classification' && m.classes.length === 2;
  $('#p-form').innerHTML = `<p class="muted small">Predicts <b>${esc(m.target)}</b>. Blank fields are filled with the values learned during training (imputation).</p>
<div class="grid">${m.feature_schema.map((f, i) => f.kind === 'numeric'
    ? `<label>${esc(f.name)}<input type="number" step="any" data-f="${esc(f.name)}" placeholder="${f.min != null ? n(f.min, 2) + ' – ' + n(f.max, 2) : ''}"></label>`
    : `<label>${esc(f.name)}<input type="text" data-f="${esc(f.name)}" list="dl${i}"><datalist id="dl${i}">${f.options.map(o => `<option value="${esc(o)}">`).join('')}</datalist></label>`).join('')}
${bin ? `<label>Decision threshold<input id="p-thr" type="number" step="0.05" min="0.01" max="0.99" value="${m.results.threshold ?? 0.5}"></label>` : ''}</div>
<button class="btn primary" data-act="doPredict">Predict</button><hr>
<h3>Batch prediction from CSV</h3><p class="muted small">Required columns: ${esc(m.features.join(', '))} (max 1000 rows)</p>
<div class="row"><input type="file" id="p-csv" accept=".csv"><button class="btn" data-act="doCsv">Predict CSV</button></div>`;
}
function showPred(r) {
  const p = r.predictions, reg = r.task === 'regression';
  if (p.length === 1) { const x = p[0];
    $('#p-result').innerHTML = `<div class="card result"><span class="muted">Predicted ${esc(r.target)}</span><div class="big">${reg ? n(x.prediction, 2) : esc(x.prediction)}</div>${reg ? '' : Object.entries(x.probabilities).sort((a, b) => b[1] - a[1]).map(([k, v]) => `<div class="bar"><span>${esc(k)}</span><i style="width:${v * 100}%"></i><em>${(v * 100).toFixed(1)}%</em></div>`).join('')}</div>`;
  } else {
    $('#p-result').innerHTML = `<div class="card"><h3>${p.length} predictions${p.length > 100 ? ' (first 100 shown)' : ''}</h3>${table(['#', 'Prediction', reg ? '' : 'Confidence'], p.slice(0, 100).map((x, i) => [i + 1, reg ? n(x.prediction, 2) : x.prediction, reg ? '' : (Math.max(...Object.values(x.probabilities)) * 100).toFixed(1) + '%']))}</div>`;
  }
  $('#p-result').scrollIntoView({behavior: 'smooth', block: 'nearest'});
}

/* ---------- models & history ---------- */
async function rModels() {
  await load();
  $('#m-list').innerHTML = S.models.length ? table(['Name', 'Type', 'Dataset', 'Target', 'Features', 'Saved', 'Test score', ''], S.models.map(m =>
    [m.name, LABEL[m.model_type], m.dataset_name, m.target, H(`<small>${esc(m.features.join(', '))}</small>`), m.saved_at.replace('T', ' '), `${m.score.label} ${n(m.score.value, 3)}`,
     H(`<button class="btn sm" data-act="open" data-id="${m.id}">Open</button> <button class="btn sm" data-act="predict_with" data-id="${m.id}">Predict</button> <button class="btn sm danger" data-act="delmodel" data-id="${m.id}">Delete</button>`)]))
    : empty('No saved models', 'Train a model, then save it from the Evaluation page.', go('train', 'Go to Training'));
}
async function rHist() {
  const h = (await api('/api/history')).history;
  $('#h-list').innerHTML = h.length ? `<p><button class="btn danger" data-act="clearHist">Clear history</button></p>` + table(['Time', 'Model', 'Inputs', 'Result'], h.map(x => [x.time, x.model_name, JSON.stringify(x.inputs), x.summary]))
    : empty('No predictions yet', 'Predictions you make will be listed here.');
}

/* ---------- actions ---------- */
const act = {
  go: d => show(d.v),
  train_with: d => { S.preModel = d.model; show('train'); },
  predict_with: d => { S.pm = d.id; show('predict'); },
  async upload() {
    const f = $('#ds-file').files[0];
    if (!f) throw new Error('Choose a CSV file first.');
    if (!/\.csv$/i.test(f.name)) throw new Error('Only .csv files are supported.');
    if (f.size > 10 * 1024 * 1024) throw new Error('File exceeds the 10 MB limit.');
    const fd = new FormData(); fd.append('file', f);
    const r = await api('/api/datasets', {method: 'POST', body: fd});
    toast('Uploaded ' + r.dataset.name); $('#ds-file').value = '';
    await rDatasets(); await act.inspect({id: r.dataset.id});
  },
  async inspect(d) {
    const p = await api('/api/datasets/' + d.id), names = p.columns.map(c => c.name);
    $('#ds-detail').innerHTML = `<h2>${esc(p.meta.name)}</h2><div class="grid stats">${stat('Rows', p.rows)}${stat('Columns', p.n_columns)}${stat('Missing values', p.total_missing)}${stat('Duplicate rows', p.duplicates)}</div>
<h2>Columns</h2>${table(['Column', 'Type', 'Kind', 'Missing', 'Unique', ''], p.columns.map(c => [c.name, c.dtype, c.kind, c.missing ? H(`<span class="badge warn">${c.missing}</span>`) : 0, c.unique, H(`<button class="btn sm" data-act="uniq" data-id="${d.id}" data-col="${esc(c.name)}">Values</button>`)]))}<div id="ds-uniq"></div>
<h2>Descriptive statistics</h2>${p.statistics.length ? table(['Column', 'Count', 'Mean', 'Std', 'Min', '25%', '50%', '75%', 'Max'], p.statistics.map(s => [s.column, s.count, n(s.mean), n(s.std), n(s.min), n(s['25%']), n(s['50%']), n(s['75%']), n(s.max)])) : '<p class="muted">No numeric columns.</p>'}
<h2>Preview (first ${p.preview.length} rows)</h2>${table(names, p.preview.map(r => names.map(c => r[c] == null ? H('<i class="muted">null</i>') : r[c])))}`;
    $('#ds-detail').scrollIntoView({behavior: 'smooth'});
  },
  async uniq(d) {
    const r = await api(`/api/datasets/${d.id}/unique/${encodeURIComponent(d.col)}`);
    $('#ds-uniq').innerHTML = `<div class="card"><h3>Values in “${esc(d.col)}” (top ${r.values.length})</h3><div class="chips">${r.values.map(v => `<span class="chip">${v.value === null ? '<i>null</i>' : esc(v.value)} <small>×${v.count}</small></span>`).join('')}</div></div>`;
  },
  async delds(d) { if (!confirm('Delete this dataset? Saved models keep working.')) return; await api('/api/datasets/' + d.id, {method: 'DELETE'}); toast('Dataset deleted'); $('#ds-detail').innerHTML = ''; await rDatasets(); },
  async train() {
    const ds = $('#t-ds').value, m = $('#t-model').value, target = $('#t-target').value, features = $$('#t-feats input:checked').map(i => i.value);
    if (!ds) throw new Error('Select a dataset.');
    if (!features.length) throw new Error('Select at least one feature.');
    const ts = +$('#t-test').value, seed = parseInt($('#t-seed').value, 10), thr = +$('#t-thr').value;
    if (!(ts >= 0.1 && ts <= 0.5)) throw new Error('Test size must be between 0.1 and 0.5.');
    if (isNaN(seed) || seed < 0) throw new Error('Random seed must be a non-negative integer.');
    let params = {};
    if (m === 'logistic_regression') params = {C: +$('#t-C').value, max_iter: +$('#t-iter').value, threshold: thr};
    if (m === 'neural_network') {
      const hidden = $('#t-hidden').value.split(',').map(x => parseInt(x.trim(), 10));
      if (hidden.some(isNaN)) throw new Error('Hidden layers must be comma-separated integers, e.g. 16,8.');
      params = {task: $('#t-task').value || undefined, hidden, activation: $('#t-act').value, lr: +$('#t-lr').value, epochs: +$('#t-epochs').value, batch_size: +$('#t-batch').value, threshold: thr};
    }
    const r = await post('/api/train', {dataset_id: ds, model_type: m, features, target, test_size: ts, random_state: seed, params,
      preprocessing: {numeric_impute: $('#t-imp').value, scaling: $('#t-scale').value, drop_duplicates: $('#t-dup').checked}});
    S.cur = {run_id: r.run_id, config: r.config, results: r.results, saved: false};
    toast('Training complete'); show('evaluation');
  },
  async save() {
    const r = await post('/api/models', {run_id: S.cur.run_id, name: $('#sv-name').value});
    Object.assign(S.cur, {saved: true, model_id: r.model.id, name: r.model.name}); toast('Model saved'); rEval();
  },
  async open(d) { const m = await api('/api/models/' + d.id); S.cur = {config: m.config, results: m.results, saved: true, model_id: m.id, name: m.name}; show('evaluation'); },
  async delmodel(d) { if (!confirm('Delete this saved model?')) return; await api('/api/models/' + d.id, {method: 'DELETE'}); if (S.cur?.model_id === d.id) S.cur = null; if (S.pm === d.id) S.pm = null; toast('Model deleted'); await rModels(); },
  async doPredict() {
    const row = {}; let any = false;
    for (const i of $$('#p-form [data-f]')) {
      const v = i.value.trim(); if (v === '') continue; any = true;
      if (i.type === 'number' && !isFinite(Number(v))) throw new Error(`"${i.dataset.f}" must be a number.`);
      row[i.dataset.f] = i.type === 'number' ? Number(v) : v;
    }
    if (!any) throw new Error('Enter at least one value.');
    const body = {rows: [row]}, t = $('#p-thr');
    if (t) { const x = Number(t.value); if (!(x >= 0.01 && x <= 0.99)) throw new Error('Threshold must be between 0.01 and 0.99.'); body.threshold = x; }
    showPred(await post('/api/predict/' + S.pm, body));
  },
  async doCsv() {
    const f = $('#p-csv').files[0];
    if (!f) throw new Error('Choose a CSV file first.');
    if (!/\.csv$/i.test(f.name)) throw new Error('Only .csv files are supported.');
    if (f.size > 10 * 1024 * 1024) throw new Error('File exceeds the 10 MB limit.');
    const fd = new FormData(); fd.append('file', f); const t = $('#p-thr'); if (t) fd.append('threshold', t.value);
    showPred(await api(`/api/predict/${S.pm}/csv`, {method: 'POST', body: fd}));
  },
  async clearHist() { if (!confirm('Clear all prediction history?')) return; await api('/api/history', {method: 'DELETE'}); rHist(); },
};

document.addEventListener('click', e => {
  const b = e.target.closest('[data-act]');
  if (b && !b.disabled && act[b.dataset.act]) busy(b, () => act[b.dataset.act](b.dataset, b));
});
$('#nav').addEventListener('click', e => { const b = e.target.closest('button'); if (b) show(b.dataset.v); });
$('#t-model').addEventListener('change', syncModel);
$('#t-ds').addEventListener('change', () => loadCols().catch(e => toast(e.message, 'err')));
$('#t-target').addEventListener('change', () => renderFeats(false));
$('#p-model').addEventListener('change', () => buildForm().catch(e => toast(e.message, 'err')));
let rt; window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(() => { if (S.view === 'evaluation' && S.cur) rEval(); }, 200); });
show('dashboard');

/* ---------- dark mode ---------- */
function themeLabel() { return document.documentElement.dataset.theme === 'dark' ? '☀ Light mode' : '☾ Dark mode'; }
function applyTheme(t) {
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem('theme', t); } catch {}
  $('#theme-btn').textContent = themeLabel();
  if (S.view === 'evaluation' && S.cur) rEval();   // redraw charts in the new colours
}
$('#theme-btn').textContent = themeLabel();
$('#theme-btn').addEventListener('click', () => applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'));
