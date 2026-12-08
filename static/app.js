const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const color = (c) => `var(--c-${c}, #888)`;
const money = (n, cur = '$') => (n == null ? '—' : cur + Number(n).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 }));
const LOW = 0.6;
const rows = [];
let selected = null;

async function upload(fd, count) {
  const p = $('#progress');
  p.hidden = false;
  p.querySelector('span').textContent = `Reading ${count} receipt${count > 1 ? 's' : ''} with OCR + BERT…`;
  p.querySelector('i').style.width = '15%';
  const timer = setInterval(() => {
    const i = p.querySelector('i');
    i.style.width = Math.min(92, parseFloat(i.style.width) + 8) + '%';
  }, 400);
  try {
    const r = await fetch('/api/receipts', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || 'Failed');
    d.results.forEach((x) => { if (!x.error) rows.unshift(x); });
    render();
    if (d.results[0] && !d.results[0].error) select(d.results[0].id);
  } catch (e) {
    alert(e.message);
  } finally {
    clearInterval(timer);
    p.hidden = true;
  }
}

function addSamples(names) {
  const fd = new FormData();
  fd.append('samples', names.join(','));
  names.forEach((n) => document.querySelector(`.sample[data-name="${n}"]`)?.classList.add('used'));
  upload(fd, names.length);
}

function render() {
  $('#count').textContent = rows.length ? `${rows.length} receipt${rows.length > 1 ? 's' : ''}` : '';
  $('#csvBtn').disabled = $('#xlsxBtn').disabled = !rows.length;
  $('#rows').innerHTML = rows.length ? rows.map((r) => `
    <tr data-id="${r.id}" class="${r.id === selected ? 'sel' : ''}">
      <td><img src="${r.thumb}" alt=""></td>
      <td>${esc(r.date ?? '—')}</td>
      <td><div class="merchant">${esc(r.merchant)}</div><div class="sub">${esc(r.file)}</div></td>
      <td><select class="cat" data-id="${r.id}" style="--dot:${color(r.category)}">
        ${window.CATEGORIES.map((c) => `<option ${c === r.category ? 'selected' : ''}>${c}</option>`).join('')}</select>
        ${r.edited ? '<span class="badge edited">edited</span>' : r.confidence < LOW ? '<span class="badge">check</span>' : ''}</td>
      <td class="num">${money(r.total, r.currency)}</td>
      <td><span class="conf ${r.confidence < LOW ? 'low' : ''}"><span class="m"><i style="width:${Math.round(r.confidence * 100)}%"></i></span>${Math.round(r.confidence * 100)}%</span></td>
    </tr>`).join('') : '<tr class="empty"><td colspan="6">Add a receipt to start.</td></tr>';
  summary();
}

function summary() {
  const by = {};
  let total = 0;
  rows.forEach((r) => { by[r.category] = (by[r.category] || 0) + (r.total || 0); total += r.total || 0; });
  $('#grand').textContent = money(total);
  const max = Math.max(1, ...Object.values(by));
  $('#bars').innerHTML = Object.entries(by).sort((a, b) => b[1] - a[1]).map(([c, v]) => `
    <div class="bar"><div class="lbl"><span>${c}</span><span>${money(v)} · ${Math.round((100 * v) / (total || 1))}%</span></div>
    <div class="t"><i style="width:${(100 * v) / max}%;background:${color(c)}"></i></div></div>`).join('') || '<p class="hint">No expenses yet.</p>';
}

function select(id) {
  selected = id;
  const r = rows.find((x) => x.id === id);
  document.querySelectorAll('#rows tr').forEach((tr) => tr.classList.toggle('sel', tr.dataset.id === id));
  if (!r) return;
  $('#detail').innerHTML = `<h2>${esc(r.merchant)}</h2>
    <p class="hint">${esc(r.date ?? 'no date')} · ${money(r.total, r.currency)}</p>
    <h3>BERT top predictions</h3>
    <div class="top3">${r.top3.map((t) => `<div><span>${t.category}</span><span class="t"><i style="width:${t.p * 100}%;background:${color(t.category)}"></i></span><span>${Math.round(t.p * 100)}%</span></div>`).join('')}</div>
    <h3 style="margin-top:12px">OCR text</h3><pre>${esc(r.text)}</pre>`;
}

$('#rows').addEventListener('click', (e) => {
  const tr = e.target.closest('tr[data-id]');
  if (tr && e.target.tagName !== 'SELECT') select(tr.dataset.id);
});
$('#rows').addEventListener('change', (e) => {
  if (!e.target.matches('select.cat')) return;
  const r = rows.find((x) => x.id === e.target.dataset.id);
  r.category = e.target.value;
  r.edited = true;
  render();
});
document.querySelectorAll('.sample').forEach((b) => b.addEventListener('click', () => addSamples([b.dataset.name])));
$('#allBtn').addEventListener('click', () => addSamples([...document.querySelectorAll('.sample:not(.used)')].map((b) => b.dataset.name)));
$('#files').addEventListener('change', (e) => {
  const fd = new FormData();
  [...e.target.files].forEach((f) => fd.append('files', f));
  if (e.target.files.length) upload(fd, e.target.files.length);
  e.target.value = '';
});
const drop = $('#drop');
['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', (e) => {
  const fd = new FormData();
  [...e.dataTransfer.files].forEach((f) => fd.append('files', f));
  upload(fd, e.dataTransfer.files.length);
});

async function exportAs(format) {
  const r = await fetch('/api/export', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ format, rows }) });
  const blob = await r.blob();
  const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: `expenses.${format}` });
  a.click();
}
$('#xlsxBtn').onclick = () => exportAs('xlsx');
$('#csvBtn').onclick = () => exportAs('csv');

fetch('/api/health').then((r) => r.json()).then((h) => {
  $('#modelChip').textContent = h.status === 'ok' ? `model: ${h.model.split('/').pop()}` : 'model not loaded';
});
render();
