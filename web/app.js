const SAMPLES = [
  ['Patient vs. father', 0.15, 'Mr. Sharma was admitted with severe chest pain. He was started on aspirin. The pain subsided after two days. It returned after the medication was stopped. His father had diabetes; he died at 60.'],
  ['Tests + family history', 0.15, 'Mrs. Mehta presented with persistent headache. She was given ibuprofen. A CT scan was ordered. The scan was normal. The headache improved overnight. Her mother had asthma; she was treated for years.'],
  ['Unsure case', 0.95, 'Mr. Bhatt was seen for tremors in both hands. His father was diagnosed with Parkinson disease. An MRI has been scheduled.'],
  ['Where it fails', 0.15, 'Ms. Banerjee presented with joint stiffness. Her father had gout. He passed away in 2019. She was started on naproxen.'],
];
const COLORS = ['#d9e4ff', '#d5efe3', '#fbdfe3', '#eadffa', '#fde8cc', '#d6eef5', '#eee9d5', '#f4dcef'];
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

async function post(url, body) {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error((await r.json()).error || r.statusText);
  return r.json();
}

// ---- tabs
document.querySelectorAll('nav button').forEach(b => b.onclick = () => {
  document.querySelectorAll('nav button').forEach(x => x.classList.toggle('active', x === b));
  document.querySelectorAll('.tab').forEach(t => t.hidden = t.id !== b.dataset.tab);
  if (b.dataset.tab === 'results') loadResults();
});

// ---- coreference
let res = null, num = {}, selected = null, request = 0;

async function run(keep = null) {
  const id = ++request;
  try {
    const data = await post('/api/analyze', { text: $('input').value, tau: +$('tau').value });
    if (id !== request) return;
    res = data;
  } catch (e) {
    $('note').innerHTML = `<span class="empty">Could not reach the server: ${esc(e.message)}</span>`;
    return;
  }
  num = {};
  Object.values(res.clusters).forEach(c => { if (!(c in num)) num[c] = Object.keys(num).length + 1; });
  selected = keep !== null && keep < res.mentions.length ? keep : null;
  drawNote(); drawStructured(); drawWhy();
}

function drawNote() {
  if (!res.sentences.length) { $('note').innerHTML = '<span class="empty">Type or pick a note first.</span>'; return; }
  const parts = [];
  res.sentences.forEach((s, si) => {
    for (let t = 0; t < s.length;) {
      const i = res.mentions.findIndex(m => m.sent === si && m.start === t);
      const first = s[t];
      let html;
      if (i >= 0) {
        const m = res.mentions[i], rev = res.ambiguous.includes(i);
        const color = rev ? '' : COLORS[(num[res.clusters[i]] - 1) % COLORS.length];
        html = `<span class="m${rev ? ' review' : ''}${i === selected ? ' sel' : ''}" data-i="${i}" role="button" tabindex="0" style="--c:${color}">${esc(m.text)}<sup>${rev ? '?' : num[res.clusters[i]]}</sup></span>`;
        t = m.end;
      } else { html = esc(s[t]); t++; }
      parts.push((parts.length && !/^[.,;:!?)]/.test(first) ? ' ' : '') + html);
    }
  });
  $('note').innerHTML = parts.join('');
}

function drawStructured() {
  const titles = { persons: 'People', symptoms: 'Symptoms / problems', treatments: 'Treatments', tests: 'Tests', family_history: 'Family history' };
  const d = res.structured;
  let h = '';
  for (const [k, title] of Object.entries(titles)) {
    if (!d[k].length) continue;
    h += `<div class="group"><h3>${title}</h3>` + d[k].map(g =>
      '<div class="chain">' + g.map(t => `<span>${esc(t)}</span>`).join('&rarr;') + '</div>').join('') + '</div>';
  }
  if (d.needs_review.length)
    h += '<div class="group"><h3>Needs human review</h3><div class="chain">' +
      d.needs_review.map(t => `<span>${esc(t)}</span>`).join('') + '</div></div>';
  $('out').innerHTML = h || '<span class="empty">No clinical mentions detected.</span>';
}

function drawWhy() {
  const el = $('why');
  if (selected === null) { el.className = 'empty'; el.textContent = 'Click any highlighted mention.'; return; }
  el.className = '';
  const m = res.mentions[selected], opts = m.options;
  let h = `<b>${esc(m.text)}</b> &nbsp;&middot;&nbsp; ${esc(m.type)} &nbsp;&middot;&nbsp; ${esc(m.exp)}`;
  if (!opts.length) { el.innerHTML = h + '<div class="verdict">No earlier mention of a compatible type, so this starts a new entity.</div>'; return; }
  h += opts.slice(0, 6).map(o => `<div class="cand"><span>${o.j === null ? '<i>new entity</i>' : esc(res.mentions[o.j].text)}</span>
    <div class="bar"><div style="width:${(o.p * 100).toFixed(1)}%"></div></div><span>${(o.p * 100).toFixed(1)}%</span></div>`).join('');
  const margin = opts[0].p - opts[1].p, tau = +$('tau').value;
  h += `<div class="verdict">Gap between top two: <b>${margin.toFixed(2)}</b>. Threshold: <b>${tau.toFixed(2)}</b>. ` +
    (res.ambiguous.includes(selected) ? 'Gap is below the threshold, so it is sent for human review.' : 'Gap is large enough, so the top option is accepted.') + '</div>';
  el.innerHTML = h;
}

function pick(e) {
  const t = e.target.closest('.m');
  if (!t) return;
  selected = +t.dataset.i; drawNote(); drawWhy();
}
$('note').addEventListener('click', pick);
$('note').addEventListener('keydown', e => { if (e.key === 'Enter') pick(e); });
$('run').onclick = () => run();
$('tau').oninput = () => { $('tauv').textContent = (+$('tau').value).toFixed(2); run(selected); };
SAMPLES.forEach(([label, tau, text]) => {
  const b = document.createElement('button');
  b.textContent = label;
  b.onclick = () => { $('input').value = text; $('tau').value = tau; $('tauv').textContent = tau.toFixed(2); run(); };
  $('samples').appendChild(b);
});
$('json').onclick = () => {
  if (!res) return;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(res.structured, null, 2)], { type: 'application/json' }));
  a.download = 'patient_information.json'; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};

// ---- language model
async function runLM() {
  const text = $('lm-input').value;
  if (!text.trim()) return;
  const d = await post('/api/perplexity', { text });
  $('lm-out').hidden = false;
  $('ppl').textContent = d.perplexity.toFixed(1);
  $('oov').textContent = d.oov_rate.toFixed(0) + '%';
  $('lm-words').innerHTML = d.tokens.map(t => {
    const style = t.unknown ? 'background:#fbdfe3;color:#8f1f2f'
      : `background:rgba(43,69,147,${(0.08 + 0.87 * t.prob).toFixed(2)});color:${t.prob > .5 ? '#fff' : '#1c2333'}`;
    return `<span style="${style}" title="P = ${t.prob.toFixed(4)}${t.unknown ? ' (unknown word)' : ''}">${esc(t.word)}</span>`;
  }).join('');
}
$('lm-run').onclick = runLM;
document.querySelectorAll('[data-lm]').forEach(b => b.onclick = () => { $('lm-input').value = b.dataset.lm; runLM(); });

// ---- experiments
async function loadResults() {
  const el = $('results-body');
  const r = await fetch('/api/results');
  if (!r.ok) { el.textContent = 'No results yet. Run: python main.py evaluate'; return; }
  const d = await r.json();
  const f = v => v.toFixed(1);
  const sets = Object.keys(d.sizes);
  let h = '<h2>Mention detection (CRF)</h2><table><tr><th>Test set</th><th>Precision</th><th>Recall</th><th>F1</th></tr>' +
    sets.map(s => { const x = d.mention_detection[s]; return `<tr><td>${s}</td><td>${f(x.P)}</td><td>${f(x.R)}</td><td>${f(x.F1)}</td></tr>`; }).join('') + '</table>';
  h += '<h2>Experiencer classification</h2><table><tr><th>Test set</th><th>Accuracy</th><th>Macro F1</th></tr>' +
    sets.map(s => { const x = d.experiencer[s]; return `<tr><td>${s}</td><td>${f(x.accuracy)}</td><td>${f(x.macro_F1)}</td></tr>`; }).join('') + '</table>';
  h += '<h2>Language model</h2><table><tr><th>Test set</th><th>Perplexity</th><th>OOV %</th></tr>' +
    sets.map(s => { const x = d.language_model[s]; return `<tr><td>${s}</td><td>${f(x.perplexity)}</td><td>${f(x.oov_rate)}</td></tr>`; }).join('') + '</table>';
  h += '<h2>Coreference, out-of-template test set (mean ± std, gold mentions)</h2><table><tr><th>System</th><th>MUC</th><th>B³</th><th>CEAF-e</th><th>CoNLL F1</th></tr>' +
    Object.entries(d.coref['Out-of-template test']).map(([k, m]) => `<tr><td>${k}</td>` + ['MUC', 'B3', 'CEAFe', 'CoNLL'].map(x => `<td>${f(m[x].mean)}${m[x].std ? ' ± ' + f(m[x].std) : ''}</td>`).join('') + '</tr>').join('') + '</table>';
  h += '<h2>Abstention</h2><table><tr><th>Threshold τ</th><th>Coverage %</th><th>Accuracy %</th></tr>' +
    d.abstention.map(x => `<tr><td>${x.tau.toFixed(2)}</td><td>${f(x.coverage)}</td><td>${x.accuracy === null ? '-' : f(x.accuracy)}</td></tr>`).join('') + '</table>';
  el.className = 'card'; el.innerHTML = h;
}

$('input').value = SAMPLES[0][2];
run();
