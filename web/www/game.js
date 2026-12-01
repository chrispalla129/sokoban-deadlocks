// Sokoban in the browser: the soko crate as WebAssembly (web.wasm, built by build.sh), drawn on a canvas.
// After every push the page runs the quick rules, the ladder and res64 right here (well under 10 ms
// together) and the full search in a worker (worker.js), which can take seconds.

const CUT = 0.161902; // results/eval-v2-seedmean/evaluation.csv: res64, mode fixed, 4 boxes (a probability)
const CUT_LOGIT = Math.log(CUT) - Math.log1p(-CUT); // the net outputs a logit, as in scoring/tune_big10.py
const BUDGET = 2_000_000; // states the full search may expand
const KEYS = { ArrowUp: 0, w: 0, ArrowDown: 1, s: 1, ArrowLeft: 2, a: 2, ArrowRight: 3, d: 3 };
const T = 52; // tile size in CSS pixels
const $ = (id) => document.getElementById(id);
const canvas = $('board'), ctx = canvas.getContext('2d');

let ex, module, worker, searching = false, seq = 0;
let sets = [], levels = [], cur = 0, levelText = '', boxesKey = '', freshLevel = false;
let state = {}, view = { r0: 0, c0: 0, rows: 10, cols: 10 }; // the drawn part of the 10x10 grid

function loadText(text) {
  const b = new TextEncoder().encode(text), p = ex.alloc(b.length);
  new Uint8Array(ex.memory.buffer, p, b.length).set(b);
  return ex.load(p, b.length);
}

async function main() {
  module = await WebAssembly.compile(await (await fetch('web.wasm')).arrayBuffer());
  ex = (await WebAssembly.instantiate(module)).exports;
  sets = (await (await fetch('sets.txt')).text()).split('\n').filter(Boolean);
  $('set').replaceChildren(...sets.map((f, i) => new Option(setLabel(f), i)));
  await openSet(0);
}

function setLabel(f) {
  const n = f.match(/^test_boxes(\d+)/);
  return n ? `Study test levels, ${n[1]} boxes` : `Scaling study: ${f.replace('.txt', '')}`;
}

async function openSet(i) {
  const text = await (await fetch(`levels/${sets[i]}`)).text();
  levels = text.split(/^;/m).slice(1).map((b) => ({ name: b.split('\n')[0].trim(), text: ';' + b }));
  $('set').value = i;
  $('level').replaceChildren(...levels.map((l, j) => new Option(`${j + 1}. ${l.name}`, j)));
  openLevel(0);
}

function openLevel(i) {
  cur = (i + levels.length) % levels.length;
  $('level').value = cur;
  levelText = levels[cur].text;
  if (!loadText(levelText)) return void ($('banner').textContent = `Level ${levels[cur].name} could not be read.`);
  frame();
  $('ladder-desc').textContent = `proof: some group of ≤ ${ex.ladder_max()} boxes can't be solved alone`;
  boxesKey = '';
  freshLevel = true;
  update();
}

// ---- detectors ----

/** f's result and its mean time in ms, repeated for at least 2 ms so tiny times survive the coarse browser clock. */
function timed(f) {
  let n = 0, r, t, t0 = performance.now();
  do { r = f(); n++; } while ((t = performance.now() - t0) < 2 && n < 1000);
  return [r, t / n];
}

function fmt(ms) {
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : ms >= 1 ? `${ms.toFixed(1)} ms` : `${Math.max(1, Math.round(ms * 1000))} µs`;
}

function show(det, cls, text, ms) {
  $(`v-${det}`).className = `v-${cls}`;
  $(`v-${det}`).textContent = text;
  $(`t-${det}`).textContent = ms == null ? '' : fmt(ms);
}

function check() {
  const pos = [0, 1, 2, 3].map((i) => ex.box_word(i)).concat(ex.player());
  const [rules, tr] = timed(() => ex.rules());
  show('rules', rules ? 'lost' : 'ok', rules ? 'lost' : 'no rule fires', tr);
  const t0 = performance.now();
  if (freshLevel) ex.ladder(); // the first call on a level builds its tables
  const tables = performance.now() - t0;
  const [k, tl] = timed(() => ex.ladder());
  show('ladder', k ? 'lost' : 'ok', k ? `lost: ${k} box${k > 1 ? 'es' : ''} can't be solved alone` : 'no dead group', tl);
  if (freshLevel) $('t-ladder').textContent += ` + ${fmt(tables)} tables`;
  const [logit, tn] = timed(() => ex.res64());
  const p = 1 / (1 + Math.exp(-logit)), alarm = logit > CUT_LOGIT;
  show('res64', alarm ? 'warn' : 'ok', `${alarm ? 'warns' : 'quiet'} (p\u00a0=\u00a0${p < 0.001 ? p.toExponential(0) : p.toFixed(3)})`, tn);
  state = { rules, k, alarm, search: null };
  show('search', 'wait', 'searching…', null);
  search(pos);
}

function search(pos) {
  if (searching || !worker) { // a search still running is for an old position: drop it
    worker?.terminate();
    worker = new Worker('worker.js');
    worker.postMessage({ module });
    worker.onmessage = ({ data }) => {
      if (data.seq !== seq) return;
      searching = false;
      state.search = data.lost;
      const n = `${data.states.toLocaleString()}\u00a0states`;
      const [cls, text] = data.lost === 1 ? ['lost', data.states ? `lost (proved, ${n})` : 'lost (the rules fire)']
        : data.lost === 0 ? ['ok', `solvable (${n})`] : ['wait', `gave up after ${n}`];
      show('search', cls, text, data.ms);
      banner();
    };
  }
  searching = true;
  worker.postMessage({ seq: ++seq, level: levelText, pos, budget: BUDGET });
}

function banner() {
  const { rules, k, alarm, search } = state, moves = ex.moves();
  const proved = rules || k > 0 || search === 1;
  const [cls, text] = ex.won() ? ['won', `Solved in ${moves} moves! Press N for the next level.`]
    : proved ? ['lost', 'Lost: this level can no longer be solved. Undo (U) to take the push back.']
    : alarm && search === 0 ? ['warn', 'res64 warns, but the search found a solution: a false alarm.']
    : alarm ? ['warn', 'res64 thinks this may be lost; the proofs have not confirmed it.']
    : ['', `${moves} moves`];
  $('banner').className = canvas.className = cls;
  $('banner').textContent = text;
  $('info').textContent = `${$('set').selectedOptions[0].text} · level ${levels[cur].name} · ${moves} moves`;
}

// ---- drawing ----

const cells = () => Array.from({ length: 100 }, (_, i) => ex.cell(i));
/** Wall with no floor around it: left undrawn, so the page shows through. */
function rock(f, r, c) {
  const wall = (r, c) => r < 0 || r > 9 || c < 0 || c > 9 || f[r * 10 + c] & 1;
  return [-1, 0, 1].every((dr) => [-1, 0, 1].every((dc) => wall(r + dr, c + dc)));
}

/** Sizes the canvas to the level's drawn cells. */
function frame() {
  const f = cells(), shown = [...Array(100).keys()].filter((i) => !rock(f, Math.floor(i / 10), i % 10));
  const rs = shown.map((i) => Math.floor(i / 10)), cs = shown.map((i) => i % 10);
  const r0 = Math.min(...rs), c0 = Math.min(...cs), dpr = Math.min(devicePixelRatio || 1, 3);
  view = { r0, c0, rows: Math.max(...rs) - r0 + 1, cols: Math.max(...cs) - c0 + 1 };
  canvas.width = view.cols * T * dpr;
  canvas.height = view.rows * T * dpr;
  canvas.style.width = `${view.cols * T}px`;
  ctx.setTransform(dpr, 0, 0, dpr, -c0 * T * dpr, -r0 * T * dpr);
}

function draw() {
  const f = cells();
  ctx.clearRect(0, 0, 10 * T, 10 * T);
  for (let i = 0; i < 100; i++) {
    const r = Math.floor(i / 10), c = i % 10, x = c * T, y = r * T, cx = x + T / 2, cy = y + T / 2;
    if (f[i] & 1) {
      if (rock(f, r, c)) continue;
      ctx.fillStyle = '#4a4f5c';
      ctx.fillRect(x, y, T, T);
      ctx.strokeStyle = '#363a44';
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let k = 0; k < 3; k++) {
        ctx.moveTo(x, y + k * T / 3); ctx.lineTo(x + T, y + k * T / 3);
        const bx = x + ((k + r) % 2 ? T * 0.25 : T * 0.75);
        ctx.moveTo(bx, y + k * T / 3); ctx.lineTo(bx, y + (k + 1) * T / 3);
      }
      ctx.stroke();
      continue;
    }
    ctx.fillStyle = '#e9e1d0';
    ctx.fillRect(x, y, T, T);
    ctx.strokeStyle = '#d9cfba';
    ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, T - 1, T - 1);
    if (f[i] & 2) {
      ctx.strokeStyle = '#d0603a';
      ctx.lineWidth = 3;
      ctx.beginPath(); ctx.arc(cx, cy, T * 0.2, 0, 2 * Math.PI); ctx.stroke();
      ctx.fillStyle = '#d0603a';
      ctx.beginPath(); ctx.arc(cx, cy, T * 0.06, 0, 2 * Math.PI); ctx.fill();
    }
    if (f[i] & 4) {
      const onGoal = f[i] & 2, dark = onGoal ? '#2f6b3e' : '#8a5a24', m = 5;
      ctx.fillStyle = onGoal ? '#5aa469' : '#c98d45';
      ctx.strokeStyle = dark;
      ctx.lineWidth = 3;
      ctx.beginPath(); ctx.roundRect(x + m, y + m, T - 2 * m, T - 2 * m, 5); ctx.fill(); ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(x + 2 * m, y + 2 * m); ctx.lineTo(x + T - 2 * m, y + T - 2 * m);
      ctx.moveTo(x + T - 2 * m, y + 2 * m); ctx.lineTo(x + 2 * m, y + T - 2 * m);
      ctx.stroke();
    }
    if (f[i] & 8) {
      ctx.fillStyle = '#3b6fd8';
      ctx.strokeStyle = '#24479a';
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(cx, cy, T * 0.3, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
      for (const dx of [-6, 6]) {
        ctx.fillStyle = '#fff';
        ctx.beginPath(); ctx.arc(cx + dx, cy - 4, 4, 0, 2 * Math.PI); ctx.fill();
        ctx.fillStyle = '#1b1f2a';
        ctx.beginPath(); ctx.arc(cx + dx, cy - 3, 2, 0, 2 * Math.PI); ctx.fill();
      }
    }
  }
}

function update() {
  draw();
  const key = [0, 1, 2, 3].map((i) => ex.box_word(i)).join();
  if (key !== boxesKey) { // the verdicts change only when a box moves
    boxesKey = key;
    check();
    freshLevel = false;
  }
  banner();
}

// ---- input ----

addEventListener('keydown', (e) => {
  if (!ex || e.target.tagName === 'SELECT' || e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (k in KEYS) ex.step(KEYS[k]);
  else if (k === 'u' || k === 'z' || k === 'Backspace') ex.undo();
  else if (k === 'r') ex.restart();
  else if (k === 'n' || k === 'p') return void openLevel(cur + (k === 'n' ? 1 : -1));
  else return;
  e.preventDefault();
  update();
});

canvas.addEventListener('click', (e) => { // a step toward the tapped square
  const b = canvas.getBoundingClientRect(), p = ex.player();
  const dr = view.r0 + Math.floor((e.clientY - b.top) / b.height * view.rows) - Math.floor(p / 10);
  const dc = view.c0 + Math.floor((e.clientX - b.left) / b.width * view.cols) - p % 10;
  if (!dr && !dc) return;
  ex.step(Math.abs(dr) > Math.abs(dc) ? (dr < 0 ? 0 : 1) : (dc < 0 ? 2 : 3));
  update();
});

$('undo').onclick = () => { ex.undo(); update(); };
$('restart').onclick = () => { ex.restart(); update(); };
$('prev').onclick = () => openLevel(cur - 1);
$('next').onclick = () => openLevel(cur + 1);
$('level').onchange = (e) => openLevel(+e.target.value);
$('set').onchange = (e) => openSet(+e.target.value);
matchMedia('(prefers-color-scheme: dark)').onchange = () => ex && draw();

main().catch((e) => { $('banner').textContent = `Could not start: ${e.message}`; });
