'use strict';
/* City Traffic Flow Solver — Smart Network Telemetry & Interactive Simulation
   Rule used at every junction: incoming traffic = outgoing traffic.
   Each rule becomes one linear equation, and Gauss-Jordan elimination solves the system. */

const EXT = 'EXT';   // special junction meaning "outside the map"; it has no equation
const EPS = 1e-9;    // anything smaller than this is treated as zero

let roads = [];      // each road: { id, name, from, to, flow }  (flow is null when unknown)
let nextId = 1;
let result = null;   // filled in by solve()
let freeValues = {}; // interactive slider values for free roads when kind === 'multiple'
let nodePos = {};    // persisted [x, y] positions on the 600x420 SVG stage
let animPaused = false;
let hotRoadId = null;

const SVG_W = 600;
const SVG_H = 420;
const SVG_NS = 'http://www.w3.org/2000/svg';

const $ = id => document.getElementById(id);

// Example networks: [name, from, to, flow]. null means "unknown".
const EXAMPLES = {
  unique: [
    ['R1', 'EXT', 'A', 500],
    ['R2', 'A', 'B', null],
    ['R3', 'A', 'C', null],
    ['R4', 'B', 'D', 200],
    ['R5', 'C', 'D', null],
    ['R6', 'D', 'EXT', null]
  ],
  none: [
    ['R1', 'EXT', 'A', 400],
    ['R2', 'A', 'B', null],
    ['R3', 'A', 'C', 200],
    ['R4', 'B', 'EXT', 300],
    ['R5', 'C', 'EXT', 200]
  ],
  multiple: [
    ['R1', 'EXT', 'A', 600],
    ['R2', 'A', 'B', null],
    ['R3', 'A', 'C', null],
    ['R4', 'B', 'C', null],
    ['R5', 'B', 'EXT', 100],
    ['R6', 'C', 'EXT', 500]
  ],
  roundabout: [
    ['R1', 'EXT', 'A', 400],
    ['R2', 'A', 'B', null],
    ['R3', 'EXT', 'B', 200],
    ['R4', 'B', 'EXT', 350],
    ['R5', 'B', 'C', null],
    ['R6', 'C', 'EXT', 150],
    ['R7', 'C', 'D', null],
    ['R8', 'D', 'EXT', 100],
    ['R9', 'D', 'A', 150]
  ]
};

/* ---------- small DOM helpers (text always set via textContent) ---------- */
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function svgEl(tag, attrs, text) {
  const e = document.createElementNS(SVG_NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  return e;
}

function fmt(v) {
  const r = Math.round(v * 1e4) / 1e4;
  return String(r === 0 ? 0 : r);
}

function showMsg(text, good) {
  const m = $('msg');
  m.textContent = text;
  m.className = text ? (good ? 'good' : 'error') : '';
}

function junctions() {
  return [...new Set(roads.flatMap(r => [r.from, r.to]))];
}

/* ---------- input validation ---------- */
function validate(name, from, to, flowText, unknown) {
  if (!name || !from || !to) return 'Road name, start junction and end junction are all required.';
  if (from.toLowerCase() === to.toLowerCase()) return 'A road must connect two different junctions.';
  if (roads.some(r => r.name.toLowerCase() === name.toLowerCase())) {
    return 'The road name "' + name + '" is already used. Pick another one.';
  }
  if (unknown) return '';
  if (flowText === '') return 'Enter a traffic flow, or tick "unknown".';
  const v = Number(flowText);
  if (!Number.isFinite(v)) return 'Traffic flow must be a real number (NaN and Infinity are not allowed).';
  if (v < 0) return 'A known traffic count cannot be negative.';
  return '';
}

function pushRoad(name, from, to, flow) {
  const fix = s => (s.toLowerCase() === 'ext' ? EXT : s);
  roads.push({ id: nextId++, name, from: fix(from), to: fix(to), flow });
}

/* ---------- equations ---------- */
function buildSystem() {
  const unk = roads.filter(r => r.flow === null);
  const col = new Map(unk.map((r, i) => [r.id, i]));
  const rows = junctions().filter(j => j !== EXT).map(j => {
    const row = Array(unk.length + 1).fill(0);
    roads.forEach(r => {
      const sign = r.to === j ? 1 : (r.from === j ? -1 : 0);
      if (!sign) return;
      if (r.flow === null) row[col.get(r.id)] += sign;
      else row[unk.length] -= sign * r.flow;
    });
    return row;
  });
  return { unk, rows };
}

/* ---------- Gauss-Jordan elimination with partial pivoting ---------- */
function gaussJordan(matrix, n) {
  const A = matrix.map(r => r.slice());
  const pivots = [];
  let row = 0;
  for (let c = 0; c < n && row < A.length; c++) {
    let best = row;
    for (let i = row + 1; i < A.length; i++) {
      if (Math.abs(A[i][c]) > Math.abs(A[best][c])) best = i;
    }
    if (Math.abs(A[best][c]) < EPS) continue;
    [A[row], A[best]] = [A[best], A[row]];
    const d = A[row][c];
    A[row] = A[row].map(v => v / d);
    for (let i = 0; i < A.length; i++) {
      if (i === row) continue;
      const f = A[i][c];
      if (Math.abs(f) > EPS) A[i] = A[i].map((v, k) => v - f * A[row][k]);
    }
    pivots.push(c);
    row++;
  }
  return { A, pivots };
}

function formula(c, terms) {
  const used = terms.filter(t => Math.abs(t[0]) > EPS);
  let s = (Math.abs(c) > EPS || !used.length) ? fmt(c) : '';
  used.forEach(([k, nm]) => {
    const part = (Math.abs(k) === 1 ? '' : fmt(Math.abs(k))) + nm;
    s += s ? (k < 0 ? ' - ' : ' + ') + part : (k < 0 ? '-' : '') + part;
  });
  return s;
}

/* ---------- recompute values for free-variable sliders ---------- */
function evaluateSolution(res) {
  if (!res || res.kind === 'none') return;
  res.pivots.forEach((c, i) => {
    let val = res.A[i][res.n];
    res.free.forEach(f => {
      val -= res.A[i][f] * (freeValues[res.unk[f].id] || 0);
    });
    res.values[res.unk[c].id] = Math.abs(val) < EPS ? 0 : val;
  });
  res.free.forEach(f => {
    res.values[res.unk[f].id] = freeValues[res.unk[f].id] || 0;
  });

  const total = list => list.reduce((s, r) => s + (r.flow !== null ? r.flow : res.values[r.id]), 0);
  res.checks = junctions().filter(j => j !== EXT).map(j => {
    const inn = total(roads.filter(r => r.to === j));
    const out = total(roads.filter(r => r.from === j));
    return { j, inn, out, ok: Math.abs(inn - out) < 1e-6 };
  });
}

/* ---------- solve, classify, verify ---------- */
function solve() {
  if (!roads.length) { showMsg('Add at least one road first.'); return; }
  showMsg('');
  const { unk, rows } = buildSystem();
  const n = unk.length;
  const { A, pivots } = gaussJordan(rows, n);
  const rank = pivots.length;
  const res = {
    n, rank, unk, A, pivots, free: [],
    values: {}, formulas: {}, notes: [], checks: [],
    validRange: null
  };

  if (A.slice(rank).some(r => Math.abs(r[n]) > 1e-7)) {
    res.kind = 'none';
  } else {
    const free = unk.map((_, i) => i).filter(i => !pivots.includes(i));
    res.free = free;
    res.kind = free.length ? 'multiple' : 'unique';
    freeValues = {};
    free.forEach(f => {
      freeValues[unk[f].id] = 0;
      res.formulas[unk[f].id] = 'free (choose any value)';
    });
    pivots.forEach((c, i) => {
      res.formulas[unk[c].id] = formula(A[i][n], free.map(f => [-A[i][f], unk[f].name]));
    });

    evaluateSolution(res);

    const negatives = unk.filter(r => res.values[r.id] < -1e-7).map(r => r.name + ' = ' + fmt(res.values[r.id]));
    if (n === 0) res.notes.push(['ok', 'Every road already has a known flow, so only the balance check below was needed.']);
    if (res.kind === 'unique' && negatives.length) {
      res.notes.push(['bad', 'The only mathematical solution has negative flow (' + negatives.join(', ') +
        '). Traffic cannot be negative on a one-way road, so these numbers are not physically possible. Re-check the known counts or road directions.']);
    }
    if (res.kind === 'multiple') {
      if (free.length === 1) {
        const f = free[0];
        let lo = 0, hi = Infinity, possible = true;
        pivots.forEach((c, i) => {
          const k = A[i][n], a = -A[i][f];
          if (a > EPS) lo = Math.max(lo, -k / a);
          else if (a < -EPS) hi = Math.min(hi, k / -a);
          else if (k < -1e-7) possible = false;
        });
        if (possible && lo <= hi + 1e-9) {
          res.validRange = { lo, hi, roadId: unk[f].id };
          const range = hi === Infinity ? 'at least ' + fmt(lo) : 'between ' + fmt(lo) + ' and ' + fmt(hi);
          res.notes.push(['ok', 'Physically valid solutions exist: choose ' + unk[f].name + ' ' + range + ' vehicles per hour and no road goes negative. Use the slider below to explore live flows!']);
          if (negatives.length) res.notes.push(['warn', 'At ' + unk[f].name + ' = 0, a dependent road is negative. Drag the slider into the valid range to see non-negative flows.']);
        } else {
          res.notes.push(['bad', 'There are infinitely many mathematical solutions, but every one of them makes some road negative. No physically valid solution exists.']);
        }
      } else {
        res.notes.push(['warn', free.length + ' roads are free. Adjust the sliders below so that every road formula stays at or above 0.']);
      }
    }
  }
  result = res;
  renderAll();
}

/* ---------- effective flow & status helpers ---------- */
function roadVisualState(r) {
  if (r.flow !== null) return { val: r.flow, status: 'known', text: fmt(r.flow) };
  if (result && result.kind !== 'none' && r.id in result.values) {
    const v = result.values[r.id];
    const isFree = result.free && result.free.some(f => result.unk[f].id === r.id);
    if (v < -1e-7) return { val: v, status: 'neg', text: fmt(v) };
    if (isFree) return { val: v, status: 'unk', text: fmt(v) + ' (free)' };
    return { val: v, status: 'sol', text: fmt(v) };
  }
  return { val: null, status: 'unk', text: '?' };
}

function maxRoadFlow() {
  let max = 100;
  roads.forEach(r => {
    const st = roadVisualState(r);
    if (st.val !== null) max = Math.max(max, Math.abs(st.val));
  });
  return max;
}

/* ---------- KPI summary strip ---------- */
function renderKPIs() {
  const knownCount = roads.filter(r => r.flow !== null).length;
  const unkCount = roads.length - knownCount;
  const js = junctions();
  const internalJs = js.filter(j => j !== EXT);
  const extLinks = roads.filter(r => r.from === EXT || r.to === EXT).length;
  const extInflow = roads
    .filter(r => r.from === EXT)
    .reduce((sum, r) => {
      const st = roadVisualState(r);
      return sum + (st.val !== null && st.val > 0 ? st.val : 0);
    }, 0);

  $('kpiRoads').textContent = String(roads.length);
  $('kpiSplit').textContent = knownCount + ' known • ' + unkCount + ' unknown';
  $('kpiJunctions').textContent = String(internalJs.length);
  $('kpiExt').textContent = 'External links: ' + extLinks;
  $('kpiFlow').textContent = fmt(extInflow);
  $('tableCount').textContent = roads.length + (roads.length === 1 ? ' road' : ' roads');

  const statusEl = $('kpiStatus');
  const rankEl = $('kpiRank');
  statusEl.className = 'kpi-val';

  if (!roads.length) {
    statusEl.textContent = 'Empty';
    rankEl.textContent = 'Add roads to begin';
  } else if (!result) {
    statusEl.textContent = 'Pending';
    statusEl.classList.add('warn');
    rankEl.textContent = 'Press Solve Network';
  } else if (result.kind === 'unique') {
    const hasNeg = result.unk.some(r => result.values[r.id] < -1e-7);
    statusEl.textContent = hasNeg ? 'Invalid Flow' : 'Solved';
    statusEl.classList.add(hasNeg ? 'bad' : 'ok');
    rankEl.textContent = 'Rank ' + result.rank + ' / ' + result.n + ' unknowns';
  } else if (result.kind === 'multiple') {
    statusEl.textContent = 'Multiple';
    statusEl.classList.add('warn');
    rankEl.textContent = result.free.length + ' free road' + (result.free.length === 1 ? '' : 's');
  } else {
    statusEl.textContent = 'Conflict';
    statusEl.classList.add('bad');
    rankEl.textContent = 'Inconsistent system';
  }
}

/* ---------- table & equations rendering ---------- */
function renderTable() {
  const tb = $('rows');
  tb.replaceChildren();
  if (!roads.length) {
    const tr = el('tr');
    const td = el('td', 'empty', 'No roads yet. Add one or load a preset network.');
    td.colSpan = 4;
    tr.append(td);
    tb.append(tr);
    return;
  }

  const peak = maxRoadFlow();
  roads.forEach((r, idx) => {
    const st = roadVisualState(r);
    const tr = el('tr', 'row-enter' + (hotRoadId === r.id ? ' is-hot' : ''));
    tr.style.animationDelay = Math.min(idx * 0.03, 0.25) + 's';
    tr.dataset.roadId = String(r.id);

    tr.append(el('td', '', r.name));

    const routeTd = el('td');
    const pill = el('span', 'route-pill');
    pill.append(el('span', '', r.from), el('span', 'route-arrow', '→'), el('span', '', r.to));
    routeTd.append(pill);
    tr.append(routeTd);

    const flowTd = el('td', 'flow-cell');
    const valLabel = st.status === 'unk' && st.val === null
      ? 'unknown'
      : (st.status === 'sol' ? fmt(st.val) + ' (solved)' : st.text);
    const valCls = st.status === 'neg' ? 'neg' : (st.status === 'sol' ? 'sol-val' : (st.status === 'unk' ? 'unk' : ''));
    flowTd.append(el('div', valCls, valLabel));

    const barWrap = el('div', 'flow-bar-wrap');
    const barFill = el('div', 'flow-bar-fill ' + (st.status === 'known' ? '' : st.status));
    const pct = st.val !== null ? Math.min(100, Math.max(4, (Math.abs(st.val) / peak) * 100)) : 50;
    barFill.style.width = pct + '%';
    barWrap.append(barFill);
    flowTd.append(barWrap);
    tr.append(flowTd);

    const actTd = el('td');
    const b = el('button', 'btn tiny danger', 'Remove');
    b.setAttribute('aria-label', 'Remove road ' + r.name);
    b.addEventListener('click', () => {
      roads = roads.filter(x => x.id !== r.id);
      if (hotRoadId === r.id) hotRoadId = null;
      changed();
    });
    actTd.append(b);
    tr.append(actTd);

    tr.addEventListener('mouseenter', () => setHotRoad(r.id));
    tr.addEventListener('mouseleave', () => setHotRoad(null));
    tb.append(tr);
  });
}

function renderEquations() {
  const ul = $('eqs');
  ul.replaceChildren();
  const js = junctions().filter(j => j !== EXT);
  if (!js.length) {
    ul.append(el('li', '', 'Equations appear here once roads connect to internal junctions.'));
    return;
  }
  const side = list => list.length
    ? list.map(r => r.flow === null ? r.name : fmt(r.flow) + ' (' + r.name + ')').join(' + ')
    : '0';

  const checkMap = new Map((result && result.checks ? result.checks : []).map(c => [c.j, c.ok]));
  js.forEach(j => {
    const ok = checkMap.get(j);
    const cls = result && result.kind === 'none' ? 'bad' : (ok === true ? 'ok' : (ok === false ? 'bad' : ''));
    const li = el('li', cls);
    li.append(
      el('span', 'eq-junc', 'Junction ' + j),
      el('code', '', side(roads.filter(r => r.to === j)) + ' = ' + side(roads.filter(r => r.from === j)))
    );
    ul.append(li);
  });
}

/* ---------- Interactive SVG Network Diagram ---------- */
function ensureNodePositions(js) {
  const present = new Set(js);
  Object.keys(nodePos).forEach(k => { if (!present.has(k)) delete nodePos[k]; });
  const missing = js.filter(j => !nodePos[j]);
  if (!missing.length) return;

  // Compute fresh balanced ellipse coordinates for any missing junctions
  js.forEach((j, i) => {
    if (nodePos[j]) return;
    const angle = (2 * Math.PI * i) / js.length - Math.PI / 2;
    const big = js.length > 1;
    nodePos[j] = [
      Math.round(SVG_W / 2 + (big ? 205 : 0) * Math.cos(angle)),
      Math.round(SVG_H / 2 + (big ? 140 : 0) * Math.sin(angle))
    ];
  });
}

function computeRoadGeometry(r) {
  const [x1, y1] = nodePos[r.from];
  const [x2, y2] = nodePos[r.to];
  const reverse = roads.some(q => q.from === r.to && q.to === r.from);
  const dx = x2 - x1, dy = y2 - y1;
  const len = Math.hypot(dx, dy) || 1;
  const bend = reverse ? 42 : 0;
  const cx = (x1 + x2) / 2 - (dy / len) * bend;
  const cy = (y1 + y2) / 2 + (dx / len) * bend;
  const unit = (ax, ay, bx, by) => {
    const l = Math.hypot(bx - ax, by - ay) || 1;
    return [(bx - ax) / l, (by - ay) / l];
  };
  const [sx, sy] = unit(x1, y1, cx, cy);
  const [ex, ey] = unit(cx, cy, x2, y2);
  const p = [x1 + sx * 26, y1 + sy * 26];
  const q = [x2 - ex * 30, y2 - ey * 30];
  const d = 'M' + p[0].toFixed(1) + ' ' + p[1].toFixed(1) +
            ' Q' + cx.toFixed(1) + ' ' + cy.toFixed(1) +
            ' ' + q[0].toFixed(1) + ' ' + q[1].toFixed(1);
  const lx = 0.25 * p[0] + 0.5 * cx + 0.25 * q[0];
  const ly = 0.25 * p[1] + 0.5 * cy + 0.25 * q[1] - 10;
  return { d, lx, ly };
}

function showTooltip(evt, r, st) {
  const tip = $('netTooltip');
  const stage = $('net').getBoundingClientRect();
  const statusText = {
    known: 'Known flow: ' + fmt(st.val) + ' vph',
    sol: 'Solved flow: ' + fmt(st.val) + ' vph',
    neg: 'Impossible negative flow: ' + fmt(st.val) + ' vph',
    unk: st.val !== null ? 'Free road: ' + fmt(st.val) + ' vph' : 'Unknown flow'
  }[st.status];
  tip.textContent = r.name + ' (' + r.from + ' → ' + r.to + ') • ' + statusText;
  tip.hidden = false;
  const x = Math.min(stage.width - 180, Math.max(10, evt.clientX - stage.left + 12));
  const y = Math.min(stage.height - 40, Math.max(10, evt.clientY - stage.top - 32));
  tip.style.left = x + 'px';
  tip.style.top = y + 'px';
}

function hideTooltip() {
  $('netTooltip').hidden = true;
}

function setHotRoad(roadId) {
  hotRoadId = roadId;
  document.querySelectorAll('#rows tr[data-road-id]').forEach(tr => {
    tr.classList.toggle('is-hot', Number(tr.dataset.roadId) === roadId);
  });
  const activeRoad = roads.find(r => r.id === roadId);
  document.querySelectorAll('#net .road-group').forEach(g => {
    const id = Number(g.dataset.roadId);
    g.classList.toggle('is-hot', roadId !== null && id === roadId);
    g.classList.toggle('is-dim', roadId !== null && id !== roadId);
  });
  document.querySelectorAll('#net .node-group').forEach(g => {
    const j = g.dataset.junction;
    const linked = !activeRoad || activeRoad.from === j || activeRoad.to === j;
    g.classList.toggle('is-dim', !linked);
  });
}

function drawNetwork() {
  const s = $('net');
  s.replaceChildren();

  const defs = svgEl('defs', {});
  // Subtle blueprint grid pattern (themed via CSS)
  const pat = svgEl('pattern', { id: 'svgGrid', width: '30', height: '30', patternUnits: 'userSpaceOnUse' });
  pat.append(svgEl('path', { d: 'M 30 0 L 0 0 0 30', class: 'svg-grid-path' }));
  defs.append(pat);

  // Colored directional arrowheads (themed via CSS)
  ['known', 'sol', 'unk', 'neg'].forEach(k => {
    const marker = svgEl('marker', {
      id: 'arr-' + k, viewBox: '0 0 10 10', refX: '8.5', refY: '5',
      markerWidth: '6.5', markerHeight: '6.5', orient: 'auto'
    });
    marker.append(svgEl('path', { d: 'M0 1L10 5L0 9L2.2 5z', class: 'arr-path ' + k }));
    defs.append(marker);
  });
  s.append(defs);

  s.append(svgEl('rect', { width: SVG_W, height: SVG_H, fill: 'url(#svgGrid)' }));

  const js = junctions();
  if (!js.length) {
    s.append(svgEl('text', { x: SVG_W / 2, y: SVG_H / 2, class: 'lbl empty-msg' }, 'Add roads or load a preset to visualize the network'));
    return;
  }

  ensureNodePositions(js);
  const peak = maxRoadFlow();
  const checkMap = new Map((result && result.checks ? result.checks : []).map(c => [c.j, c.ok]));

  // Draw roads + animated vehicles
  const roadsLayer = svgEl('g', { id: 'roadsLayer' });
  roads.forEach(r => {
    const st = roadVisualState(r);
    const geom = computeRoadGeometry(r);
    const rg = svgEl('g', { class: 'road-group', 'data-road-id': String(r.id) });

    // Multi-layer road graphic: dark casing -> asphalt -> dashed lane -> glowing flow vector
    const pathId = 'rp-' + r.id;
    rg.append(svgEl('path', { d: geom.d, class: 'road-casing', 'data-role': 'casing' }));
    rg.append(svgEl('path', { d: geom.d, class: 'road-asphalt', 'data-role': 'asphalt' }));
    rg.append(svgEl('path', { d: geom.d, class: 'road-center', 'data-role': 'center' }));
    rg.append(svgEl('path', {
      id: pathId,
      d: geom.d,
      class: 'road ' + st.status,
      'marker-end': 'url(#arr-' + st.status + ')',
      'data-role': 'flow'
    }));

    // Animated traffic capsules traveling along the curve
    const flowMag = st.val !== null ? Math.abs(st.val) : 180;
    if (st.val === null || flowMag > 0) {
      const count = st.val === null ? 2 : Math.max(1, Math.min(6, Math.round((flowMag / peak) * 5) + 1));
      const dur = st.val === null ? 3.2 : Math.max(1.35, Math.min(4.0, 3.8 - (flowMag / peak) * 2.2));
      for (let i = 0; i < count; i++) {
        const car = svgEl('rect', {
          x: -5, y: -2.4, width: 10, height: 4.8, rx: 2.4,
          class: 'flow-dot ' + st.status
        });
        const anim = svgEl('animateMotion', {
          dur: dur.toFixed(2) + 's',
          repeatCount: 'indefinite',
          rotate: 'auto',
          begin: (-((i * dur) / count)).toFixed(2) + 's'
        });
        const mpath = svgEl('mpath', {});
        mpath.setAttributeNS('http://www.w3.org/1999/xlink', 'href', '#' + pathId);
        mpath.setAttribute('href', '#' + pathId);
        anim.append(mpath);
        car.append(anim);
        rg.append(car);
      }
    }

    // Pill label
    const labelText = r.name + ': ' + st.text;
    const pillW = Math.max(52, labelText.length * 7.2 + 14);
    rg.append(svgEl('rect', {
      x: (geom.lx - pillW / 2).toFixed(1),
      y: (geom.ly - 10).toFixed(1),
      width: pillW.toFixed(1),
      height: 20,
      class: 'lbl-pill ' + st.status,
      'data-role': 'pill',
      'data-w': pillW.toFixed(1)
    }));
    rg.append(svgEl('text', {
      x: geom.lx.toFixed(1),
      y: geom.ly.toFixed(1),
      class: 'lbl ' + st.status,
      'data-role': 'lbl'
    }, labelText));

    rg.addEventListener('mouseenter', e => { setHotRoad(r.id); showTooltip(e, r, st); });
    rg.addEventListener('mousemove', e => showTooltip(e, r, st));
    rg.addEventListener('mouseleave', () => { setHotRoad(null); hideTooltip(); });

    roadsLayer.append(rg);
  });
  s.append(roadsLayer);

  // Draw draggable smart-city junction nodes
  const nodesLayer = svgEl('g', { id: 'nodesLayer' });
  js.forEach(j => {
    const [x, y] = nodePos[j];
    const isExt = j === EXT;
    const ok = checkMap.get(j);
    const stateCls = isExt ? 'ext' : (result && result.kind === 'none' ? 'bad' : (ok === true ? 'ok' : (ok === false ? 'bad' : '')));

    const ng = svgEl('g', {
      class: 'node-group',
      'data-junction': j,
      transform: 'translate(' + x + ',' + y + ')'
    });
    ng.append(svgEl('circle', { cx: 0, cy: 0, r: 28, class: 'node-halo ' + stateCls }));
    ng.append(svgEl('circle', { cx: 0, cy: 0, r: 22, class: 'node ' + stateCls }));
    ng.append(svgEl('circle', { cx: 0, cy: -15, r: 2.5, class: 'node-core ' + stateCls }));
    ng.append(svgEl('text', { x: 0, y: 1, class: 'nt' }, j.length > 6 ? j.slice(0, 5) + '…' : j));

    attachDragHandler(ng, j);
    nodesLayer.append(ng);
  });
  s.append(nodesLayer);

  if (animPaused && typeof s.pauseAnimations === 'function') s.pauseAnimations();
  if (hotRoadId !== null) setHotRoad(hotRoadId);
}

function updateGeometryInPlace() {
  const s = $('net');
  roads.forEach(r => {
    const g = s.querySelector('.road-group[data-road-id="' + r.id + '"]');
    if (!g) return;
    const geom = computeRoadGeometry(r);
    g.querySelectorAll('path[data-role]').forEach(p => p.setAttribute('d', geom.d));
    const pill = g.querySelector('[data-role="pill"]');
    const lbl = g.querySelector('[data-role="lbl"]');
    if (pill) {
      const w = Number(pill.getAttribute('data-w'));
      pill.setAttribute('x', (geom.lx - w / 2).toFixed(1));
      pill.setAttribute('y', (geom.ly - 10).toFixed(1));
    }
    if (lbl) {
      lbl.setAttribute('x', geom.lx.toFixed(1));
      lbl.setAttribute('y', geom.ly.toFixed(1));
    }
  });
}

function attachDragHandler(ng, junctionName) {
  ng.addEventListener('pointerdown', e => {
    e.preventDefault();
    const s = $('net');
    ng.setPointerCapture(e.pointerId);

    const move = ev => {
      const rect = s.getBoundingClientRect();
      const x = Math.max(40, Math.min(SVG_W - 40, ((ev.clientX - rect.left) / rect.width) * SVG_W));
      const y = Math.max(40, Math.min(SVG_H - 40, ((ev.clientY - rect.top) / rect.height) * SVG_H));
      nodePos[junctionName] = [Math.round(x), Math.round(y)];
      ng.setAttribute('transform', 'translate(' + nodePos[junctionName][0] + ',' + nodePos[junctionName][1] + ')');
      updateGeometryInPlace();
    };
    const up = ev => {
      ng.releasePointerCapture(ev.pointerId);
      ng.removeEventListener('pointermove', move);
      ng.removeEventListener('pointerup', up);
      ng.removeEventListener('pointercancel', up);
    };
    ng.addEventListener('pointermove', move);
    ng.addEventListener('pointerup', up);
    ng.addEventListener('pointercancel', up);
  });
}

/* ---------- results & interactive sliders ---------- */
function renderResult() {
  const box = $('results');
  box.replaceChildren();
  if (!result) {
    box.append(el('p', 'hint', 'Press Solve Network to calculate the unknown flows and verify junction conservation.'));
    return;
  }

  const r = result;
  const info = {
    unique: ['ok', 'Unique solution', 'Exactly one set of flows satisfies every junction.'],
    none: ['bad', 'No solution', 'The equations contradict each other, so no set of flows can work.'],
    multiple: ['warn', 'Multiple solutions', 'More than one set of flows works because some roads are free.']
  }[r.kind];

  const header = el('div', 'res-header');
  header.append(
    el('span', 'badge ' + info[0], info[1]),
    el('span', 'hint', info[2] + ' (' + r.n + ' unknown, rank ' + r.rank + ')')
  );
  box.append(header);

  // Interactive sliders when free variables exist
  if (r.kind === 'multiple' && r.free.length) {
    const panel = el('div', 'free-controls');
    panel.append(el('p', 'free-controls-title', 'Interactive Free-Road Simulator — drag to adjust live traffic flow:'));
    const grid = el('div', 'slider-grid');

    const sliderMax = Math.max(800, Math.ceil(maxRoadFlow() / 100) * 100 + 200);
    r.free.forEach(f => {
      const road = r.unk[f];
      const item = el('div', 'slider-item');
      const top = el('div', 'slider-top');
      const valText = el('span', '', fmt(freeValues[road.id] || 0) + ' vph');
      top.append(el('span', '', road.name + ' (' + road.from + ' → ' + road.to + ')'), valText);

      const input = el('input');
      input.type = 'range';
      input.min = '0';
      input.max = String(r.validRange && Number.isFinite(r.validRange.hi) ? Math.max(sliderMax, Math.ceil(r.validRange.hi + 100)) : sliderMax);
      input.step = '10';
      input.value = String(freeValues[road.id] || 0);
      input.setAttribute('aria-label', 'Set flow for free road ' + road.name);
      input.addEventListener('input', () => {
        freeValues[road.id] = Number(input.value);
        valText.textContent = fmt(freeValues[road.id]) + ' vph';
        evaluateSolution(result);
        renderKPIs();
        renderTable();
        renderEquations();
        drawNetwork();
        updateResultRowsAndChecks();
      });

      item.append(top, input);
      grid.append(item);
    });
    panel.append(grid);
    box.append(panel);
  }

  if (r.kind !== 'none' && r.n > 0) {
    const t = el('table');
    t.id = 'resultTable';
    const head = el('tr');
    (r.kind === 'unique'
      ? ['Road', 'Route', 'Solved Flow']
      : ['Road', 'Route', 'General Formula', 'Current Sample']
    ).forEach(h => head.append(el('th', '', h)));
    t.append(head);

    r.unk.forEach(road => {
      const tr = el('tr');
      tr.dataset.resRoadId = String(road.id);
      const v = r.values[road.id];
      tr.append(el('td', '', road.name), el('td', '', road.from + ' → ' + road.to));
      if (r.kind === 'multiple') tr.append(el('td', '', r.formulas[road.id]));
      const vTd = el('td', v < -1e-7 ? 'neg' : 'sol-val', fmt(v) + ' vph');
      vTd.dataset.role = 'res-val';
      tr.append(vTd);
      t.append(tr);
    });
    const wrap = el('div', 'scroll');
    wrap.append(t);
    box.append(wrap);
  }

  r.notes.forEach(([cls, text]) => box.append(el('div', 'note ' + cls, text)));

  box.append(el('h3', '', r.kind === 'multiple' ? 'Junction Balance Verification (live sample)' : 'Junction Balance Verification'));
  if (r.kind === 'none') {
    box.append(el('p', 'hint', 'There are no values to substitute, because no set of flows satisfies all the equations at once.'));
    return;
  }

  const ul = el('ul', 'checks');
  ul.id = 'resultChecks';
  box.append(ul);
  renderCheckCards(ul, r.checks);
}

function renderCheckCards(ul, checks) {
  ul.replaceChildren();
  const maxTotal = Math.max(1, ...checks.flatMap(c => [Math.abs(c.inn), Math.abs(c.out)]));
  checks.forEach(c => {
    const li = el('li', c.ok ? 'ok' : 'bad');
    const top = el('div', 'check-top');
    top.append(
      el('span', '', 'Junction ' + c.j),
      el('span', 'check-status ' + (c.ok ? 'ok' : 'bad'), c.ok ? 'Balanced ✓' : 'Mismatch ✕')
    );

    const bars = el('div', 'check-bars');
    const mkRow = (label, val, cls) => {
      const row = el('div', 'check-row');
      const track = el('div', 'mini-track');
      const fill = el('div', 'mini-fill ' + cls);
      fill.style.width = Math.min(100, Math.max(3, (Math.abs(val) / maxTotal) * 100)) + '%';
      track.append(fill);
      row.append(el('span', '', label), track, el('span', '', fmt(val)));
      return row;
    };
    bars.append(
      mkRow('IN', c.inn, c.ok ? 'in' : 'bad'),
      mkRow('OUT', c.out, c.ok ? 'out' : 'bad')
    );
    li.append(top, bars);
    ul.append(li);
  });
}

function updateResultRowsAndChecks() {
  if (!result) return;
  result.unk.forEach(road => {
    const td = document.querySelector('tr[data-res-road-id="' + road.id + '"] td[data-role="res-val"]');
    if (!td) return;
    const v = result.values[road.id];
    td.className = v < -1e-7 ? 'neg' : 'sol-val';
    td.textContent = fmt(v) + ' vph';
  });
  const ul = $('resultChecks');
  if (ul) renderCheckCards(ul, result.checks);
}

function renderAll() {
  renderKPIs();
  renderTable();
  renderEquations();
  drawNetwork();
  renderResult();
}

function changed() {
  result = null;
  freeValues = {};
  renderAll();
}

function loadExample(key) {
  roads = [];
  nextId = 1;
  nodePos = {};
  EXAMPLES[key].forEach(a => pushRoad(...a));
  changed();
  solve();
  showMsg('Loaded "' + key + '" preset network.', true);
}

/* ---------- events ---------- */
$('unknown').addEventListener('change', e => {
  $('flow').disabled = e.target.checked;
  if (e.target.checked) $('flow').value = '';
});

$('roadForm').addEventListener('submit', e => {
  e.preventDefault();
  const name = $('name').value.trim();
  const from = $('from').value.trim();
  const to = $('to').value.trim();
  const flowText = $('flow').value.trim();
  const unknown = $('unknown').checked;
  const error = validate(name, from, to, flowText, unknown);
  if (error) { showMsg(error); return; }
  pushRoad(name, from, to, unknown ? null : Number(flowText));
  e.target.reset();
  $('flow').disabled = false;
  $('name').focus();
  showMsg('Road ' + name + ' added.', true);
  changed();
});

$('solve').addEventListener('click', solve);

$('clear').addEventListener('click', () => {
  roads = [];
  nextId = 1;
  nodePos = {};
  changed();
  showMsg('All roads removed.', true);
});

$('toggleAnim').addEventListener('click', () => {
  animPaused = !animPaused;
  const s = $('net');
  if (animPaused && typeof s.pauseAnimations === 'function') s.pauseAnimations();
  else if (!animPaused && typeof s.unpauseAnimations === 'function') s.unpauseAnimations();
  $('toggleAnim').textContent = animPaused ? 'Play Flow' : 'Pause Flow';
});

$('resetLayout').addEventListener('click', () => {
  nodePos = {};
  drawNetwork();
});

document.querySelectorAll('[data-ex]').forEach(b => {
  b.addEventListener('click', () => loadExample(b.dataset.ex));
});

/* ---------- theme switcher ---------- */
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  document.querySelectorAll('#themeSwitcher .theme-btn').forEach(btn => {
    btn.classList.toggle('is-active', btn.dataset.theme === theme);
  });
  try { localStorage.setItem('traffic-solver-theme', theme); } catch (_) {}
}

document.querySelectorAll('#themeSwitcher .theme-btn').forEach(btn => {
  btn.addEventListener('click', () => applyTheme(btn.dataset.theme));
});

try {
  const savedTheme = localStorage.getItem('traffic-solver-theme');
  if (savedTheme && ['violet', 'emerald', 'light'].includes(savedTheme)) applyTheme(savedTheme);
  else applyTheme('violet');
} catch (_) {
  applyTheme('violet');
}

loadExample('unique');
showMsg('');
