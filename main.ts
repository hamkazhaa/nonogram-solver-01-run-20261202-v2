// Nonogram solver v2: exact line-DP fixpoint + two complementary search engines.
// Engine A: BP-guided single-cell DPLL with a short guide list (BP recomputed
// only when the guide runs out) — cracks most 60-70 cores in ~700 nodes.
// Engine B: BP-batch branching (fix 8 confident cells, try flips) + line-MRV
// placement branching with placement probing — cracks the cores A cannot
// (e.g. practice i008). Engine C: seeded-jitter restart of A.
// All budgets count search work (nodes + BP calls + line-DP calls), never time.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// --- seeded PRNG (mulberry32) from a 32-bit FNV-1a hash of the clue text ---
function hash32(s) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t = (t + Math.imul(t ^ (t >>> 7), t | 61)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// --- line DP: pref/suff tables with prefix sums; shared scratch, no alloc ---
// cells: Int8Array (-1 unknown, 0 empty, 1 filled), clue: number[]
// returns shared Int8Array of forced cells, or null on contradiction.
const _pref = new Uint8Array(73 * 41), _suff = new Uint8Array(73 * 41);
const _zp = new Uint16Array(73), _diff = new Int16Array(73), _out = new Int8Array(72);
let lfCalls = 0;
function lineForce(cells, clue) {
  lfCalls++;
  const n = cells.length, k = clue.length, W = k + 1;
  const pref = _pref, suff = _suff, zp = _zp;
  zp[0] = 0;
  for (let i = 0; i < n; i++) zp[i + 1] = zp[i] + (cells[i] === 0 ? 1 : 0);
  pref[0] = 1;
  for (let j = 1; j <= k; j++) pref[j] = 0;
  for (let i = 1; i <= n; i++) pref[i * W] = (cells[i - 1] !== 1 && pref[(i - 1) * W]) ? 1 : 0;
  for (let i = 1; i <= n; i++) for (let j = 1; j <= k; j++) {
    let v = 0;
    if (cells[i - 1] !== 1 && pref[(i - 1) * W + j]) v = 1;
    else {
      const L = clue[j - 1];
      if (i >= L && zp[i] - zp[i - L] === 0) {
        if (i - L === 0) { if (j === 1) v = 1; }
        else if (cells[i - L - 1] !== 1 && pref[(i - L - 1) * W + j - 1]) v = 1;
      }
    }
    pref[i * W + j] = v;
  }
  if (!pref[n * W + k]) return null;
  suff[n * W + k] = 1;
  for (let j = 0; j < k; j++) suff[n * W + j] = 0;
  for (let i = n - 1; i >= 0; i--) suff[i * W + k] = (cells[i] !== 1 && suff[(i + 1) * W + k]) ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) for (let j = k - 1; j >= 0; j--) {
    let v = 0;
    if (cells[i] !== 1 && suff[(i + 1) * W + j]) v = 1;
    else {
      const L = clue[j];
      if (i + L <= n && zp[i + L] - zp[i] === 0) {
        if (i + L === n) { if (j === k - 1) v = 1; }
        else if (cells[i + L] !== 1 && suff[(i + L + 1) * W + j + 1]) v = 1;
      }
    }
    suff[i * W + j] = v;
  }
  for (let i = 0; i <= n; i++) _diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    for (let s = 0; s + L <= n; s++) {
      if (zp[s + L] - zp[s] !== 0) continue;
      const pre = s === 0 ? j === 0 : (cells[s - 1] !== 1 && pref[(s - 1) * W + j]);
      if (!pre) continue;
      const suf = s + L === n ? j === k - 1 : (cells[s + L] !== 1 && suff[(s + L + 1) * W + j + 1]);
      if (suf) { _diff[s]++; _diff[s + L]--; }
    }
  }
  const out = _out;
  let run = 0;
  for (let x = 0; x < n; x++) {
    run += _diff[x];
    const canF = run > 0;
    let canE = 0;
    if (cells[x] !== 1) for (let j = 0; j <= k; j++) if (pref[x * W + j] && suff[(x + 1) * W + j]) { canE = 1; break; }
    if (!canF && !canE) return null;
    out[x] = canF && !canE ? 1 : !canF && canE ? 0 : -1;
  }
  return out;
}

// --- placement counting (capped) for MRV line choice ---
const _cdp = new Float64Array(73 * 41);
function countPlacements(cells, clue, cap) {
  const n = cells.length, k = clue.length, W = k + 1;
  const dp = _cdp;
  dp[0] = 1;
  for (let j = 1; j <= k; j++) dp[j] = 0;
  for (let i = 1; i <= n; i++) dp[i * W] = cells[i - 1] !== 1 ? dp[(i - 1) * W] : 0;
  for (let i = 1; i <= n; i++) for (let j = 1; j <= k; j++) {
    let v = cells[i - 1] !== 1 ? dp[(i - 1) * W + j] : 0;
    const L = clue[j - 1];
    if (i >= L && _zp[i] - _zp[i - L] === 0) {
      if (i - L === 0) { if (j === 1) v += 1; }
      else if (cells[i - L - 1] !== 1) v += dp[(i - L - 1) * W + j - 1];
    }
    dp[i * W + j] = v > cap ? cap + 1 : v;
  }
  return dp[n * W + k];
}

// NOTE: countPlacements above reuses _zp, which lineForce fills for the last
// line it processed. To stay correct it recomputes the zero prefix itself.
function countPlacementsSafe(cells, clue, cap) {
  const n = cells.length;
  _zp[0] = 0;
  for (let i = 0; i < n; i++) _zp[i + 1] = _zp[i] + (cells[i] === 0 ? 1 : 0);
  return countPlacements(cells, clue, cap);
}

// --- enumerate all placements of a line (assumes count is small) ---
function enumPlacements(cells, clue, out, cap) {
  const n = cells.length, k = clue.length;
  const mask = new Int8Array(n);
  const rec = (bi, start) => {
    if (out.length >= cap) return;
    if (bi === k) {
      for (let t = start; t < n; t++) if (cells[t] === 1) return;
      out.push(mask.slice());
      return;
    }
    const L = clue[bi];
    for (let s = start; s + L <= n; s++) {
      let ok = 1;
      for (let t = start; t < s; t++) if (cells[t] === 1) { ok = 0; break; }
      if (!ok) break;
      for (let t = s; t < s + L; t++) if (cells[t] === 0) { ok = 0; break; }
      if (!ok) continue;
      if (bi < k - 1) {
        if (s + L >= n || cells[s + L] === 1) continue;
        for (let t = s; t < s + L; t++) mask[t] = 1;
        rec(bi + 1, s + L + 1);
        for (let t = s; t < s + L; t++) mask[t] = 0;
      } else {
        let ok2 = 1;
        for (let t = s + L; t < n; t++) if (cells[t] === 1) { ok2 = 0; break; }
        if (!ok2) continue;
        for (let t = s; t < s + L; t++) mask[t] = 1;
        out.push(mask.slice());
        for (let t = s; t < s + L; t++) mask[t] = 0;
        if (out.length >= cap) return;
      }
    }
  };
  rec(0, 0);
  return out;
}

// --- weighted line marginals (forward/backward over placements) ---
const _P = new Float64Array(73), _H = new Float64Array(73 * 41), _F = new Float64Array(73 * 41), _K = new Float64Array(73 * 41), _B = new Float64Array(73 * 41);
function lineMarginals(clue, w) {
  const n = w.length, k = clue.length, W = k + 1;
  const P = _P, H = _H, F = _F, K = _K, B = _B;
  P[0] = 1;
  for (let i = 0; i < n; i++) P[i + 1] = P[i] * w[i];
  const prod = (a, b) => P[b] / P[a];
  for (let j = 1; j <= k; j++) { H[j] = 0; F[j] = 0; }
  H[0] = 1; F[0] = 1;
  for (let i = 1; i <= n; i++) for (let j = 0; j <= k; j++) {
    H[i * W + j] = F[(i - 1) * W + j] * (1 - w[i - 1]);
    let v = H[i * W + j];
    if (j > 0) {
      const L = clue[j - 1];
      if (i >= L) v += H[(i - L) * W + j - 1] * prod(i - L, i);
    }
    F[i * W + j] = v;
  }
  for (let j = 0; j < k; j++) { K[n * W + j] = 0; B[n * W + j] = 0; }
  K[n * W + k] = 1; B[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) for (let j = k; j >= 0; j--) {
    K[i * W + j] = B[(i + 1) * W + j] * (1 - w[i]);
    let v = K[i * W + j];
    if (j < k) {
      const L = clue[j];
      if (i + L <= n) v += K[(i + L) * W + j + 1] * prod(i, i + L);
    }
    B[i * W + j] = v;
  }
  const Z = F[n * W + k];
  const out = new Float64Array(n);
  out.Z = Z;
  if (!(Z > 0)) return out;
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    for (let st = 0; st + L <= n; st++) {
      const m = H[st * W + j] * prod(st, st + L) * K[(st + L) * W + j + 1] / Z;
      for (let t = st; t < st + L; t++) out[t] += m;
    }
  }
  return out;
}

// --- loopy BP on the row/column factor graph, warm-started across calls ---
const clamp = (v) => Math.min(0.999999, Math.max(0.000001, v));
function bpBeliefs(g, w, h, rows, cols, st, sweeps, damp) {
  const N = w * h;
  if (!st.rowMsg) {
    st.rowMsg = new Float64Array(N).fill(0.5);
    st.colMsg = new Float64Array(N).fill(0.5);
  }
  const rowMsg = st.rowMsg, colMsg = st.colMsg;
  const bel = new Float64Array(N);
  const wts = new Float64Array(Math.max(w, h));
  for (let i = 0; i < N; i++) {
    if (g[i] === 1) { rowMsg[i] = 0.999999; colMsg[i] = 0.999999; }
    else if (g[i] === 0) { rowMsg[i] = 0.000001; colMsg[i] = 0.000001; }
  }
  for (let it = 0; it < sweeps; it++) {
    let maxCh = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) wts[x] = g[y * w + x] >= 0 ? (g[y * w + x] ? 0.999999 : 0.000001) : clamp(colMsg[y * w + x]);
      const m = lineMarginals(rows[y], wts.subarray(0, w));
      const Z = m.Z;
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (g[i] >= 0) continue;
        const wt = wts[x];
        const A = m[x] * Z, C = Z - A;
        const Ap = A * (0.5 / wt), Cp = C * (0.5 / (1 - wt));
        const nm = Ap + Cp > 0 ? Ap / (Ap + Cp) : 0.5;
        const nv = (1 - damp) * rowMsg[i] + damp * clamp(nm);
        if (Math.abs(nv - rowMsg[i]) > maxCh) maxCh = Math.abs(nv - rowMsg[i]);
        rowMsg[i] = nv;
      }
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) wts[y] = g[y * w + x] >= 0 ? (g[y * w + x] ? 0.999999 : 0.000001) : clamp(rowMsg[y * w + x]);
      const m = lineMarginals(cols[x], wts.subarray(0, h));
      const Z = m.Z;
      for (let y = 0; y < h; y++) {
        const i = y * w + x;
        if (g[i] >= 0) continue;
        const wt = wts[y];
        const A = m[y] * Z, C = Z - A;
        const Ap = A * (0.5 / wt), Cp = C * (0.5 / (1 - wt));
        const nm = Ap + Cp > 0 ? Ap / (Ap + Cp) : 0.5;
        const nv = (1 - damp) * colMsg[i] + damp * clamp(nm);
        if (Math.abs(nv - colMsg[i]) > maxCh) maxCh = Math.abs(nv - colMsg[i]);
        colMsg[i] = nv;
      }
    }
    if (maxCh < 0.002) break;
  }
  for (let i = 0; i < N; i++) {
    if (g[i] >= 0) { bel[i] = g[i]; continue; }
    const r = clamp(rowMsg[i]), c = clamp(colMsg[i]);
    const o = (r / (1 - r)) * (c / (1 - c));
    bel[i] = o / (1 + o);
  }
  return bel;
}

// --- propagate to fixpoint; seeds = lines to (re)check (null = all) ---
// returns known-cell count, or -1 on contradiction.
function propagate(g, w, h, rows, cols, seedR, seedC) {
  const N = w * h;
  const rq = seedR ? seedR.slice() : Array.from({ length: h }, (_, i) => i);
  const cq = seedC ? seedC.slice() : Array.from({ length: w }, (_, i) => i);
  const inR = new Uint8Array(h), inC = new Uint8Array(w);
  for (const y of rq) inR[y] = 1;
  for (const x of cq) inC[x] = 1;
  const buf = new Int8Array(Math.max(w, h));
  let known = 0;
  for (let i = 0; i < N; i++) if (g[i] >= 0) known++;
  while (rq.length || cq.length) {
    while (rq.length) {
      const y = rq.pop(); inR[y] = 0;
      for (let x = 0; x < w; x++) buf[x] = g[y * w + x];
      const f = lineForce(buf.subarray(0, w), rows[y]);
      if (!f) return -1;
      for (let x = 0; x < w; x++) if (f[x] >= 0 && g[y * w + x] === -1) {
        g[y * w + x] = f[x]; known++;
        if (!inC[x]) { cq.push(x); inC[x] = 1; }
      }
    }
    while (cq.length) {
      const x = cq.pop(); inC[x] = 0;
      for (let y = 0; y < h; y++) buf[y] = g[y * w + x];
      const f = lineForce(buf.subarray(0, h), cols[x]);
      if (!f) return -1;
      for (let y = 0; y < h; y++) if (f[y] >= 0 && g[y * w + x] === -1) {
        g[y * w + x] = f[y]; known++;
        if (!inR[y]) { rq.push(y); inR[y] = 1; }
      }
    }
  }
  return known;
}

// --- shared per-puzzle best-effort tracking ---
let P_best = null, P_bestKnown = -1;
function noteBest(g, known) {
  if (known > P_bestKnown) { P_bestKnown = known; P_best = g.slice(); }
}

// --- Engine A: BP-guided single-cell DPLL with a short guide list ---
// cfg: {guideSize, sweeps, damp, jitterAmp, seed}. work = nodes + 7*bpCalls.
function solveA(w, h, rows, cols, seed, cap, cfg) {
  const N = w * h;
  const st = {};
  const rnd = cfg.jitterAmp ? rng((seed ^ Math.imul(cfg.seed + 1, 2654435761)) >>> 0) : null;
  let nodes = 0, bpCalls = 0;
  const work = () => nodes + 7 * bpCalls;
  const rec = (g, seedR, seedC, guide, gpos) => {
    if (work() > cap) return null;
    if (++nodes > cap) return null;
    const known = propagate(g, w, h, rows, cols, seedR, seedC);
    if (known === -1) return null;
    if (known === N) return g;
    noteBest(g, known);
    let gd = guide, pos = gpos;
    while (gd && pos < gd.order.length && g[gd.order[pos]] !== -1) pos++;
    if (!gd || pos >= gd.order.length) {
      const bel = bpBeliefs(g, w, h, rows, cols, st, cfg.sweeps, cfg.damp);
      bpCalls++;
      const idx = [];
      for (let i = 0; i < N; i++) if (g[i] === -1) idx.push(i);
      let jv = null;
      if (rnd) { jv = new Float64Array(N); for (const i of idx) jv[i] = rnd() * cfg.jitterAmp; }
      idx.sort((x, y) => (Math.abs(bel[y] - 0.5) + (jv ? jv[y] : 0)) - (Math.abs(bel[x] - 0.5) + (jv ? jv[x] : 0)));
      const take = idx.slice(0, cfg.guideSize);
      const order = new Int32Array(take.length), val = new Uint8Array(take.length);
      for (let q = 0; q < take.length; q++) { order[q] = take[q]; val[q] = bel[take[q]] > 0.5 ? 1 : 0; }
      gd = { order, val }; pos = 0;
      if (!order.length) return null;
    }
    const bi = gd.order[pos], v0 = gd.val[pos];
    for (const v of [v0, 1 - v0]) {
      const child = g.slice(); child[bi] = v;
      const r = rec(child, [Math.floor(bi / w)], [bi % w], gd, pos + 1);
      if (r) return r;
      if (work() > cap) return null;
    }
    return null;
  };
  const r = rec(new Int8Array(N).fill(-1), null, null, null, 0);
  return { solved: r, work: work(), nodes, bpCalls };
}

// --- Engine B: BP-batch branching + line-MRV placement branching ---
// work (v1 units) = nodes + 17*bpCalls + lfCalls/128. cap is in v1 units.
function solveB(w, h, rows, cols, seed, cap) {
  const N = w * h;
  let nodes = 0, bpCalls = 0, lf0 = lfCalls;
  const work = () => nodes + 17 * bpCalls + (((lfCalls - lf0) / 128) | 0);
  const buf = new Int8Array(Math.max(w, h));
  const lineCells = (g, isRow, idx) => {
    if (isRow) { for (let x = 0; x < w; x++) buf[x] = g[idx * w + x]; }
    else { for (let y = 0; y < h; y++) buf[y] = g[y * w + idx]; }
  };
  const writeLine = (g, isRow, idx, vals) => {
    if (isRow) for (let x = 0; x < w; x++) { if (vals[x] >= 0 && g[idx * w + x] === -1) g[idx * w + x] = vals[x]; }
    else for (let y = 0; y < h; y++) { if (vals[y] >= 0 && g[y * w + idx] === -1) g[y * w + idx] = vals[y]; }
  };
  let softLimit = Infinity;
  function dfs(g, seedR, seedC, depth) {
    if (nodes > softLimit) return null;
    if (work() > cap) return null;
    nodes++;
    const known0 = propagate(g, w, h, rows, cols, seedR, seedC);
    if (known0 === -1) return null;
    if (known0 === N) return g;
    noteBest(g, known0);
    let known = known0;
    // MRV line: fewest unknown cells first, then fewest placements (cap 20000)
    const cand = [];
    for (let y = 0; y < h; y++) {
      let u = 0;
      for (let x = 0; x < w; x++) if (g[y * w + x] === -1) u++;
      if (u) cand.push({ u, isRow: true, idx: y });
    }
    for (let x = 0; x < w; x++) {
      let u = 0;
      for (let y = 0; y < h; y++) if (g[y * w + x] === -1) u++;
      if (u) cand.push({ u, isRow: false, idx: x });
    }
    cand.sort((a, b) => a.u - b.u);
    let bi = -1, bIsRow = true, bCnt = 20001;
    for (const c of cand.slice(0, 10)) {
      const n = c.isRow ? w : h;
      lineCells(g, c.isRow, c.idx);
      const cnt = countPlacementsSafe(buf.subarray(0, n), c.isRow ? rows[c.idx] : cols[c.idx], 20000);
      if (cnt > 1 && cnt < bCnt) { bCnt = cnt; bi = c.idx; bIsRow = c.isRow; if (cnt === 2) break; }
    }
    // BP-batch: fix the 8 most confident cells at once (tried as-is, then
    // with the top cell flipped, then the 2nd flipped); fall through to MRV.
    // Beliefs are computed FRESH each call (v1 behaviour): warm-started
    // messages from abandoned subtrees mislead the batch choice here.
    if ((bi === -1 || N - known > 250) && work() <= cap - 50) {
      const bel = bpBeliefs(g, w, h, rows, cols, {}, 7, 0.5);
      bpCalls++;
      const conf = [];
      for (let i = 0; i < N; i++) if (g[i] === -1) {
        const c = Math.abs(bel[i] - 0.5);
        if (c >= 0.35) conf.push({ i, c, v: bel[i] > 0.5 ? 1 : 0 });
      }
      if (conf.length) {
        conf.sort((a, b) => b.c - a.c);
        const batch = conf.slice(0, 8);
        for (const flip of [null, 0, 1]) {
          if (flip !== null && flip >= batch.length) continue;
          const n0 = nodes, sl0 = softLimit;
          softLimit = nodes + 1500;
          const child = g.slice();
          const bRows = [], bCols = [];
          for (let q = 0; q < batch.length; q++) {
            child[batch[q].i] = flip === q ? 1 - batch[q].v : batch[q].v;
            const cy = Math.floor(batch[q].i / w), cx = batch[q].i % w;
            if (!bRows.includes(cy)) bRows.push(cy);
            if (!bCols.includes(cx)) bCols.push(cx);
          }
          const r = dfs(child, bRows, bCols, depth + 1);
          softLimit = sl0;
          if (r) return r;
          if (work() > cap) return null;
          if (nodes - n0 > 1500) break;
        }
      }
    }
    if (bi === -1) {
      let ci = -1;
      for (let i = 0; i < N; i++) if (g[i] === -1) { ci = i; break; }
      if (ci < 0) return null;
      const cy = Math.floor(ci / w), cx = ci % w;
      for (const v of [1, 0]) {
        const child = g.slice();
        child[ci] = v;
        const r = dfs(child, [cy], [cx], depth + 1);
        if (r) return r;
        if (work() > cap) return null;
      }
      return null;
    }
    const n = bIsRow ? w : h;
    const clue = bIsRow ? rows[bi] : cols[bi];
    lineCells(g, bIsRow, bi);
    const allCols = Array.from({ length: w }, (_, i) => i);
    const allRows = Array.from({ length: h }, (_, i) => i);
    if (bCnt > 5000) {
      let cx = -1, cy = -1;
      if (bIsRow) { cy = bi; for (let x = 0; x < w; x++) if (g[bi * w + x] === -1) { cx = x; break; } }
      else { cx = bi; for (let y = 0; y < h; y++) if (g[y * w + bi] === -1) { cy = y; break; } }
      for (const v of [1, 0]) {
        const child = g.slice();
        child[cy * w + cx] = v;
        const r = dfs(child, [cy], [cx], depth + 1);
        if (r) return r;
        if (work() > cap) return null;
      }
      return null;
    }
    const pls = enumPlacements(buf.subarray(0, n), clue, [], 5000);
    if (!pls.length) return null;
    const vote = new Float64Array(n);
    for (const p of pls) for (let i = 0; i < n; i++) vote[i] += p[i];
    for (let i = 0; i < n; i++) vote[i] /= pls.length;
    const rnd = rng((seed ^ Math.imul(1, 2654435761)) >>> 0);
    const scored = pls.map((p) => {
      let s = 0;
      for (let i = 0; i < n; i++) s += p[i] ? vote[i] : 1 - vote[i];
      return { p, s: s + rnd() * 0.002 };
    });
    scored.sort((a, b) => b.s - a.s);
    if (bCnt <= 64) {
      // placement probing: propagate every placement, keep survivors,
      // force cells all survivors agree on, then branch on survivors
      const surv = [];
      for (const { p } of scored) {
        if (work() > cap) return null;
        const child = g.slice();
        writeLine(child, bIsRow, bi, p);
        const st2 = propagate(child, w, h, rows, cols, bIsRow ? [] : allRows, bIsRow ? allCols : []);
        if (st2 === N) return child;
        if (st2 !== -1) surv.push(child);
      }
      if (!surv.length) return null;
      if (surv.length === 1) return dfs(surv[0], [], [], depth + 1);
      let forced = 0;
      for (let i = 0; i < N; i++) {
        if (g[i] !== -1) continue;
        const v = surv[0][i];
        if (v < 0) continue;
        let all = 1;
        for (let q = 1; q < surv.length; q++) if (surv[q][i] !== v) { all = 0; break; }
        if (all) { g[i] = v; forced++; }
      }
      if (forced) return dfs(g, null, null, depth + 1);
      for (const child of surv) {
        const r = dfs(child, [], [], depth + 1);
        if (r) return r;
        if (work() > cap) return null;
      }
      return null;
    }
    for (const { p } of scored) {
      const child = g.slice();
      writeLine(child, bIsRow, bi, p);
      const r = dfs(child, bIsRow ? [] : allRows, bIsRow ? allCols : [], depth + 1);
      if (r) return r;
      if (work() > cap) return null;
    }
    return null;
  }
  const r = dfs(new Int8Array(N).fill(-1), null, null, 0);
  return { solved: r, work: work(), nodes, bpCalls };
}

function checkSolved(w, h, rows, cols, g) {
  const runs = (line) => {
    const r = [];
    let c = 0;
    for (const v of line) { if (v === 1) c++; else if (c) { r.push(c); c = 0; } }
    if (c) r.push(c);
    return r;
  };
  const eq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < h; y++) if (!eq(runs(g.subarray(y * w, (y + 1) * w)), rows[y])) return false;
  for (let x = 0; x < w; x++) {
    const col = new Int8Array(h);
    for (let y = 0; y < h; y++) col[y] = g[y * w + x];
    if (!eq(runs(col), cols[x])) return false;
  }
  return true;
}

// --- one puzzle: engines A -> B -> C share the puzzle work budget ---
// workCap in v2 units (A/C: nodes + 7*bp; B: 2x its v1 units).
let lastPuzzleWork = 0;
function solvePuzzle(w, h, rows, cols, seedText, workCap) {
  const N = w * h;
  const seed = hash32(seedText);
  P_best = null; P_bestKnown = -1;
  let used = 0;
  const capA = Math.max(200, Math.floor(workCap * 0.2));
  const capA2 = Math.max(200, Math.floor(workCap * 0.2));
  const capB = Math.max(400, Math.floor(workCap * 0.45));
  const capC = Math.max(150, Math.floor(workCap * 0.15));
  const ra = solveA(w, h, rows, cols, seed, capA, { guideSize: 12, sweeps: 2, damp: 0.5, jitterAmp: 0, seed: 0 });
  used += ra.work;
  console.error('  A nodes', ra.nodes, 'bp', ra.bpCalls, 'work', ra.work, 'solved', !!ra.solved);
  if (ra.solved) { lastPuzzleWork = used; return ra.solved; }
  // A2: 1-sweep BP (flatter, noisier beliefs) — sometimes cracks cores where
  // converged BP walks into a dead region (e.g. s7 i007: 1108 nodes vs 11469).
  const ra2 = solveA(w, h, rows, cols, seed, capA2, { guideSize: 12, sweeps: 1, damp: 0.5, jitterAmp: 0, seed: 0 });
  used += ra2.work;
  console.error('  A2 nodes', ra2.nodes, 'bp', ra2.bpCalls, 'work', ra2.work, 'solved', !!ra2.solved);
  if (ra2.solved) { lastPuzzleWork = used; return ra2.solved; }
  // B cap is in v1 units; 1 v1 unit ~= 2 v2 units by wall time.
  const rb = solveB(w, h, rows, cols, seed, Math.floor(capB / 2));
  used += rb.work * 2;
  console.error('  B nodes', rb.nodes, 'bp', rb.bpCalls, 'work', rb.work, 'solved', !!rb.solved);
  if (rb.solved) { lastPuzzleWork = used; return rb.solved; }
  const rc = solveA(w, h, rows, cols, seed, capC, { guideSize: 12, sweeps: 2, damp: 0.5, jitterAmp: 0.08, seed: 1 });
  used += rc.work;
  console.error('  C nodes', rc.nodes, 'bp', rc.bpCalls, 'work', rc.work, 'solved', !!rc.solved);
  if (rc.solved) { lastPuzzleWork = used; return rc.solved; }
  const out = P_best ? P_best.slice() : new Int8Array(N).fill(-1);
  for (let i = 0; i < N; i++) if (out[i] < 0) out[i] = 0;
  lastPuzzleWork = used;
  return out;
}

const TOTAL_WORK = 42000;
const PUZZLE_CAP = 12000;
const ids = readdirSync(IN).sort();
const areas = {};
let cellsLeft = 0;
for (const id of ids) {
  const l0 = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8').split('\n')[0].split(' ').map(Number);
  areas[id] = l0[0] * l0[1]; cellsLeft += areas[id];
}
let totalWork = 0;
for (const id of ids) {
  const txt = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8').trim().split('\n');
  const [w, h] = txt[0].split(' ').map(Number);
  const clue = (s) => s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number);
  const rows = txt.slice(1, 1 + h).map(clue);
  const cols = txt.slice(1 + h, 1 + h + w).map(clue);
  const share = Math.floor((TOTAL_WORK - totalWork) * areas[id] / cellsLeft);
  const workCap = Math.max(400, Math.min(PUZZLE_CAP, share));
  cellsLeft -= areas[id];
  const g = solvePuzzle(w, h, rows, cols, txt.join('\n'), workCap);
  totalWork += lastPuzzleWork;
  console.error(id, w + 'x' + h, 'solved=' + checkSolved(w, h, rows, cols, g));
  const lines = [];
  for (let y = 0; y < h; y++) {
    let s = '';
    for (let x = 0; x < w; x++) s += g[y * w + x] === 1 ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), lines.join('\n') + '\n');
}
