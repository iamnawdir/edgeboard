/* Prices any combination of legs. Same bet language as edge/dsl.py. */
const Engine = (() => {
  const cond = ([t, op, l], v, i) => { let x = 0; for (const k in t) x += t[k] * v[k][i];
    return op === '>' ? x > l : op === '<' ? x < l : op === '=' ? x === l : op === 'odd' ? x % 2 === 1 : x % 2 === 0; };
  const holds = (dnf, v, i) => dnf.some(c => c.every(k => cond(k, v, i)));
  const cache = new Map();
  function rng(s) { return () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function football(r) {
    const M = 6, p = l => { const a = [Math.exp(-l)]; for (let k = 1; k < M; k++) a.push(a[k - 1] * l / k); return a; };
    const A = p(r.lh * r.share), B = p(r.la * r.share), C = p(r.lh * (1 - r.share)), D = p(r.la * (1 - r.share)), v = { h1: [], a1: [], h2: [], a2: [] }, w = [];
    for (let i = 0; i < M; i++) for (let j = 0; j < M; j++) for (let k = 0; k < M; k++) for (let l = 0; l < M; l++) {
      const H = i + k, G = j + l, t = !H && !G ? 1 - r.lh * r.la * r.rho : !H && G === 1 ? 1 + r.lh * r.rho : H === 1 && !G ? 1 + r.la * r.rho : H === 1 && G === 1 ? 1 - r.rho : 1;
      v.h1.push(i); v.a1.push(j); v.h2.push(k); v.a2.push(l); w.push(A[i] * B[j] * C[k] * D[l] * t); }
    const s = w.reduce((a, b) => a + b); return { v, w: w.map(x => x / s) };
  }
  function basketball(r, S, n = 6000) {
    const u = rng(11), z = () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
    const reg = r.total - S.om * 2 * .055, e = [...S.sh.map(x => x * (reg + r.margin) / 2), ...S.sa.map(x => x * (reg - r.margin) / 2)];
    const N = ['h1', 'h2', 'h3', 'h4', 'a1', 'a2', 'a3', 'a4'], v = { ho: [], ao: [] }; N.forEach(k => v[k] = []); let g;
    for (let i = 0; i < n; i++) {
      g = i % 2 ? g.map(x => -x) : Array.from({ length: 8 }, z);
      const x = S.chol.map((row, a) => { let t = 0; for (let b = 0; b <= a; b++) t += row[b] * g[b]; return Math.max(0, Math.round(e[a] + t)); });
      let d = x[0] + x[1] + x[2] + x[3] - x[4] - x[5] - x[6] - x[7]; if (Math.abs(d) <= 2 && u() < S.tie) { if (d > 0) x[7] += d; else x[3] -= d; d = 0; }
      let ho = 0, ao = 0, c = 0; while (d + ho - ao === 0 && c++ < 4) { ho += Math.max(0, Math.round(S.om + r.margin * .06 + z() * S.os)); ao += Math.max(0, Math.round(S.om - r.margin * .06 + z() * S.os)); } if (d + ho - ao === 0) ho++;
      N.forEach((k, a) => v[k].push(x[a])); v.ho.push(ho); v.ao.push(ao); }
    return { v, w: new Array(n).fill(1 / n) };
  }
  const world = (g, sims) => { if (!cache.has(g.id)) cache.set(g.id, g.sport === 'football' ? football(g.ref) : basketball(g.ref, sims[g.comp === 'NBA' ? 'nba' : 'euro'])); return cache.get(g.id); };
  /* joint probability that every leg from one game wins, given none is refunded */
  function joint(g, legs, sims) {
    const dep = legs.filter(l => l.win), ind = legs.filter(l => !l.win); let p = ind.reduce((a, l) => a * l.p, 1);
    if (dep.length === 1) p *= dep[0].p;
    else if (dep.length) { const { v, w } = world(g, sims); let a = 0, b = 0; const one = dep.map(() => 0); for (let i = 0; i < w.length; i++) { if (dep.some(l => l.push && holds(l.push, v, i))) continue; b += w[i]; const h = dep.map(l => holds(l.win, v, i)); h.forEach((x, k) => { if (x) one[k] += w[i]; }); if (h.every(Boolean)) a += w[i]; }
      /* keep each leg's own published chance; the simulation only supplies how they move together */
      p *= b ? Math.min(dep.reduce((q, l, k) => one[k] ? q * l.p / (one[k] / b) : 0, a / b), ...dep.map(l => l.p)) : 0; }
    return { p, approx: ind.length > 0 && legs.length > 1 };
  }
  return { joint, world, holds, clear: () => cache.clear(), rng };
})();
if (typeof module !== 'undefined') module.exports = Engine;
