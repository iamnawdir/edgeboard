/* The walk: a players' tunnel hung with tonight's real fixtures, opening on an arena that is half pitch, half court.
   One value, t (0 to 1), comes from the scroll position and drives the camera. Nothing moves unless you do. */
import * as T from './assets/three.module.min.js';
const L = 46, W = 3.6, H = 4.3, lerp = (a, b, k) => a + (b - a) * k, cl = x => Math.min(1, Math.max(0, x)), sm = x => (x = cl(x), x * x * (3 - 2 * x));
const canvas = (w, h, f) => { const c = document.createElement('canvas'); c.width = w; c.height = h; f(c.getContext('2d'), w, h); const t = new T.CanvasTexture(c); t.colorSpace = T.SRGBColorSpace; t.anisotropy = 8; return t; };
const fit = (g, s, max, size, face) => { do g.font = `700 ${size}px ${face}`; while (g.measureText(s).width > max && (size -= 3) > 20); g.font = `700 ${size}px ${face}`; };
const D = '"Barlow Condensed","Arial Narrow",sans-serif', C = { football: '#4fbf74', basketball: '#e79a55' };

function board(g, tm) {
  return canvas(768, 480, (x, w, h) => {
    x.fillStyle = '#0f0a0d'; x.fillRect(0, 0, w, h); x.fillStyle = C[g.sport]; x.fillRect(0, 0, w, 14);
    x.fillStyle = '#fff'; x.font = `700 118px ${D}`; x.fillText(tm(g.t), 40, 140); x.fillStyle = C[g.sport]; x.font = `600 40px ${D}`; x.textAlign = 'right'; x.fillText(g.comp, w - 40, 84); x.textAlign = 'left';
    x.fillStyle = '#fff'; fit(x, g.home, w - 80, 104, D); x.fillText(g.home, 40, 288); fit(x, g.away, w - 80, 104, D); x.fillStyle = '#d9c6cc'; x.fillText(g.away, 40, 410);
  });
}
const floorTex = () => canvas(2048, 1365, (x, w, h) => {
  const m = w / 2; for (let i = 0; i < 10; i++) { x.fillStyle = i % 2 ? '#1f7a40' : '#26894a'; x.fillRect(0, i * h / 10, m, h / 10 + 1); }
  for (let i = 0; i < 46; i++) { x.fillStyle = ['#b8763d', '#c07e44', '#b26f38', '#c4854c'][(i * 7) % 4]; x.fillRect(m + i * m / 46, 0, m / 46 + 1, h); }
  x.strokeStyle = '#fff'; x.lineWidth = 9; const p = 70; x.strokeRect(p, p, w - 2 * p, h - 2 * p); x.beginPath(); x.moveTo(m, p); x.lineTo(m, h - p); x.stroke(); x.beginPath(); x.arc(m, h / 2, 170, 0, 7); x.stroke();
  x.strokeRect(p, h / 2 - 330, 270, 660); x.strokeRect(p, h / 2 - 150, 110, 300); x.beginPath(); x.arc(p + 190, h / 2, 170, -.98, .98); x.stroke();
  x.fillStyle = '#6d0f2c'; x.fillRect(w - p - 330, h / 2 - 140, 330, 280); x.strokeRect(w - p - 330, h / 2 - 140, 330, 280); x.beginPath(); x.arc(w - p - 330, h / 2, 140, 0, 7); x.stroke(); x.beginPath(); x.arc(w - p - 90, h / 2, 430, 1.72, 4.56); x.stroke();
});

export function start(cv, { games, lines, time }) {
  const r = new T.WebGLRenderer({ canvas: cv, antialias: true, powerPreference: 'low-power' }); r.setPixelRatio(Math.min(devicePixelRatio, 2));
  const s = new T.Scene(), cam = new T.PerspectiveCamera(60, 1, .05, 260), bg = new T.Color('#0a0609'); s.background = bg; s.fog = new T.Fog(bg, 30, 190);
  const mat = o => new T.MeshBasicMaterial(o), add = (g, m, x = 0, y = 0, z = 0, ry = 0, rx = 0) => { const o = new T.Mesh(g, m); o.position.set(x, y, z); o.rotation.set(rx, ry, 0); s.add(o); return o; };
  /* tunnel */
  const wall = canvas(1024, 256, (x, w, h) => { const g = x.createLinearGradient(0, 0, 0, h); g.addColorStop(0, '#2a0a15'); g.addColorStop(.5, '#7a1433'); g.addColorStop(.72, '#5c0e27'); g.addColorStop(.73, '#17090e'); g.addColorStop(1, '#0c0508'); x.fillStyle = g; x.fillRect(0, 0, w, h); x.fillStyle = '#ffffff10'; for (let i = 0; i < 8; i++) x.fillRect(i * 128, 0, 2, h); x.fillStyle = '#f3e9ec'; x.fillRect(0, h * .72, w, 4); }); wall.wrapS = T.RepeatWrapping; wall.repeat.x = 6;
  for (const k of [-1, 1]) add(new T.PlaneGeometry(L, H), mat({ map: wall }), k * W, H / 2, -L / 2, -k * Math.PI / 2);
  const fl = canvas(64, 1024, (x, w, h) => { const g = x.createLinearGradient(0, 0, 0, h); g.addColorStop(0, '#8d97b8'); g.addColorStop(.16, '#35303c'); g.addColorStop(1, '#130b10'); x.fillStyle = g; x.fillRect(0, 0, w, h); });
  add(new T.PlaneGeometry(2 * W, L), mat({ map: fl }), 0, 0, -L / 2, 0, -Math.PI / 2); add(new T.PlaneGeometry(2 * W, L), mat({ color: '#14090e' }), 0, H, -L / 2, 0, Math.PI / 2);
  const pool = canvas(256, 256, (x, w) => { const g = x.createRadialGradient(w / 2, w / 2, 0, w / 2, w / 2, w / 2); g.addColorStop(0, 'rgba(255,255,255,1)'); g.addColorStop(.18, 'rgba(226,234,255,.55)'); g.addColorStop(.5, 'rgba(180,198,255,.13)'); g.addColorStop(1, 'rgba(160,180,255,0)'); x.fillStyle = g; x.fillRect(0, 0, w, w); });
  const glow = (o = 1) => mat({ map: pool, transparent: true, depthWrite: false, blending: T.AdditiveBlending, opacity: o, fog: false });
  for (let z = -4; z > -L; z -= 6) { add(new T.PlaneGeometry(2.6, .16), mat({ color: '#f4f6ff', fog: false }), 0, H - .01, z, 0, Math.PI / 2); add(new T.PlaneGeometry(6, 4), glow(.22), 0, .02, z, 0, -Math.PI / 2); }
  /* fixtures on the walls */
  for (const [sp, k] of [['football', -1], ['basketball', 1]]) games.filter(g => g.sport === sp).slice(0, 8).forEach((g, i) => {
    const z = -5.2 - i * 4.9; add(new T.PlaneGeometry(4.7, 3.7), glow(.5), k * (W - .03), 2.45, z, -k * Math.PI / 2); add(new T.PlaneGeometry(3.3, 2.06), mat({ map: board(g, time) }), k * (W - .06), 2.3, z, -k * Math.PI / 2); });
  /* arena */
  const Z = -L - 34; add(new T.PlaneGeometry(260, 200), mat({ color: '#0d0a10' }), 0, -.08, Z, 0, -Math.PI / 2); add(new T.PlaneGeometry(72, 48), mat({ map: floorTex() }), 0, 0, Z, 0, -Math.PI / 2); add(new T.PlaneGeometry(74, 60), glow(.35), 0, .05, Z, 0, -Math.PI / 2);
  const face = mat({ color: '#12080c' }); add(new T.PlaneGeometry(200, 26), face, 0, H + 13, -L - .01); add(new T.PlaneGeometry(100, 40), face, -W - 50, 10, -L - .01); add(new T.PlaneGeometry(100, 40), face, W + 50, 10, -L - .01);
  const N = innerWidth < 700 ? 9000 : 17000, P = new Float32Array(N * 3), K = new Float32Array(N * 3), pal = ['#6d0f2c', '#f1e8ea', '#3f5dff', '#8c7f8a', '#33262e', '#c9a27a', '#241a21'].map(c => new T.Color(c)); let q = 9; const rnd = () => (q = (q * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < N; i++) { const row = Math.floor(rnd() * 34), side = rnd(), up = 2 + row * .78 + (row > 16 ? 3.4 : 0), out = row * 1.05; let x, z; if (side < .6) { x = (rnd() - .5) * (92 + out); z = Z - 30 - out; } else { const e = side < .8 ? -1 : 1; x = e * (43 + out); z = Z + (rnd() - .5) * (70 + out); } P.set([x + rnd() * .3, up + rnd() * .3, z], i * 3); const c = pal[Math.floor(rnd() * pal.length)], b = .45 + rnd() * .55; K.set([c.r * b, c.g * b, c.b * b], i * 3); }
  const cg = new T.BufferGeometry(); cg.setAttribute('position', new T.BufferAttribute(P, 3)); cg.setAttribute('color', new T.BufferAttribute(K, 3)); s.add(new T.Points(cg, new T.PointsMaterial({ size: .62, vertexColors: true })));
  const lamps = []; for (const [x, z] of [[-50, Z - 60], [50, Z - 60], [-22, Z - 70], [22, Z - 70]]) { add(new T.PlaneGeometry(9, 3.4), mat({ color: '#fff', fog: false }), x, 46, z); const g = new T.Sprite(new T.SpriteMaterial({ map: pool, transparent: true, depthWrite: false, blending: T.AdditiveBlending, fog: false })); g.scale.set(62, 62, 1); g.position.set(x, 46, z + 2); s.add(g); lamps.push(g); }
  const post = (x, y, z, w, h, d, c = '#fff') => add(new T.BoxGeometry(w, h, d), mat({ color: c }), x, y, z);
  post(-33.6, 1.8, Z - 4.4, .24, 3.6, .24); post(-33.6, 1.8, Z + 4.4, .24, 3.6, .24); post(-33.6, 3.6, Z, .24, .24, 9); post(34.6, 2.6, Z, .4, 5.2, .4, '#33262e'); post(33.2, 5.2, Z, .16, 2.6, 4.2); const ring = add(new T.TorusGeometry(.8, .09, 8, 28), mat({ color: '#ff7a33' }), 32.2, 4.5, Z, 0, Math.PI / 2);
  /* hanging scoreboard with today's real numbers */
  const sb = canvas(1200, 600, (x, w, h) => { x.fillStyle = '#0b070a'; x.fillRect(0, 0, w, h); x.strokeStyle = '#6d0f2c'; x.lineWidth = 18; x.strokeRect(9, 9, w - 18, h - 18); x.textAlign = 'center'; lines.forEach(([n, l], i) => { const cx = w * (i + .5) / lines.length; x.fillStyle = i === lines.length - 1 ? '#a9b8ff' : '#fff'; fit(x, n, w / lines.length - 40, 230, D); x.fillText(n, cx, 330); x.fillStyle = '#d9c6cc'; x.font = `600 50px ${D}`; x.fillText(l, cx, 430); }); });
  add(new T.PlaneGeometry(25, 12.5), mat({ map: sb, fog: false }), 0, 20.5, Z - 14); for (const x of [-9, 9]) post(x, 42, Z - 14.2, .2, 30, .2, '#2a1a20');
  /* daylight at the tunnel mouth */
  const mouth = add(new T.PlaneGeometry(15, 12), glow(.9), 0, 2.2, -L + .5), tgt = new T.Vector3();
  let tall = false; const size = () => { const w = cv.clientWidth, h = cv.clientHeight; r.setSize(w, h, false); cam.aspect = w / h; tall = w < h; cam.fov = tall ? 74 : 56; cam.updateProjectionMatrix(); };
  function draw(t) {
    /* walk to the mouth, step clear of it, and only then rise */
    const a = cl(t / .7), b = sm((t - .7) / .3), k = a * .8 + sm(a) * .2, z = lerp(1.5, -L - 1.5, k), bob = Math.sin(z * 2.1) * .035 * (1 - b);
    cam.position.set(Math.sin(z * 1.05) * .05 * (1 - b), lerp(1.75 + bob, tall ? 15 : 11, b), z - 2.5 * b); tgt.set(0, lerp(1.95, tall ? 7.5 : 8.2, b), lerp(z - 12, Z - 14, b)); cam.lookAt(tgt);
    mouth.material.opacity = .9 * (1 - sm((t - .42) / .22)); lamps.forEach(l => l.material.opacity = .35 + .65 * sm((t - .5) / .3)); r.render(s, cam);
  }
  size(); return { draw, size, stop() { r.dispose(); r.forceContextLoss(); } };
}
