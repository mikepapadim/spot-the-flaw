const $ = id => document.getElementById(id);
const {width: W, height: H} = await (await fetch('/api/server')).json(); // what the network looks at
const ACROSS = W / 14, DOWN = H / 14, SQUARES = ACROSS * DOWN, INSPECT = 0, LEARN = 1;
const products = await (await fetch('parts/parts.json')).json();
const hint = text => { $('hint').textContent = text; };

// the picture, and what the network thinks of it
const canvas = $('stage'), gl = canvas.getContext('webgl2', {alpha: false, preserveDrawingBuffer: true});
const shader = (type, source) => { const s = gl.createShader(type); gl.shaderSource(s, source); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
const program = gl.createProgram();
gl.attachShader(program, shader(gl.VERTEX_SHADER, `#version 300 es
out vec2 at; void main() { at = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.; gl_Position = vec4(at.x * 2. - 1., 1. - at.y * 2., 0, 1); }`));
gl.attachShader(program, shader(gl.FRAGMENT_SHADER, `#version 300 es
precision highp float; precision highp sampler2D;
in vec2 at; out vec4 colour; uniform sampler2D photo, strange, tint; uniform float scan, time, limit; uniform int look; uniform vec2 size;
vec4 soft(sampler2D map, vec2 p) { // cubic, so that squares do not show
  vec2 n = vec2(textureSize(map, 0)), q = p * n - .5, f = fract(q), c = q - f; vec4 sum = vec4(0); float all = 0.;
  for (int j = -1; j <= 2; j++) for (int i = -1; i <= 2; i++) { vec2 d = abs(vec2(i, j) - f), w = mix(2. / 3. - d * d + d * d * d / 2., pow(max(vec2(0), 2. - d), vec2(3)) / 6., step(1., d)); float k = w.x * w.y; sum += k * texelFetch(map, ivec2(clamp(c + vec2(i, j), vec2(0), n - 1.)), 0); all += k; }
  return sum / all;
}
vec3 fire(float t) { return vec3(smoothstep(0., .42, t), smoothstep(.22, .85, t) * .92, smoothstep(.7, 1.25, t) * .85) * (1. + .25 * t); }
void main() {
  if (at.x > 1. || at.y > 1.) discard;
  vec3 p = texture(photo, at).rgb; float grey = dot(p, vec3(.3, .59, .11)); colour = vec4(p, 1);
  float seen = smoothstep(0., .012, scan - at.x);
  if (look == 1) {
    float h = soft(strange, at).r / limit; // 1 is as strange as a part may be
    vec3 cold = mix(vec3(.01, .03, .06), vec3(.42, .60, .76), grey) * .8; // everything normal turns to steel
    float hot = smoothstep(.72, 1.7, h);
    float e = fwidth(h) + 1e-5, ring = 1. - smoothstep(0., 1.6 * e, abs(h - 1.05));
    vec3 seenAs = mix(cold, p * .55 + fire(hot * 1.15) * (.72 + .5 * grey), hot) + vec3(1, .72, .3) * ring * .9;
    seenAs += vec3(1, .35, .08) * hot * hot * .16 * (1. + sin(time * 5.));
    colour.rgb = mix(p, seenAs, seen);
  } else if (look == 2) colour.rgb = mix(p, pow(soft(tint, at).rgb, vec3(1.2)) * (.35 + .9 * grey), seen);
  if (look > 0 && scan < 1.) { float d = (at.x - scan) * size.x; colour.rgb += vec3(1, .62, .2) * (exp(-d * d / 14.) * 1.5 + step(0., -d) * exp(d / 60.) * .5); }
}`));
gl.linkProgram(program); if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program)); gl.useProgram(program); gl.bindVertexArray(gl.createVertexArray());
const uniform = Object.fromEntries(['photo', 'strange', 'tint', 'scan', 'time', 'limit', 'look', 'size'].map(n => [n, gl.getUniformLocation(program, n)]));
const textures = ['photo', 'strange', 'tint'].map((name, unit) => { const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); const f = unit ? gl.NEAREST : gl.LINEAR; for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, f], [gl.TEXTURE_MAG_FILTER, f], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v); gl.uniform1i(uniform[name], unit); return t; });
gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
new ResizeObserver(() => { const r = canvas.getBoundingClientRect(), d = Math.min(2, devicePixelRatio); canvas.width = r.width * d; canvas.height = r.height * d; }).observe(canvas);

let look = 1, scan = 1, scanning = 0, current = null, limit = 1, calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const present = seen => { // a photo, and with it the network's answer
  current = seen; gl.activeTexture(gl.TEXTURE0); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, seen.photo);
  gl.activeTexture(gl.TEXTURE1); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, ACROSS, DOWN, 0, gl.RED, gl.FLOAT, seen.far);
  gl.activeTexture(gl.TEXTURE2); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, ACROSS, DOWN, 0, gl.RGB, gl.UNSIGNED_BYTE, seen.tint);
};
const allowed = () => limit * 2 ** ((50 - $('strict').value) / 50);
function draw(now) {
  if (scan < 1) scan = calm ? 1 : Math.min(1, (now - scanning) / 620);
  gl.viewport(0, 0, canvas.width, canvas.height); gl.uniform1f(uniform.scan, scan); gl.uniform1f(uniform.time, now / 1000); gl.uniform1i(uniform.look, current?.far ? look : 0);
  gl.uniform1f(uniform.limit, Math.max(1e-4, allowed())); gl.uniform2f(uniform.size, canvas.width, canvas.height); gl.drawArrays(gl.TRIANGLES, 0, 3);
  roll(now); requestAnimationFrame(draw);
}

// pictures go to the server as they are; the answer comes back over the same socket
let socket, number = 0, open; const waiting = new Map(), small = new OffscreenCanvas(W, H), pen = small.getContext('2d', {willReadFrequently: true});
const shrink = source => { const w = source.videoWidth ?? source.width, h = source.videoHeight ?? source.height, s = Math.max(W / w, H / h); pen.drawImage(source, (W - w * s) / 2, (H - h * s) / 2, w * s, h * s); return pen.getImageData(0, 0, W, H); };
const ask = (photo, kind) => new Promise(done => {
  if (socket?.readyState !== WebSocket.OPEN) return done(null);
  const message = new Uint8Array(8 + 3 * W * H), head = new DataView(message.buffer); head.setInt32(0, ++number, true); head.setInt32(4, kind, true);
  for (let i = 0, j = 8, d = photo.data; i < d.length; i += 4) { message[j++] = d[i]; message[j++] = d[i + 1]; message[j++] = d[i + 2]; }
  waiting.set(number, data => {
    if (!data) return done(null); const v = new DataView(data); limit = v.getFloat32(12, true) || limit;
    done({photo, score: v.getFloat32(8, true), parts: v.getInt32(16, true), far: new Float32Array(data, 24, SQUARES), like: new Int32Array(data, 24 + 4 * SQUARES, SQUARES), tint: new Uint8Array(data, 24 + 8 * SQUARES, 3 * SQUARES)});
  });
  socket.send(message);
});

// the good parts
let goods = [];
async function learn(photo) {
  const seen = await ask(photo, LEARN); if (!seen || goods.length >= 24) return seen;
  const c = document.createElement('canvas'); c.width = W / 4; c.height = H / 4; const image = new OffscreenCanvas(W, H); image.getContext('2d').putImageData(photo, 0, 0); c.getContext('2d').drawImage(image, 0, 0, c.width, c.height);
  goods.push(image); $('tray').append(c); $('count').textContent = goods.length; return seen;
}
const forget = () => { for (const late of waiting.values()) late(null); waiting.clear(); socket?.send('forget'); goods = []; $('tray').replaceChildren(); $('count').textContent = ''; limit = 1; $('stamp').className = ''; $('level').style.width = 0; $('words').textContent = ''; };

function judge(seen) {
  if (seen.parts < 2) { $('words').textContent = 'Show it two or more good parts first.'; return null; }
  const strange = seen.score / allowed(), bad = strange > 1; seen.bad = bad;
  $('level').style.width = `${Math.min(100, 50 * strange)}%`;
  let hot = 0; for (const f of seen.far) if (f > allowed()) hot++;
  const text = document.createElement('strong'), more = document.createElement('small'); text.textContent = bad ? 'Something is wrong here' : 'Looks like the good ones';
  more.textContent = bad ? `${hot} of ${SQUARES.toLocaleString('en')} squares look like nothing in the good parts` : `${Math.round(100 * strange)}% of what is allowed`; $('words').replaceChildren(text, more);
  $('stamp').textContent = bad ? 'FLAW' : 'GOOD'; $('stamp').className = `${bad ? 'bad' : 'good'} on`; return bad;
}
$('strict').oninput = () => { if (current?.far) judge(current); };

// the belt
let line = [], at = 0, last = 0, rolling = true, manual = false, job = 0, product = null; const STEP = 140, STAY = 2300;
let stop = 0;
function roll(now) {
  const dt = Math.min(50, now - last); last = now; if (!line.length || !product) return;
  const goal = stop * STEP; if (at < goal) at = Math.min(goal, at + dt * .42);
  const wide = $('belt').clientWidth, all = line.length * STEP; $('belt').style.setProperty('--roll', `${-at % 42}px`);
  line.forEach((part, i) => { const x = ((i * STEP - at + wide / 2) % all + all) % all, shown = x > wide + STEP ? x - all : x; part.button.style.transform = `translateX(${shown - 62}px)`; });
  if (at >= goal && part() !== part.last) inspect(part.last = part());
  if (rolling && !manual && at >= goal && part.done && now - part.done > STAY) { stop++; part.done = 0; }
}
const part = () => line[(stop % line.length + line.length) % line.length];
async function inspect(one, live = false) {
  const turn = ++job; line.forEach(p => p.button.classList.toggle('now', p === one)); $('stamp').className = ''; $('twin').hidden = true;
  current = null; const seen = await ask(one.photo, INSPECT); if (!seen || turn !== job) return;
  present(seen); scan = 0; scanning = performance.now();
  setTimeout(() => { if (turn !== job) return; const bad = judge(seen); one.button.classList.toggle('bad', bad === true); one.button.classList.toggle('good', bad === false); part.done = performance.now(); }, calm ? 0 : 640);
}
const load = async url => { const image = new Image(); image.src = url; await image.decode(); return shrink(image); };
async function choose(name) {
  stopCamera(); const mine = product = {name}; job++; line = []; $('belt').replaceChildren(); part.last = null; part.done = 0; at = stop = 0; forget();
  document.querySelectorAll('#products button').forEach(b => { b.ariaPressed = String(b.dataset.name === name); });
  const {good, line: files} = products.find(p => p.name === name);
  const photos = await Promise.all(good.map(f => load(`parts/${f}`)));
  for (const photo of photos) { if (product !== mine) return; hint(`Learning what a good one looks like: ${goods.length + 1} of ${good.length}`); const seen = await learn(photo); if (seen) { scan = 1; present(seen); } await new Promise(r => setTimeout(r, 110)); }
  const parts = await Promise.all(files.map(async f => { const button = document.createElement('button'), image = document.createElement('img'); image.src = `parts/${f}`; image.alt = 'a part on the belt'; button.append(image); return {button, photo: await load(image.src)}; }));
  if (product !== mine) return; hint(''); parts.forEach((p, i) => { p.button.onclick = () => { const n = parts.length, now = (stop % n + n) % n; stop += (i - now + n) % n; part.last = null; part.done = 0; }; $('belt').append(p.button); }); line = parts;
}
$('products').append(...products.map(p => { const b = document.createElement('button'); b.dataset.name = p.name; b.textContent = p.title; b.onclick = () => choose(p.name); return b; }));
$('run').onclick = () => { rolling = !rolling; $('run').ariaPressed = String(rolling); $('run').textContent = rolling ? 'Stop the belt' : 'Run the belt'; };

// your own camera, your own parts
let stream = null; const video = document.createElement('video'); video.muted = video.playsInline = true; let teach = false;
function stopCamera() { if (!stream) return; stream.getTracks().forEach(t => t.stop()); stream = null; $('camera').ariaPressed = 'false'; $('teach').hidden = $('forget').hidden = true; $('belt').hidden = false; $('run').hidden = false; }
$('camera').onclick = async () => {
  if (stream) { choose(products[0].name); return; }
  try { stream = await navigator.mediaDevices.getUserMedia({video: {width: 1280, height: 960}}); } catch (e) { hint(`No camera: ${e.message}`); return; }
  product = null; job++; line = []; forget(); video.srcObject = stream; await video.play(); $('camera').ariaPressed = 'true'; $('teach').hidden = $('forget').hidden = false; $('belt').hidden = true; $('run').hidden = true;
  document.querySelectorAll('#products button').forEach(b => { b.ariaPressed = 'false'; }); hint('Hold a good part in front of the camera and press the green button. Turn it a little, press again.');
  while (stream) {
    const photo = shrink(video), learning = teach; teach = false; const seen = learning ? await learn(photo) : await ask(photo, INSPECT);
    if (!seen) { await new Promise(r => setTimeout(r, 300)); continue; } if (!stream) break;
    scan = 1; present(seen); if (seen.parts >= 2) { judge(seen); if (goods.length > 3) hint(''); } await new Promise(r => requestAnimationFrame(r));
  }
};
$('teach').onclick = () => { teach = true; }; $('forget').onclick = forget;

document.querySelectorAll('[data-look]').forEach(b => { b.onclick = () => { look = Number(b.dataset.look); document.querySelectorAll('[data-look]').forEach(o => { o.ariaPressed = String(o === b); }); if (!stream) { scan = 0; scanning = performance.now(); } }; });

// point at something: which good part is it compared with?
canvas.onpointermove = e => {
  if (!current?.like || !goods.length || scan < 1) return; const r = canvas.getBoundingClientRect(), x = Math.min(ACROSS - 1, Math.floor((e.clientX - r.left) / r.width * ACROSS)), y = Math.min(DOWN - 1, Math.floor((e.clientY - r.top) / r.height * DOWN));
  const like = current.like[y * ACROSS + x], good = Math.floor(like / SQUARES), square = like % SQUARES; if (!goods[good]) return;
  const c = $('twin').querySelector('canvas').getContext('2d'); c.imageSmoothingQuality = 'high'; c.fillStyle = '#000'; c.fillRect(0, 0, 112, 112); c.drawImage(goods[good], square % ACROSS * 14 - 21, Math.floor(square / ACROSS) * 14 - 21, 56, 56, 0, 0, 112, 112);
  $('twin').hidden = false; [...$('tray').children].forEach((t, i) => t.classList.toggle('twin', i === good));
};
canvas.onpointerleave = () => { $('twin').hidden = true; [...$('tray').children].forEach(t => t.classList.remove('twin')); };

function connect() {
  socket = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/line`); socket.binaryType = 'arraybuffer';
  socket.onmessage = ({data}) => { const n = new DataView(data).getInt32(0, true); waiting.get(n)?.(data); waiting.delete(n); };
  socket.onclose = () => { waiting.forEach(w => w(null)); waiting.clear(); ready = false; $('server').className = 'server down'; $('server-name').textContent = 'Quarkus has stopped'; $('server-facts').textContent = 'waiting for it to come back'; $('speed').textContent = ''; setTimeout(connect, 1500); };
}
let ready = false;
async function check() {
  try {
    const s = await (await fetch('/api/status')).json(), v = await (await fetch('/api/server')).json();
    $('server').className = 'server'; $('server-name').textContent = `Quarkus ${v.version} is running`;
    $('server-facts').textContent = `Java ${v.java}, page up in ${(v.startMillis / 1000).toFixed(2)} s${v.aotCache ? ' with a Leyden cache' : ''}${v.gpuMillis ? `, network on the ${s.device} after ${(v.gpuMillis / 1000).toFixed(1)} s` : ''}`;
    if (s.problem) hint(`The network did not start: ${s.problem}`); else if (!s.ready) hint(s.downloaded < 1 ? `Downloading the network, once: ${Math.round(100 * s.downloaded)}%` : 'Compiling the network for the GPU');
    $('speed').textContent = s.millis ? `${s.millis.toFixed(0)} ms for a look, ${goods.length} good parts in memory` : '';
    if (s.ready && !ready && socket.readyState === WebSocket.OPEN) { ready = true; hint(''); if (!stream) choose(product?.name ?? products[0].name); }
  } catch { /* the socket says when the server is gone */ }
}
connect(); setInterval(check, 500); requestAnimationFrame(draw);

const escape = s => s.replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'})[c]);
const highlight = text => escape(text).replace(
  /(\/\*[\s\S]*?\*\/|\/\/.*)|("[^"\n]*")|(@\w+)|\b(static|final|void|float|int|long|for|while|if|else|return|new|var|private|char|boolean|class|extends|try)\b|\b(\d[\w.]*)/g,
  (all, comment, string, annotation, keyword) => `<span class="${comment ? 'c' : string || annotation ? 'a' : keyword ? 'k' : 'n'}">${all}</span>`);
let code;
const select = tab => { document.querySelectorAll('[data-tab]').forEach(b => { b.ariaSelected = String(b.dataset.tab === tab); }); $('code').innerHTML = highlight(code[tab]); $('code').scrollTop = 0; };
document.querySelectorAll('[data-tab]').forEach(b => { b.onclick = () => select(b.dataset.tab); });
$('show').onclick = async () => {
  const opening = $('panel').hidden; if (opening) { code = await (await fetch('/api/code')).json(); select('memory'); }
  $('panel').hidden = !opening; $('show').ariaPressed = String(opening); $('show').textContent = opening ? 'Hide the code' : 'Show the code';
};
window.demo = {state: () => ({ready, look, scan, bad: current?.bad, line: line.length, goods: goods.length, limit, score: current?.score})}; // for the tests
