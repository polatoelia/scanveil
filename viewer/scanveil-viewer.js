/**
 * scanveil viewer: streams a scanveil cloud (<name>.json + <name>-<k>.pnz layers) into a <canvas> with WebGL2.
 *
 * No dependencies, no build step: an ES module you can copy next to your page.
 *
 *   import { createViewer } from "./scanveil-viewer.js";
 *   const viewer = await createViewer(document.querySelector("canvas"), { src: "clouds/plant.json" });
 *
 * Drawing happens in two passes:
 *  1. points go into an offscreen image (colour + depth);
 *  2. a full-screen pass darkens outlines where an object stands in front of another (Eye-Dome Lighting),
 *     so pipes, beams and columns stand out even without colours.
 *
 * Two camera modes:
 *  - "orbit": the cloud turns in front of you, like a model on a table;
 *  - "inside": a panoramic view from the cloud's viewpoint (e.g. a scan station), like standing there.
 *
 * Requires WebGL2 and DecompressionStream (all current desktop and mobile browsers).
 *
 * @license MIT
 */

const FORMAT_NAME = "scanveil";
const FORMAT_VERSION = 1;

const VERT = `#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aCol;
uniform int uMode;          // 0 = orbit, 1 = inside (panoramic)
uniform vec2 uRes;          // width, height in pixels
uniform vec2 uCentre;       // centre of the view in pixels
uniform float uYaw, uPitch;
uniform float uScale;       // orbit: pixels per unit; inside: pixels per radian
uniform float uHalfFov;     // inside: half the horizontal field of view, radians
uniform float uDist;        // orbit: camera distance
uniform vec3 uCam;          // inside: viewer position
uniform float uNear;        // inside: nothing closer than this
uniform float uMpu;         // metres per unit
uniform float uLight, uSize;
out vec3 vCol;
out float vSize;
void hide() { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; }
void main() {
  float cy = cos(uYaw), sy = sin(uYaw), cp = cos(uPitch), sp = sin(uPitch);
  vec2 scr; float depth; float size;
  if (uMode == 0) {
    float x1 = aPos.x * cy - aPos.z * sy;
    float z1 = aPos.x * sy + aPos.z * cy;
    float y2 = aPos.y * cp + z1 * sp;     // seen from above
    float z2 = z1 * cp - aPos.y * sp;
    float f = uDist / (uDist + z2);
    scr = vec2(uCentre.x + x1 * f * uScale, uCentre.y - y2 * f * uScale);
    depth = clamp((z2 + 1.2) / 2.4, 0.001, 1.0);
    vCol = aCol * uLight * (1.08 - depth * 0.5);
    size = uSize * (depth < 0.35 ? 1.4 : 1.0);
  } else {
    vec3 p = aPos - uCam;
    float x1 = p.x * cy - p.z * sy;
    float z1 = p.x * sy + p.z * cy;
    float y2 = p.y * cp - z1 * sp;        // pitch > 0: looking slightly up
    float z2 = p.y * sp + z1 * cp;
    // cylindrical projection: a wide field of view without stretched edges
    float r = length(vec2(x1, z2));
    if (r < uNear) { hide(); return; }
    float th = atan(x1, z2);
    if (abs(th) > uHalfFov + 0.08) { hide(); return; }
    scr = vec2(uCentre.x + th * uScale, uCentre.y - atan(y2, r) * uScale);
    float m = r * uMpu;
    vCol = aCol * uLight * (1.1 - min(1.0, m / 35.0) * 0.45);
    size = clamp(uSize * 7.0 / m, uSize, uSize * 2.2);
    depth = clamp(m / 300.0, 0.0005, 1.0);
  }
  gl_Position = vec4(scr.x / uRes.x * 2.0 - 1.0, 1.0 - scr.y / uRes.y * 2.0, depth * 2.0 - 1.0, 1.0);
  gl_PointSize = size;
  vSize = size;
}`;

const FRAG_POINTS = `#version 300 es
precision highp float;
in vec3 vCol;
in float vSize;
out vec4 o;
void main() {
  if (vSize > 2.5) { vec2 c = gl_PointCoord - 0.5; if (dot(c, c) > 0.25) discard; }
  o = vec4(vCol, 1.0);
}`;

const VERT_SCREEN = `#version 300 es
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const FRAG_EDL = `#version 300 es
precision highp float;
uniform sampler2D uColour;
uniform sampler2D uDepth;
uniform vec2 uRes;
uniform float uRadius;      // pixels
uniform float uStrength;
out vec4 o;
float logDepth(vec2 px) {
  float d = texture(uDepth, px / uRes).r;
  return d >= 0.9999 ? 0.0 : log2(d * 300.0 + 0.001);
}
void main() {
  vec2 px = gl_FragCoord.xy;
  float dc = texture(uDepth, px / uRes).r;
  if (dc >= 0.9999) { o = vec4(0.0); return; }          // no point here: transparent
  float c = log2(dc * 300.0 + 0.001);
  float response = 0.0;
  for (int i = 0; i < 8; i++) {
    float a = float(i) * 0.7853982;
    float v = logDepth(px + vec2(cos(a), sin(a)) * uRadius);
    if (v != 0.0) response += max(0.0, c - v);
  }
  float shade = exp(-response / 8.0 * 300.0 * uStrength * 0.01);
  o = vec4(texture(uColour, px / uRes).rgb * shade, 1.0);
}`;

/** @typedef {{file: string, count: number, kb?: number}} Layer */
/**
 * @typedef {object} CloudInfo
 * @property {string} format
 * @property {number} version
 * @property {number} count
 * @property {[number, number, number]} min
 * @property {[number, number, number]} size
 * @property {Layer[]} layers
 * @property {[number, number, number]} [viewpoint]
 */

/**
 * @typedef {object} ViewerOptions
 * @property {string} src                 URL of the cloud's .json (layers are loaded next to it)
 * @property {"orbit"|"inside"} [mode]    default "orbit"; "inside" needs a viewpoint in the cloud
 * @property {boolean} [autoRotate]       slow rotation until the user drags (default true; off with reduced motion)
 * @property {number} [speed]             auto-rotation, degrees per second (default 10)
 * @property {number} [pitch]             orbit: degrees above the horizon (default 25)
 * @property {number} [fov]               inside: horizontal field of view in degrees (default 120)
 * @property {number} [pointSize]         CSS pixels (default 1.4)
 * @property {number} [edl]               outline shading strength, 0 = off (default 1)
 * @property {number} [brightness]        colour multiplier (default 1)
 * @property {number} [maxLayers]         stop after this many layers (default: all; 1 with Save-Data)
 * @property {(loaded: number, total: number) => void} [onProgress]  called after each layer
 */

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) || "shader");
  return s;
}

function program(gl, vs, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || "link");
  return p;
}

function locations(gl, p, names) {
  return Object.fromEntries(names.map((n) => [n, gl.getUniformLocation(p, n)]));
}

/** Fetch and check a cloud description. */
export async function readInfo(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`cloud description not found: ${url}`);
  const info = await r.json();
  if (info.format !== FORMAT_NAME || info.version !== FORMAT_VERSION) {
    throw new Error(`not a ${FORMAT_NAME} v${FORMAT_VERSION} cloud: ${url}`);
  }
  return info;
}

/** Download and decompress one layer. */
async function readLayer(url, n) {
  const r = await fetch(url);
  if (!r.ok || !r.body) throw new Error(`layer not found: ${url}`);
  const buf = await new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  if (buf.byteLength < n * 7) throw new Error(`truncated layer: ${url}`);
  return { packed: new Uint32Array(buf, 0, n), col: new Uint8Array(buf, n * 4, n * 3) };
}

/**
 * Create a viewer on a canvas. Resolves once the first layer is on screen; the other layers keep loading.
 * @param {HTMLCanvasElement} canvas
 * @param {ViewerOptions} options
 */
export async function createViewer(canvas, options) {
  const opt = {
    mode: "orbit",
    autoRotate: true,
    speed: 10,
    pitch: 25,
    fov: 120,
    pointSize: 1.4,
    edl: 1,
    brightness: 1,
    maxLayers: Infinity,
    ...options,
  };
  if (!opt.src) throw new Error("scanveil: options.src is required");
  if (typeof DecompressionStream === "undefined") throw new Error("scanveil: this browser lacks DecompressionStream");
  const gl = canvas.getContext("webgl2", { antialias: false, premultipliedAlpha: true, alpha: true });
  if (!gl) throw new Error("scanveil: WebGL2 is not available");

  const src = new URL(opt.src, document.baseURI);
  const info = await readInfo(src);
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const saveData = navigator.connection && navigator.connection.saveData;
  const layerCount = Math.min(info.layers.length, opt.maxLayers, saveData ? 1 : Infinity);
  const total = info.layers.slice(0, layerCount).reduce((s, l) => s + l.count, 0);

  // normalised coordinates: centre of the bounding box at 0, radius 1
  const radius = Math.hypot(...info.size) / 2 || 1;
  let viewpoint = null;
  if (info.viewpoint) {
    viewpoint = info.viewpoint.map((v, k) => (v - (info.min[k] + info.size[k] / 2)) / radius);
  }
  let mode = opt.mode === "inside" && viewpoint ? "inside" : "orbit";

  // ---- GPU programs and buffers
  const points = program(gl, VERT, FRAG_POINTS);
  const edl = program(gl, VERT_SCREEN, FRAG_EDL);
  const U = locations(gl, points, ["uMode", "uRes", "uCentre", "uYaw", "uPitch", "uScale", "uHalfFov", "uDist",
    "uCam", "uNear", "uMpu", "uLight", "uSize"]);
  const E = locations(gl, edl, ["uColour", "uDepth", "uRes", "uRadius", "uStrength"]);
  const empty = gl.createVertexArray();
  const vao = gl.createVertexArray();
  const posBuf = gl.createBuffer();
  const colBuf = gl.createBuffer();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
  gl.bufferData(gl.ARRAY_BUFFER, total * 12, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, colBuf);
  gl.bufferData(gl.ARRAY_BUFFER, total * 3, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 3, gl.UNSIGNED_BYTE, true, 0, 0);
  gl.bindVertexArray(null);
  let loaded = 0;

  const fbo = gl.createFramebuffer();
  const texCol = gl.createTexture();
  const texDepth = gl.createTexture();
  let fw = 0;
  let fh = 0;
  const prepareTargets = (w, h) => {
    if (w === fw && h === fh) return;
    fw = w;
    fh = h;
    gl.bindTexture(gl.TEXTURE_2D, texCol);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    for (const t of [texCol, texDepth]) {
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }
    gl.bindTexture(gl.TEXTURE_2D, texDepth);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24, w, h, 0, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texCol, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, texDepth, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  };

  let sample = new Float32Array(0); // copy of the first layer, used to frame the orbit view

  async function loadLayer(k) {
    const layer = info.layers[k];
    const { packed, col } = await readLayer(new URL(layer.file, src), layer.count);
    const [dx, dy, dz] = info.size;
    // normalised position = (min + q / MAX * size - centre) / radius = q * a + b
    const ax = dx / 2047 / radius;
    const ay = dy / 1023 / radius;
    const az = dz / 2047 / radius;
    const pos = new Float32Array(layer.count * 3);
    for (let i = 0; i < layer.count; i++) {
      const v = packed[i];
      pos[i * 3] = (v & 2047) * ax - dx / 2 / radius;
      pos[i * 3 + 1] = ((v >>> 11) & 1023) * ay - dy / 2 / radius;
      pos[i * 3 + 2] = (v >>> 21) * az - dz / 2 / radius;
    }
    if (k === 0) sample = pos;
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, loaded * 12, pos);
    gl.bindBuffer(gl.ARRAY_BUFFER, colBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, loaded * 3, col);
    loaded += layer.count;
    if (opt.onProgress) opt.onProgress(k + 1, layerCount);
  }

  // ---- view state
  const D = 3.2;
  let W = 1;
  let H = 1;
  let dpr = 1;
  let yaw = (-38 * Math.PI) / 180;
  let orbitPitch = (opt.pitch * Math.PI) / 180;
  let insidePitch = (5 * Math.PI) / 180;
  let zoom = 1;
  let fovDeg = opt.fov;
  let spinning = opt.autoRotate && !reduceMotion;
  let fit = { s: 1, cy: 0 };

  const resize = () => {
    const r = canvas.getBoundingClientRect();
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = Math.max(1, Math.round(r.width * dpr));
    H = Math.max(1, Math.round(r.height * dpr));
    canvas.width = W;
    canvas.height = H;
  };

  /** Scale and vertical centre that keep the cloud inside the canvas for a whole turn. */
  const computeFit = () => {
    const n = sample.length / 3;
    if (!n) return;
    const step = Math.max(1, Math.floor(n / 6000));
    const cp = Math.cos(orbitPitch);
    const sp = Math.sin(orbitPitch);
    let mx = 0;
    let lo = Infinity;
    let hi = -Infinity;
    for (let deg = 0; deg < 360; deg += 15) {
      const cy = Math.cos((deg * Math.PI) / 180);
      const sy = Math.sin((deg * Math.PI) / 180);
      for (let i = 0; i < n; i += step) {
        const x1 = sample[i * 3] * cy - sample[i * 3 + 2] * sy;
        const z1 = sample[i * 3] * sy + sample[i * 3 + 2] * cy;
        const y2 = sample[i * 3 + 1] * cp + z1 * sp;
        const z2 = z1 * cp - sample[i * 3 + 1] * sp;
        const f = D / (D + z2);
        mx = Math.max(mx, Math.abs(x1 * f));
        lo = Math.min(lo, y2 * f);
        hi = Math.max(hi, y2 * f);
      }
    }
    fit = { s: Math.min((W * 0.96) / (2 * mx), (H * 0.9) / (hi - lo)), cy: (lo + hi) / 2 };
  };

  const draw = () => {
    prepareTargets(W, H);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.viewport(0, 0, W, H);
    gl.clearColor(0, 0, 0, 0);
    gl.clearDepth(1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (loaded > 0) {
      const size = opt.pointSize * dpr * (mode === "orbit" ? Math.sqrt(zoom) : 1);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LESS);
      gl.useProgram(points);
      gl.uniform2f(U.uRes, W, H);
      gl.uniform1f(U.uYaw, yaw);
      gl.uniform1f(U.uMpu, radius);
      gl.uniform1f(U.uLight, opt.brightness);
      gl.uniform1f(U.uSize, size);
      gl.uniform1f(U.uDist, D);
      if (mode === "inside") {
        const fov = (fovDeg * Math.PI) / 180;
        gl.uniform1i(U.uMode, 1);
        gl.uniform2f(U.uCentre, W / 2, H / 2);
        gl.uniform1f(U.uPitch, insidePitch);
        gl.uniform1f(U.uScale, W / fov);
        gl.uniform1f(U.uHalfFov, fov / 2);
        gl.uniform3f(U.uCam, viewpoint[0], viewpoint[1], viewpoint[2]);
        gl.uniform1f(U.uNear, 1.2 / radius);
      } else {
        gl.uniform1i(U.uMode, 0);
        gl.uniform2f(U.uCentre, W / 2, H / 2 + fit.cy * fit.s * zoom);
        gl.uniform1f(U.uPitch, orbitPitch);
        gl.uniform1f(U.uScale, fit.s * zoom);
        gl.uniform1f(U.uHalfFov, 0);
        gl.uniform3f(U.uCam, 0, 0, 0);
        gl.uniform1f(U.uNear, 0);
      }
      gl.bindVertexArray(vao);
      gl.drawArrays(gl.POINTS, 0, loaded);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, W, H);
    gl.disable(gl.DEPTH_TEST);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(edl);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, texCol);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, texDepth);
    gl.uniform1i(E.uColour, 0);
    gl.uniform1i(E.uDepth, 1);
    gl.uniform2f(E.uRes, W, H);
    gl.uniform1f(E.uRadius, Math.max(1, opt.pointSize * dpr));
    gl.uniform1f(E.uStrength, opt.edl);
    gl.bindVertexArray(empty);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
  };

  // ---- animation loop: runs only while the canvas is visible
  let raf = 0;
  let last = null;
  let visible = true;
  let dirty = true;
  const frame = (now) => {
    raf = 0;
    if (spinning && last !== null) {
      yaw += ((Math.min(100, now - last) / 1000) * opt.speed * Math.PI) / 180;
      dirty = true;
    }
    last = now;
    if (dirty) {
      draw();
      dirty = false;
    }
    if (visible && spinning) raf = requestAnimationFrame(frame);
  };
  const redraw = () => {
    dirty = true;
    if (!raf && visible) raf = requestAnimationFrame(frame);
  };
  const restart = () => {
    last = null;
    redraw();
  };

  // ---- interaction: drag to turn (and tilt), mouse wheel to zoom (orbit) or widen the view (inside)
  let drag = null;
  const down = (e) => {
    drag = { x: e.clientX, y: e.clientY, yaw, pitch: mode === "orbit" ? orbitPitch : insidePitch };
    spinning = false;
    canvas.setPointerCapture(e.pointerId);
    canvas.style.cursor = "grabbing";
  };
  const move = (e) => {
    if (!drag) return;
    const k = Math.PI / 180;
    if (mode === "orbit") {
      yaw = drag.yaw + (e.clientX - drag.x) * 0.35 * k;
      orbitPitch = Math.min(80 * k, Math.max(0, drag.pitch + (e.clientY - drag.y) * 0.25 * k));
      computeFit();
    } else {
      // from the inside you "grab" the surroundings: dragging right turns the gaze left
      yaw = drag.yaw - (e.clientX - drag.x) * 0.25 * k;
      insidePitch = Math.min(45 * k, Math.max(-30 * k, drag.pitch + (e.clientY - drag.y) * 0.2 * k));
    }
    redraw();
  };
  const up = (e) => {
    if (!drag) return;
    drag = null;
    canvas.style.cursor = "";
    if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
  };
  const wheel = (e) => {
    e.preventDefault();
    const f = Math.exp(-e.deltaY * 0.0015);
    if (mode === "orbit") zoom = Math.min(6, Math.max(0.5, zoom * f));
    else fovDeg = Math.min(150, Math.max(50, fovDeg / f));
    redraw();
  };
  canvas.style.touchAction = "none";
  canvas.addEventListener("pointerdown", down);
  canvas.addEventListener("pointermove", move);
  canvas.addEventListener("pointerup", up);
  canvas.addEventListener("pointercancel", up);
  canvas.addEventListener("wheel", wheel, { passive: false });

  const ro = new ResizeObserver(() => {
    resize();
    computeFit();
    redraw();
  });
  const io = new IntersectionObserver(([entry]) => {
    const was = visible;
    visible = entry.isIntersecting && !document.hidden;
    if (visible && !was) restart();
  });
  const onVisibility = () => {
    const was = visible;
    visible = !document.hidden;
    if (visible && !was) restart();
  };

  // ---- first layer, then the rest in the background
  resize();
  await loadLayer(0);
  computeFit();
  ro.observe(canvas);
  io.observe(canvas);
  document.addEventListener("visibilitychange", onVisibility);
  restart();
  let disposed = false;
  const rest = (async () => {
    for (let k = 1; k < layerCount && !disposed; k++) {
      await loadLayer(k);
      redraw();
    }
  })();

  return {
    info,
    /** Resolves when every requested layer is loaded. */
    ready: rest,
    get mode() {
      return mode;
    },
    /** Switch between "orbit" and "inside" (inside only if the cloud has a viewpoint). */
    setMode(m) {
      if (m === "inside" && !viewpoint) return false;
      mode = m === "inside" ? "inside" : "orbit";
      redraw();
      return true;
    },
    /** Start or stop the slow automatic rotation. */
    setAutoRotate(on) {
      spinning = Boolean(on) && !reduceMotion;
      restart();
    },
    dispose() {
      disposed = true;
      cancelAnimationFrame(raf);
      ro.disconnect();
      io.disconnect();
      document.removeEventListener("visibilitychange", onVisibility);
      canvas.removeEventListener("pointerdown", down);
      canvas.removeEventListener("pointermove", move);
      canvas.removeEventListener("pointerup", up);
      canvas.removeEventListener("pointercancel", up);
      canvas.removeEventListener("wheel", wheel);
      for (const b of [posBuf, colBuf]) gl.deleteBuffer(b);
      for (const t of [texCol, texDepth]) gl.deleteTexture(t);
      gl.deleteFramebuffer(fbo);
      gl.deleteVertexArray(vao);
      gl.deleteVertexArray(empty);
      gl.deleteProgram(points);
      gl.deleteProgram(edl);
    },
  };
}
