/* Reality View 3D (Phase 6 prototype): minimal WebGL2 Gaussian-splat viewer, no dependencies.
   Data: data/q1_poses.json (exports[] = keyframes with .splat files + ribbon polyline) and the antimatter15 .splat files it names
   (32 bytes per Gaussian: pos f32x3, scale f32x3, rgba u8x4, rot u8x4). Gaussians are isotropic here, so only the first scale is used.
   Rendering: each Gaussian is a camera-facing quad with a Gaussian alpha falloff, sorted back to front on the CPU (16-bit counting sort) whenever the camera moves. */
(function () {
  "use strict";
  var BASE = "data/";
  var canvas = document.getElementById("r3d-canvas");
  var statusEl = document.getElementById("r3d-status");
  var gl = canvas.getContext("webgl2", { antialias: false, alpha: false, premultipliedAlpha: false });
  if (!gl) { statusEl.textContent = "This browser has no WebGL2, so the 3-D viewer cannot run."; return; }

  var TW = 2048;
  var VS = "#version 300 es\n" +
    "precision highp float; precision highp int;\n" +
    "uniform highp sampler2D uPos; uniform highp sampler2D uCol; uniform mat4 uView, uProj; uniform vec2 uVp;\n" +
    "in vec2 aCorner; in uint aIdx; out vec4 vCol; out vec2 vC;\n" +
    "void main(){\n" +
    "  ivec2 t = ivec2(int(aIdx) % " + TW + ", int(aIdx) / " + TW + ");\n" +
    "  vec4 pr = texelFetch(uPos, t, 0); vec4 col = texelFetch(uCol, t, 0);\n" +
    "  vec4 vp = uView * vec4(pr.xyz, 1.0);\n" +
    "  if (vp.z > -0.2) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }\n" +
    "  vec4 cl = uProj * vp;\n" +
    "  float rpx = 2.5 * pr.w * uProj[1][1] * uVp.y * 0.5 / (-vp.z);\n" +
    "  rpx = max(rpx, 1.2);\n" +
    "  vec2 off = aCorner * rpx * 2.0 / uVp;\n" +
    "  gl_Position = vec4(cl.xy / cl.w + off, cl.z / cl.w, 1.0);\n" +
    "  vCol = col; vC = aCorner;\n" +
    "}";
  var FS = "#version 300 es\nprecision highp float;\nin vec4 vCol; in vec2 vC; out vec4 o;\n" +
    "void main(){ float d2 = dot(vC, vC); if (d2 > 1.0) discard; float a = exp(-0.5 * 6.25 * d2) * vCol.a; o = vec4(vCol.rgb * a, a); }";
  var VS2 = "#version 300 es\nprecision highp float;\nuniform mat4 uVP; in vec3 aP; void main(){ gl_Position = uVP * vec4(aP,1.0); }";
  var FS2 = "#version 300 es\nprecision highp float;\nuniform vec4 uC; out vec4 o; void main(){ o = uC; }";

  function prog(vs, fs) {
    var p = gl.createProgram();
    [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]].forEach(function (s) {
      var sh = gl.createShader(s[0]); gl.shaderSource(sh, s[1]); gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      gl.attachShader(p, sh);
    });
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }
  var P1 = prog(VS, FS), P2 = prog(VS2, FS2);

  var quad = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quad);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  var idxBuf = gl.createBuffer();
  var vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, quad);
  var lc = gl.getAttribLocation(P1, "aCorner"); gl.enableVertexAttribArray(lc); gl.vertexAttribPointer(lc, 2, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, idxBuf);
  var li = gl.getAttribLocation(P1, "aIdx"); gl.enableVertexAttribArray(li); gl.vertexAttribIPointer(li, 1, gl.UNSIGNED_INT, 0, 0); gl.vertexAttribDivisor(li, 1);
  var lineVao = gl.createVertexArray(), lineBuf = gl.createBuffer();
  gl.bindVertexArray(lineVao); gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
  var lp = gl.getAttribLocation(P2, "aP"); gl.enableVertexAttribArray(lp); gl.vertexAttribPointer(lp, 3, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);

  var manifest = null, cache = {}, cur = null, useFixed = true, ribbon = null, showRibbon = true;
  var cam = { az: Math.PI, el: 0.42, dist: 17, tgt: [0, 0, 0.6] };      // world: x forward, y left, z up. az = direction of the camera from the target.
  var dirty = true, sortDirty = true, order = null;

  function tex(w, h, fmt, ifmt, type, data) {
    var t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, ifmt, w, h, 0, fmt, type, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    return t;
  }
  function parseSplat(bufRaw, bufFix) {
    var n = bufFix.byteLength / 32, h = Math.ceil(n / TW);
    var pos = new Float32Array(TW * h * 4), cR = new Uint8Array(TW * h * 4), cF = new Uint8Array(TW * h * 4);
    var f = new Float32Array(bufFix), u = new Uint8Array(bufFix), r = new Uint8Array(bufRaw);
    var xyz = new Float32Array(n * 3);
    for (var i = 0; i < n; i++) {
      var x = f[i * 8], y = f[i * 8 + 1], z = f[i * 8 + 2];
      pos[i * 4] = x; pos[i * 4 + 1] = y; pos[i * 4 + 2] = z; pos[i * 4 + 3] = f[i * 8 + 3];
      xyz[i * 3] = x; xyz[i * 3 + 1] = y; xyz[i * 3 + 2] = z;
      for (var k = 0; k < 4; k++) { cF[i * 4 + k] = u[i * 32 + 24 + k]; cR[i * 4 + k] = r[i * 32 + 24 + k]; }
    }
    return {
      n: n, xyz: xyz,
      texPos: tex(TW, h, gl.RGBA, gl.RGBA32F, gl.FLOAT, pos),
      texRaw: tex(TW, h, gl.RGBA, gl.RGBA8, gl.UNSIGNED_BYTE, cR),
      texFix: tex(TW, h, gl.RGBA, gl.RGBA8, gl.UNSIGNED_BYTE, cF)
    };
  }
  function fetchBuf(name) { return fetch(BASE + name).then(function (r) { if (!r.ok) throw new Error(name + " " + r.status); return r.arrayBuffer(); }); }

  function lookAt() {
    var ce = Math.cos(cam.el), se = Math.sin(cam.el);
    var eye = [cam.tgt[0] + cam.dist * ce * Math.cos(cam.az), cam.tgt[1] + cam.dist * ce * Math.sin(cam.az), cam.tgt[2] + cam.dist * se];
    var f = norm(sub(cam.tgt, eye)), s = norm(cross(f, [0, 0, 1])), u = cross(s, f);
    var V = new Float32Array([s[0], u[0], -f[0], 0, s[1], u[1], -f[1], 0, s[2], u[2], -f[2], 0, -dot(s, eye), -dot(u, eye), dot(f, eye), 1]);
    return { V: V, eye: eye, f: f };
  }
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function norm(a) { var l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
  function proj(aspect) {
    var fy = 1 / Math.tan(55 * Math.PI / 360), n = 0.3, fa = 400;
    return new Float32Array([fy / aspect, 0, 0, 0, 0, fy, 0, 0, 0, 0, (fa + n) / (n - fa), -1, 0, 0, 2 * fa * n / (n - fa), 0]);
  }
  function mul(a, b) { var o = new Float32Array(16); for (var c = 0; c < 4; c++) for (var r = 0; r < 4; r++) { var s = 0; for (var k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; } return o; }

  function sortSplats(view) {
    if (!cur) return;
    var n = cur.n, xyz = cur.xyz, V = view.V, keys = new Uint16Array(n), cnt = new Uint32Array(65537);
    var zmin = 1e9, zmax = -1e9, z = new Float32Array(n);
    for (var i = 0; i < n; i++) {
      var d = -(V[2] * xyz[i * 3] + V[6] * xyz[i * 3 + 1] + V[10] * xyz[i * 3 + 2] + V[14]);          // distance in front of the camera
      z[i] = d; if (d < zmin) zmin = d; if (d > zmax) zmax = d;
    }
    var sc = 65535 / Math.max(zmax - zmin, 1e-6);
    for (i = 0; i < n; i++) { keys[i] = 65535 - Math.round((z[i] - zmin) * sc); cnt[keys[i] + 1]++; }   // far first
    for (i = 0; i < 65536; i++) cnt[i + 1] += cnt[i];
    if (!order || order.length !== n) order = new Uint32Array(n);
    for (i = 0; i < n; i++) order[cnt[keys[i]]++] = i;
    gl.bindBuffer(gl.ARRAY_BUFFER, idxBuf); gl.bufferData(gl.ARRAY_BUFFER, order, gl.DYNAMIC_DRAW);
    sortDirty = false;
  }

  function resize() {
    var r = canvas.getBoundingClientRect(), d = Math.min(window.devicePixelRatio || 1, 2);
    var w = Math.max(2, Math.round(r.width * d)), h = Math.max(2, Math.round(r.height * d));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; dirty = sortDirty = true; }
  }

  function draw() {
    requestAnimationFrame(draw);
    resize();
    if (!dirty) return;
    var view = lookAt(), aspect = canvas.width / canvas.height, Pm = proj(aspect);
    if (sortDirty) sortSplats(view);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0.62, 0.70, 0.80, 1); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    if (cur) {
      gl.useProgram(P1); gl.bindVertexArray(vao);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, cur.texPos); gl.uniform1i(gl.getUniformLocation(P1, "uPos"), 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, useFixed ? cur.texFix : cur.texRaw); gl.uniform1i(gl.getUniformLocation(P1, "uCol"), 1);
      gl.uniformMatrix4fv(gl.getUniformLocation(P1, "uView"), false, view.V); gl.uniformMatrix4fv(gl.getUniformLocation(P1, "uProj"), false, Pm);
      gl.uniform2f(gl.getUniformLocation(P1, "uVp"), canvas.width, canvas.height);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, cur.n);
    }
    if (ribbon && showRibbon) {
      gl.useProgram(P2); gl.bindVertexArray(lineVao);
      gl.uniformMatrix4fv(gl.getUniformLocation(P2, "uVP"), false, mul(Pm, view.V));
      gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf); gl.bufferData(gl.ARRAY_BUFFER, ribbon.strip, gl.DYNAMIC_DRAW);
      gl.uniform4f(gl.getUniformLocation(P2, "uC"), 0.10, 0.30, 0.62, 0.62);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, ribbon.strip.length / 3);
      gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf); gl.bufferData(gl.ARRAY_BUFFER, ribbon.line, gl.DYNAMIC_DRAW);
      gl.uniform4f(gl.getUniformLocation(P2, "uC"), 0.2, 0.55, 1.0, 1.0);
      gl.drawArrays(gl.LINE_STRIP, 0, ribbon.line.length / 3);
    }
    dirty = false;
  }

  function buildRibbon(r) {
    if (!r) return null;
    var strip = [], line = [], n = r.centre.length;
    for (var i = 0; i < n; i++) {
      strip.push(r.left[i][0], r.left[i][1], 0.05, r.right[i][0], r.right[i][1], 0.05);
      line.push(r.centre[i][0], r.centre[i][1], 0.08);
    }
    return { strip: new Float32Array(strip), line: new Float32Array(line) };
  }

  function show(i) {
    var k = manifest.exports[i];
    statusEl.textContent = "Loading keyframe " + (i + 1) + "...";
    var p = cache[i] ? Promise.resolve(cache[i]) : Promise.all([fetchBuf(k.raw), fetchBuf(k.fixed)]).then(function (b) { return (cache[i] = parseSplat(b[0], b[1])); });
    return p.then(function (d) {
      cur = d; ribbon = buildRibbon(k.ribbon);
      var yaw = k.pose[2];
      if (!show.init) { cam.az = yaw + Math.PI; show.init = true; }
      cam.tgt = [k.pose[0] + 8 * Math.cos(yaw), k.pose[1] + 8 * Math.sin(yaw), 0.6];
      dirty = sortDirty = true;
      statusEl.textContent = "Keyframe " + (i + 1) + " of " + manifest.exports.length + " at t = " + k.t_s.toFixed(1) + " s, " + k.n.toLocaleString() + " Gaussians. Drag to orbit, scroll or pinch to zoom, right-drag or two fingers to pan.";
      document.getElementById("r3d-time").textContent = "t = " + k.t_s.toFixed(1) + " s";
    }).catch(function (e) { statusEl.textContent = "Could not load the data: " + e.message; });
  }

  // ---- input
  var drag = null, pts = {};
  canvas.addEventListener("contextmenu", function (e) { e.preventDefault(); });
  canvas.addEventListener("pointerdown", function (e) { canvas.setPointerCapture(e.pointerId); pts[e.pointerId] = [e.clientX, e.clientY]; drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey, n: Object.keys(pts).length }; });
  canvas.addEventListener("pointerup", function (e) { delete pts[e.pointerId]; drag = null; });
  canvas.addEventListener("pointercancel", function (e) { delete pts[e.pointerId]; drag = null; });
  function pan(dx, dy) {
    var v = lookAt(), s = norm(cross(v.f, [0, 0, 1])), k = cam.dist * 0.0016;
    var fl = norm([v.f[0], v.f[1], 0]);
    for (var a = 0; a < 3; a++) cam.tgt[a] += (-dx * k) * s[a] + (dy * k) * fl[a];
  }
  canvas.addEventListener("pointermove", function (e) {
    var ids = Object.keys(pts);
    if (ids.length === 2 && pts[e.pointerId]) {                                  // two fingers: pinch to zoom, drag to pan
      var o = pts[e.pointerId], other = pts[ids.filter(function (k) { return +k !== e.pointerId; })[0]];
      var d0 = Math.hypot(o[0] - other[0], o[1] - other[1]), d1 = Math.hypot(e.clientX - other[0], e.clientY - other[1]);
      cam.dist = Math.min(80, Math.max(2, cam.dist * d0 / Math.max(d1, 1)));
      pan((e.clientX - o[0]) * 0.5, (e.clientY - o[1]) * 0.5);
      pts[e.pointerId] = [e.clientX, e.clientY]; dirty = sortDirty = true; return;
    }
    if (!drag || !pts[e.pointerId]) return;
    var dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY; pts[e.pointerId] = [e.clientX, e.clientY];
    if (drag.pan) pan(dx, dy);
    else { cam.az -= dx * 0.006; cam.el = Math.min(1.5, Math.max(-0.1, cam.el + dy * 0.005)); }
    dirty = sortDirty = true;
  });
  canvas.addEventListener("wheel", function (e) { e.preventDefault(); cam.dist = Math.min(80, Math.max(2, cam.dist * Math.exp(e.deltaY * 0.001))); dirty = sortDirty = true; }, { passive: false });

  // ---- UI
  var slider = document.getElementById("r3d-slider");
  slider.addEventListener("input", function () { show(+slider.value); });
  function setMode(fixed) {
    useFixed = fixed; dirty = true;
    document.getElementById("r3d-photo").setAttribute("aria-pressed", fixed);
    document.getElementById("r3d-raw").setAttribute("aria-pressed", !fixed);
  }
  document.getElementById("r3d-photo").addEventListener("click", function () { setMode(true); });
  document.getElementById("r3d-raw").addEventListener("click", function () { setMode(false); });
  var rb = document.getElementById("r3d-ribbon");
  rb.addEventListener("change", function () { showRibbon = rb.checked; dirty = true; });
  document.getElementById("r3d-reset").addEventListener("click", function () { show.init = false; show(+slider.value); cam.el = 0.42; cam.dist = 17; });

  fetch(BASE + "q1_poses.json").then(function (r) { if (!r.ok) throw new Error("q1_poses.json " + r.status); return r.json(); }).then(function (m) {
    manifest = m; slider.max = m.exports.length - 1; slider.value = 0;
    show(0); draw();
  }).catch(function (e) { statusEl.textContent = "Could not load the keyframe list: " + e.message; });
  window.addEventListener("resize", function () { dirty = true; });
})();
