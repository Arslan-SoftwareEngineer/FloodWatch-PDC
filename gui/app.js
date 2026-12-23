"use strict";
/* FloodWatch GUI. Plain JavaScript, no libraries, no internet needed. */
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const COLORS = {NONE: "#2ca02c", LOW: "#f2c500", MEDIUM: "#ff7f0e", HIGH: "#d62728", OUTSIDE: "#8895a3"};
const ORDER = {HIGH: 0, MEDIUM: 1, LOW: 2, NONE: 3, OUTSIDE: 4};
const S = {info: null, backend: "cpu", run: null, res: null, view: "depth", tool: "inspect", live: false, liveN: 0, places: [],
           probe: null, polling: null, logNext: 0, presetInfo: null, grey: [], gauges: [], playTimer: null, sel: [], labTimer: null,
           labMode: "time", lastLab: null, inputsTimer: null};

// ------------------------------------------------------------------ helpers
async function api(path, opts) {
  const r = await fetch(path, opts);
  let j = {};
  try { j = await r.json(); } catch (e) { /* not json */ }
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
const post = (path, body) => api(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body || {})});
const fmt = (x, d = 2) => x == null || isNaN(x) ? "n/a" : Number(x).toFixed(d);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
function lead(min) { return min == null ? "none" : min < 120 ? `${Math.round(min)} min` : `${(min / 60).toFixed(1)} h`; }
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.style.display = "block"; clearTimeout(toast.t); toast.t = setTimeout(() => t.style.display = "none", 4500); }
function download(name, blob) { const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000); }
function store(key, val) { try { if (val === undefined) return JSON.parse(localStorage.getItem(key) || "null"); localStorage.setItem(key, JSON.stringify(val)); } catch (e) { return null; } }
function snapTimes(meta, n) {   // same rule as the server
  const T = meta.hours * 60, s = meta.snap_minutes, t = [];
  for (let i = 0; i < n; i++) t.push(Math.min(i * s, T));
  if (n > 1 && Math.abs(Math.round(T / s) * s - T) > 1e-6 && n === Math.floor(T / s) + 2) t[n - 1] = T;
  return t;
}
const setup = m => m.backend === "gpu" ? `GPU, ${m.ranks} rank${m.ranks > 1 ? "s" : ""}` : m.backend === "saved" ? "saved run" : `CPU, ${m.ranks} rank${m.ranks > 1 ? "s" : ""} x ${m.threads} thread${m.threads > 1 ? "s" : ""}`;

// ------------------------------------------------------------------ start up
async function init() {
  S.info = await api("/api/info");
  const I = S.info, P = I.presets;
  const opts = P.map(p => `<option value="${p.name}">${p.name} (${p.nx} x ${p.ny})</option>`).join("");
  $("#preset").innerHTML = opts; $("#lab-preset").innerHTML = opts;
  const last = P[P.length - 1];
  if (last) $("#preset").value = last.name;
  const small = P[0]; if (small) $("#lab-preset").value = small.name;
  $("#b-cpu").textContent = `CPU: ${I.threads} threads` + (I.cores ? ` / ${I.cores} cores` : "");
  $("#b-gpu").textContent = I.gpu ? `GPU: ${I.gpu_name || "CUDA build ready"}` : "GPU: not built";
  $("#b-gpu").classList.toggle("off", !I.gpu);
  $("#b-mpi").textContent = I.mpirun ? "MPI: ready" : "MPI: mpirun not found";
  $("#b-mpi").classList.toggle("off", !I.mpirun);
  if (!I.gpu) $("#seg-backend [data-v=gpu]").disabled = true;
  if (!I.cpu) { $("#seg-backend [data-v=cpu]").disabled = true; if (I.gpu) setBackend("gpu"); }
  const tOpts = [1, 2, 4, 8, 16, 32, 64].filter(t => t <= (I.threads || 8));
  $("#threads").innerHTML = tOpts.map(t => `<option>${t}</option>`).join("");
  const pref = I.cores && tOpts.includes(I.cores) ? I.cores : tOpts[tOpts.length - 1];
  $("#threads").value = pref;
  $("#ranks").innerHTML = [1, 2, 4].map(r => `<option>${r}</option>`).join("");
  $("#saved").innerHTML = I.saved.length ? I.saved.map(s => `<option>${s}</option>`).join("") : "<option value=''>(none found)</option>";
  $("#loadsaved").disabled = !I.saved.length;
  onPreset(); drawDecomp(); buildLab();
  if (I.busy) { S.run = I.busy; S.live = true; watch(); }
  if (I.lab_busy) { showTab("lab"); labWatch(); }
}
function onPreset() {
  const p = S.info.presets.find(p => p.name === $("#preset").value);
  S.presetInfo = p;
  if (p) { $("#hours").max = Math.max(1, Math.round(p.hours)); $("#hours").value = Math.round(p.hours); }
  sliders();
  api("/api/places?preset=" + $("#preset").value).then(v => S.grey = v).catch(() => {});
}
function sliders() {
  $("#v-hours").textContent = $("#hours").value + " h";
  $("#v-rain").textContent = (+$("#rain").value).toFixed(1) + "x";
  $("#v-inflow").textContent = (+$("#inflow").value).toFixed(1) + "x";
  $$("#storms .chip").forEach(c => c.classList.toggle("on", Math.abs(+c.dataset.r - $("#rain").value) < .01 && Math.abs(+c.dataset.i - $("#inflow").value) < .01));
  clearTimeout(S.inputsTimer); S.inputsTimer = setTimeout(stormChart, 150);
}

// ------------------------------------------------------------------ small charts (SVG strings)
async function stormChart() {
  let d;
  try { d = await api(`/api/inputs?preset=${$("#preset").value}&rain=${$("#rain").value}&inflow=${$("#inflow").value}`); } catch (e) { return; }
  S.gauges = d.stations; if ($("#chk-gauge").checked && $("#map-body").style.display !== "none") renderDots();
  const H = +$("#hours").max || 6, hrs = +$("#hours").value, W = 300, Ht = 96, L = 6, R = 6, T = 8, B = 18;
  const X = h => L + h / H * (W - L - R);
  const rmax = Math.max(20, ...d.rain_mean) * 1.1, qmax = Math.max(100, ...d.hydro.map(p => p[1])) * 1.1;
  const yr = v => T + (1 - v / rmax) * (Ht - T - B), yq = v => T + (1 - v / qmax) * (Ht - T - B);
  const stepH = d.rain_interval_min / 60;
  let s = `<rect x="${X(hrs)}" y="${T}" width="${Math.max(0, W - R - X(hrs))}" height="${Ht - T - B}" fill="#e8edf3"/>`;
  d.rain_mean.forEach((v, k) => { if (k * stepH < H) s += `<rect x="${X(k * stepH) + 1}" y="${yr(v)}" width="${Math.max(1, X(stepH) - X(0) - 2)}" height="${Ht - B - yr(v)}" fill="#6baed6"/>`; });
  const hy = d.hydro.filter(p => p[0] <= H);
  if (d.hydro.length) {
    const nxt = d.hydro.find(p => p[0] > H), prv = hy[hy.length - 1];
    if (nxt && prv) hy.push([H, prv[1] + (nxt[1] - prv[1]) * (H - prv[0]) / (nxt[0] - prv[0])]);
    s += `<polyline fill="none" stroke="#e6781e" stroke-width="2" points="${hy.map(p => `${X(p[0])},${yq(p[1])}`).join(" ")}"/>`;
  }
  s += `<line x1="${L}" x2="${W - R}" y1="${Ht - B}" y2="${Ht - B}" stroke="#9aa5b1"/>`;
  for (let h = 0; h <= H; h += H > 6 ? 2 : 1) s += `<text x="${X(h)}" y="${Ht - 5}" font-size="9" text-anchor="middle" fill="#5b6978">${h} h</text>`;
  s += `<text x="${L + 2}" y="${T + 8}" font-size="9" fill="#2171b5">${Math.round(Math.max(...d.rain_mean))} mm/h peak</text>`;
  s += `<text x="${W - R - 2}" y="${T + 8}" font-size="9" text-anchor="end" fill="#c55a0a">${Math.round(Math.max(0, ...d.hydro.map(p => p[1])))} m³/s peak</text>`;
  $("#stormsvg").innerHTML = s;
}

function areaChart(el, o) {
  const W = 300, H = 150, L = 34, R = 8, T = 12, B = 24;
  const tmax = o.t[o.t.length - 1] || 1, ymax = Math.max(0.5, ...o.h) * 1.15;
  const X = v => L + v / tmax * (W - L - R), Y = v => T + (1 - v / ymax) * (H - T - B);
  let s = "";
  const step = ymax > 3 ? 1 : ymax > 1.2 ? 0.5 : 0.25;
  for (let v = 0; v <= ymax; v += step) s += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="#e1e8f0"/><text x="${L - 4}" y="${Y(v) + 3}" font-size="9" text-anchor="end" fill="#5b6978">${v.toFixed(step < 1 ? 2 : 0).replace(/\.00$/, "")}</text>`;
  const hs = tmax / 60 > 8 ? 2 : 1;
  for (let h = 0; h <= tmax / 60 + 1e-6; h += hs) s += `<text x="${X(h * 60)}" y="${H - 8}" font-size="9" text-anchor="middle" fill="#5b6978">${h} h</text>`;
  s += `<line x1="${L}" x2="${W - R}" y1="${Y(0.1)}" y2="${Y(0.1)}" stroke="#d62728" stroke-dasharray="3 3" opacity=".6"/>`;
  s += `<text x="${W - R}" y="${Y(0.1) - 2}" font-size="8" text-anchor="end" fill="#d62728">10 cm</text>`;
  if (o.t.length > 1) {
    const pts = o.t.map((t, i) => `${X(t)},${Y(o.h[i])}`);
    s += `<polygon points="${X(0)},${Y(0)} ${pts.join(" ")} ${X(tmax)},${Y(0)}" fill="#6baed6" opacity=".45"/><polyline points="${pts.join(" ")}" fill="none" stroke="#1d6fb5" stroke-width="2"/>`;
  }
  if (o.arrival != null) s += `<line x1="${X(o.arrival)}" x2="${X(o.arrival)}" y1="${T}" y2="${H - B}" stroke="#e6781e" stroke-dasharray="4 3"/><text x="${X(o.arrival) + 3}" y="${T + 8}" font-size="9" fill="#c55a0a">arrives ${lead(o.arrival)}</text>`;
  if (o.mark != null) s += `<line x1="${X(o.mark)}" x2="${X(o.mark)}" y1="${T}" y2="${H - B}" stroke="#111" opacity=".7"/>`;
  s += `<text x="9" y="${T + 40}" font-size="9" fill="#5b6978" transform="rotate(-90 9 ${T + 40})">depth (m)</text>`;
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${s}</svg>`;
}

function timelineChart(el, villages, hours) {
  const at = villages.filter(v => v.risk !== "NONE" && v.arrival != null).sort((a, b) => a.arrival - b.arrival);
  if (!at.length) { el.innerHTML = `<div class="banner ok">No village is reached by the flood in this forecast.</div>`; return; }
  const W = 760, rh = 24, L = 120, R = 70, T = 24, H = T + at.length * rh + 26, tmax = hours * 60;
  const X = v => L + v / tmax * (W - L - R);
  let s = "";
  for (let h = 0; h <= hours; h++) s += `<line x1="${X(h * 60)}" x2="${X(h * 60)}" y1="${T - 6}" y2="${H - 22}" stroke="#e1e8f0"/><text x="${X(h * 60)}" y="${H - 8}" font-size="11" text-anchor="middle" fill="#5b6978">${h} h</text>`;
  at.forEach((v, i) => {
    const y = T + i * rh + rh / 2;
    s += `<text x="${L - 8}" y="${y + 4}" font-size="12" text-anchor="end" fill="#14202c">${esc(v.name)}</text>`;
    s += `<rect x="${X(0)}" y="${y - 6}" width="${X(v.arrival) - X(0)}" height="12" rx="3" fill="#dfe9f3"/>`;
    s += `<circle cx="${X(v.arrival)}" cy="${y}" r="7" fill="${COLORS[v.risk]}" stroke="#111" stroke-width="1"/>`;
    s += `<text x="${X(v.arrival) + 12}" y="${y + 4}" font-size="11" fill="#5b6978">${lead(v.arrival)} &middot; ${fmt(v.depth)} m</text>`;
  });
  s += `<text x="${L}" y="12" font-size="11" fill="#5b6978">Grey bar = time to prepare before the water reaches 10 cm. Dot colour = risk.</text>`;
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${s}</svg>`;
}

// ------------------------------------------------------------------ controls
function setBackend(b) {
  S.backend = b;
  $$("#seg-backend button").forEach(x => x.classList.toggle("on", x.dataset.v === b));
  $("#threads").disabled = b === "gpu";
  drawDecomp();
}
function drawDecomp() {
  const R = +$("#ranks").value, T = +$("#threads").value, pal = ["#5b92c4", "#7fb77e", "#e0a458", "#b58acb"];
  let s = "", h = 70 / R;
  for (let r = 0; r < R; r++) {
    s += `<rect x="10" y="${10 + r * h}" width="170" height="${h - 2}" rx="3" fill="${pal[r % 4]}" opacity=".85"/>`;
    s += `<text x="95" y="${10 + r * h + h / 2 + 4}" font-size="11" text-anchor="middle" fill="#fff">rank ${r}</text>`;
  }
  const unit = S.backend === "gpu" ? "1 GPU thread per cell" : `${T} thread${T > 1 ? "s" : ""} per rank`;
  s += `<text x="188" y="30" font-size="10.5" fill="#14202c">${R} strip${R > 1 ? "s" : ""} of rows</text>`;
  s += `<text x="188" y="46" font-size="10.5" fill="#5b6978">${unit}</text>`;
  if (R > 1) s += `<text x="188" y="62" font-size="10.5" fill="#5b6978">edge rows swap</text>`;
  $("#decomp").innerHTML = s;
  let note = "";
  if (S.backend === "gpu" && R > 1) note = "Ranks share one GPU, so expect this to be slower than a single rank.";
  else if (S.backend === "cpu" && R * T > (S.info.threads || 1)) note = `${R} x ${T} = ${R * T} threads is more than this CPU has (${S.info.threads}). It will run, but much slower.`;
  $("#decomp-note").textContent = note;
}

// ------------------------------------------------------------------ running a forecast
async function run() {
  $("#status").className = "status";
  try {
    const r = await post("/api/run", {preset: $("#preset").value, backend: S.backend, ranks: +$("#ranks").value,
      threads: S.backend === "gpu" ? 1 : +$("#threads").value, hours: +$("#hours").value, rain_scale: +$("#rain").value, inflow_scale: +$("#inflow").value});
    S.run = r.id; S.logNext = 0; S.runLog = ""; S.cmd = ""; S.live = true; S.liveN = 0; S.res = null; S.probe = null;
    watch();
  } catch (e) { $("#status").textContent = e.message; $("#status").className = "status err"; toast(e.message); }
}
function watch() {
  $("#run").disabled = true; $("#cancel").style.display = "block"; $("#prog").style.display = "block"; $("#b-live").style.display = "";
  enterLive();
  clearInterval(S.polling); S.polling = setInterval(poll, 500); poll();
}
function enterLive() {
  $("#map-empty").style.display = "none"; $("#map-body").style.display = "block"; $("#map-body").classList.add("islive");
  const p = S.presetInfo || S.info.presets[0];
  $("#mapwrap").style.aspectRatio = `${p.nx} / ${p.ny}`;
  $("#mapimg").removeAttribute("src");                    // filled in as soon as the first snapshot exists
  $("#livebadge").style.display = "block"; $("#livebadge").textContent = "LIVE  starting...";
  $("#legend").innerHTML = ""; renderDots(); showTab("map");
}
async function poll() {
  let j;
  try { j = await api(`/api/job?id=${S.run}&since=${S.logNext}`); } catch (e) { return; }
  S.logNext = j.next;
  if (j.log.length) S.runLog = (S.runLog || "") + j.log.join("\n") + "\n";
  S.cmd = j.cmd; S.liveMeta = j.meta;
  $("#prog i").style.width = (j.progress * 100) + "%";
  if (j.state === "running") {
    $("#status").textContent = `Running... ${j.elapsed.toFixed(0)} s`;
    if (j.snaps > S.liveN) {
      S.liveN = j.snaps;
      const t = (j.snaps - 1) * j.meta.snap_minutes;
      $("#mapimg").src = `/img/${S.run}/snap${j.snaps - 1}.png`;
      $("#livebadge").textContent = `LIVE  ${(t / 60).toFixed(1)} h of ${j.meta.hours} h`;
    }
    return;
  }
  clearInterval(S.polling); S.live = false;
  $("#run").disabled = false; $("#cancel").style.display = "none"; $("#b-live").style.display = "none";
  setTimeout(() => $("#prog").style.display = "none", 600);
  $("#map-body").classList.remove("islive"); $("#livebadge").style.display = "none";
  if (j.state === "done") { await openResult(S.run, true); }
  else {
    $("#status").textContent = j.state === "cancelled" ? "Run cancelled." : "The run failed. The solver output is on the This run tab.";
    $("#status").className = "status err";
    $("#run-empty").style.display = "none"; $("#run-body").style.display = "block";
    $("#log").textContent = S.runLog || ""; $("#cmdline").textContent = S.cmd || ""; $("#runcards").innerHTML = ""; $("#splitbox").innerHTML = "";
    if (j.state === "failed") showTab("run");
    else { $("#map-body").style.display = "none"; $("#map-empty").style.display = "block"; }
  }
}

// ------------------------------------------------------------------ results
async function openResult(id, fresh) {
  S.run = id;
  try { S.res = await api(`/api/result?id=${id}`); } catch (e) { toast(e.message); return; }
  if (!fresh) $("#status").textContent = "";
  else $("#status").textContent = "Finished.";
  S.probe = null; $("#probe").style.display = "none";
  $("#probe-chart").innerHTML = `<div class="mini">Click anywhere on the map to see how deep the water gets there over time.</div>`; $("#probe-info").textContent = "";
  $("#map-empty").style.display = "none"; $("#map-body").style.display = "block"; $("#map-body").classList.remove("islive");
  $("#livebadge").style.display = "none";
  $("#vill-empty").style.display = "none"; $("#vill-body").style.display = "block";
  S.placesKey = "fw_places_" + S.res.meta.preset;
  S.places = (store(S.placesKey) || []).map(p => ({...p}));
  buildCards(); renderDots(); buildTable(); buildRun();
  timelineChart($("#timeline"), S.res.villages, S.res.meta.hours);
  const n = S.res.snapshots; $("#snap").max = Math.max(0, n - 1); $("#snap").value = n - 1;
  setView("depth"); showTab("map"); scorePlaces();
}
function buildCards() {
  const r = S.res, c = r.counts;
  const items = [["Highest water", fmt(r.max_depth), "m"], ["Flooded area", fmt(r.flooded_km2, 1), "km²"],
    ["High risk", c.HIGH, "villages"], ["Medium risk", c.MEDIUM, "villages"], ["Low risk", c.LOW, "villages"], ["No risk", c.NONE, "villages"]];
  $("#cards").innerHTML = items.map(([k, v, u]) => `<div class="card"><div class="k">${k}</div><div class="v">${v} <span class="u">${u}</span></div></div>`).join("");
  const vs = r.villages.filter(v => v.risk === "HIGH" || v.risk === "MEDIUM").sort((a, b) => (a.arrival ?? 1e9) - (b.arrival ?? 1e9));
  const b = $("#banner"); b.style.display = "block";
  if (vs.length) {
    const f = vs[0], nz = r.villages.filter(v => v.risk !== "NONE").length;
    b.className = "banner" + (c.HIGH ? "" : " mid");
    b.innerHTML = `<b>First warning:</b> ${esc(f.name)} (${f.risk}, ${fmt(f.depth)} m deep) gets water after <b>${lead(f.arrival)}</b>. ${nz} of ${r.villages.length} villages are flooded to at least 10 cm.`;
  } else if (c.LOW) { b.className = "banner ok"; b.innerHTML = `No village reaches MEDIUM risk. ${c.LOW} ${c.LOW > 1 ? "have" : "has"} shallow water (LOW).`; }
  else { b.className = "banner ok"; b.innerHTML = "No village is flooded to 10 cm in this forecast."; }
}

// ------------------------------------------------------------------ map
function mapDims() {
  const r = S.res, p = S.presetInfo;
  if (r) return {nx: r.nx, ny: r.ny, dx: r.dx};
  const q = S.live && S.liveMeta ? S.info.presets.find(x => x.name === S.liveMeta.preset) : p;
  return {nx: q.nx, ny: q.ny, dx: q.dx};
}
function renderDots() {
  $$(".dot,.gauge").forEach(d => d.remove());
  const wrap = $("#mapwrap"), tip = $("#tip"), D = mapDims(), W = D.nx * D.dx, H = D.ny * D.dx;
  const tipAt = (html, x, y) => { tip.innerHTML = html; tip.style.display = "block"; tip.style.left = Math.min(x / W * wrap.clientWidth + 14, wrap.clientWidth - 200) + "px"; tip.style.top = Math.max(y / H * wrap.clientHeight - 20, 4) + "px"; };
  const mk = (v, cls, color) => {
    const d = document.createElement("div"); d.className = "dot " + cls;
    d.style.left = (v.x / W * 100) + "%"; d.style.top = (v.y / H * 100) + "%"; d.style.background = color;
    d.onmouseenter = () => tipAt(`<b>${esc(v.name)}</b>` + (v.risk ? ` &middot; ${v.risk}<br>max depth ${fmt(v.depth)} m<br>` + (v.arrival == null ? "water never reaches 10 cm" : `water arrives after ${lead(v.arrival)}`) : ""), v.x, v.y);
    d.onmouseleave = () => tip.style.display = "none";
    d.onclick = e => e.stopPropagation();
    wrap.appendChild(d);
  };
  if ($("#chk-vill").checked) {
    if (S.res) S.res.villages.forEach(v => mk(v, "", COLORS[v.risk]));
    else S.grey.forEach(v => mk(v, "grey", "#9aa5b1"));
    S.places.forEach(p => mk(p, "place", p.risk ? COLORS[p.risk] : "#fff"));
  }
  if ($("#chk-gauge").checked) S.gauges.forEach(g => {
    const e = document.createElement("div"); e.className = "gauge"; e.textContent = "\u25B2"; e.title = g.name;
    e.style.left = (g.x / W * 100) + "%"; e.style.top = (g.y / H * 100) + "%"; wrap.appendChild(e);
  });
}
function setView(v) {
  S.view = v;
  $$("#seg-view button").forEach(b => b.classList.toggle("on", b.dataset.v === v));
  $("#snapctl").style.display = v === "snap" ? "flex" : "none";
  const m = S.res.meta, hrs = m.hours, depthRamp = `<span class="ramp" style="background:linear-gradient(90deg,#c6dbef,#6baed6,#2171b5,#08306b)"></span><span>0.05 m to 3 m or more</span>`;
  let src, leg;
  if (v === "depth") { src = "depth"; leg = `<span>Deepest water during the storm</span>${depthRamp}`; }
  else if (v === "arrival") { src = "arrival"; leg = `<span>Time until 10 cm</span><span>0 min</span><span class="ramp" style="background:linear-gradient(90deg,#fde725,#5ec962,#21918c,#3b528b,#440154)"></span><span>${Math.round(hrs * 60)} min</span>`; }
  else {
    const i = +$("#snap").value, n = S.res.snapshots, t = snapTimes(m, n)[i];
    src = "snap" + i; S.snapT = t;
    $("#snaplab").textContent = `${(t / 60).toFixed(2)} h (${Math.round(t)} min)`;
    leg = `<span>Water depth at this moment</span>${depthRamp}`;
  }
  $("#mapimg").src = `/img/${S.run}/${src}.png`;
  $("#legend").innerHTML = leg + ["NONE", "LOW", "MEDIUM", "HIGH"].map(k => `<span><i class="sw" style="background:${COLORS[k]}"></i>${k}</span>`).join("");
  if (S.probe) drawProbe();
}
function togglePlay() {
  const b = $("#play");
  if (S.playTimer) { clearInterval(S.playTimer); S.playTimer = null; b.innerHTML = "&#9654;"; return; }
  const n = S.res.snapshots; if (+$("#snap").value >= n - 1) $("#snap").value = 0;
  b.innerHTML = "&#10074;&#10074;";
  S.playTimer = setInterval(() => {
    const s = $("#snap"); s.value = +s.value + 1; setView("snap");
    if (+s.value >= n - 1) { clearInterval(S.playTimer); S.playTimer = null; b.innerHTML = "&#9654;"; }
  }, 350);
}

// click on the map: inspect a spot, or add a village
function mapClick(e) {
  if (!S.res) return;
  const r = $("#mapwrap").getBoundingClientRect(), D = mapDims();
  const x = (e.clientX - r.left) / r.width * D.nx * D.dx, y = (e.clientY - r.top) / r.height * D.ny * D.dx;
  if (S.tool === "add") {
    const n = S.places.length ? Math.max(...S.places.map(p => +p.name.replace(/\D/g, "") || 0)) + 1 : 1;
    S.places.push({name: `My village ${n}`, x, y}); scorePlaces();
  } else doProbe(x, y);
}
async function doProbe(x, y) {
  try { S.probe = await api(`/api/probe?id=${S.run}&x=${x}&y=${y}`); } catch (e) { toast(e.message); return; }
  drawProbe();
}
function drawProbe() {
  const p = S.probe, D = mapDims(), mk = $("#probe");
  mk.style.display = "block"; mk.style.left = (p.x / (D.nx * D.dx) * 100) + "%"; mk.style.top = (p.y / (D.ny * D.dx) * 100) + "%";
  areaChart($("#probe-chart"), {t: p.t, h: p.h, arrival: p.arrival, mark: S.view === "snap" ? S.snapT : null});
  $("#probe-info").innerHTML = `Spot at x ${fmt(p.x / 1000, 2)} km, y ${fmt(p.y / 1000, 2)} km. Ground is ${fmt(p.ground, 1)} m above the lowest point of the map.<br>` +
    `Deepest water: <b>${fmt(p.hmax)} m</b>. ` + (p.arrival == null ? "Never reaches 10 cm." : `Reaches 10 cm after <b>${lead(p.arrival)}</b>.`);
}
async function scorePlaces() {
  store(S.placesKey, S.places.map(({name, x, y}) => ({name, x, y})));
  if (S.places.length && S.res) {
    try { const r = await post("/api/score", {id: S.run, points: S.places.map(({name, x, y}) => ({name, x, y}))}); S.places = r; } catch (e) { toast(e.message); }
  }
  renderPlaces(); renderDots();
}
function renderPlaces() {
  $("#plist tbody").innerHTML = S.places.map((p, i) => `<tr><td>${esc(p.name)}</td><td><span class="pill ${p.risk || "NONE"}">${p.risk || "..."}</span></td>` +
    `<td class="num">${p.depth == null ? "" : fmt(p.depth) + " m"}</td><td class="num">${p.arrival == null ? (p.depth == null ? "" : "dry") : lead(p.arrival)}</td><td class="x" data-i="${i}" title="Remove">&#10005;</td></tr>`).join("");
  $$("#plist .x").forEach(x => x.onclick = () => { S.places.splice(+x.dataset.i, 1); scorePlaces(); });
  $("#places-hint").style.display = S.places.length ? "none" : "block";
}

// exports
function exportCsv() {
  const rows = [["name", "kind", "x_m", "y_m", "max_depth_m", "warning_min", "risk"]];
  S.res.villages.forEach(v => rows.push([v.name, "scenario", v.x, v.y, v.depth, v.arrival ?? "NA", v.risk]));
  S.places.forEach(v => rows.push([v.name, "mine", Math.round(v.x), Math.round(v.y), v.depth == null ? "NA" : v.depth, v.arrival ?? "NA", v.risk || "NA"]));
  download(`floodwatch_villages_${S.run}.csv`, new Blob([rows.map(r => r.join(",")).join("\n") + "\n"], {type: "text/csv"}));
}
async function exportPng() {
  const D = mapDims(), img = new Image();
  img.src = $("#mapimg").src; await img.decode();
  const k = Math.max(1, Math.ceil(900 / D.nx)), w = D.nx * k, h = D.ny * k, top = 44, bot = 34;
  const c = document.createElement("canvas"); c.width = w; c.height = h + top + bot;
  const g = c.getContext("2d");
  g.fillStyle = "#fff"; g.fillRect(0, 0, c.width, c.height);
  g.drawImage(img, 0, top, w, h);
  const m = S.res.meta, what = S.view === "depth" ? "Maximum flood depth" : S.view === "arrival" ? "Flood arrival time" : `Water depth at ${(S.snapT / 60).toFixed(2)} h`;
  g.fillStyle = "#14202c"; g.font = "bold 18px system-ui"; g.fillText(`FloodWatch: ${what}`, 12, 26);
  g.font = "12px system-ui"; g.fillStyle = "#5b6978";
  g.fillText(`${m.preset}, ${m.hours} h storm, rain ${m.rain_scale}x, inflow ${m.inflow_scale}x, ${setup(m)}`, 12, 40);
  const dot = (v, sq) => {
    const x = v.x / (D.nx * D.dx) * w, y = top + v.y / (D.ny * D.dx) * h;
    g.fillStyle = COLORS[v.risk] || "#fff"; g.strokeStyle = "#111"; g.lineWidth = 1.5;
    if (sq) { g.save(); g.translate(x, y); g.rotate(Math.PI / 4); g.fillRect(-6, -6, 12, 12); g.strokeRect(-6, -6, 12, 12); g.restore(); }
    else { g.beginPath(); g.arc(x, y, 7, 0, 7); g.fill(); g.stroke(); }
  };
  S.res.villages.forEach(v => dot(v, false)); S.places.forEach(v => dot(v, true));
  let x = 12; g.font = "13px system-ui";
  ["NONE", "LOW", "MEDIUM", "HIGH"].forEach(k2 => { g.fillStyle = COLORS[k2]; g.beginPath(); g.arc(x + 6, top + h + 18, 6, 0, 7); g.fill(); g.strokeStyle = "#111"; g.stroke(); g.fillStyle = "#14202c"; g.fillText(k2, x + 18, top + h + 23); x += 90; });
  c.toBlob(b => download(`floodwatch_${S.view}_${S.run}.png`, b));
}

// ------------------------------------------------------------------ villages tab, run tab
function buildTable() {
  let rows = S.res.villages.slice().sort((a, b) => ORDER[a.risk] - ORDER[b.risk] || b.depth - a.depth);
  const draw = () => $("#vtable tbody").innerHTML = rows.map(v => `<tr><td>${esc(v.name)}</td><td><span class="pill ${v.risk}">${v.risk}</span></td><td class="num">${fmt(v.depth)}</td><td class="num">${v.arrival == null ? "&ndash;" : fmt(v.arrival, 0)}</td></tr>`).join("");
  draw();
  $$("#vtable th").forEach(th => th.onclick = () => {
    const k = th.dataset.k;
    rows.sort((a, b) => k === "name" ? a.name.localeCompare(b.name) : k === "risk" ? ORDER[a.risk] - ORDER[b.risk] : ((a[k] ?? 1e9) - (b[k] ?? 1e9)) * (k === "depth" ? -1 : 1));
    draw();
  });
}
function buildRun() {
  const r = S.res, m = r.meta, s = r.summary;
  $("#run-empty").style.display = "none"; $("#run-body").style.display = "block";
  $("#log").textContent = r.log || (S.run === r.id && S.runLog) || "";
  $("#cmdline").textContent = m.cmd || (S.cmd && S.run === r.id ? S.cmd : "(command not recorded for this run)");
  if (!s) {
    $("#runcards").innerHTML = `<div class="card"><div class="k">Run</div><div class="v" style="font-size:16px">${esc(m.preset)}</div><div class="u">opened from a saved folder, no timings stored</div></div>`;
    $("#splitbox").innerHTML = ""; return;
  }
  const cells = [["Backend", s.backend, ""], ["Ranks x threads", `${s.ranks} x ${s.threads}`, ""], ["Wall time", fmt(s.wall_s, 2), "s"],
    ["Speed", fmt(s.mcells_per_s, 0), "Mcells/s"], ["Time steps", (+s.steps).toLocaleString(), ""], ["Grid", `${s.nx} x ${s.ny}`, ""]];
  $("#runcards").innerHTML = cells.map(([k, v, u]) => `<div class="card"><div class="k">${k}</div><div class="v" style="font-size:${String(v).length > 10 ? 15 : 22}px">${v} <span class="u">${u}</span></div></div>`).join("");
  const parts = [["t_step", "Updating the cells", "#2171b5", "the main stencil: every cell recomputes depth and flow"],
    ["t_dt", "Finding the time step", "#e0a458", "fastest wave per rank, then one MPI_Allreduce"],
    ["t_halo", "Edge swaps and boundaries", "#7fb77e", "halo rows between ranks and the open edges"],
    ["t_io", "Rain and file output", "#b58acb", "rain interpolation, snapshots, village scan"]];
  const tot = parts.reduce((a, p) => a + (+s[p[0]] || 0), 0) || 1;
  $("#splitbox").innerHTML = `<label>Where the time went</label><div class="split">` +
    parts.map(p => `<div style="width:${(+s[p[0]] || 0) / tot * 100}%;background:${p[2]}" title="${p[1]}"></div>`).join("") + `</div><div class="splitleg">` +
    parts.map(p => `<div><i class="sq" style="background:${p[2]}"></i>${p[1]}: <b>${fmt(+s[p[0]], 2)} s</b><br><span class="note">${p[3]}</span></div>`).join("") + `</div>` +
    (r.forecast_line ? `<p class="note">Forecast check: ${esc(r.forecast_line)}</p>` : "");
}

// ------------------------------------------------------------------ Speed Lab
function labSetups() {
  const I = S.info, T = I.threads || 2, C = I.cores || Math.max(1, T / 2), L = [];
  L.push({id: "serial", label: "Serial (1 thread)", backend: "cpu", ranks: 1, threads: 1, on: true, serial: true});
  [2, 4, 8, 16, 32].filter(t => t <= T).forEach(t => L.push({id: "omp" + t, label: `OpenMP, ${t} threads`, backend: "cpu", ranks: 1, threads: t, on: t === 4 || t === C}));
  [2, 4].filter(r => r <= T).forEach(r => L.push({id: "mpi" + r, label: `MPI, ${r} ranks`, backend: "cpu", ranks: r, threads: 1, on: r === 4 || (r === 2 && T < 4), need: "mpi"}));
  if (T >= 4) { const t = Math.max(1, Math.floor(C / 2)); L.push({id: "hyb", label: `MPI 2 ranks x OpenMP ${t}`, backend: "cpu", ranks: 2, threads: t, on: true, need: "mpi"}); }
  L.push({id: "gpu1", label: "GPU, 1 rank", backend: "gpu", ranks: 1, threads: 1, on: true, need: "gpu"});
  L.push({id: "gpu2", label: "GPU, 2 ranks", backend: "gpu", ranks: 2, threads: 1, on: false, need: "gpu"});
  return L;
}
function buildLab() {
  const I = S.info;
  S.labList = labSetups();
  $("#lab-checks").innerHTML = S.labList.map(s => {
    const off = (s.need === "gpu" && !I.gpu) || (s.need === "mpi" && !I.mpirun) || (s.backend === "cpu" && !I.cpu);
    return `<label class="${off ? "dis" : ""}"><input type="checkbox" data-id="${s.id}" ${s.on && !off ? "checked" : ""} ${off ? "disabled" : ""}> ${s.label}${off ? " (not available)" : ""}</label>`;
  }).join("");
  labHint();
}
function labHint() {
  const p = S.info.presets.find(x => x.name === $("#lab-preset").value); if (!p) return;
  const est = p.nx * p.ny * 1430 * (+$("#lab-hours").value) / 19e6;
  $("#lab-hint").textContent = `Rough guess for the serial run on this grid: ${est < 90 ? Math.round(est) + " s" : (est / 60).toFixed(1) + " min"}. The others are faster. Pick the smaller grid for a quick demo.`;
}
async function labStart() {
  const cfgs = $$("#lab-checks input:checked").map(c => S.labList.find(s => s.id === c.dataset.id));
  if (!cfgs.length) { toast("Tick at least one setup."); return; }
  try {
    await post("/api/lab/start", {preset: $("#lab-preset").value, hours: +$("#lab-hours").value, repeats: +$("#lab-rep").value,
      configs: cfgs.map(c => ({label: c.label, backend: c.backend, ranks: c.ranks, threads: c.threads}))});
    S.labCfgs = cfgs; labWatch();
  } catch (e) { toast(e.message); }
}
function labWatch() {
  $("#lab-run").disabled = true; $("#lab-cancel").style.display = ""; $("#b-live").style.display = "";
  clearInterval(S.labTimer); S.labTimer = setInterval(labPoll, 700); labPoll();
}
async function labPoll() {
  let st; try { st = await api("/api/lab/status"); } catch (e) { return; }
  S.lastLab = st; renderLab(st);
  $("#lab-status").textContent = st.state === "running" ? `Running: ${st.current || "..."}` : st.state === "cancelled" ? "Stopped." : "Finished.";
  if (st.state !== "running") { clearInterval(S.labTimer); $("#lab-run").disabled = false; $("#lab-cancel").style.display = "none"; $("#b-live").style.display = "none"; }
}
function labRows(st) {
  const med = a => { const b = a.slice().sort((x, y) => x - y); return b.length ? (b.length % 2 ? b[(b.length - 1) / 2] : (b[b.length / 2 - 1] + b[b.length / 2]) / 2) : null; };
  const rows = st.items.map(it => ({...it, wall: med(it.walls), mc: med(it.mcells)}));
  const ser = rows.find(r => r.backend === "cpu" && r.ranks === 1 && r.threads === 1 && r.wall);
  rows.forEach(r => { r.speed = ser && r.wall ? ser.wall / r.wall : null; r.eff = r.speed && r.backend === "cpu" ? r.speed / (r.ranks * r.threads) : null; });
  return rows;
}
function renderLab(st) {
  const rows = labRows(st), done = rows.filter(r => r.wall);
  if (!rows.length) return;
  const useSp = S.labMode === "speed" && done.some(r => r.speed);
  const val = r => useSp ? r.speed : r.wall;
  const vs = done.map(val).filter(v => v > 0);
  const lo = Math.log10(Math.min(...vs, useSp ? 1 : Infinity)) - 0.2, hi = Math.log10(Math.max(...vs)) + 0.05;
  const width = v => 6 + 94 * (Math.log10(v) - lo) / ((hi - lo) || 1);
  const bars = rows.map(r => {
    const v = val(r);
    const w = r.wall && v ? Math.max(3, Math.min(100, width(v))) : (r.status === "running" ? 30 : 0);
    const lab = r.wall ? (useSp ? `${fmt(r.speed, 1)}x` : `${fmt(r.wall, r.wall < 1 ? 3 : 2)} s`) + (useSp ? "" : (r.speed ? ` &middot; ${fmt(r.speed, 1)}x` : "")) : r.status === "running" ? "running..." : r.status === "failed" ? "failed" : "waiting";
    return `<div class="b"><span>${esc(r.label)}</span><div class="track"><div class="fill ${r.backend === "gpu" ? "gpu" : ""} ${r.status === "running" && !r.wall ? "run" : ""}" style="width:${w}%"></div></div><span class="lab">${lab}</span></div>`;
  }).join("");
  const tbl = `<table style="margin-top:14px"><thead><tr><th>Setup</th><th class="num">Runs</th><th class="num">Median wall (s)</th><th class="num">Speed-up</th><th class="num">Efficiency</th><th class="num">Mcells/s</th></tr></thead><tbody>` +
    rows.map(r => `<tr><td>${esc(r.label)}${r.error ? `<br><span class="note" style="color:#d62728">${esc(r.error)}</span>` : ""}</td><td class="num">${r.walls.length}</td><td class="num">${fmt(r.wall, 3)}</td><td class="num">${r.speed ? fmt(r.speed, 1) + "x" : "n/a"}</td><td class="num">${r.eff ? Math.round(r.eff * 100) + " %" : "n/a"}</td><td class="num">${r.mc ? fmt(r.mc, 0) : "n/a"}</td></tr>`).join("") + `</tbody></table>`;
  $("#lab-out").innerHTML = `<div class="viewbar"><div class="seg" id="seg-lab" style="width:auto"><button data-v="time" class="${useSp ? "" : "on"}">Wall time</button><button data-v="speed" class="${useSp ? "on" : ""}">Speed-up</button></div>` +
    `<span class="note">${esc(st.meta.preset)}, ${st.meta.hours} simulated hour${st.meta.hours > 1 ? "s" : ""}, ${st.meta.repeats} run${st.meta.repeats > 1 ? "s" : ""} each. Log scale, so the GPU and the serial run fit on one chart.</span>` +
    `<span style="flex:1"></span>${st.state !== "running" && done.length ? `<button class="btn ghost small" id="lab-csv">Download CSV</button>` : ""}</div><div class="bars">${bars}</div>${tbl}` +
    (done.some(r => r.eff && r.eff < 0.7) ? `<p class="note">Efficiency is speed-up divided by the number of CPU threads used. It drops when threads share cores or when communication costs more than the extra threads save.</p>` : "");
  $$("#seg-lab button").forEach(b => b.onclick = () => { S.labMode = b.dataset.v; renderLab(S.lastLab); });
  const c = $("#lab-csv"); if (c) c.onclick = () => download("floodwatch_speed_lab.csv", new Blob([["setup,ranks,threads,backend,runs,median_wall_s,speedup,efficiency,mcells_per_s"].concat(rows.map(r => [r.label, r.ranks, r.threads, r.backend, r.walls.length, r.wall ?? "", r.speed ?? "", r.eff ?? "", r.mc ?? ""].join(","))).join("\n") + "\n"], {type: "text/csv"}));
}

// ------------------------------------------------------------------ History and compare
async function loadHistory() {
  let runs = []; try { runs = await api("/api/runs"); } catch (e) { return; }
  S.runs = runs;
  $("#hist-empty").style.display = runs.length ? "none" : "block"; $("#hist-body").style.display = runs.length ? "block" : "none";
  S.sel = S.sel.filter(id => runs.some(r => r.id === id));
  $("#htable tbody").innerHTML = runs.map(r => {
    const d = new Date(r.created * 1000), c = r.counts;
    return `<tr class="${S.sel.includes(r.id) ? "sel" : ""}"><td><input type="checkbox" data-id="${r.id}" ${S.sel.includes(r.id) ? "checked" : ""}></td>` +
      `<td>${d.toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"})}</td><td>${esc(r.preset)}</td><td>${setup(r)}</td>` +
      `<td class="num">${r.hours} h, ${r.rain_scale}x / ${r.inflow_scale}x</td><td class="num">${fmt(r.wall, 2)}</td><td class="num">${fmt(r.max_depth)}</td>` +
      `<td>${c.HIGH} / ${c.MEDIUM} / ${c.LOW}</td><td style="white-space:nowrap"><button class="btn ghost small" data-open="${r.id}">Open</button> <button class="btn ghost small" data-del="${r.id}" title="Delete">&#10005;</button></td></tr>`;
  }).join("");
  $$("#htable input[type=checkbox]").forEach(c => c.onchange = () => {
    const id = c.dataset.id;
    S.sel = c.checked ? [...S.sel, id].slice(-2) : S.sel.filter(x => x !== id);
    loadHistory();
  });
  $$("#htable [data-open]").forEach(b => b.onclick = () => openResult(b.dataset.open));
  $$("#htable [data-del]").forEach(b => b.onclick = async () => { if (confirm("Delete this run and its files?")) { await post("/api/delete", {id: b.dataset.del}); S.sel = S.sel.filter(x => x !== b.dataset.del); loadHistory(); } });
  renderCompare();
}
async function renderCompare() {
  const box = $("#cmp");
  if (S.sel.length !== 2) { box.innerHTML = S.sel.length === 1 ? `<p class="note">Tick one more run to compare.</p>` : ""; return; }
  const [a, b] = S.sel.map(id => S.runs.find(r => r.id === id));
  let ra, rb; try { [ra, rb] = await Promise.all([api("/api/result?id=" + a.id), api("/api/result?id=" + b.id)]); } catch (e) { return; }
  const same = a.preset === b.preset;
  const sameFc = same && a.hours === b.hours && a.rain_scale === b.rain_scale && a.inflow_scale === b.inflow_scale;
  const row = (k, x, y, d) => `<tr><td>${k}</td><td class="num">${x}</td><td class="num">${y}</td><td class="num">${d || ""}</td></tr>`;
  const delta = (x, y, u, dig = 2) => x == null || y == null ? "" : `${y - x >= 0 ? "+" : ""}${fmt(y - x, dig)} ${u}`;
  let verdict = "";
  if (sameFc && a.wall && b.wall) verdict = `<p class="banner ok" style="margin-top:12px">Same forecast, different setup: <b>B is ${fmt(a.wall / b.wall, 2)}x ${a.wall >= b.wall ? "faster" : "slower"}</b> than A (${fmt(a.wall, 2)} s against ${fmt(b.wall, 2)} s).</p>`;
  else verdict = `<p class="note" style="margin-top:12px">These runs use different storms or scenarios, so their times are not directly comparable.</p>`;
  box.innerHTML = `<h3>Compare</h3><div class="cmp">` +
    `<figure><figcaption><b>A</b>: ${esc(a.preset)}, ${setup(a)}, rain ${a.rain_scale}x</figcaption><img src="/img/${a.id}/depth.png"></figure>` +
    `<figure><figcaption><b>B</b>: ${esc(b.preset)}, ${setup(b)}, rain ${b.rain_scale}x</figcaption><img src="/img/${b.id}/depth.png"></figure>` +
    `<figure><figcaption>${same ? "Difference (B minus A): red = deeper in B, blue = shallower" : "No difference map: different scenarios"}</figcaption>${same ? `<img src="/diff/${a.id}/${b.id}.png">` : ""}</figure></div>${verdict}` +
    `<table style="margin-top:8px"><thead><tr><th></th><th class="num">A</th><th class="num">B</th><th class="num">B minus A</th></tr></thead><tbody>` +
    row("Wall time", fmt(a.wall, 2) + " s", fmt(b.wall, 2) + " s", delta(a.wall, b.wall, "s")) +
    row("Speed", fmt(a.mcells, 0) + " Mcells/s", fmt(b.mcells, 0) + " Mcells/s", "") +
    row("Highest water", fmt(ra.max_depth) + " m", fmt(rb.max_depth) + " m", delta(ra.max_depth, rb.max_depth, "m")) +
    row("Flooded area", fmt(ra.flooded_km2, 1) + " km²", fmt(rb.flooded_km2, 1) + " km²", delta(ra.flooded_km2, rb.flooded_km2, "km²", 1)) +
    ["HIGH", "MEDIUM", "LOW", "NONE"].map(k => row(`${k} villages`, ra.counts[k], rb.counts[k], (rb.counts[k] - ra.counts[k] >= 0 ? "+" : "") + (rb.counts[k] - ra.counts[k]))).join("") +
    `</tbody></table>`;
}

// ------------------------------------------------------------------ Benchmarks
async function bench() {
  const b = await api("/api/bench");
  if (!b.rows.length) { $("#bars").innerHTML = '<div class="empty">No benchmark files found in results/.</div>'; $("#bench-table").innerHTML = ""; return; }
  $("#bench-note").textContent = `Median of ${b.runs} benchmark run${b.runs > 1 ? "s" : ""}, 1 simulated hour on a 1024 x 1024 grid, measured on this machine. Log scale, so the GPU and the serial run fit on one chart.`;
  const maxw = Math.max(...b.rows.map(r => r.wall)), minw = Math.min(...b.rows.map(r => r.wall)), lo = Math.log10(minw) - 0.3, hi = Math.log10(maxw);
  $("#bars").innerHTML = b.rows.map(r => `<div class="b"><span>${esc(r.label)}</span><div class="track"><div class="fill ${r.backend === "GPU" ? "gpu" : ""}" style="width:${6 + 94 * (Math.log10(r.wall) - lo) / (hi - lo)}%"></div></div><span class="lab">${fmt(r.wall, r.wall < 1 ? 3 : 1)} s &middot; ${fmt(r.speedup, 1)}x</span></div>`).join("");
  $("#bench-table").innerHTML = `<table style="margin-top:14px"><thead><tr><th>Setup</th><th class="num">Median (s)</th><th class="num">Range (s)</th><th class="num">Speed-up</th><th class="num">Efficiency</th><th class="num">Mcells/s</th></tr></thead><tbody>` +
    b.rows.map(r => `<tr><td>${esc(r.label)}</td><td class="num">${fmt(r.wall, 3)}</td><td class="num">${fmt(r.wmin, 2)} to ${fmt(r.wmax, 2)}</td><td class="num">${fmt(r.speedup, 1)}x</td><td class="num">${r.backend === "CPU" && r.speedup ? Math.round(r.speedup / (r.ranks * r.threads) * 100) + " %" : "n/a"}</td><td class="num">${fmt(r.mcells, 0)}</td></tr>`).join("") + `</tbody></table>`;
}

// ------------------------------------------------------------------ wiring
function showTab(t) {
  $$("#tabs button").forEach(b => b.classList.toggle("on", b.dataset.t === t));
  $$(".tab").forEach(x => x.classList.toggle("on", x.id === "t-" + t));
  if (t === "bench") bench(); if (t === "hist") loadHistory(); if (t === "lab" && S.lastLab) renderLab(S.lastLab);
}
$$("#tabs button").forEach(b => b.onclick = () => showTab(b.dataset.t));
$$("#seg-backend button").forEach(b => b.onclick = () => { if (!b.disabled) setBackend(b.dataset.v); });
$$("#seg-view button").forEach(b => b.onclick = () => S.res && setView(b.dataset.v));
$$("#seg-tool button").forEach(b => b.onclick = () => { S.tool = b.dataset.v; $$("#seg-tool button").forEach(x => x.classList.toggle("on", x === b)); $("#mapwrap").className = "mapwrap " + S.tool; });
$$("#storms .chip").forEach(c => c.onclick = () => { $("#rain").value = c.dataset.r; $("#inflow").value = c.dataset.i; sliders(); });
["hours", "rain", "inflow"].forEach(id => $("#" + id).oninput = sliders);
$("#preset").onchange = () => { onPreset(); };
$("#ranks").onchange = drawDecomp; $("#threads").onchange = drawDecomp;
$("#snap").oninput = () => S.res && setView("snap");
$("#play").onclick = togglePlay;
$("#mapwrap").onclick = mapClick;
$("#chk-vill").onchange = renderDots; $("#chk-gauge").onchange = renderDots;
$("#exp-csv").onclick = exportCsv; $("#exp-png").onclick = exportPng;
$("#run").onclick = run;
$("#cancel").onclick = () => post("/api/cancel", {id: S.run});
$("#loadsaved").onclick = () => { const s = $("#saved").value; if (s) { S.runLog = ""; openResult("saved-" + s); } };
$("#lab-run").onclick = labStart; $("#lab-cancel").onclick = () => post("/api/lab/cancel");
$("#lab-preset").onchange = labHint; $("#lab-hours").onchange = labHint;
window.addEventListener("resize", () => { if ($("#map-body").style.display !== "none") renderDots(); });
init().catch(e => { document.body.insertAdjacentHTML("afterbegin", `<div class="banner" style="margin:16px">Could not reach the server: ${esc(e.message)}</div>`); });
