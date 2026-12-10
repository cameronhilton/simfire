// SimFire browser viewer: the Rust engine (WebAssembly) on a pan/zoom canvas.
import { loadEngine, MOISTURE, Renderer, Simulation } from "./engine.js";
import { Terrain3D } from "./terrain3d.js";

const $ = (id) => document.getElementById(id);
const canvas = $("map");
const ctx = canvas.getContext("2d");
const offscreen = document.createElement("canvas");
const offctx = offscreen.getContext("2d");

const PROCEDURAL = [
  { key: "proc:0", label: "Procedural hills (seed 0)", seed: 0, size: 384 },
  { key: "proc:7", label: "Procedural hills (seed 7)", seed: 7, size: 384 },
  { key: "proc:21", label: "Procedural mountains (seed 21)", seed: 21, size: 448, relief: 1100 },
];
const LINE_COLORS = {
  dozer: "#ffffff",
  handline: "#ffeca0",
  wetline: "#46a0ff",
  retardant: "#dc2878",
};
const CROWN = ["surface", "torching", "crowning"];
const TREATMENTS = ["none", "hand line", "wet line", "retardant", "dozer line"];

const state = {
  engine: null,
  land: null,
  meta: null,
  renderer: null,
  sim: null,
  snapshot: null,
  // The snapshot run without the actions taken since, kept at the same time and weather.
  baseline: null,
  playing: false,
  tool: "ignite",
  view: { scale: 1, ox: 0, oy: 0 },
  stroke: null, // cells of the line being drawn
  pan: null,
  hover: null,
  dirty: true,
  // View-only changes (pan, zoom, resize, a stroke in progress) recompose the cached
  // raster instead of re-rendering it through the engine.
  viewDirty: true,
  weatherDirty: false,
  weatherAppliedAt: 0,
  fuelLabels: new Map(),
  startHour: null, // local solar time at t=0 when the fuel moisture model is on
  layerTime: -Infinity, // sim time the base layer was last refreshed
  view3d: false,
  terrain: null, // Terrain3D, created on first use
};

// ---- controls ---------------------------------------------------------------------------

// Daily cycle used when "Daily cycle" is on: the sliders give the afternoon high and
// humidity low; nights are this much cooler and more humid.
const NIGHT_COOLING_C = 16;
const NIGHT_RH_RISE = 40;

function weather() {
  const temp = +$("temp").value;
  const rh = +$("rh").value;
  return {
    windMph: +$("wind").value,
    windFrom: +$("dir").value,
    moisture: MOISTURE[$("moisture").value],
    airTemp: temp,
    foliar: +$("foliar").value / 100,
    rh,
    diurnal: $("diurnal").checked
      ? { tMin: temp - NIGHT_COOLING_C, tMax: temp, rhMin: rh, rhMax: Math.min(95, rh + NIGHT_RH_RISE) }
      : null,
  };
}

function syncOutputs() {
  $("wind-out").value = `${$("wind").value} mph`;
  $("dir-out").value = `${$("dir").value}°`;
  $("temp-out").value = `${$("temp").value} °C`;
  $("rh-out").value = `${$("rh").value}%`;
  const cycle = $("diurnal").checked;
  $("temp-label").textContent = cycle ? "Afternoon high" : "Air temperature";
  $("rh-label").textContent = cycle ? "Afternoon humidity" : "Humidity";
  $("foliar-out").value = `${$("foliar").value}%`;
  drawCompass();
}

for (let h = 0; h < 24; h++) $("start-hour").add(new Option(`${String(h).padStart(2, "0")}:00`, h));
$("start-hour").value = 13;

for (const id of ["wind", "dir", "moisture", "temp", "rh", "diurnal", "foliar"]) {
  $(id).addEventListener("input", () => {
    syncOutputs();
    state.weatherDirty = true;
  });
}

function setPlaying(on) {
  state.playing = on;
  $("play").textContent = on ? "Pause" : "Play";
}

$("play").onclick = () => setPlaying(!state.playing);
/** Advance the run, and the baseline with it. */
function advance(minutes) {
  state.sim.advance(minutes);
  state.baseline?.advance(minutes);
  state.dirty = true;
}

function setWeather(w) {
  state.sim.setWeather(w);
  state.baseline?.setWeather(w);
  refreshLayer();
}

// Base layers: name and units for the legend; layers 4 and 5 change over time.
const LAYERS = [
  null,
  ["Elevation", (v) => `${v.toFixed(0)} m`],
  ["Slope", (v) => `${v.toFixed(0)}°`],
  ["Canopy cover", (v) => `${(v * 100).toFixed(0)}%`],
  ["Spread rate (log)", (v) => `${v.toFixed(v < 10 ? 1 : 0)} m/min`],
  ["1-h fuel moisture", (v) => `${v.toFixed(0)}%`],
];
const DYNAMIC_LAYER_MINUTES = 30;

function refreshLayer() {
  if (!state.sim || !state.renderer) return;
  const layer = +$("layer").value;
  const [lo, hi] = state.renderer.setLayer(state.sim, layer);
  state.layerTime = state.sim.time;
  $("ramp").hidden = !LAYERS[layer];
  if (LAYERS[layer]) {
    const [title, fmt] = LAYERS[layer];
    $("ramp-title").textContent = title;
    $("ramp-lo").textContent = fmt(lo);
    $("ramp-hi").textContent = fmt(hi);
  }
  state.dirty = true;
}
$("layer").onchange = refreshLayer;
$("contours").onchange = () => (state.dirty = true);

$("step").onclick = () => advance(60);
$("reset").onclick = () => resetSimulation();
$("snapshot").onclick = () => {
  state.snapshot?.free();
  state.snapshot = state.sim.clone();
  state.baseline?.free();
  state.baseline = state.sim.clone();
  $("restore").disabled = false;
  $("compare").disabled = false;
  state.dirty = true;
};
$("restore").onclick = () => {
  if (!state.snapshot) return;
  state.sim.free();
  state.sim = state.snapshot.clone();
  state.baseline?.free();
  state.baseline = state.snapshot.clone();
  state.weatherDirty = true; // replay the moment under the current weather controls
  refreshLayer();
};
$("compare").onchange = () => (state.dirty = true);

function selectTool(tool) {
  if (state.view3d && tool !== "ignite") return; // lines are drawn in 2D
  state.tool = tool;
  for (const b of document.querySelectorAll(".tools button")) {
    b.classList.toggle("active", b.dataset.tool === tool);
  }
}
for (const b of document.querySelectorAll(".tools button")) {
  b.onclick = () => selectTool(b.dataset.tool);
}

document.addEventListener("keydown", (e) => {
  if (e.target.matches("input, select")) return;
  const tools = ["ignite", "dozer", "handline", "wetline", "retardant"];
  if (e.key === " ") {
    e.preventDefault();
    setPlaying(!state.playing);
  } else if (e.key >= "1" && e.key <= "5") selectTool(tools[+e.key - 1]);
  else if (e.key === "r") $("reset").click();
  else if (e.key === "s") $("snapshot").click();
  else if (e.key === "b") $("restore").click();
  else if (e.key === "t") $("view3d").click();
  else if (e.key === "c" && !$("compare").disabled) {
    $("compare").checked = !$("compare").checked;
    state.dirty = true;
  }
});

// ---- compass ----------------------------------------------------------------------------

const compass = $("compass");
function drawCompass() {
  const c = compass.getContext("2d");
  const { width: w, height: h } = compass;
  const r = w / 2 - 14;
  c.clearRect(0, 0, w, h);
  c.save();
  c.translate(w / 2, h / 2);
  c.strokeStyle = "#3a3e44";
  c.lineWidth = 1.5;
  c.beginPath();
  c.arc(0, 0, r, 0, 2 * Math.PI);
  c.stroke();
  c.fillStyle = "#8f8c86";
  c.font = "11px system-ui";
  c.textAlign = "center";
  c.textBaseline = "middle";
  ["N", "E", "S", "W"].forEach((t, i) => {
    const a = (i * Math.PI) / 2;
    c.fillText(t, Math.sin(a) * (r + 9), -Math.cos(a) * (r + 9));
  });
  // Arrow from the upwind edge through the center, pointing downwind.
  const from = (+$("dir").value * Math.PI) / 180;
  const k = Math.min(1, +$("wind").value / 30);
  const [ux, uy] = [Math.sin(from), -Math.cos(from)];
  c.strokeStyle = c.fillStyle = "#ff8c1e";
  c.lineWidth = 2 + 2 * k;
  c.beginPath();
  c.moveTo(ux * r * 0.85, uy * r * 0.85);
  c.lineTo(-ux * r * 0.6, -uy * r * 0.6);
  c.stroke();
  const [tx, ty] = [-ux * r * 0.85, -uy * r * 0.85];
  c.beginPath();
  c.moveTo(tx, ty);
  c.lineTo(tx + ux * 12 - uy * 7, ty + uy * 12 + ux * 7);
  c.lineTo(tx + ux * 12 + uy * 7, ty + uy * 12 - ux * 7);
  c.fill();
  c.restore();
}

function compassPick(e) {
  const rect = compass.getBoundingClientRect();
  const x = e.clientX - rect.left - rect.width / 2;
  const y = e.clientY - rect.top - rect.height / 2;
  const deg = Math.round(((Math.atan2(x, -y) * 180) / Math.PI + 360) % 360);
  $("dir").value = deg;
  $("dir").dispatchEvent(new Event("input"));
}
compass.addEventListener("pointerdown", (e) => {
  compass.setPointerCapture(e.pointerId);
  compassPick(e);
});
compass.addEventListener("pointermove", (e) => {
  if (compass.hasPointerCapture(e.pointerId)) compassPick(e);
});

// ---- scenarios --------------------------------------------------------------------------

async function scenarioOptions() {
  const select = $("scenario");
  const add = (value, label) => select.add(new Option(label, value));
  try {
    const r = await fetch("scenarios/index.json");
    if (r.ok) {
      for (const s of await r.json()) add(`bundle:${s.name}`, `${s.name} (${s.width}×${s.height})`);
    }
  } catch {
    // No exported scenarios: procedural only.
  }
  for (const p of PROCEDURAL) add(p.key, p.label);
  select.onchange = () => loadScenario(select.value);
  return select.value;
}

async function loadScenario(key) {
  setPlaying(false);
  for (const k of ["sim", "snapshot", "baseline", "renderer", "land"]) {
    state[k]?.free();
    state[k] = null;
  }
  $("restore").disabled = true;
  const engine = state.engine;
  if (key.startsWith("bundle:")) {
    const name = key.slice(7);
    const meta = await (await fetch(`scenarios/${name}.json`)).json();
    const buffer = await (await fetch(`scenarios/${name}.bin`)).arrayBuffer();
    state.meta = meta;
    state.land = engine.bundleLandscape(meta, buffer);
  } else {
    const p = PROCEDURAL.find((s) => s.key === key);
    state.meta = { name: p.label, corners: null, ignition: null };
    state.land = engine.proceduralLandscape(p.size, p.size, p.seed, p.relief ?? 600);
  }
  state.renderer = new Renderer(engine, state.land);
  offscreen.width = state.land.width;
  offscreen.height = state.land.height;
  resetSimulation();
  fitView();
}

/** Latitude of a georeferenced scenario's center, else central California. */
function scenarioLatitude() {
  const c = state.meta?.corners;
  return c ? c.reduce((sum, p) => sum + p[1], 0) / c.length : 37;
}

function resetSimulation() {
  state.sim?.free();
  state.snapshot?.free();
  state.snapshot = null;
  state.baseline?.free();
  state.baseline = null;
  $("restore").disabled = true;
  $("compare").disabled = true;
  state.sim = new Simulation(state.engine, state.land, weather(), {
    spotting: $("spotting").checked,
    crownFire: $("crown").checked,
    acceleration: $("accel").checked,
    seed: +$("seed").value,
    moistureModel: $("moisture-model").checked,
    latitude: scenarioLatitude(),
    dayOfYear: +$("month").value,
    startHour: +$("start-hour").value,
  });
  state.startHour = $("moisture-model").checked ? +$("start-hour").value : null;
  const ig = state.meta.ignition;
  if (ig) state.sim.ignite(ig[0], ig[1]);
  refreshLayer();
  setPlaying(false);
  state.dirty = true;
}

// ---- view -------------------------------------------------------------------------------

function resize() {
  const dpr = window.devicePixelRatio || 1;
  const { clientWidth: w, clientHeight: h } = canvas;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  state.viewDirty = true;
}
new ResizeObserver(() => {
  const first = canvas.width === 0;
  resize();
  if (first && state.land) fitView();
}).observe(canvas);

function fitView() {
  const { width: cw, height: ch } = canvas;
  const { width: w, height: h } = state.land;
  const scale = Math.min(cw / w, ch / h) * 0.96;
  state.view = { scale, ox: (cw - w * scale) / 2, oy: (ch - h * scale) / 2 };
  state.viewDirty = true;
}

function toCell(e) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const { scale, ox, oy } = state.view;
  return [
    ((e.clientX - rect.left) * dpr - ox) / scale,
    ((e.clientY - rect.top) * dpr - oy) / scale,
  ];
}

function clampCell([x, y]) {
  return [
    Math.min(state.land.width - 1, Math.max(0, x)),
    Math.min(state.land.height - 1, Math.max(0, y)),
  ];
}

function inside([x, y]) {
  return x >= 0 && y >= 0 && x < state.land.width && y < state.land.height;
}

canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const [px, py] = [(e.clientX - rect.left) * dpr, (e.clientY - rect.top) * dpr];
  const v = state.view;
  // Normalize line/page deltas to pixels; trackpad pinch arrives as ctrl+wheel with
  // small deltas, so it gets a steeper rate.
  const dy = e.deltaY * (e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? canvas.clientHeight : 1);
  const k = Math.exp(-dy * (e.ctrlKey ? 0.01 : 0.003));
  const scale = Math.min(64, Math.max(0.2, v.scale * k));
  v.ox = px - ((px - v.ox) * scale) / v.scale;
  v.oy = py - ((py - v.oy) * scale) / v.scale;
  v.scale = scale;
  state.viewDirty = true;
});
canvas.addEventListener("contextmenu", (e) => e.preventDefault());

canvas.addEventListener("pointerdown", (e) => {
  canvas.setPointerCapture(e.pointerId);
  if (e.button === 2 || e.button === 1 || e.shiftKey) {
    state.pan = { x: e.clientX, y: e.clientY, ox: state.view.ox, oy: state.view.oy };
    return;
  }
  const cell = toCell(e).map(Math.floor);
  if (state.tool !== "ignite") {
    // Lines may start just off the map; clamp so the stroke still begins at the edge.
    state.stroke = [clampCell(cell)];
    return;
  }
  if (inside(cell)) igniteAt(cell);
});

function igniteAt(cell) {
  if (state.sim.ignite(cell[0], cell[1])) state.dirty = true;
  else flash(`Can't ignite here: ${fuelLabel(state.sim.cellInfo(...cell).fuel)}`);
}

canvas.addEventListener("pointermove", (e) => {
  if (state.pan) {
    const dpr = window.devicePixelRatio || 1;
    state.view.ox = state.pan.ox + (e.clientX - state.pan.x) * dpr;
    state.view.oy = state.pan.oy + (e.clientY - state.pan.y) * dpr;
    state.viewDirty = true;
    return;
  }
  const cell = toCell(e).map(Math.floor);
  if (state.stroke) {
    const last = state.stroke.at(-1);
    const c = clampCell(cell);
    if (c[0] !== last[0] || c[1] !== last[1]) state.stroke.push(c);
    state.viewDirty = true;
  }
  state.hover = inside(cell) ? cell : null;
  updateHover();
});

canvas.addEventListener("pointerleave", () => {
  state.hover = null;
  updateHover();
});

canvas.addEventListener("pointerup", () => {
  state.pan = null;
  if (!state.stroke) return;
  const cells = rasterize(state.stroke, state.tool === "retardant" ? 1 : 0);
  state.sim.treat(cells, state.tool);
  state.stroke = null;
  state.dirty = true;
});

/** Cells along a polyline (Bresenham), optionally thickened by `radius` cells. */
function rasterize(points, radius) {
  const seen = new Set();
  const out = [];
  const add = (x, y) => {
    for (let dy = -radius; dy <= radius; dy++) {
      for (let dx = -radius; dx <= radius; dx++) {
        const [cx, cy] = [x + dx, y + dy];
        if (!inside([cx, cy])) continue;
        const k = cy * state.land.width + cx;
        if (!seen.has(k)) {
          seen.add(k);
          out.push([cx, cy]);
        }
      }
    }
  };
  let [x0, y0] = points[0];
  add(x0, y0);
  for (const [x1, y1] of points.slice(1)) {
    const [dx, dy] = [Math.abs(x1 - x0), -Math.abs(y1 - y0)];
    const [sx, sy] = [x0 < x1 ? 1 : -1, y0 < y1 ? 1 : -1];
    let err = dx + dy;
    while (x0 !== x1 || y0 !== y1) {
      const e2 = 2 * err;
      const stepX = e2 >= dy;
      const stepY = e2 <= dx;
      if (stepX) {
        err += dy;
        x0 += sx;
      }
      // Split diagonal steps in two so lines are 4-connected: fire can't slip through.
      if (stepX && stepY) add(x0, y0);
      if (stepY) {
        err += dx;
        y0 += sy;
      }
      add(x0, y0);
    }
  }
  return out;
}

// ---- 3D view (web/terrain3d.js) ---------------------------------------------------------

const HINT_2D = $("tools-hint").textContent;
const HINT_3D = "Drag to orbit, right-drag or shift-drag to pan, scroll to zoom. Click to ignite; lines are drawn in 2D (t).";

function set3D(on) {
  if (on && !state.terrain) {
    try {
      state.terrain = new Terrain3D($("map3d"), {
        onClick: igniteAt,
        onHover: (cell) => {
          state.hover = cell;
          updateHover();
        },
      });
      state.terrain.setExaggeration(+$("exag").value);
    } catch (err) {
      $("view3d").checked = false;
      flash(`3D unavailable: ${err.message}`);
      return;
    }
  }
  state.view3d = on;
  if (on) selectTool("ignite");
  for (const b of document.querySelectorAll(".tools button")) b.disabled = on && b.dataset.tool !== "ignite";
  $("map3d").hidden = !on;
  $("exag-row").hidden = !on;
  $("tools-hint").textContent = on ? HINT_3D : HINT_2D;
  state.hover = null;
  updateHover();
  state.dirty = true; // upload the current frame, or recompose the 2D view
}
$("view3d").onchange = () => {
  set3D($("view3d").checked);
  $("view3d").blur(); // keep the keyboard shortcuts live
};
$("exag").oninput = () => {
  $("exag-out").value = `${(+$("exag").value).toFixed(1)}×`;
  state.terrain?.setExaggeration(+$("exag").value);
};

// ---- hover readout ----------------------------------------------------------------------

function fuelLabel(n) {
  if (!state.fuelLabels.has(n)) state.fuelLabels.set(n, state.engine.fuelLabel(n));
  return state.fuelLabels.get(n);
}

function clock(minutes) {
  const m = Math.floor(minutes);
  return `${Math.floor(m / 60)}:${String(m % 60).padStart(2, "0")}`;
}

function lonLat(x, y) {
  const c = state.meta.corners;
  if (!c) return null;
  const [u, v] = [(x + 0.5) / state.land.width, (y + 0.5) / state.land.height];
  const lerp = (a, b, t) => a + (b - a) * t;
  const top = [lerp(c[0][0], c[1][0], u), lerp(c[0][1], c[1][1], u)];
  const bottom = [lerp(c[3][0], c[2][0], u), lerp(c[3][1], c[2][1], u)];
  return [lerp(top[0], bottom[0], v), lerp(top[1], bottom[1], v)];
}

function updateHover() {
  const el = $("hover");
  if (!state.hover || !state.sim) {
    el.hidden = true;
    return;
  }
  const [x, y] = state.hover;
  const c = state.sim.cellInfo(x, y);
  const rows = [
    ["Fuel", fuelLabel(c.fuel)],
    ["Elevation", `${c.elevation.toFixed(0)} m`],
    ["Slope", `${c.slope.toFixed(0)}°`],
  ];
  if (c.cover > 0) rows.push(["Canopy", `${(c.cover * 100).toFixed(0)}%, base ${c.cbh.toFixed(1)} m`]);
  if (Number.isFinite(c.arrival)) {
    rows.push(
      ["Burned at", clock(c.arrival)],
      ["Flame length", `${c.flame.toFixed(1)} m`],
      ["Intensity", `${(c.intensity / 1000).toFixed(1)} MW/m`],
      ["Fire type", CROWN[c.crown]],
    );
  }
  if (c.treatment > 0) rows.push(["Treatment", TREATMENTS[c.treatment]]);
  if (state.startHour !== null && (c.fuel < 91 || c.fuel > 99)) rows.push(["1-h moisture", `${(c.m1 * 100).toFixed(1)}%`]);
  const ll = lonLat(x, y);
  rows.push(["Cell", ll ? `${ll[1].toFixed(4)}, ${ll[0].toFixed(4)}` : `${x}, ${y}`]);
  const dl = document.createElement("dl");
  for (const [k, v] of rows) {
    const dt = document.createElement("dt");
    const dd = document.createElement("dd");
    dt.textContent = k;
    dd.textContent = v;
    dl.append(dt, dd);
  }
  el.replaceChildren(dl);
  el.hidden = false;
}

let flashTimer = 0;
function flash(text) {
  const el = $("hover");
  el.textContent = text;
  el.hidden = false;
  clearTimeout(flashTimer);
  flashTimer = setTimeout(updateHover, 1500);
}

// ---- render loop ------------------------------------------------------------------------

function render() {
  const layer = +$("layer").value;
  if ((layer === 4 || layer === 5) && Math.abs(state.sim.time - state.layerTime) >= DYNAMIC_LAYER_MINUTES) {
    refreshLayer();
  }
  const baseline = $("compare").checked ? state.baseline : null;
  const image = state.renderer.draw(state.sim, 45, baseline, +$("contours").value);
  offctx.putImageData(image, 0, 0);
  if (state.view3d) state.terrain.update(state.land, image);
  else compose();
  updateStats();
}

/** Draw the cached raster and any overlay at the current pan/zoom. Cheap. */
function compose() {
  const { scale, ox, oy } = state.view;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#0b0c0d";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingEnabled = scale < 1;
  ctx.setTransform(scale, 0, 0, scale, ox, oy);
  ctx.drawImage(offscreen, 0, 0);
  if (state.stroke) {
    ctx.strokeStyle = LINE_COLORS[state.tool];
    ctx.lineWidth = state.tool === "retardant" ? 3 : 1;
    ctx.globalAlpha = 0.8;
    ctx.beginPath();
    state.stroke.forEach(([x, y], i) => ctx[i ? "lineTo" : "moveTo"](x + 0.5, y + 0.5));
    ctx.stroke();
    ctx.globalAlpha = 1;
  }
}

function updateStats() {
  const s = state.sim.stats();
  $("stat-time").textContent = clock(s.time);
  $("stat-clock-wrap").hidden = state.startHour === null;
  if (state.startHour !== null) {
    const m = Math.floor(state.startHour * 60 + s.time) % 1440;
    $("stat-clock").textContent = `${String(Math.floor(m / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`;
  }
  $("stat-area").textContent = Math.round(s.areaHa).toLocaleString();
  $("stat-spots").textContent = s.spotFires.toLocaleString();
  $("stat-crown").textContent = `${(((s.crowning + s.torching) * state.land.cellSize ** 2) / 1e4).toFixed(0)} ha`;
  $("stat-out").hidden = !(s.out && s.areaHa > 0);
  const diff = state.renderer.diff;
  $("stat-compare").hidden = !diff;
  $("legend-compare").hidden = !diff;
  if (diff) {
    const ha = (cells) => Math.round((cells * state.land.cellSize ** 2) / 1e4).toLocaleString();
    $("stat-saved").textContent = ha(diff.saved);
    $("stat-extra").textContent = ha(diff.extra);
  }
  if (state.hover) updateHover();
}

let last = performance.now();
function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (state.sim) {
    // Recomputing spread for every cell takes ~100+ ms on big scenarios: rate-limit it
    // while a slider is being dragged.
    if (state.weatherDirty && now - state.weatherAppliedAt > 250) {
      setWeather(weather());
      state.weatherDirty = false;
      state.weatherAppliedAt = now;
    }
    if (state.playing) advance(dt * +$("speed").value);
    if (state.dirty) render();
    else if (state.viewDirty && !state.view3d) compose();
    if (state.view3d) state.terrain.frame();
    state.dirty = state.viewDirty = false;
  }
  requestAnimationFrame(frame);
}

// ---- start ------------------------------------------------------------------------------

// Exposed for the browser console and automated checks.
window.simfire = state;

async function main() {
  syncOutputs();
  try {
    state.engine = await loadEngine("simfire.wasm");
    await loadScenario(await scenarioOptions());
  } catch (err) {
    $("error").textContent = `Failed to start: ${err.message}`;
    $("error").hidden = false;
    throw err;
  }
  requestAnimationFrame(frame);
}

main();
