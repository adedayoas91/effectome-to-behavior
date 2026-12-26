"use strict";

const byId = (id) => document.getElementById(id);
const ui = {
  run: byId("run-label"),
  worm: byId("worm"),
  methodControls: byId("method-controls"),
  method: byId("method"),
  compareMethod: byId("compare-method"),
  methodStatus: byId("method-status"),
  unavailableMethods: byId("unavailable-methods"),
  unavailableMethodList: byId("unavailable-method-list"),
  origin: byId("origin"),
  previous: byId("previous"),
  next: byId("next"),
  originLabel: byId("origin-label"),
  search: byId("search"),
  linkedOnly: byId("linked-only"),
  neurons: byId("neurons"),
  restore: byId("restore"),
  count: byId("selection-count"),
  groupName: byId("group-name"),
  saveGroup: byId("save-group"),
  save: byId("save"),
  groups: byId("groups"),
  apply: byId("apply"),
  delete: byId("delete"),
  groupStatus: byId("group-status"),
  status: byId("forecast-status"),
  table: byId("forecast-table"),
  probabilities: byId("probabilities"),
  model: byId("model"),
  details: byId("forecast-details"),
  dynamicsForm: byId("dynamics-form"),
  dynamicsMotif: byId("dynamics-motif"),
  dynamicsExploratory: byId("dynamics-exploratory"),
  dynamicsRun: byId("dynamics-run"),
  dynamicsContext: byId("dynamics-context"),
  dynamicsStatus: byId("dynamics-status"),
  dynamicsValidation: byId("dynamics-validation"),
  dynamicsValidationSummary: byId("dynamics-validation-summary"),
  dynamicsValidationContext: byId("dynamics-validation-context"),
  dynamicsScores: byId("dynamics-scores"),
  dynamicsResults: byId("dynamics-results"),
  dynamicsHeading: byId("dynamics-timeline-heading"),
  dynamicsCanvas: byId("dynamics-timeline"),
  dynamicsLead: byId("dynamics-lead"),
  dynamicsPoint: byId("dynamics-point"),
  dynamicsComparisonNote: byId("dynamics-comparison-note"),
  dynamicsComparisons: byId("dynamics-comparisons"),
  dynamicsInteraction: byId("dynamics-interaction"),
  dynamicsMatched: byId("dynamics-matched"),
  dynamicsMatchedSummary: byId("dynamics-matched-summary"),
  dynamicsMedian: byId("dynamics-median"),
  dynamicsSpread: byId("dynamics-spread"),
  dynamicsMean: byId("dynamics-mean"),
  dynamicsDirection: byId("dynamics-direction"),
  canvas: byId("trajectory"),
  view3d: byId("trajectory-3d"),
  view2d: byId("trajectory-2d"),
  zoomOut: byId("trajectory-zoom-out"),
  zoomIn: byId("trajectory-zoom-in"),
  zoomLevel: byId("trajectory-zoom-level"),
  resetView: byId("trajectory-reset"),
  trajectoryHint: byId("trajectory-hint"),
  observedMotif: byId("observed-motif"),
  legend: byId("motif-legend"),
  effectomeCanvas: byId("effectome-matrix"),
  effectomeViewport: byId("effectome-viewport"),
  effectomeName: byId("effectome-name"),
  matrixLink: byId("matrix-link"),
  matrixLayout: byId("matrix-layout"),
  effectomeFit: byId("effectome-fit"),
  effectomeLag: byId("effectome-lag"),
  effectomeLagLabel: byId("effectome-lag-label"),
  effectomeZoom: byId("effectome-zoom"),
  effectomeReset: byId("effectome-reset"),
  effectomeLegend: byId("effectome-legend"),
  effectomeNegative: byId("effectome-neg"),
  effectomePositive: byId("effectome-pos"),
  effectomeCell: byId("effectome-cell"),
  effectomeEmphasis: byId("effectome-emphasis"),
  comparisonMatrixPane: byId("comparison-matrix-pane"),
  comparisonMatrixName: byId("comparison-matrix-name"),
  comparisonCanvas: byId("comparison-matrix"),
  comparisonViewport: byId("comparison-matrix-viewport"),
  comparisonStatus: byId("comparison-status"),
  comparisonResults: byId("comparison-results"),
  comparisonSummary: byId("comparison-summary"),
  comparisonScores: byId("comparison-scores"),
  primaryEffectLabel: byId("primary-effect-label"),
  comparisonEffectLabel: byId("comparison-effect-label"),
  comparisonEffects: byId("comparison-effects"),
};
const defaultCamera = { yaw: 0.72, pitch: 0.50 };
const defaultZoom = { scale: 1, offsetX: 0, offsetY: 0 };
const zoomStep = 1.25;
const minZoom = 0.5, maxZoom = 5;
const zoomHint = "With the plot focused, scroll or use +/− to zoom. Select a point to choose an origin.";
const state = {
  run: null,
  worm: null,
  methods: [],
  method: "",
  comparator: "",
  originIndex: 0,
  off: new Set(),
  groups: [],
  wormRequest: null,
  forecastRequest: null,
  forecastTimer: null,
  dynamicsRequest: null,
  dynamicsTimeline: [],
  effectome: null,
  comparisonEffectome: null,
  effectomeResponse: null,
  matrixCell: null,
  matrixEmphasis: null,
  matrixGeometry: null,
  comparisonGeometry: null,
  plottedPoints: [],
  trajectoryView: "3d",
  zoom: { "3d": defaultZoom, "2d": defaultZoom },
  camera: { ...defaultCamera },
  rotation: null,
  rotated: false,
};
const palette = ["#187566", "#81488c", "#947025", "#3f628f", "#a55044", "#497137", "#786050", "#a24a72"];

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  return node;
}

function setStatus(message, failed = false) {
  ui.status.textContent = message;
  ui.status.classList.toggle("error", failed);
}

async function getJson(path, params = {}, signal) {
  const query = new URLSearchParams(params).toString();
  const response = await fetch(query ? `${path}?${query}` : path, { signal });
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.error || `Request failed (${response.status})`);
  }
  return response.json();
}

function origin() {
  return state.worm?.origins[state.originIndex];
}

function methodQuery(method = state.method) {
  return method ? { method } : {};
}

function methodLabel(id) {
  return state.methods.find((item) => item.id === id)?.label || id;
}

function cancelForecast() {
  clearTimeout(state.forecastTimer);
  state.forecastRequest?.abort();
  state.forecastRequest = null;
}

function clearForecast(message) {
  ui.model.hidden = true;
  ui.table.hidden = true;
  ui.comparisonResults.hidden = true;
  ui.table.setAttribute("aria-busy", "true");
  setStatus(message);
}

function queueForecast(resetAnalysis = true) {
  cancelForecast();
  if (resetAnalysis) resetDynamics();
  const current = origin();
  if (!current || state.wormRequest) return;
  if (state.effectome?.origin !== current.sample || state.effectome.method !== state.method) {
    state.effectome = null;
    ui.effectomeCell.textContent = "Loading fitted weights…";
  }
  if (state.comparisonEffectome?.origin !== current.sample
      || state.comparisonEffectome.method !== state.comparator) state.comparisonEffectome = null;
  ui.comparisonStatus.hidden = !state.comparator;
  ui.comparisonStatus.textContent = state.comparator ? "Calculating comparison…" : "";
  drawEffectome();
  clearForecast("Calculating paired forecasts…");
  state.forecastTimer = setTimeout(renderForecast, 100);
}

function probabilityCell(motif, label, probability, style) {
  const cell = element("td");
  const container = element("div", undefined, "probability-entry");
  const bar = element("progress", undefined, style);
  bar.max = 1;
  bar.value = probability;
  bar.setAttribute("aria-label", `${motif}, ${label}`);
  container.append(bar, element("span", `${(probability * 100).toFixed(1)}%`));
  cell.append(container);
  return cell;
}

function formatDifference(delta) {
  const value = Math.abs(delta) < 0.005 ? 0 : delta;
  const sign = value < 0 ? "−" : value > 0 ? "+" : "";
  return `${sign}${Math.abs(value).toFixed(2)} pp`;
}

function differenceCell(delta) {
  const value = Math.abs(delta) < 0.005 ? 0 : delta;
  const cls = value < 0 ? " negative" : value > 0 ? " positive" : "";
  return element("td", formatDifference(value), `change${cls}`);
}

async function renderForecast() {
  const current = origin();
  if (!current) return;
  const controller = new AbortController();
  state.forecastRequest = controller;
  try {
    const params = {
      worm: state.worm.id,
      origin: current.sample,
      off: [...state.off].sort((a, b) => a - b).join(","),
    };
    const method = state.method;
    const comparator = state.comparator;
    const [primary, comparison] = await Promise.allSettled([
      getJson("/api/intervene", { ...params, ...methodQuery(method) }, controller.signal),
      comparator ? getJson("/api/intervene", { ...params, ...methodQuery(comparator) }, controller.signal) : null,
    ]);
    if (state.forecastRequest !== controller) return;
    if (primary.status === "rejected") throw primary.reason;
    const result = primary.value;
    const compared = comparison.status === "fulfilled" ? comparison.value : null;
    const rows = result.motifs.map((motif, i) => {
      const row = element("tr");
      const name = element("th", motif);
      name.scope = "row";
      row.append(
        name,
        probabilityCell(motif, "all on", result.factual[i], "factual"),
        probabilityCell(motif, "disconnected", result.disconnected[i], "disconnected"),
        differenceCell(result.delta_pp[i]),
      );
      return row;
    });
    ui.probabilities.replaceChildren(...rows);
    ui.model.textContent = [
      result.method_label || methodLabel(method), fitName(result),
    ].filter(Boolean).join(" · ");
    ui.model.hidden = false;
    showEffectome(result, compared);
    if (compared) renderComparison(result, compared);
    else if (comparison.status === "rejected") ui.comparisonStatus.textContent = comparison.reason.message;
    else ui.comparisonStatus.hidden = true;
    const links = result.removed_edges === 1 ? "edge" : "edges";
    setStatus(result.off.length
      ? `${result.removed_edges} outgoing ${links} removed in the joint simulation`
      : "All outgoing connections are on");
    ui.details.textContent = `${result.draws} paired draws · Horizon ${result.horizon_seconds.toFixed(2)} s · Terminal window ${result.target_seconds.toFixed(2)} s`;
    ui.table.hidden = false;
    ui.table.setAttribute("aria-busy", "false");
  } catch (error) {
    if (state.forecastRequest === controller && !controller.signal.aborted) {
      setStatus(error.message, true);
      ui.table.setAttribute("aria-busy", "false");
      ui.comparisonStatus.hidden = true;
      if (!state.effectome) ui.effectomeCell.textContent = "Fitted weights unavailable.";
    }
  }
}

function setDynamicsStatus(message, failed = false) {
  if (ui.dynamicsStatus.textContent !== message) ui.dynamicsStatus.textContent = message;
  ui.dynamicsStatus.classList.toggle("error", failed);
}

function resetDynamics() {
  state.dynamicsRequest?.abort();
  state.dynamicsRequest = null;
  state.dynamicsTimeline = [];
  ui.dynamicsValidation.hidden = ui.dynamicsResults.hidden = true;
  ui.dynamicsResults.setAttribute("aria-busy", "false");
  if (state.matrixEmphasis !== null) {
    state.matrixEmphasis = null;
    drawEffectome();
  }
  const current = origin();
  const count = state.off.size;
  ui.dynamicsMotif.disabled = ui.dynamicsExploratory.disabled = !current;
  ui.dynamicsRun.disabled = !current || Boolean(state.wormRequest) || !count || ui.dynamicsMotif.value === "";
  ui.dynamicsContext.textContent = current
    ? `Starting motif ${state.worm.motifs[current.observed_motif]} · ${count} ${count === 1 ? "neuron" : "neurons"} off`
    : "";
  if (!current) setDynamicsStatus("Waiting for a forecast origin.");
  else if (!count) setDynamicsStatus("Turn off one or more neuron outputs to compare.");
  else if (ui.dynamicsMotif.value === "") setDynamicsStatus("Choose a target motif.");
  else setDynamicsStatus("Run the analysis for this selection.");
}

function analysisProbability(probability) {
  return probability === null ? "—" : `${(probability * 100).toFixed(1)}%`;
}

function analysisSeconds(seconds) {
  return seconds === null ? "—" : seconds.toFixed(2);
}

function drawDynamicsTimeline() {
  const points = state.dynamicsTimeline;
  const canvas = ui.dynamicsCanvas;
  const { width, height } = canvas.getBoundingClientRect();
  if (!points.length || width <= 64 || height <= 56) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.scale(ratio, ratio);
  const left = 44, right = width - 18, top = 14, bottom = height - 42;
  const end = points.at(-1).seconds;
  const x = (seconds) => left + seconds / end * (right - left);
  const y = (probability) => bottom - probability * (bottom - top);
  ctx.font = "11px system-ui, sans-serif";
  ctx.fillStyle = "#516560";
  ctx.textAlign = "right";
  for (const tick of [0, 0.25, 0.5, 0.75, 1]) {
    ctx.strokeStyle = "#dce6e0";
    ctx.beginPath();
    ctx.moveTo(left, y(tick));
    ctx.lineTo(right, y(tick));
    ctx.stroke();
    ctx.fillText(`${tick * 100}%`, left - 6, y(tick) + 3);
  }
  ctx.textAlign = "center";
  const step = Math.max(1, Math.ceil(points.length / 4));
  ctx.fillText("0", left, bottom + 16);
  for (let i = step - 1; i < points.length - 1; i += step) {
    ctx.fillText(analysisSeconds(points[i].seconds), x(points[i].seconds), bottom + 16);
  }
  ctx.fillText(analysisSeconds(end), right, bottom + 16);
  ctx.fillText("Seconds after intervention", (left + right) / 2, height - 6);

  const selected = points[Number(ui.dynamicsLead.value)];
  ctx.strokeStyle = "#a7b8ad";
  ctx.beginPath();
  ctx.moveTo(x(selected.seconds), top);
  ctx.lineTo(x(selected.seconds), bottom);
  ctx.stroke();
  for (const [key, color, dash] of [
    ["all_on", "#54647c", [5, 4]],
    ["group_off", "#177468", []],
  ]) {
    ctx.lineWidth = 2;
    ctx.strokeStyle = ctx.fillStyle = color;
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (const [i, point] of points.entries()) {
      if (i === 0) ctx.moveTo(x(point.seconds), y(point[key]));
      else ctx.lineTo(x(point.seconds), y(point[key]));
    }
    ctx.stroke();
    ctx.setLineDash([]);
    for (const point of points) {
      ctx.beginPath();
      ctx.arc(x(point.seconds), y(point[key]), point === selected ? 4 : 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function selectDynamicsLead(index) {
  const point = state.dynamicsTimeline[index];
  if (!point) return;
  ui.dynamicsLead.value = index;
  const lead = `${analysisSeconds(point.seconds)} s`;
  ui.dynamicsLead.setAttribute("aria-valuetext", lead);
  ui.dynamicsPoint.textContent = `${lead} · All on ${analysisProbability(point.all_on)} · Selected outputs off ${analysisProbability(point.group_off)} · ${formatDifference(point.delta_pp)}`;
  drawDynamicsTimeline();
}

function pickDynamicsLead(event) {
  const points = state.dynamicsTimeline;
  if (!points.length) return;
  const rect = ui.dynamicsCanvas.getBoundingClientRect();
  if (rect.width <= 64) return;
  const seconds = (event.clientX - rect.left - 44) / (rect.width - 62) * points.at(-1).seconds;
  const nearest = points.reduce((best, point, index) => (
    Math.abs(point.seconds - seconds) < Math.abs(points[best].seconds - seconds) ? index : best
  ), 0);
  selectDynamicsLead(nearest);
}

function comparisonRows(comparisons) {
  const names = new Map(state.worm.neurons.map(({ id, name, raw_name }) => [
    id, [name || raw_name, `ROI ${id}`].filter(Boolean).join(" · "),
  ]));
  return comparisons.map((comparison) => {
    const row = element("tr");
    const label = names.get(comparison.roi) || `ROI ${comparison.roi}`;
    const conditions = {
      baseline: "All on", group: "Selected outputs off", single: `Only ${label} off`, restore: `Restore ${label}`,
    };
    const condition = element("th", conditions[comparison.kind]);
    condition.scope = "row";
    if (comparison.kind === "restore") {
      const link = element("button", "Show in matrix");
      link.type = "button";
      link.setAttribute("aria-label", `Show outgoing links from ${label} in the matrix`);
      link.addEventListener("click", () => emphasizeEffectomeSource(comparison.roi, label));
      condition.append(link);
    }
    row.append(
      condition,
      element("td", analysisProbability(comparison.probability)),
      differenceCell(comparison.delta_pp),
      element("td", analysisProbability(comparison.entry_probability)),
      element("td", analysisSeconds(comparison.median_entry_seconds)),
      element("td", analysisSeconds(comparison.occupancy_seconds)),
      comparison.recovery_pp === null ? element("td", "—") : differenceCell(comparison.recovery_pp),
    );
    return row;
  });
}

function renderDynamics(result) {
  const { validation, timeline, comparisons, matched, starting_motif: starting, target_motif: target } = result;
  ui.dynamicsValidation.hidden = false;
  ui.dynamicsValidation.open = timeline.length === 0;
  ui.dynamicsValidationSummary.textContent =
    `Held-out lead-time check · ${validation.verified_steps} of ${validation.leads.length} consecutive leads`;
  ui.dynamicsValidationContext.textContent =
    `Lower Brier is better. A lead qualifies when the all-on forecast beats training prevalence across ${validation.origins} held-out origins. The default horizon ends at the first lead that misses this check.`;
  ui.dynamicsScores.replaceChildren(...validation.leads.map((lead) => {
    const row = element("tr");
    row.append(
      element("td", analysisSeconds(lead.seconds)),
      element("td", lead.model_brier.toFixed(3)),
      element("td", lead.prevalence_brier.toFixed(3)),
    );
    return row;
  }));
  if (!timeline.length) {
    setDynamicsStatus("Training prevalence matched or beat the first forecast lead. Select Show exploratory forecasts to inspect the fitted response.");
    return;
  }
  setDynamicsStatus(result.exploratory
    ? "Exploratory model forecasts include leads beyond the held-out check."
    : "Model forecasts use leads that passed the held-out check.");
  ui.dynamicsResults.hidden = false;
  ui.dynamicsHeading.textContent = `${target} probability by lead`;
  state.dynamicsTimeline = timeline;
  ui.dynamicsLead.max = timeline.length - 1;
  ui.dynamicsLead.disabled = timeline.length < 2;
  selectDynamicsLead(timeline.length - 1);
  ui.dynamicsComparisons.replaceChildren(...comparisonRows(comparisons));
  const entryNote = starting === target
    ? "Entry timing applies when the target differs from the starting motif."
    : "Median entry time uses only draws that entered the target motif.";
  ui.dynamicsComparisonNote.textContent =
    `Entry and time in motif use the most-probable label at each step of each simulated path. ${entryNote}`;
  ui.dynamicsInteraction.hidden = result.interaction_pp === null;
  if (!ui.dynamicsInteraction.hidden) {
    ui.dynamicsInteraction.textContent =
      `Pair interaction at the final lead ${formatDifference(result.interaction_pp)}. This is the joint change minus the two single-neuron changes.`;
  }
  ui.dynamicsMatched.hidden = !matched;
  if (matched) {
    ui.dynamicsMatchedSummary.textContent =
      `Final change in ${target} probability across ${matched.origins} held-out origins starting in ${starting}.`;
    ui.dynamicsMedian.textContent = formatDifference(matched.median_delta_pp);
    ui.dynamicsSpread.textContent = `${formatDifference(matched.q25_delta_pp)} to ${formatDifference(matched.q75_delta_pp)}`;
    ui.dynamicsMean.textContent = formatDifference(matched.mean_delta_pp);
    const unchanged = matched.origins - matched.target_probability_increased - matched.target_probability_decreased;
    ui.dynamicsDirection.textContent =
      `${matched.target_probability_increased} increased · ${matched.target_probability_decreased} decreased · ${unchanged} unchanged`;
  }
}

async function runDynamics(event) {
  event.preventDefault();
  const current = origin();
  if (ui.dynamicsRun.disabled || !current) return;
  resetDynamics();
  const controller = new AbortController();
  state.dynamicsRequest = controller;
  ui.dynamicsRun.disabled = true;
  ui.dynamicsResults.setAttribute("aria-busy", "true");
  setDynamicsStatus("Checking forecast leads and running paired simulations…");
  try {
    const result = await getJson("/api/dynamics", {
      worm: state.worm.id,
      origin: current.sample,
      off: [...state.off].sort((a, b) => a - b).join(","),
      motif: ui.dynamicsMotif.value,
      exploratory: ui.dynamicsExploratory.checked ? "1" : "0",
      ...methodQuery(),
    }, controller.signal);
    if (state.dynamicsRequest === controller) renderDynamics(result);
  } catch (error) {
    if (state.dynamicsRequest === controller) setDynamicsStatus(error.message, true);
  } finally {
    if (state.dynamicsRequest === controller) {
      state.dynamicsRequest = null;
      ui.dynamicsRun.disabled = false;
      ui.dynamicsResults.setAttribute("aria-busy", "false");
    }
  }
}

function updateOrigin(index) {
  if (index < 0 || index >= (state.worm?.origins.length ?? 0)) return;
  state.originIndex = index;
  const current = origin();
  const lastIndex = state.worm.origins.length - 1;
  ui.origin.value = index;
  ui.previous.disabled = index === 0;
  ui.next.disabled = index === lastIndex;
  ui.originLabel.textContent = `${current.seconds.toFixed(1)} s · sample ${current.sample} · ${index + 1} of ${lastIndex + 1}`;
  ui.origin.setAttribute("aria-valuetext", ui.originLabel.textContent);
  ui.observedMotif.textContent = `Recorded motif ${state.worm.motifs[current.observed_motif]}`;
  drawTrajectory();
  queueForecast();
}

function neuronItem(neuron) {
  const item = element("li", undefined, "neuron-item");
  const label = element("label");
  const name = neuron.name || neuron.raw_name || `ROI ${neuron.id}`;
  const aliases = neuron.raw_name && neuron.raw_name !== name ? ` · ${neuron.raw_name}` : "";
  const edges = `${neuron.outgoing_edges} outgoing ${neuron.outgoing_edges === 1 ? "edge" : "edges"}`;
  const metadata = `ROI ${neuron.id}${aliases} · ${edges}`;
  const toggle = element("input");
  toggle.type = "checkbox";
  toggle.setAttribute("role", "switch");
  toggle.setAttribute("aria-label", `Outgoing connections for ${name}, ROI ${neuron.id}`);
  toggle.checked = !state.off.has(neuron.id);
  const indicator = element("span", toggle.checked ? "On" : "Off");
  indicator.setAttribute("aria-hidden", "true");
  const control = element("span", undefined, "neuron-switch");
  control.append(toggle, indicator);
  toggle.addEventListener("change", () => {
    if (toggle.checked) state.off.delete(neuron.id);
    else state.off.add(neuron.id);
    indicator.textContent = toggle.checked ? "On" : "Off";
    updateSelectionCount();
    queueForecast();
  });
  label.append(element("span", name, "neuron-name"), element("span", metadata, "neuron-info"), control);
  item.append(label);
  return item;
}

function renderNeurons() {
  const query = ui.search.value.trim().toLowerCase();
  const matches = state.worm.neurons.filter((neuron) => (
    (!ui.linkedOnly.checked || neuron.outgoing_edges > 0)
    && [neuron.id, neuron.name, neuron.raw_name].some((value) => String(value).toLowerCase().includes(query))
  ));
  ui.neurons.replaceChildren(...(matches.length
    ? matches.map(neuronItem)
    : [element("li", "No matching neurons", "empty-list")]));
}

function updateSelectionCount() {
  const count = state.off.size;
  ui.count.textContent = count ? `${count} ${count === 1 ? "neuron" : "neurons"} off` : "All neurons on";
  ui.restore.disabled = count === 0;
  ui.groupName.disabled = count === 0;
  ui.save.disabled = count === 0;
}

function setOff(ids) {
  state.off = new Set(ids);
  renderNeurons();
  updateSelectionCount();
  queueForecast();
}

function groupKey() {
  return `effectome:disconnections:${JSON.stringify([state.run.run_id, state.worm.id])}`;
}

function loadGroups() {
  try {
    const options = JSON.parse(localStorage.getItem(groupKey()) || "[]");
    const known = new Set(state.worm.neurons.map((neuron) => neuron.id));
    return options.filter((group) => (
      typeof group?.name === "string" && Array.isArray(group.ids) && group.ids.length > 0
      && group.ids.every((id) => known.has(id))
    ));
  } catch {
    return [];
  }
}

function renderGroups(selected = "") {
  const options = state.groups.map((group) => new Option(group.name, group.name));
  ui.groups.replaceChildren(...(options.length ? options : [new Option("No saved groups", "")]));
  if (options.some((option) => option.value === selected)) ui.groups.value = selected;
  ui.groups.disabled = options.length === 0;
  ui.apply.disabled = options.length === 0;
  ui.delete.disabled = options.length === 0;
}

function persistGroups(message) {
  ui.groupStatus.textContent = message;
  try {
    localStorage.setItem(groupKey(), JSON.stringify(state.groups));
  } catch {
    ui.groupStatus.textContent += " Browser storage unavailable. Groups are available for this session.";
  }
}

function saveGroup(event) {
  event.preventDefault();
  const name = ui.groupName.value.trim();
  if (!state.worm || !name || !state.off.size) return;
  const group = { name, ids: [...state.off] };
  const index = state.groups.findIndex((saved) => saved.name === name);
  if (index >= 0) state.groups[index] = group;
  else state.groups.push(group);
  ui.groupName.value = "";
  renderGroups(name);
  persistGroups(`Saved ${name}`);
}

function deleteGroup() {
  const name = ui.groups.value;
  state.groups = state.groups.filter((group) => group.name !== name);
  renderGroups();
  persistGroups(`Deleted ${name}`);
}

function renderLegend() {
  const markers = state.worm.motifs.map((name, index) => {
    const dot = element("canvas");
    dot.width = dot.height = 10;
    dot.setAttribute("aria-hidden", "true");
    const context = dot.getContext("2d");
    if (context) {
      context.fillStyle = palette[index % palette.length];
      context.beginPath();
      context.arc(5, 5, 4, 0, Math.PI * 2);
      context.fill();
    }
    const marker = element("li");
    marker.append(dot, element("span", name));
    return marker;
  });
  ui.legend.replaceChildren(...markers);
}

function fitName(result) {
  return result.model === "local" ? "Trailing local fit" : "Pooled fit";
}

function showEffectome(result, compared) {
  state.effectomeResponse = { result, compared };
  const n = state.worm.neurons.length;
  const lagCount = Math.max(result.effectome_by_lag?.length ?? 1, compared?.effectome_by_lag?.length ?? 1);
  const lag = Math.min(Number(ui.effectomeLag.value) || 1, lagCount);
  if (ui.effectomeLag.options.length !== lagCount) {
    ui.effectomeLag.replaceChildren(...Array.from({ length: lagCount }, (_, index) =>
      new Option(index === 0 ? "1 frame" : `${index + 1} frames`, String(index + 1))));
  }
  ui.effectomeLag.value = String(lag);
  const toFit = (payload, method) => {
    const edges = (payload.effectome_by_lag ?? [payload.effectome])[lag - 1];
    return {
      origin: payload.origin,
      method,
      label: payload.method_label || methodLabel(method),
      model: fitName(payload),
      hasLag: Boolean(edges),
      edges: edges ?? [],
      weights: new Map((edges ?? []).map(([row, column, weight]) => [row * n + column, weight])),
    };
  };
  state.effectome = toFit(result, state.method);
  state.comparisonEffectome = compared ? toFit(compared, state.comparator) : null;
  const magnitudes = [...state.effectome.edges, ...(state.comparisonEffectome?.edges ?? [])]
    .map(([, , weight]) => Math.abs(weight)).filter((weight) => weight !== 0).sort((a, b) => a - b);
  const limit = magnitudes[Math.ceil(0.9 * magnitudes.length) - 1] ?? 0;
  state.effectome.limit = limit;
  if (state.comparisonEffectome) state.comparisonEffectome.limit = limit;
  ui.effectomeFit.textContent = compared ? "Shared color scale" : ui.model.textContent;
  ui.effectomeNegative.textContent = formatWeight(-limit);
  ui.effectomePositive.textContent = formatWeight(limit);
  drawEffectome();
}

function comparisonProbabilityCell(result, index) {
  const allOn = analysisProbability(result.factual[index]);
  const off = analysisProbability(result.disconnected[index]);
  const cell = differenceCell(result.delta_pp[index]);
  cell.append(element("span", `${allOn} → ${off}`, "hint"));
  return cell;
}

function renderComparison(primary, compared) {
  ui.comparisonStatus.hidden = true;
  const { effectome, comparisonEffectome } = state;
  const shared = [...effectome.weights.keys()]
    .filter((edge) => comparisonEffectome.weights.has(edge)).length;
  const union = effectome.weights.size + comparisonEffectome.weights.size - shared;
  const overlap = union
    ? `${shared} shared directed edges out of ${union} · ${(100 * shared / union).toFixed(1)}% overlap`
    : "Both supports are empty";
  const lagLabel = ui.effectomeLag.options.length > 1 ? `Lag ${ui.effectomeLag.value} · ` : "";
  ui.comparisonSummary.textContent =
    `${lagLabel}${overlap} · Outgoing edges removed ${primary.removed_edges} vs ${compared.removed_edges}`;
  const brierText = [
    [effectome.label, primary.brier?.selected],
    [comparisonEffectome.label, compared.brier?.selected],
  ].filter(([, score]) => Number.isFinite(score)).map(([label, score]) => `${label} ${score.toFixed(3)}`);
  if (brierText.length && Number.isFinite(primary.brier?.training_prevalence)) {
    brierText.push(`training prevalence ${primary.brier.training_prevalence.toFixed(3)}`);
  }
  ui.comparisonScores.textContent = brierText.length ? `Held-out Brier · ${brierText.join(" · ")}` : "";
  ui.primaryEffectLabel.textContent = effectome.label;
  ui.comparisonEffectLabel.textContent = comparisonEffectome.label;
  ui.comparisonEffects.replaceChildren(...primary.motifs.map((motif, index) => {
    const row = element("tr");
    const name = element("th", motif);
    name.scope = "row";
    row.append(
      name, comparisonProbabilityCell(primary, index), comparisonProbabilityCell(compared, index),
      differenceCell(compared.delta_pp[index] - primary.delta_pp[index]),
    );
    return row;
  }));
  ui.comparisonResults.hidden = false;
}

function formatWeight(weight) {
  return weight === 0 ? "0" : `${weight < 0 ? "−" : "+"}${Math.abs(weight).toPrecision(3)}`;
}

function describeEffectomeCell() {
  if (!state.matrixCell) {
    ui.effectomeCell.textContent = state.effectome.edges.length
      ? "Cell details appear here." : "This fit has no cross-neuron links.";
    return;
  }
  const [row, column] = state.matrixCell;
  const neurons = state.worm.neurons;
  const label = ({ id, name, raw_name }) => [name || raw_name, `ROI ${id}`].filter(Boolean).join(" · ");
  const connection = `${label(neurons[row])} → ${label(neurons[column])}`;
  if (row === column) {
    ui.effectomeCell.textContent = `${connection} · Self-history is fitted separately`;
    return;
  }
  const describe = (fit) => {
    if (!fit.hasLag) return "Lag unavailable";
    const weight = fit.weights.get(row * neurons.length + column);
    if (weight === undefined) return "Outside fitted support";
    const disabled = state.off.has(neurons[row].id) ? " (0 in this intervention)" : "";
    return `Fitted weight ${formatWeight(weight)}${disabled}`;
  };
  const comparison = state.comparisonEffectome;
  ui.effectomeCell.textContent = comparison
    ? `${connection} · ${state.effectome.label} ${describe(state.effectome)} · ${comparison.label} ${describe(comparison)}`
    : `${connection} · ${describe(state.effectome)}`;
}

function drawEffectome() {
  const fit = state.effectome;
  const compared = state.comparisonEffectome;
  ui.effectomeFit.hidden = ui.effectomeLegend.hidden = !fit;
  ui.effectomeLagLabel.hidden = ui.effectomeLag.hidden = !fit || ui.effectomeLag.options.length < 2;
  ui.effectomeEmphasis.hidden = !fit || state.matrixEmphasis === null;
  ui.effectomeZoom.disabled = !fit;
  ui.effectomeReset.disabled = !fit || ui.effectomeZoom.value === "1";
  ui.effectomeName.hidden = ui.comparisonMatrixPane.hidden = !compared;
  ui.matrixLayout.classList.toggle("comparing", Boolean(compared));
  if (compared) {
    ui.effectomeName.textContent = `${fit.label} · ${fit.model}`;
    ui.comparisonMatrixName.textContent = `${compared.label} · ${compared.model}`;
  }
  state.matrixGeometry = drawMatrix(ui.effectomeCanvas, fit);
  state.comparisonGeometry = compared ? drawMatrix(ui.comparisonCanvas, compared) : null;
  if (fit) describeEffectomeCell();
}

function drawMatrix(canvas, fit) {
  const size = canvas.getBoundingClientRect().width;
  if (!size) return null;
  const ratio = Math.min(window.devicePixelRatio || 1, 2048 / size);
  const pixels = Math.round(size * ratio);
  if (canvas.width !== pixels || canvas.height !== pixels) canvas.width = canvas.height = pixels;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, size, size);
  if (!fit) return null;

  const { neurons } = state.worm;
  const n = neurons.length;
  const left = 56, top = 50, side = size - 67;
  if (side <= 0) return null;
  const cell = side / n;
  const off = neurons.map((neuron) => state.off.has(neuron.id));
  ctx.fillStyle = "#f4f7f5";
  ctx.fillRect(left, top, side, side);
  for (let i = 0; i < n; i += 1) {
    const y = top + i * cell;
    if (off[i]) {
      ctx.fillStyle = "#e3e8e5";
      ctx.fillRect(left, y, side, cell);
      ctx.fillStyle = "#697970";
      ctx.fillRect(left - 4, y, 3, cell);
    }
    ctx.fillStyle = "#dbe5df";
    ctx.fillRect(left + i * cell, y, cell, cell);
  }
  for (const [row, column, weight] of fit.edges) {
    const color = off[row] ? "90, 105, 96" : weight < 0 ? "49, 90, 143" : "166, 69, 39";
    const opacity = fit.limit ? Math.sqrt(Math.min(1, Math.abs(weight) / fit.limit)) : 0;
    ctx.fillStyle = `rgba(${color}, ${off[row] ? 0.6 : opacity})`;
    ctx.fillRect(left + column * cell, top + row * cell, cell, cell);
  }
  ctx.strokeStyle = "#bdcdc4";
  ctx.strokeRect(left, top, side, side);
  if (state.matrixEmphasis !== null) {
    ctx.strokeStyle = "#315a8f";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(left, top + state.matrixEmphasis * cell, side, cell);
  }

  ctx.fillStyle = "#516560";
  ctx.font = "11px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("Target ROI", left + side / 2, 17);
  ctx.save();
  ctx.translate(13, top + side / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Source ROI", 0, 0);
  ctx.restore();
  const tickCount = Math.max(2, Math.floor(side / 44));
  const step = Math.max(1, Math.ceil(n / tickCount));
  ctx.font = "10px system-ui, sans-serif";
  for (let i = 0; i < n; i += step) {
    ctx.textAlign = "center";
    ctx.fillText(neurons[i].id, left + (i + 0.5) * cell, top - 10);
    ctx.textAlign = "right";
    ctx.fillText(neurons[i].id, left - 8, top + (i + 0.5) * cell + 3);
  }
  if (state.matrixCell) {
    const [row, column] = state.matrixCell;
    ctx.strokeStyle = "#182927";
    ctx.lineWidth = 1.6;
    ctx.strokeRect(left + column * cell, top + row * cell, cell, cell);
  }
  return { left, top, cell };
}

function inspectEffectomeCell(row, column) {
  const n = state.worm.neurons.length;
  if (row < 0 || row >= n || column < 0 || column >= n) return;
  if (state.matrixCell?.[0] === row && state.matrixCell[1] === column) return;
  state.matrixCell = [row, column];
  drawEffectome();
}

function inspectEffectomePointer(event) {
  const geometry = event.currentTarget === ui.comparisonCanvas ? state.comparisonGeometry : state.matrixGeometry;
  if (!geometry) return;
  const { left, top, cell } = geometry;
  const rect = event.currentTarget.getBoundingClientRect();
  inspectEffectomeCell(
    Math.floor((event.clientY - rect.top - top) / cell),
    Math.floor((event.clientX - rect.left - left) / cell),
  );
}

function revealEffectomeCell() {
  if (!state.matrixCell) return;
  const [row, column] = state.matrixCell;
  const reveal = (point, scroll, span) => Math.max(point - span + 12, Math.min(point - 12, scroll));
  for (const [viewport, geometry] of [
    [ui.effectomeViewport, state.matrixGeometry], [ui.comparisonViewport, state.comparisonGeometry],
  ]) {
    if (!geometry) continue;
    const { left, top, cell } = geometry;
    viewport.scrollLeft = reveal(left + (column + 0.5) * cell, viewport.scrollLeft, viewport.clientWidth);
    viewport.scrollTop = reveal(top + (row + 0.5) * cell, viewport.scrollTop, viewport.clientHeight);
  }
}

function emphasizeEffectomeSource(roi, label) {
  const row = state.worm.neurons.findIndex((neuron) => neuron.id === roi);
  if (row < 0) return;
  const edge = state.effectome?.edges.find(([source]) => source === row);
  state.matrixEmphasis = row;
  state.matrixCell = [row, edge?.[1] ?? 0];
  ui.effectomeEmphasis.textContent = `${label} outgoing row highlighted for the restoration comparison.`;
  drawEffectome();
  revealEffectomeCell();
  ui.effectomeCanvas.focus({ preventScroll: true });
  byId("effectome-heading").scrollIntoView();
}

function setEffectomeZoom(value) {
  ui.effectomeZoom.value = value;
  ui.effectomeCanvas.dataset.zoom = ui.comparisonCanvas.dataset.zoom = value;
  drawEffectome();
  if (value === "1") {
    ui.effectomeViewport.scrollTo(0, 0);
    ui.comparisonViewport.scrollTo(0, 0);
  }
  else revealEffectomeCell();
}

function zoomCoordinates(x, y, width, height) {
  const { scale, offsetX, offsetY } = state.zoom[state.trajectoryView];
  return [
    width / 2 + (x - width / 2) * scale + offsetX * width,
    height / 2 + (y - height / 2) * scale + offsetY * height,
  ];
}

function plotTwoDimensions(ctx, points, width, height, xMin, xMax, yMin, yMax) {
  const left = 36, right = width - 18, top = 18, bottom = height - 30;
  const scale = Math.min((right - left) / (xMax - xMin || 1), (bottom - top) / (yMax - yMin || 1));
  const project = (x, y) => zoomCoordinates(x, y, width, height);
  const positions = points.map((point) => project(
    (left + right) / 2 + (point.code[0] - (xMin + xMax) / 2) * scale,
    (top + bottom) / 2 - (point.code[1] - (yMin + yMax) / 2) * scale,
  ));
  ctx.strokeStyle = "#bdcdc4";
  ctx.beginPath();
  ctx.moveTo(...project(left - 7, top - 6));
  ctx.lineTo(...project(left - 7, bottom + 3));
  ctx.lineTo(...project(right + 6, bottom + 3));
  ctx.stroke();
  ctx.font = "11px system-ui, sans-serif";
  ctx.fillStyle = "#516560";
  ctx.textAlign = "center";
  ctx.fillText("Code 1", ...project(width / 2, height - 8));
  ctx.save();
  ctx.translate(...project(15, height / 2));
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Code 2", 0, 0);
  ctx.restore();
  return positions;
}

function plotThreeDimensions(ctx, points, width, height, xMin, xMax, yMin, yMax) {
  const { yaw, pitch } = state.camera;
  const cosine = Math.cos(yaw), sine = Math.sin(yaw);
  const tiltCos = Math.cos(pitch), tiltSin = Math.sin(pitch);
  // Rotate around the time axis, then tilt the view for an orthographic projection.
  const rotate = (x, y, time) => {
    const depth = sine * x + cosine * y;
    return [cosine * x - sine * y, tiltCos * time + tiltSin * depth, tiltCos * depth - tiltSin * time];
  };
  const sides = [-0.5, 0.5];
  const corners = sides.flatMap((x) => sides.flatMap((y) => sides.map((time) => rotate(x, y, time))));
  const halfWidth = Math.max(...corners.map(([x]) => Math.abs(x)));
  const halfHeight = Math.max(...corners.map(([, y]) => Math.abs(y)));
  const scale = Math.min((width - 106) / (2 * halfWidth), (height - 63) / (2 * halfHeight));
  const project = (...coordinates) => {
    const [x, y, depth] = rotate(...coordinates);
    return [...zoomCoordinates(width / 2 + 12 + x * scale, height / 2 - y * scale, width, height), depth];
  };
  const first = points[0].seconds, last = points.at(-1).seconds;
  const connector = (from, to) => {
    ctx.beginPath();
    ctx.moveTo(...project(...from).slice(0, 2));
    ctx.lineTo(...project(...to).slice(0, 2));
    ctx.stroke();
  };
  ctx.strokeStyle = "#dbe6df";
  for (const tick of [-0.5, 0, 0.5]) {
    connector([tick, -0.5, -0.5], [tick, 0.5, -0.5]);
    connector([-0.5, tick, -0.5], [0.5, tick, -0.5]);
  }
  const base = [-0.5, -0.5, -0.5];
  const xAxis = [0.5, -0.5, -0.5];
  const yAxis = [-0.5, 0.5, -0.5];
  ctx.strokeStyle = "#8ca69a";
  for (const end of [xAxis, yAxis]) connector(base, end);
  ctx.fillStyle = "#516560";
  ctx.font = "11px system-ui, sans-serif";
  ctx.textAlign = "center";
  for (const [label, axis] of [["Code 1", xAxis], ["Code 2", yAxis]]) {
    const [x, y] = project(...axis);
    ctx.fillText(label, x, y + 16);
  }
  // Place the time scale beside the trajectory to keep its labels clear as the view rotates.
  const [railX] = zoomCoordinates(width / 2 - halfWidth * scale, 0, width, height);
  const [, topY] = project(0, 0, 0.5);
  const [, bottomY] = project(0, 0, -0.5);
  ctx.beginPath();
  ctx.moveTo(railX, topY);
  ctx.lineTo(railX, bottomY);
  ctx.textAlign = "right";
  ctx.fillText("Time (s)", railX, topY - 14);
  for (const [y, seconds] of [[bottomY, first], [topY, last]]) {
    ctx.moveTo(railX - 4, y);
    ctx.lineTo(railX, y);
    ctx.fillText(seconds.toFixed(1), railX - 7, y + 4);
  }
  ctx.stroke();

  // Both code axes use the same scale. The time axis spans the observed elapsed seconds.
  const span = Math.max(xMax - xMin, yMax - yMin) || 1;
  const midX = (xMin + xMax) / 2, midY = (yMin + yMax) / 2;
  return points.map((point) => project(
    (point.code[0] - midX) / span,
    (point.code[1] - midY) / span,
    (point.seconds - first) / (last - first || 1) - 0.5,
  ));
}

function drawTrajectory() {
  const points = state.worm?.origins;
  const hasData = Boolean(points?.length);
  const threeDimensions = state.trajectoryView === "3d";
  const { scale } = state.zoom[state.trajectoryView];
  state.plottedPoints = [];
  ui.canvas.classList.toggle("has-data", hasData);
  ui.canvas.classList.toggle("is-3d", threeDimensions);
  ui.resetView.disabled = !hasData;
  ui.zoomOut.disabled = !hasData || scale <= minZoom;
  ui.zoomIn.disabled = !hasData || scale >= maxZoom;
  ui.zoomLevel.value = `${Math.round(scale * 100)}%`;
  const { width, height } = ui.canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  ui.canvas.width = Math.round(width * ratio);
  ui.canvas.height = Math.round(height * ratio);
  const ctx = ui.canvas.getContext("2d");
  if (!ctx || !hasData || width < 120 || height < 95) return;
  ctx.scale(ratio, ratio);
  const xs = points.map((point) => point.code[0]);
  const ys = points.map((point) => point.code[1]);
  const plot = threeDimensions ? plotThreeDimensions : plotTwoDimensions;
  state.plottedPoints = plot(ctx, points, width, height, Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys));

  ctx.strokeStyle = "#b0c3b8";
  ctx.beginPath();
  state.plottedPoints.forEach(([x, y], i) => {
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  const drawOrder = state.plottedPoints.map((_, index) => index);
  if (threeDimensions) {
    drawOrder.sort((a, b) => state.plottedPoints[a][2] - state.plottedPoints[b][2]);
  }
  drawOrder.forEach((i) => {
    const [x, y] = state.plottedPoints[i];
    ctx.fillStyle = palette[points[i].observed_motif % palette.length];
    ctx.beginPath();
    ctx.arc(x, y, 2.8, 0, Math.PI * 2);
    ctx.fill();
  });
  const [x, y] = state.plottedPoints[state.originIndex];
  ctx.strokeStyle = "#182927";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(x, y, 7, 0, Math.PI * 2);
  ctx.stroke();
}

function setTrajectoryView(view) {
  state.trajectoryView = view;
  const threeDimensions = view === "3d";
  ui.view3d.setAttribute("aria-pressed", threeDimensions);
  ui.view2d.setAttribute("aria-pressed", !threeDimensions);
  ui.trajectoryHint.textContent = threeDimensions
    ? `Drag or use arrow keys to rotate. ${zoomHint}`
    : zoomHint;
  ui.canvas.setAttribute("aria-label", threeDimensions
    ? "Motif trajectory with time as the third axis. The forecast origin is circled."
    : "Two-dimensional trajectory colored by recorded motif. The forecast origin is circled.");
  drawTrajectory();
}

function zoomTrajectory(factor, anchor) {
  if (!state.plottedPoints.length) return;
  const view = state.trajectoryView;
  const { scale, offsetX, offsetY } = state.zoom[view];
  const nextScale = Math.max(minZoom, Math.min(maxZoom, scale * factor));
  if (nextScale === scale) return;
  const { width, height } = ui.canvas.getBoundingClientRect();
  const [selectedX, selectedY] = state.plottedPoints[state.originIndex];
  const selectionVisible = selectedX >= 0 && selectedX <= width && selectedY >= 0 && selectedY <= height;
  const [x, y] = anchor ?? (selectionVisible ? [selectedX, selectedY] : [width / 2, height / 2]);
  const ratio = nextScale / scale;
  // Keep the point under the zoom anchor in place as the projection scales.
  state.zoom[view] = {
    scale: nextScale,
    offsetX: offsetX * ratio + (x / width - 0.5) * (1 - ratio),
    offsetY: offsetY * ratio + (y / height - 0.5) * (1 - ratio),
  };
  drawTrajectory();
}

function wheelZoom(event) {
  if (document.activeElement !== ui.canvas || !state.plottedPoints.length || event.ctrlKey || event.metaKey) return;
  if (event.deltaY === 0) return;
  event.preventDefault();
  const { left, top, height } = ui.canvas.getBoundingClientRect();
  const units = event.deltaMode === WheelEvent.DOM_DELTA_PAGE ? height
    : event.deltaMode === WheelEvent.DOM_DELTA_LINE ? 16 : 1;
  zoomTrajectory(Math.exp(-0.002 * event.deltaY * units), [event.clientX - left, event.clientY - top]);
}

function resetTrajectory() {
  const view = state.trajectoryView;
  state.zoom[view] = defaultZoom;
  if (view === "3d") state.camera = { ...defaultCamera };
  drawTrajectory();
}

function rotateTrajectory(yaw, pitch) {
  state.camera = { yaw, pitch: Math.max(0.12, Math.min(1.25, pitch)) };
  drawTrajectory();
}

function startRotation(event) {
  if (!event.isPrimary || event.button !== 0) return;
  state.rotated = false;
  if (state.trajectoryView !== "3d" || !state.worm) return;
  state.rotation = { id: event.pointerId, x: event.clientX, y: event.clientY, ...state.camera };
  ui.canvas.setPointerCapture(event.pointerId);
}

function moveRotation(event) {
  const start = state.rotation;
  if (!start || start.id !== event.pointerId) return;
  const dx = event.clientX - start.x, dy = event.clientY - start.y;
  if (!state.rotated && Math.hypot(dx, dy) < 4) return;
  state.rotated = true;
  ui.canvas.classList.add("is-rotating");
  rotateTrajectory(start.yaw + 0.012 * dx, start.pitch + 0.012 * dy);
}

function stopRotation(event) {
  if (state.rotation?.id !== event.pointerId) return;
  state.rotation = null;
  ui.canvas.classList.remove("is-rotating");
}

function pickOrigin(event) {
  if (state.rotated) {
    state.rotated = false;
    return;
  }
  const rect = ui.canvas.getBoundingClientRect();
  const x = event.clientX - rect.left;
  const y = event.clientY - rect.top;
  let winner = -1;
  let nearest = 16 ** 2;
  for (const [index, [cx, cy]] of state.plottedPoints.entries()) {
    if (cx < 0 || cy < 0 || cx > rect.width || cy > rect.height) continue;
    const distance = (x - cx) ** 2 + (y - cy) ** 2;
    if (distance < nearest) {
      nearest = distance;
      winner = index;
    }
  }
  if (winner >= 0) updateOrigin(winner);
}

function methodKey(id) {
  return `effectome:connectivity-methods:${JSON.stringify([state.run.run_id, String(id)])}`;
}

function persistMethods() {
  try {
    localStorage.setItem(methodKey(state.worm.id), JSON.stringify([state.method, state.comparator]));
  } catch {
    // Both selections remain available for the current page.
  }
}

function renderMethodOptions() {
  const options = state.methods.map(({ id, label }) => new Option(label, id));
  const otherOptions = state.methods.filter(({ id }) => id !== state.method);
  ui.method.replaceChildren(...options);
  ui.method.value = state.method;
  ui.compareMethod.replaceChildren(
    new Option("None", ""), ...otherOptions.map(({ id, label }) => new Option(label, id)),
  );
  ui.compareMethod.value = state.comparator;
  const waiting = !state.worm || Boolean(state.wormRequest);
  ui.method.disabled = waiting || options.length < 2;
  ui.compareMethod.disabled = waiting || otherOptions.length === 0;
}

function configureMethods(id) {
  const entry = state.run.worms.find((worm) => String(worm.id) === String(id));
  state.methods = entry?.methods ?? [];
  const unavailable = entry?.unavailable_methods ?? [];
  const ids = state.methods.map((method) => method.id);
  let saved = [];
  try {
    const stored = JSON.parse(localStorage.getItem(methodKey(id)) ?? "null");
    if (Array.isArray(stored)) saved = stored;
  } catch {
    // Fall back to the default pair when browser storage is unavailable.
  }
  const preferred = ids.includes("fast_cgc") ? "fast_cgc" : (ids[0] ?? "");
  state.method = ids.includes(saved[0]) ? saved[0] : preferred;
  const defaultComparator = ids.find((method) => method !== state.method) ?? "";
  state.comparator = saved[1] === "" || (ids.includes(saved[1]) && saved[1] !== state.method)
    ? saved[1] : defaultComparator;
  ui.methodControls.hidden = !ids.length && !unavailable.length;
  ui.matrixLink.textContent = ids.length > 1 ? "Compare connectivity matrices" : "View connectivity matrix";
  ui.methodStatus.textContent = "";
  ui.unavailableMethods.hidden = !unavailable.length;
  ui.unavailableMethods.open = false;
  ui.unavailableMethodList.replaceChildren(...unavailable.map(({ id, label, reason }) =>
    element("li", `${label || id} · ${reason}`)));
  renderMethodOptions();
}

async function changeMethod() {
  const requested = ui.method.value;
  const previous = state.method;
  if (!state.worm || requested === previous) return;
  cancelForecast();
  state.wormRequest?.abort();
  const controller = new AbortController();
  state.wormRequest = controller;
  ui.method.disabled = ui.compareMethod.disabled = true;
  ui.comparisonStatus.hidden = true;
  state.effectome = state.comparisonEffectome = null;
  state.matrixEmphasis = null;
  ui.effectomeCell.textContent = "Loading fitted weights…";
  drawEffectome();
  resetDynamics();
  clearForecast(`Loading ${methodLabel(requested)}…`);
  ui.methodStatus.textContent = "";
  try {
    const data = await getJson("/api/worm", { worm: state.worm.id, ...methodQuery(requested) }, controller.signal);
    if (state.wormRequest !== controller) return;
    const sample = origin()?.sample;
    const position = data.origins.findIndex((entry) => entry.sample === sample);
    if (position < 0 || data.neurons.some((entry, index) => entry.id !== state.worm.neurons[index]?.id)
        || data.neurons.length !== state.worm.neurons.length) {
      throw new Error("The selected method uses a different ROI order or forecast grid.");
    }
    state.worm = data;
    state.originIndex = position;
    state.method = requested;
    if (state.comparator === requested) state.comparator = previous;
    renderNeurons();
    persistMethods();
  } catch (error) {
    if (state.wormRequest === controller && !controller.signal.aborted) {
      ui.methodStatus.textContent = error.message;
    }
  } finally {
    if (state.wormRequest === controller) {
      state.wormRequest = null;
      renderMethodOptions();
      updateOrigin(state.originIndex);
    }
  }
}

async function loadWorm(id) {
  cancelForecast();
  state.wormRequest?.abort();
  const controller = new AbortController();
  state.wormRequest = controller;
  state.worm = null;
  state.originIndex = 0;
  state.effectome = null;
  state.comparisonEffectome = null;
  state.matrixCell = null;
  ui.comparisonStatus.hidden = true;
  configureMethods(id);
  ui.dynamicsMotif.replaceChildren(new Option("Choose a motif", ""));
  ui.dynamicsExploratory.checked = false;
  resetDynamics();
  ui.effectomeCell.textContent = "Waiting for a fitted forecast.";
  setEffectomeZoom("1");
  state.zoom = { "3d": defaultZoom, "2d": defaultZoom };
  state.off.clear();
  state.groups = [];
  ui.origin.disabled = ui.previous.disabled = ui.next.disabled = ui.linkedOnly.disabled = true;
  ui.search.disabled = ui.restore.disabled = ui.save.disabled = ui.groupName.disabled = true;
  ui.search.value = ui.groupStatus.textContent = ui.observedMotif.textContent = ui.count.textContent = "";
  ui.originLabel.textContent = "Loading origins…";
  ui.neurons.replaceChildren();
  ui.legend.replaceChildren();
  renderGroups();
  drawTrajectory();
  clearForecast("Loading worm…");
  try {
    const worm = await getJson("/api/worm", { worm: id, ...methodQuery() }, controller.signal);
    if (state.wormRequest !== controller) return;
    state.wormRequest = null;
    state.worm = worm;
    renderMethodOptions();
    state.groups = loadGroups();
    ui.dynamicsMotif.append(...worm.motifs.map((motif, index) => new Option(motif, index)));
    ui.origin.disabled = ui.search.disabled = ui.linkedOnly.disabled = false;
    ui.origin.max = worm.origins.length - 1;
    renderNeurons();
    renderGroups();
    renderLegend();
    updateSelectionCount();
    updateOrigin(0);
  } catch (error) {
    if (state.wormRequest === controller && !controller.signal.aborted) {
      state.wormRequest = null;
      ui.originLabel.textContent = "Origins unavailable";
      setStatus(error.message, true);
      ui.effectomeCell.textContent = "Fitted weights unavailable.";
    }
  }
}

async function initialize() {
  try {
    state.run = await getJson("/api/run");
    ui.run.textContent = `Run ${state.run.run_id}`;
    ui.worm.replaceChildren(...state.run.worms.map((worm) => new Option(worm.label, worm.id)));
    if (!state.run.worms.length) {
      setStatus("No completed worm forecasts in this run.", true);
      return;
    }
    ui.worm.disabled = false;
    await loadWorm(ui.worm.value);
  } catch (error) {
    setStatus(error.message, true);
  }
}

ui.worm.addEventListener("change", () => loadWorm(ui.worm.value));
ui.method.addEventListener("change", changeMethod);
ui.compareMethod.addEventListener("change", () => {
  state.comparator = ui.compareMethod.value;
  persistMethods();
  queueForecast(false);
});
ui.origin.addEventListener("input", () => updateOrigin(Number(ui.origin.value)));
ui.previous.addEventListener("click", () => updateOrigin(state.originIndex - 1));
ui.next.addEventListener("click", () => updateOrigin(state.originIndex + 1));
ui.search.addEventListener("input", renderNeurons);
ui.linkedOnly.addEventListener("change", renderNeurons);
ui.restore.addEventListener("click", () => setOff([]));
ui.saveGroup.addEventListener("submit", saveGroup);
ui.apply.addEventListener("click", () => {
  const group = state.groups.find((option) => option.name === ui.groups.value);
  if (group) setOff(group.ids);
});
ui.delete.addEventListener("click", deleteGroup);
ui.dynamicsForm.addEventListener("submit", runDynamics);
ui.dynamicsMotif.addEventListener("change", resetDynamics);
ui.dynamicsExploratory.addEventListener("change", resetDynamics);
ui.dynamicsLead.addEventListener("input", () => selectDynamicsLead(Number(ui.dynamicsLead.value)));
ui.dynamicsCanvas.addEventListener("click", pickDynamicsLead);
ui.effectomeLag.addEventListener("change", () => {
  if (!state.effectome || !state.effectomeResponse) return;
  const { result } = state.effectomeResponse;
  const compared = state.comparisonEffectome ? state.effectomeResponse.compared : null;
  showEffectome(result, compared);
  if (compared && !ui.comparisonResults.hidden) renderComparison(result, compared);
});
ui.effectomeZoom.addEventListener("change", () => setEffectomeZoom(ui.effectomeZoom.value));
ui.effectomeReset.addEventListener("click", () => setEffectomeZoom("1"));
for (const canvas of [ui.effectomeCanvas, ui.comparisonCanvas]) {
  canvas.addEventListener("pointermove", (event) => {
    if (event.pointerType !== "touch") inspectEffectomePointer(event);
  });
  canvas.addEventListener("click", inspectEffectomePointer);
  canvas.addEventListener("keydown", (event) => {
    const geometry = canvas === ui.comparisonCanvas ? state.comparisonGeometry : state.matrixGeometry;
    if (!geometry) return;
    const direction = {
      ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1],
    }[event.key];
    if (!direction) return;
    event.preventDefault();
    const [row, column] = state.matrixCell ?? [0, 0];
    const clamp = (index) => Math.max(0, Math.min(state.worm.neurons.length - 1, index));
    inspectEffectomeCell(clamp(row + direction[0]), clamp(column + direction[1]));
    revealEffectomeCell();
  });
}
ui.view3d.addEventListener("click", () => setTrajectoryView("3d"));
ui.view2d.addEventListener("click", () => setTrajectoryView("2d"));
ui.zoomOut.addEventListener("click", () => zoomTrajectory(1 / zoomStep));
ui.zoomIn.addEventListener("click", () => zoomTrajectory(zoomStep));
ui.resetView.addEventListener("click", resetTrajectory);
ui.canvas.addEventListener("pointerdown", startRotation);
ui.canvas.addEventListener("pointermove", moveRotation);
ui.canvas.addEventListener("lostpointercapture", stopRotation);
ui.canvas.addEventListener("click", pickOrigin);
ui.canvas.addEventListener("wheel", wheelZoom, { passive: false });
ui.canvas.addEventListener("keydown", (event) => {
  if (!state.worm || event.ctrlKey || event.metaKey) return;
  if (["+", "=", "-"].includes(event.key)) {
    event.preventDefault();
    zoomTrajectory(event.key === "-" ? 1 / zoomStep : zoomStep);
    return;
  }
  if (state.trajectoryView !== "3d") return;
  const direction = {
    ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1],
  }[event.key];
  if (!direction) return;
  event.preventDefault();
  rotateTrajectory(state.camera.yaw + direction[0] * 0.12, state.camera.pitch + direction[1] * 0.12);
});
if ("ResizeObserver" in window) {
  new ResizeObserver(drawTrajectory).observe(ui.canvas);
  const matrixObserver = new ResizeObserver(drawEffectome);
  matrixObserver.observe(ui.effectomeViewport);
  matrixObserver.observe(ui.comparisonViewport);
  new ResizeObserver(drawDynamicsTimeline).observe(ui.dynamicsCanvas);
} else {
  window.addEventListener("resize", drawTrajectory);
  window.addEventListener("resize", drawEffectome);
  window.addEventListener("resize", drawDynamicsTimeline);
}

initialize();
