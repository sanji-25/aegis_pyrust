/* global fetch, document, window, requestAnimationFrame, cancelAnimationFrame, HTMLElement, EventSource */

const $ = (id) => document.getElementById(id);
const form = $("score-form");
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const narrowInspector = window.matchMedia("(max-width: 980px)");

const DECISIONS = {
  APPROVE: { label: "Approved", tone: "approve", title: "Low risk" },
  REVIEW: { label: "In review", tone: "review", title: "Needs a closer look" },
  DECLINE: { label: "Declined", tone: "decline", title: "High risk" },
};

const STATUSES = {
  PENDING: "Pending",
  APPROVED_BY_ANALYST: "Approved by analyst",
  CONFIRMED_FRAUD: "Confirmed fraud",
};

const FILTERS = [
  { value: "ALL", label: "All" },
  { value: "REVIEW", label: "In review" },
  { value: "DECLINE", label: "Declined" },
  { value: "APPROVE", label: "Approved" },
];

const CHANNELS = {
  card_present: "Card present",
  online: "Online",
  transfer: "Transfer",
  atm: "ATM",
};

const AVATAR_HUES = [228, 190, 156, 268, 328, 206];
const RING_RADIUS = 52;
const RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS;
const HISTORY_LIMIT = 50;
const STREAM_WINDOW_MS = 5000;

const state = {
  model: null,
  demoCases: [],
  cases: [],
  historyTotal: 0,
  selectedCaseId: null,
  queueFilter: "ALL",
  stats: { total: 0, approved: 0, review: 0, declined: 0, recent: [], feedback: {} },
  engineStatus: "loading",
  loaded: false,
  loading: false,
  seeding: false,
  resolving: false,
  drawerOpen: false,
  drawerTrigger: null,
  toastTimer: null,
  webCounter: 0,
};

const stream = {
  active: false,
  source: null,
  latencies: [],
  timestamps: [],
  refreshTimer: null,
};

/* Helpers ----------------------------------------------------------------- */

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[character]));
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
  });
  const text = await response.text();
  let body = null;
  if (text) {
    try {
      body = JSON.parse(text);
    } catch {
      body = null;
    }
  }
  if (!response.ok) {
    throw new Error((body && body.error) || `Request failed with status ${response.status}.`);
  }
  return body;
}

function clamp01(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return 0;
  return Math.max(0, Math.min(1, number));
}

function normalizeDecision(value) {
  return Object.prototype.hasOwnProperty.call(DECISIONS, value) ? value : "REVIEW";
}

function normalizeStatus(value) {
  return Object.prototype.hasOwnProperty.call(STATUSES, value) ? value : "PENDING";
}

function formatInteger(value) {
  const number = Number(value);
  return Number.isFinite(number) ? Math.round(number).toLocaleString("en-US") : "—";
}

function formatFixed(value, digits) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : "—";
}

function formatWholePercent(value) {
  const number = Number(value);
  return Number.isFinite(number) ? `${(number * 100).toFixed(1)}%` : "—";
}

function formatThreshold(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(3) : "—";
}

function formatRisk(value) {
  const percentage = clamp01(value) * 100;
  if (percentage >= 99.95) return "100%";
  if (percentage === 0) return "0.00%";
  if (percentage < 0.01) return "<0.01%";
  if (percentage < 1) return `${percentage.toFixed(2)}%`;
  return `${percentage.toFixed(1)}%`;
}

function formatAmount(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return number.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function formatClock(unixMilliseconds) {
  const date = new Date(Number(unixMilliseconds) || Date.now());
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function formatClockShort(unixMilliseconds) {
  const date = new Date(Number(unixMilliseconds) || Date.now());
  return date.toLocaleTimeString([], { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function channelLabel(channel) {
  return CHANNELS[String(channel || "").toLowerCase()] || "Payment";
}

function initials(name) {
  const words = String(name || "").trim().split(/\s+/).filter(Boolean);
  if (words.length === 0) return "—";
  const first = words[0][0] || "";
  const second = words.length > 1 ? words[1][0] : (words[0][1] || "");
  return `${first}${second}`.toUpperCase();
}

function avatarHue(name) {
  let hash = 0;
  for (const character of String(name || "")) {
    hash = (hash * 31 + character.charCodeAt(0)) % 9973;
  }
  return AVATAR_HUES[hash % AVATAR_HUES.length];
}

function transactionMeta(transaction) {
  if (!transaction) return "";
  const home = String(transaction.home_country || "").toUpperCase();
  const merchant = String(transaction.merchant_country || "").toUpperCase();
  const route = home !== merchant ? `${home} → ${merchant}` : home;
  return [channelLabel(transaction.channel), route].filter(Boolean).join(" · ") || "Recorded payment";
}

function getCaseById(caseId) {
  return state.cases.find((caseItem) => caseItem.id === caseId) || null;
}

/* Status, controls and feedback ------------------------------------------- */

function setEngineStatus(status) {
  state.engineStatus = status;

  const pill = $("engine-pill");
  pill.dataset.state = status;
  $("engine-pill-text").textContent = status === "online" ? "Live engine" : status === "offline" ? "Engine offline" : "Connecting";

  const dot = $("sidebar-status-dot");
  dot.dataset.state = status;
  $("sidebar-status-text").textContent = status === "online" ? "Engine online" : status === "offline" ? "Engine offline" : "Connecting";
  $("sidebar-status-sub").textContent = status === "online" ? "Persistent risk engine connected" : status === "offline" ? "Run make dev and reload" : "Checking scoring API";
}

function updateActionButtons() {
  const unavailable = !state.loaded || state.loading || state.engineStatus !== "online";
  $("open-drawer-btn").disabled = unavailable;
  $("rescore-btn").disabled = unavailable;
  $("submit-score-btn").disabled = unavailable;
  $("stream-toggle").disabled = unavailable;
}

function setLoading(busy) {
  state.loading = busy;
  updateActionButtons();
}

function setSubmitBusy(busy) {
  const button = $("submit-score-btn");
  button.classList.toggle("is-loading", busy);
  button.setAttribute("aria-busy", String(busy));
  const label = button.querySelector(".btn-label");
  if (label) label.textContent = busy ? "Scoring…" : "Run assessment";
}

function setRescoreBusy(busy) {
  const button = $("rescore-btn");
  button.classList.toggle("is-loading", busy);
  button.setAttribute("aria-busy", String(busy));
  const label = button.querySelector(".btn-label");
  if (label) label.textContent = busy ? "Scoring…" : "Re-run samples";
}

function clearDrawerError() {
  const errorBox = $("drawer-error");
  errorBox.hidden = true;
  errorBox.textContent = "";
}

function showDrawerError(message) {
  const errorBox = $("drawer-error");
  errorBox.textContent = message;
  errorBox.hidden = false;
}

function showToast(title, text, tone = "success") {
  const toast = $("toast");
  $("toast-title").textContent = title;
  $("toast-text").textContent = text || "";
  $("toast-icon").textContent = tone === "error" ? "!" : "✓";
  toast.dataset.tone = tone;
  toast.hidden = false;

  requestAnimationFrame(() => toast.classList.add("is-visible"));
  window.clearTimeout(state.toastTimer);
  state.toastTimer = window.setTimeout(() => {
    toast.classList.remove("is-visible");
    window.setTimeout(() => {
      if (!toast.classList.contains("is-visible")) toast.hidden = true;
    }, reduceMotion ? 0 : 280);
  }, 3400);
}

function startClock() {
  const tick = () => {
    const time = new Date().toLocaleTimeString("en-GB", {
      timeZone: "UTC",
      hour12: false,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
    $("topbar-clock").textContent = `${time} UTC`;
  };
  tick();
  window.setInterval(tick, 1000);
}

/* Live stream ------------------------------------------------------------- */

function updateStreamMetrics() {
  const now = Date.now();
  stream.timestamps = stream.timestamps.filter((time) => now - time <= STREAM_WINDOW_MS);
  const rate = stream.timestamps.length / (STREAM_WINDOW_MS / 1000);
  $("stream-rate").textContent = `${rate.toFixed(1)} tx/s`;
  if (stream.latencies.length > 0) {
    const sorted = [...stream.latencies].sort((left, right) => left - right);
    const index = Math.max(0, Math.min(sorted.length - 1, Math.ceil(sorted.length * 0.95) - 1));
    $("stream-latency").textContent = `p95 ${formatInteger(sorted[index])} µs`;
  } else {
    $("stream-latency").textContent = "p95 — µs";
  }
}

function updateStreamUI() {
  const button = $("stream-toggle");
  button.classList.toggle("is-active", stream.active);
  button.setAttribute("aria-pressed", String(stream.active));
  $("stream-pill").hidden = !stream.active;
  if (stream.active) {
    updateStreamMetrics();
  } else {
    stream.latencies = [];
    stream.timestamps = [];
  }
}

function closeEventSource() {
  if (stream.source) {
    stream.source.close();
    stream.source = null;
  }
}

function scheduleStreamRefresh() {
  window.clearTimeout(stream.refreshTimer);
  stream.refreshTimer = window.setTimeout(async () => {
    try {
      await Promise.all([refreshStats(), loadHistory()]);
    } catch {
      /* transient refresh errors are ignored; the next event retries */
    }
  }, 120);
}

function openEventSource() {
  closeEventSource();
  if (typeof EventSource === "undefined") return;
  const source = new EventSource("/api/stream");
  source.addEventListener("transaction", (event) => {
    let payload;
    try {
      payload = JSON.parse(event.data);
    } catch {
      return;
    }
    if (!payload || !payload.transaction_id) return;
    stream.timestamps.push(Date.now());
    const latency = Number(payload.latency_us);
    if (Number.isFinite(latency)) {
      stream.latencies.push(latency);
      if (stream.latencies.length > 200) stream.latencies.shift();
    }
    updateStreamMetrics();
    scheduleStreamRefresh();
  });
  source.onerror = () => {
    /* EventSource reconnects automatically while the stream toggle is on. */
  };
  stream.source = source;
}

async function toggleLiveStream() {
  if (state.engineStatus !== "online" || !state.loaded) return;

  if (stream.active) {
    stream.active = false;
    updateStreamUI();
    closeEventSource();
    try {
      await api("/api/simulate", { method: "POST", body: JSON.stringify({ action: "stop" }) });
    } catch (error) {
      showToast("Stream stop failed", error.message || "The simulator did not stop.", "error");
      return;
    }
    showToast("Live stream stopped", "Simulated traffic is paused. Stored decisions stay in the queue.");
    return;
  }

  try {
    await api("/api/simulate", { method: "POST", body: JSON.stringify({ action: "start", interval_ms: 1100 }) });
    stream.active = true;
    stream.latencies = [];
    stream.timestamps = [];
    openEventSource();
    updateStreamUI();
    showToast("Live stream started", "Simulated payments and card-testing bursts arrive in real time.");
  } catch (error) {
    showToast("Could not start the stream", error.message || "The simulator did not start.", "error");
  }
}

/* KPI cards and model health --------------------------------------------- */

function animateCount(element, target, duration = 460) {
  const to = Math.max(0, Math.round(Number(target) || 0));
  const from = Number(element.dataset.value || 0);
  element.dataset.value = String(to);

  if (element._raf) cancelAnimationFrame(element._raf);
  if (reduceMotion || from === to) {
    element.textContent = formatInteger(to);
    return;
  }

  const started = performance.now();
  const step = (now) => {
    const progress = Math.min(1, (now - started) / duration);
    const eased = 1 - Math.pow(1 - progress, 3);
    element.textContent = formatInteger(Math.round(from + (to - from) * eased));
    if (progress < 1) element._raf = requestAnimationFrame(step);
  };
  element._raf = requestAnimationFrame(step);
}

function setShare(bar, textElement, count, total) {
  const share = total > 0 ? (Number(count) / total) * 100 : 0;
  bar.style.width = `${Math.max(0, Math.min(100, share))}%`;
  textElement.textContent = total > 0 ? `${Math.round(share)}% of scored` : "No decisions yet";
}

function renderSparkline(recent) {
  const spark = $("kpi-spark");
  const entries = [...(Array.isArray(recent) ? recent : [])].slice(0, 8).reverse();

  if (entries.length === 0) {
    spark.innerHTML = [24, 42, 30, 56, 38, 66, 48, 72]
      .map((height) => `<span class="spark-bar is-empty" style="height:${height}%"></span>`)
      .join("");
    return;
  }

  spark.innerHTML = entries.map((entry) => {
    const tone = DECISIONS[normalizeDecision(entry.decision)].tone;
    const height = Math.round(12 + clamp01(entry.risk_score) * 88);
    return `<span class="spark-bar spark-${tone}" style="height:${height}%"></span>`;
  }).join("");
}

function renderFeedback(feedback) {
  const data = feedback || {};
  const resolved = Number(data.resolved) || 0;
  const precision = data.review_precision;
  const overrideRate = data.override_rate;

  $("kpi-precision").textContent = precision === null || precision === undefined ? "—" : `${(Number(precision) * 100).toFixed(1)}%`;
  $("kpi-precision-sub").textContent = resolved > 0 ? `Confirmed fraud across ${formatInteger(resolved)} resolved` : "No analyst decisions yet";
  $("kpi-overrides").textContent = formatInteger(data.approved_by_analyst || 0);
  $("kpi-overrides-sub").textContent = overrideRate === null || overrideRate === undefined
    ? "Marked legitimate after review"
    : `${(Number(overrideRate) * 100).toFixed(1)}% of resolved cases`;
  $("kpi-confirmed").textContent = formatInteger(data.confirmed_fraud || 0);
  $("kpi-pending").textContent = formatInteger(data.pending || 0);
}

function renderKpis(stats) {
  const total = Number(stats.total) || 0;
  const approved = Number(stats.approved) || 0;
  const review = Number(stats.review) || 0;
  const declined = Number(stats.declined) || 0;

  animateCount($("kpi-total"), total);
  animateCount($("kpi-approved"), approved);
  animateCount($("kpi-review"), review);
  animateCount($("kpi-declined"), declined);

  setShare($("kpi-approved-bar"), $("kpi-approved-share"), approved, total);
  setShare($("kpi-review-bar"), $("kpi-review-share"), review, total);
  setShare($("kpi-declined-bar"), $("kpi-declined-share"), declined, total);
  renderSparkline(stats.recent);
  renderFeedback(stats.feedback || {});
  $("nav-queue-count").textContent = String(state.cases.length);
}

function renderModelUI(model) {
  state.model = model;
  const version = model.model_version || "—";
  const test = (model.metrics && model.metrics.test) || {};
  const review = test.review || {};
  const decline = test.decline || {};
  const training = model.training || {};

  $("sidebar-model").textContent = `Model v${version}`;
  $("model-pill").textContent = `v${version}`;
  $("inspector-model").textContent = `v${version}`;

  $("metric-auc").textContent = formatFixed(test.roc_auc, 3);
  $("metric-pr-auc").textContent = formatFixed(test.pr_auc, 3);
  $("metric-recall").textContent = formatWholePercent(review.recall);
  $("metric-fpr").textContent = formatWholePercent(review.false_positive_rate);

  const setMeter = (id, percent) => {
    $(id).style.width = `${Math.max(0, Math.min(100, Number(percent) || 0))}%`;
  };
  setMeter("meter-auc", clamp01(test.roc_auc) * 100);
  setMeter("meter-pr-auc", clamp01(test.pr_auc) * 100);
  setMeter("meter-recall", clamp01(review.recall) * 100);
  setMeter("meter-fpr", clamp01(review.false_positive_rate) * 100);

  $("threshold-review").textContent = formatThreshold(model.thresholds && model.thresholds.review);
  $("threshold-review-sub").textContent = `Precision ${formatWholePercent(review.precision)} · Recall ${formatWholePercent(review.recall)}`;
  $("threshold-decline").textContent = formatThreshold(model.thresholds && model.thresholds.decline);
  $("threshold-decline-sub").textContent = `Precision ${formatWholePercent(decline.precision)} · Recall ${formatWholePercent(decline.recall)}`;

  const architecture = training.architecture ? `<strong>${escapeHtml(training.architecture)}</strong> network. ` : "";
  $("performance-note").innerHTML = `${architecture}Fit on <strong>${formatInteger(training.fit_samples)}</strong> rows at a <strong>${formatWholePercent(training.fraud_rate)}</strong> fraud base rate. Evaluated on <strong>${formatInteger(test.samples)}</strong> held-out rows.`;
}

/* Decision queue ---------------------------------------------------------- */

function historyToCase(item) {
  const result = item.result || {};
  const transaction = item.transaction || {};
  const demo = state.demoCases.find((entry) => entry.transaction && entry.transaction.transaction_id === result.transaction_id);
  const transactionId = result.transaction_id || transaction.transaction_id;
  return {
    id: transactionId,
    name: demo ? demo.name : `${channelLabel(transaction.channel)} payment`,
    description: demo ? demo.description : "Recorded by the Aegis scoring engine.",
    customer: result.customer || (demo && demo.customer) || "Guest cardholder",
    merchant: result.merchant || (demo && demo.merchant) || "Unknown merchant",
    transaction,
    result,
    isCustom: !demo,
  };
}

function filterCounts() {
  const counts = { ALL: state.cases.length, APPROVE: 0, REVIEW: 0, DECLINE: 0 };
  for (const caseItem of state.cases) {
    if (caseItem.result) counts[normalizeDecision(caseItem.result.decision)] += 1;
  }
  return counts;
}

function renderFilters() {
  const counts = filterCounts();
  $("queue-filters").innerHTML = FILTERS.map((filter) => {
    const active = state.queueFilter === filter.value;
    return `<button type="button" class="filter-chip${active ? " is-active" : ""}" data-filter="${filter.value}" aria-pressed="${active}">${filter.label}<span>${counts[filter.value]}</span></button>`;
  }).join("");
}

function filteredCases() {
  if (state.queueFilter === "ALL") return state.cases;
  return state.cases.filter((caseItem) => caseItem.result && normalizeDecision(caseItem.result.decision) === state.queueFilter);
}

function resolvedMarkup(status) {
  if (status === "APPROVED_BY_ANALYST") {
    return '<span class="q-status q-status-approve" title="Approved by analyst" aria-label="Approved by analyst">✓</span>';
  }
  if (status === "CONFIRMED_FRAUD") {
    return '<span class="q-status q-status-fraud" title="Confirmed fraud" aria-label="Confirmed fraud">!</span>';
  }
  return "";
}

function queueRowTemplate(caseItem, index) {
  const transaction = caseItem.transaction || {};
  const result = caseItem.result;
  const selected = caseItem.id === state.selectedCaseId;
  const hue = avatarHue(caseItem.customer);
  let riskMarkup = '<span class="q-risk-pending">Pending</span>';
  let decisionMarkup = '<span class="badge badge-pending">Not scored</span>';

  if (result) {
    const decision = normalizeDecision(result.decision);
    const meta = DECISIONS[decision];
    const probability = clamp01(result.risk_score);
    const width = probability > 0 ? Math.max(probability * 100, 2) : 0;
    const status = normalizeStatus(result.status);
    riskMarkup = `<span class="q-risk-value">${formatRisk(probability)}</span><span class="q-risk-bar" aria-hidden="true"><i class="fill-${meta.tone}" style="width:${width.toFixed(1)}%"></i></span>`;
    decisionMarkup = `<span class="badge badge-${meta.tone}">${meta.label}</span>${resolvedMarkup(status)}`;
  }

  return `
    <button type="button" class="queue-row${selected ? " is-selected" : ""}" data-case-id="${escapeHtml(caseItem.id)}" aria-pressed="${selected}" style="--i:${index}">
      <span class="q-identity">
        <span class="avatar avatar-sm" style="--avatar-hue:${hue}" aria-hidden="true">${escapeHtml(initials(caseItem.customer))}</span>
        <span class="q-identity-copy"><strong title="${escapeHtml(caseItem.customer)}">${escapeHtml(caseItem.customer)}</strong><span>${escapeHtml(transaction.transaction_id || result && result.transaction_id || caseItem.id)}</span></span>
      </span>
      <span class="q-merchant"><strong title="${escapeHtml(caseItem.merchant)}">${escapeHtml(caseItem.merchant)}</strong><span>${escapeHtml(transactionMeta(transaction))}</span></span>
      <span class="q-amount">$${formatAmount(transaction.amount)}</span>
      <span class="q-risk">${riskMarkup}</span>
      <span class="q-decision">${decisionMarkup}<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="m6.2 3.8 4.2 4.2-4.2 4.2" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg></span>
    </button>`;
}

function queueEmptyTemplate() {
  if (state.queueFilter !== "ALL") {
    const active = FILTERS.find((filter) => filter.value === state.queueFilter);
    return `
      <div class="queue-empty">
        <div class="queue-empty-icon" aria-hidden="true">∅</div>
        <strong>No cases in this view</strong>
        <span>There are no ${escapeHtml((active ? active.label : "matching").toLowerCase())} decisions in the stored history yet.</span>
        <button type="button" class="btn btn-ghost btn-sm" data-action="clear-filter">Show all cases</button>
      </div>`;
  }

  return `
    <div class="queue-empty">
      <div class="queue-empty-icon" aria-hidden="true">∅</div>
      <strong>No cases yet</strong>
      <span>New assessments will appear here after you score them.</span>
    </div>`;
}

function renderQueue() {
  const total = state.cases.length;
  const visible = filteredCases();
  renderFilters();
  $("nav-queue-count").textContent = String(total);

  if (state.seeding) {
    $("queue-sub").textContent = "Scoring sample cases…";
  } else if (state.queueFilter === "ALL") {
    const stored = Math.max(Number(state.historyTotal) || 0, total);
    $("queue-sub").textContent = stored > total
      ? `${total} of ${formatInteger(stored)} stored cases · newest first`
      : `${total} ${total === 1 ? "case" : "cases"} in stored history`;
  } else {
    const active = FILTERS.find((filter) => filter.value === state.queueFilter);
    $("queue-sub").textContent = `${visible.length} of ${total} shown · ${active ? active.label : "filtered"}`;
  }

  if (visible.length === 0) {
    $("queue-list").innerHTML = queueEmptyTemplate();
    return;
  }

  $("queue-list").innerHTML = visible.map((caseItem, index) => queueRowTemplate(caseItem, index)).join("");
}

function updateQueueSelection() {
  document.querySelectorAll(".queue-row").forEach((row) => {
    const selected = row.dataset.caseId === state.selectedCaseId;
    row.classList.toggle("is-selected", selected);
    row.setAttribute("aria-pressed", String(selected));
  });
}

function revealInspectorOnNarrow() {
  if (!narrowInspector.matches) return;
  window.setTimeout(() => {
    const inspector = $("inspector");
    const rect = inspector.getBoundingClientRect();
    if (rect.top < 68 || rect.top > window.innerHeight * 0.72) {
      inspector.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
    }
  }, 90);
}

function selectCase(caseId, options = {}) {
  const target = getCaseById(caseId);
  if (!target) return;
  state.selectedCaseId = caseId;
  updateQueueSelection();
  renderInspector();
  if (options.scroll) revealInspectorOnNarrow();
}

let historyRequest = 0;
async function loadHistory(selectId) {
  const request = ++historyRequest;
  const response = await api(`/api/transactions?limit=${HISTORY_LIMIT}`);
  if (request !== historyRequest) return;
  const items = Array.isArray(response && response.items) ? response.items : [];
  state.historyTotal = Number(response && response.total) || items.length;
  state.cases = items.map(historyToCase);
  const wanted = selectId || state.selectedCaseId;
  if (wanted && state.cases.some((caseItem) => caseItem.id === wanted)) {
    state.selectedCaseId = wanted;
  } else {
    state.selectedCaseId = state.cases[0] ? state.cases[0].id : null;
  }
  renderQueue();
  renderInspector();
}

/* Case inspector ---------------------------------------------------------- */

function placeholderTemplate({ loading, title, text, action = "" }) {
  return `
    <div class="inspector-placeholder">
      <div class="placeholder-orbit${loading ? "" : " is-static"}" aria-hidden="true"><span></span></div>
      <strong>${escapeHtml(title)}</strong>
      <p>${escapeHtml(text)}</p>
      ${action}
    </div>`;
}

function decisionSentence(decision, risk, thresholds) {
  const review = formatThreshold(thresholds.review);
  const decline = formatThreshold(thresholds.decline);
  if (decision === "APPROVE") {
    return {
      title: "Low risk",
      description: `Risk of ${formatRisk(risk)} is below the review threshold of ${review}. Behaviour matches the cardholder's usual pattern.`,
    };
  }
  if (decision === "DECLINE") {
    return {
      title: "High risk",
      description: `Risk of ${formatRisk(risk)} is above the decline threshold of ${decline}. Stop the payment and review the account before any further action.`,
    };
  }
  return {
    title: "Needs a closer look",
    description: `Risk of ${formatRisk(risk)} sits in the review band. Check the top factors and contact the cardholder before you fulfil the order.`,
  };
}

function bandMarkup(result, risk) {
  const thresholds = result.thresholds || {};
  const review = clamp01(thresholds.review);
  const decline = Math.max(review, clamp01(thresholds.decline));
  const widths = [review * 100, (decline - review) * 100, (1 - decline) * 100];
  return `
    <div class="decision-band">
      <div class="band-rail" aria-hidden="true">
        <span class="band band-approve" style="width:${widths[0].toFixed(2)}%"></span>
        <span class="band band-review" style="width:${widths[1].toFixed(2)}%"></span>
        <span class="band band-decline" style="width:${widths[2].toFixed(2)}%"></span>
        <span class="band-marker" style="left:${(clamp01(risk) * 100).toFixed(2)}%"></span>
      </div>
      <div class="band-labels">
        <span>0</span>
        <span>Review ${formatThreshold(thresholds.review)}</span>
        <span>Decline ${formatThreshold(thresholds.decline)}</span>
        <span>1</span>
      </div>
    </div>`;
}

function factorMarkup(factors) {
  if (factors.length === 0) {
    return '<div class="signal-empty">No factor details were returned for this score.</div>';
  }
  const impacts = factors.map((factor) => {
    const impact = Number(factor.impact);
    return Number.isFinite(impact) ? impact : null;
  });
  const maxImpact = Math.max(...impacts.map((impact) => (impact === null ? 0 : Math.abs(impact))), 0);

  return factors.map((factor, index) => {
    const impact = impacts[index];
    const finite = impact !== null;
    const isDecrease = finite ? (impact < 0 || String(factor.direction || "").toLowerCase() === "decreases") : false;
    const tone = isDecrease ? "down" : "up";
    const absolute = finite ? Math.abs(impact) : 0;
    const value = finite ? `${isDecrease ? "-" : "+"}${absolute.toFixed(2)}` : "—";
    const width = finite && maxImpact > 0 ? Math.max((absolute / maxImpact) * 100, 4) : 0;
    const label = factor.label || "Risk factor";
    const order = String(index + 1).padStart(2, "0");
    return `
      <div class="signal-item">
        <div class="signal-top">
          <span class="signal-index">${order}</span>
          <span class="signal-name" title="${escapeHtml(label)}">${escapeHtml(label)}</span>
          <span class="signal-impact signal-impact-${tone}">${value}</span>
        </div>
        <div class="signal-track"><span class="signal-fill signal-fill-${tone}" style="width:${width.toFixed(1)}%; --bar-width:${width.toFixed(1)}%; --i:${index}"></span></div>
      </div>`;
  }).join("");
}

function pendingTemplate(caseItem) {
  return placeholderTemplate({
    loading: false,
    title: "Not scored yet",
    text: `${caseItem.name} is queued for scoring but has no decision yet.`,
    action: '<button type="button" class="btn btn-primary btn-sm" data-action="score-case">Score this case</button>',
  });
}

function resolutionMarkup(caseItem) {
  const result = caseItem.result;
  const decision = normalizeDecision(result.decision);
  const status = normalizeStatus(result.status);

  if (status === "APPROVED_BY_ANALYST") {
    return `
      <div class="resolution-bar is-resolved">
        <div class="resolution-copy">
          <span class="mini-label">Analyst disposition</span>
          <p><span class="badge badge-approve">Approved by analyst</span> Marked legitimate${result.resolved_at_unix_ms ? ` at ${formatClockShort(result.resolved_at_unix_ms)} UTC` : ""}.</p>
        </div>
      </div>`;
  }
  if (status === "CONFIRMED_FRAUD") {
    return `
      <div class="resolution-bar is-resolved">
        <div class="resolution-copy">
          <span class="mini-label">Analyst disposition</span>
          <p><span class="badge badge-decline">Confirmed fraud</span> Recorded${result.resolved_at_unix_ms ? ` at ${formatClockShort(result.resolved_at_unix_ms)} UTC` : ""}.</p>
        </div>
      </div>`;
  }
  if (decision !== "REVIEW") return "";

  const busy = state.resolving ? " disabled" : "";
  return `
    <div class="resolution-bar">
      <div class="resolution-copy">
        <span class="mini-label">Analyst disposition</span>
        <p>Check the factors, then record what this case really is. Your decision updates live precision and override KPIs.</p>
      </div>
      <div class="resolution-actions">
        <button type="button" class="btn btn-approve btn-sm" data-action="resolve-approve"${busy}>Approve case</button>
        <button type="button" class="btn btn-danger btn-sm" data-action="resolve-fraud"${busy}>Confirm fraud</button>
      </div>
    </div>`;
}

function inspectorTemplate(caseItem) {
  const result = caseItem.result;
  const transaction = caseItem.transaction || {};
  const thresholds = result.thresholds || {};
  const decision = normalizeDecision(result.decision);
  const meta = DECISIONS[decision];
  const risk = clamp01(result.risk_score);
  const percentage = Math.round(risk * 100);
  const targetOffset = RING_CIRCUMFERENCE * (1 - risk);
  const copy = decisionSentence(decision, risk, thresholds);
  const factors = Array.isArray(result.top_factors) ? result.top_factors.slice(0, 4) : [];
  const transactionId = transaction.transaction_id || result.transaction_id || caseItem.id;

  return `
    <div class="inspector-case">
    <div class="score-hero">
      <div class="ring-box">
        <svg class="risk-ring" viewBox="0 0 120 120" aria-hidden="true">
          <circle class="ring-track" cx="60" cy="60" r="${RING_RADIUS}"></circle>
          <circle class="ring-progress ring-${meta.tone}" cx="60" cy="60" r="${RING_RADIUS}" style="--ring-length:${RING_CIRCUMFERENCE.toFixed(2)}; stroke-dasharray:${RING_CIRCUMFERENCE.toFixed(2)}; stroke-dashoffset:${RING_CIRCUMFERENCE.toFixed(2)};" data-offset="${targetOffset.toFixed(2)}"></circle>
        </svg>
        <div class="ring-center"><strong>${percentage}<span>%</span></strong><small>risk</small></div>
      </div>
      <div class="score-copy">
        <span class="badge badge-${meta.tone}">${meta.label}</span>
        <h3>${escapeHtml(copy.title)}</h3>
        <p>${escapeHtml(copy.description)}</p>
      </div>
    </div>

    ${bandMarkup(result, risk)}

    ${resolutionMarkup(caseItem)}

    <div class="signals-section">
      <div class="section-row">
        <h3>Top risk factors</h3>
        <span>${factors.length} largest attributions</span>
      </div>
      <div class="signal-list">${factorMarkup(factors)}</div>
      <p class="signals-note">Exact Shapley values of the model log-odds for this prediction, computed from the tanh network. Positive values push the score toward a decline.</p>
    </div>

    <div class="inspector-foot">
      <div class="inspector-meta">
        <span title="${escapeHtml(transactionId)}">${escapeHtml(transactionId)}</span>
        <span>${formatInteger(result.latency_us)} µs · ${formatClockShort(result.scored_at_unix_ms)} · v${escapeHtml(result.model_version || "—")}</span>
      </div>
      <div class="inspector-actions">
        <button type="button" class="btn btn-ghost" data-action="score-new">New</button>
        <button type="button" class="btn btn-primary" data-action="rescore-case">Score again</button>
      </div>
    </div>
    </div>`;
}

function renderInspector() {
  const sub = $("inspector-sub");
  const body = $("inspector-body");
  const caseItem = getCaseById(state.selectedCaseId);

  if (!caseItem) {
    sub.textContent = "Pick a transaction from the queue to inspect its score.";
    body.innerHTML = placeholderTemplate({
      loading: false,
      title: "Nothing to inspect yet",
      text: "Choose a case from the queue, or run a new assessment to see its score, band and top risk factors here.",
    });
    return;
  }

  sub.textContent = `${caseItem.customer} · ${caseItem.name}`;

  if (!caseItem.result) {
    body.innerHTML = pendingTemplate(caseItem);
    return;
  }

  body.innerHTML = inspectorTemplate(caseItem);

  const ring = body.querySelector(".ring-progress");
  if (ring) {
    const target = Number(ring.dataset.offset);
    if (Number.isFinite(target)) {
      if (reduceMotion) {
        ring.style.strokeDashoffset = String(target);
      } else {
        ring.getBoundingClientRect();
        requestAnimationFrame(() => {
          ring.style.strokeDashoffset = String(target);
        });
      }
    }
  }
}

async function resolveSelected(status) {
  const selected = getCaseById(state.selectedCaseId);
  if (!selected || !selected.result || state.resolving) return;
  if (!Object.prototype.hasOwnProperty.call(STATUSES, status) || status === "PENDING") return;

  state.resolving = true;
  renderInspector();
  try {
    const updated = await api(`/api/transactions/${encodeURIComponent(selected.result.transaction_id)}/resolve`, {
      method: "POST",
      body: JSON.stringify({ status }),
    });
    selected.result = { ...selected.result, ...updated };
    state.resolving = false;
    renderQueue();
    renderInspector();
    try {
      await refreshStats();
    } catch {
      showToast("Disposition saved", "Stats could not be refreshed.", "error");
    }
    showToast(
      status === "CONFIRMED_FRAUD" ? "Fraud confirmed" : "Case approved",
      `${selected.customer} · ${STATUSES[status].toLowerCase()} recorded.`,
    );
  } catch (error) {
    state.resolving = false;
    renderInspector();
    showToast("Could not record disposition", error.message || "The resolution request failed.", "error");
  }
}

/* Activity and failure states -------------------------------------------- */

function renderActivity(recent) {
  const entries = Array.isArray(recent) ? recent.slice(0, 5) : [];
  const list = $("activity-list");

  if (entries.length === 0) {
    list.innerHTML = '<li class="activity-empty">No decisions recorded yet.</li>';
    return;
  }

  list.innerHTML = entries.map((entry, index) => {
    const decision = normalizeDecision(entry.decision);
    const meta = DECISIONS[decision];
    const linked = state.cases.find((caseItem) => caseItem.result && caseItem.result.transaction_id === entry.transaction_id);
    const fallbackTitle = String(entry.transaction_id || "").startsWith("web-") ? "Ad-hoc assessment" : (entry.transaction_id || "Transaction");
    const title = linked ? linked.customer : (entry.customer || fallbackTitle);
    const status = normalizeStatus(entry.status);
    const statusSuffix = status === "APPROVED_BY_ANALYST" ? " · analyst approved" : status === "CONFIRMED_FRAUD" ? " · fraud confirmed" : "";
    return `
      <li class="activity-item" style="--i:${index}">
        <span class="activity-dot dot-${meta.tone}" aria-hidden="true"></span>
        <div class="activity-copy">
          <strong title="${escapeHtml(title)}">${escapeHtml(title)}</strong>
          <span>${meta.label}${statusSuffix} · ${formatClock(entry.scored_at_unix_ms)}</span>
        </div>
        <span class="activity-risk tone-${meta.tone}">${formatRisk(entry.risk_score)}</span>
      </li>`;
  }).join("");
}

function renderFailure(error) {
  const message = error && error.message ? error.message : "The scoring API did not respond.";
  state.resolving = false;
  stream.active = false;
  closeEventSource();
  updateStreamUI();
  $("nav-queue-count").textContent = "0";
  $("queue-sub").textContent = "Waiting for the scoring engine";
  $("queue-list").innerHTML = placeholderTemplate({
    loading: false,
    title: "Engine is not reachable",
    text: `Start the API with make dev, then retry. Details: ${message}`,
    action: '<button type="button" class="btn btn-primary btn-sm" data-action="retry-connect">Retry connection</button>',
  });
  $("inspector-sub").textContent = "Pick a transaction from the queue to inspect its score.";
  $("inspector-body").innerHTML = placeholderTemplate({
    loading: false,
    title: "Inspector is offline",
    text: "Scores and risk factors will appear here when the scoring engine is online.",
  });
  $("model-pill").textContent = "Offline";
  $("sidebar-model").textContent = "Model —";
  $("inspector-model").textContent = "v—";
  $("metric-auc").textContent = "—";
  $("metric-pr-auc").textContent = "—";
  $("metric-recall").textContent = "—";
  $("metric-fpr").textContent = "—";
  document.querySelectorAll(".meter-fill").forEach((fill) => { fill.style.width = "0%"; });
  $("threshold-review").textContent = "—";
  $("threshold-decline").textContent = "—";
  $("performance-note").textContent = "Model metrics are not available while the engine is offline.";
  renderFeedback({});
  renderActivity([]);
}

/* Data loading ------------------------------------------------------------ */

let statsRequest = 0;
async function refreshStats() {
  const request = ++statsRequest;
  const stats = await api("/api/stats");
  if (request !== statsRequest) return;
  state.stats = stats;
  renderKpis(stats);
  renderActivity(stats.recent);
}

async function seedInitialCases() {
  setLoading(true);
  state.seeding = true;
  renderQueue();
  try {
    let lastId = null;
    for (const demo of state.demoCases) {
      const result = await api("/api/score", { method: "POST", body: JSON.stringify(demo.transaction) });
      lastId = result.transaction_id;
    }
    await refreshStats();
    state.seeding = false;
    await loadHistory(lastId);
  } catch (error) {
    state.seeding = false;
    setEngineStatus("offline");
    state.loaded = false;
    state.cases = [];
    state.selectedCaseId = null;
    renderFailure(error);
  } finally {
    state.seeding = false;
    setLoading(false);
  }
}

async function loadInitial() {
  if (state.loading) return;
  setLoading(true);
  setEngineStatus("loading");
  state.loaded = false;
  clearDrawerError();
  updateActionButtons();

  try {
    const health = await api("/api/health");
    if (!health || String(health.status || "").toLowerCase() !== "ok") {
      throw new Error("The scoring API is not healthy.");
    }
    setEngineStatus("online");

    const [model, stats, demoCases, simulator] = await Promise.all([
      api("/api/model"),
      api("/api/stats"),
      api("/api/demo-cases"),
      api("/api/simulator").catch(() => ({ running: false })),
    ]);
    renderModelUI(model);
    state.demoCases = Array.isArray(demoCases) ? demoCases : [];
    state.stats = stats || state.stats;
    state.loaded = true;
    updateActionButtons();
    renderKpis(state.stats);
    renderActivity(state.stats.recent);

    if (simulator && simulator.running) {
      stream.active = true;
      openEventSource();
    }
    updateStreamUI();

    if ((Number(state.stats.total) || 0) === 0 && state.demoCases.length > 0) {
      state.cases = state.demoCases.map((demo) => ({
        id: demo.transaction.transaction_id,
        name: demo.name,
        description: demo.description,
        customer: demo.customer,
        merchant: demo.merchant,
        transaction: demo.transaction,
        result: null,
        isCustom: false,
      }));
      await seedInitialCases();
    } else {
      state.seeding = false;
      await loadHistory();
    }
  } catch (error) {
    setEngineStatus("offline");
    state.loaded = false;
    state.cases = [];
    state.selectedCaseId = null;
    renderFailure(error);
  } finally {
    state.seeding = false;
    setLoading(false);
  }
}

async function rescoreDemoCases() {
  if (state.loading || !state.loaded || state.engineStatus !== "online") return;
  setLoading(true);
  setRescoreBusy(true);
  state.seeding = true;

  try {
    let lastId = null;
    for (const demo of state.demoCases) {
      const result = await api("/api/score", { method: "POST", body: JSON.stringify(demo.transaction) });
      lastId = result.transaction_id;
    }
    try {
      await Promise.all([refreshStats(), loadHistory(lastId)]);
    } catch (error) {
      showToast("Samples scored", "Stats could not be refreshed.", "error");
    }
    state.seeding = false;
    showToast("Sample batch re-scored", `${state.demoCases.length} new decisions were added to the stored history.`);
  } catch (error) {
    state.seeding = false;
    renderQueue();
    showToast("Sample batch failed", error.message || "Could not score the sample cases.", "error");
  } finally {
    state.seeding = false;
    setRescoreBusy(false);
    setLoading(false);
  }
}

/* Scoring drawer --------------------------------------------------------- */

function populateHours() {
  const hour = $("hour");
  if (!hour || hour.options.length > 0) return;
  for (let value = 0; value < 24; value += 1) {
    const option = document.createElement("option");
    option.value = String(value);
    option.textContent = `${String(value).padStart(2, "0")}:00`;
    hour.appendChild(option);
  }
}

function setFieldValue(fieldId, value) {
  const field = $(fieldId);
  if (field) field.value = value === null || value === undefined ? "" : String(value);
}

function updateRiskOutput() {
  const slider = $("merchant_risk_score");
  const output = $("risk-output");
  if (!slider || !output) return;
  const value = Number(slider.value);
  output.textContent = Number.isFinite(value) ? value.toFixed(2) : "0.00";
}

function updateLiveWindowFields() {
  const live = $("live_window").checked;
  for (const id of ["avg_amount_30d", "tx_count_24h", "failed_attempts_24h"]) {
    const input = $(id);
    if (!input) continue;
    input.disabled = live;
    const field = input.closest(".field");
    if (field) field.classList.toggle("is-disabled", live);
  }
  $("live-window-hint").hidden = !live;
}

function applyTransactionToForm(transaction) {
  const tx = transaction || {};
  setFieldValue("amount", tx.amount);
  setFieldValue("hour", tx.hour);
  setFieldValue("channel", tx.channel);
  setFieldValue("home_country", String(tx.home_country || "US").toUpperCase());
  setFieldValue("merchant_country", String(tx.merchant_country || "US").toUpperCase());
  setFieldValue("account_age_days", tx.account_age_days);
  setFieldValue("avg_amount_30d", tx.avg_amount_30d);
  setFieldValue("tx_count_24h", tx.tx_count_24h);
  setFieldValue("failed_attempts_24h", tx.failed_attempts_24h);
  setFieldValue("distance_from_home_km", tx.distance_from_home_km);
  setFieldValue("merchant_risk_score", tx.merchant_risk_score);
  setFieldValue("account_id", tx.account_id || "acct_guest");
  $("live_window").checked = false;
  $("new_device").checked = Boolean(tx.new_device);
  $("new_merchant").checked = Boolean(tx.new_merchant);
  updateRiskOutput();
  updateLiveWindowFields();
}

function openDrawer(transaction, context, trigger) {
  if (state.loading || !state.loaded || state.engineStatus !== "online") return;
  const layer = $("drawer-layer");
  const active = document.activeElement;
  state.drawerTrigger = trigger || (active instanceof HTMLElement ? active : null);

  form.reset();
  clearDrawerError();
  setSubmitBusy(false);
  if (transaction) applyTransactionToForm(transaction);
  else {
    updateRiskOutput();
    updateLiveWindowFields();
  }
  $("drawer-context").textContent = context || "New transaction · Web console";

  layer.hidden = false;
  layer.setAttribute("aria-hidden", "false");
  document.documentElement.classList.add("no-scroll");
  state.drawerOpen = true;

  layer.getBoundingClientRect();
  requestAnimationFrame(() => {
    if (state.drawerOpen) layer.classList.add("is-open");
  });

  window.setTimeout(() => {
    if (!state.drawerOpen) return;
    if (narrowInspector.matches) {
      $("score-drawer").focus({ preventScroll: true });
    } else {
      const amountField = $("amount");
      if (amountField) {
        amountField.focus({ preventScroll: true });
        amountField.select();
      }
    }
  }, reduceMotion ? 0 : 90);
}

function closeDrawer() {
  if (!state.drawerOpen) return;
  const layer = $("drawer-layer");
  state.drawerOpen = false;
  layer.classList.remove("is-open");
  layer.setAttribute("aria-hidden", "true");
  document.documentElement.classList.remove("no-scroll");

  window.setTimeout(() => {
    if (!state.drawerOpen) layer.hidden = true;
  }, reduceMotion ? 0 : 360);

  const trigger = state.drawerTrigger;
  state.drawerTrigger = null;
  const fallback = document.querySelector(".queue-row.is-selected") || $("open-drawer-btn");
  const target = trigger && document.contains(trigger) && !trigger.disabled ? trigger : fallback;
  if (target && typeof target.focus === "function") target.focus({ preventScroll: true });
}

function trapDrawerFocus(event) {
  if (event.key !== "Tab" || !state.drawerOpen) return;
  const drawer = $("score-drawer");
  const focusable = Array.from(drawer.querySelectorAll('button:not(:disabled), input:not(:disabled), select:not(:disabled), [href], [tabindex]:not([tabindex="-1"])'))
    .filter((element) => element.offsetParent !== null);
  if (focusable.length === 0) return;

  const first = focusable[0];
  const last = focusable[focusable.length - 1];
  const active = document.activeElement;
  if (event.shiftKey) {
    if (active === first || !drawer.contains(active)) {
      event.preventDefault();
      last.focus();
    }
  } else if (active === last || !drawer.contains(active)) {
    event.preventDefault();
    first.focus();
  }
}

function nextWebId() {
  state.webCounter += 1;
  return `web-${Date.now().toString(36)}-${state.webCounter}`;
}

function capitalise(value) {
  return value.charAt(0).toUpperCase() + value.slice(1);
}

function formatConstraint(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return Number.isInteger(number) ? formatInteger(number) : String(Number(number.toFixed(4)));
}

function readNumberField(id, label, options) {
  const raw = $(id).value.trim();
  const value = raw === "" ? NaN : Number(raw);
  const name = capitalise(label);
  if (!Number.isFinite(value)) throw new Error(`Enter a valid ${label}.`);
  if (value < options.min || value > options.max) {
    throw new Error(`${name} must be between ${formatConstraint(options.min)} and ${formatConstraint(options.max)}.`);
  }
  if (options.integer && !Number.isInteger(value)) {
    throw new Error(`${name} must be a whole number.`);
  }
  return value;
}

function roundMoney(value) {
  return Math.round(value * 100) / 100;
}

function readForm() {
  const amount = readNumberField("amount", "amount", { min: 0.01, max: 100000000 });
  const hour = Number($("hour").value);
  if (!Number.isInteger(hour) || hour < 0 || hour > 23) {
    throw new Error("Choose an hour between 00:00 and 23:00.");
  }
  const channel = $("channel").value;
  if (!Object.prototype.hasOwnProperty.call(CHANNELS, channel)) {
    throw new Error("Choose a valid channel.");
  }
  const home = $("home_country").value.trim();
  const merchantCountry = $("merchant_country").value.trim();
  if (!/^[A-Za-z]{2}$/.test(home) || !/^[A-Za-z]{2}$/.test(merchantCountry)) {
    throw new Error("Country codes must be 2 letters, for example US.");
  }
  const accountId = $("account_id").value.trim() || "acct_guest";
  if (!/^[A-Za-z0-9_.-]{1,64}$/.test(accountId)) {
    throw new Error("Account ID can use letters, numbers, dots, dashes and underscores (max 64 characters).");
  }
  const liveWindow = $("live_window").checked;

  const accountAge = readNumberField("account_age_days", "account age", { min: 0, max: 36500, integer: true });
  const distance = readNumberField("distance_from_home_km", "distance from home", { min: 0, max: 100000 });
  const merchantRisk = Number($("merchant_risk_score").value);
  if (!Number.isFinite(merchantRisk) || merchantRisk < 0 || merchantRisk > 1) {
    throw new Error("Merchant risk must be between 0 and 1.");
  }

  const payload = {
    transaction_id: nextWebId(),
    account_id: accountId,
    live_window: liveWindow,
    amount: roundMoney(amount),
    hour,
    channel,
    home_country: home.toUpperCase(),
    merchant_country: merchantCountry.toUpperCase(),
    account_age_days: accountAge,
    distance_from_home_km: distance,
    new_device: $("new_device").checked,
    merchant_risk_score: merchantRisk,
    new_merchant: $("new_merchant").checked,
    customer: "Ad-hoc assessment",
    merchant: "Custom merchant",
  };

  if (!liveWindow) {
    payload.avg_amount_30d = roundMoney(readNumberField("avg_amount_30d", "average amount", { min: 0.01, max: 100000000 }));
    payload.tx_count_24h = readNumberField("tx_count_24h", "24h transaction count", { min: 0, max: 10000, integer: true });
    payload.failed_attempts_24h = readNumberField("failed_attempts_24h", "failed attempts", { min: 0, max: 10000, integer: true });
  }
  return payload;
}

function createCustomCase(result, transaction) {
  return {
    id: result.transaction_id,
    name: `${channelLabel(transaction.channel)} payment`,
    description: "Scored from the web console.",
    customer: result.customer || "Ad-hoc assessment",
    merchant: result.merchant || "Custom merchant",
    transaction,
    result,
    isCustom: true,
  };
}

function handleFormInput(event) {
  if (event.target && event.target.id === "merchant_risk_score") updateRiskOutput();
  if (event.target && event.target.id === "live_window") updateLiveWindowFields();
  if (!$("drawer-error").hidden) clearDrawerError();
}

async function handleFormSubmit(event) {
  event.preventDefault();
  const submitButton = $("submit-score-btn");
  if (submitButton.classList.contains("is-loading") || state.loading || state.engineStatus !== "online") return;
  clearDrawerError();

  let transaction;
  try {
    transaction = readForm();
  } catch (error) {
    showDrawerError(error.message || "Check the form values and try again.");
    return;
  }

  setSubmitBusy(true);
  try {
    const result = await api("/api/score", { method: "POST", body: JSON.stringify(transaction) });
    if (!result || typeof result !== "object" || !result.decision) {
      throw new Error("The scoring API returned an incomplete result.");
    }

    const caseItem = createCustomCase(result, transaction);
    state.cases.unshift(caseItem);
    state.cases = state.cases.slice(0, HISTORY_LIMIT);
    state.selectedCaseId = caseItem.id;
    state.queueFilter = "ALL";
    renderQueue();
    renderInspector();

    let statsRefreshed = true;
    try {
      await Promise.all([refreshStats(), loadHistory(caseItem.id)]);
    } catch (error) {
      statsRefreshed = false;
    }

    closeDrawer();
    const decision = normalizeDecision(result.decision);
    const meta = DECISIONS[decision];
    const summary = `${meta.label} · ${formatRisk(result.risk_score)} risk${statsRefreshed ? ` · ${formatInteger(result.latency_us)} µs` : " · stats not refreshed"}`;
    showToast("Assessment complete", summary);
  } catch (error) {
    const message = error.message || "The scoring request failed. Check the engine and try again.";
    if (state.drawerOpen) showDrawerError(message);
    else showToast("Assessment failed", message, "error");
  } finally {
    setSubmitBusy(false);
  }
}

/* Navigation, events and startup ---------------------------------------- */

const NAV_SECTIONS = ["overview", "queue-section", "model-section", "activity-section"];
let navLockUntil = 0;
let scrollTicking = false;

function setActiveNav(sectionId) {
  document.querySelectorAll(".nav-item[data-nav]").forEach((item) => {
    const active = item.dataset.nav === sectionId;
    item.classList.toggle("is-active", active);
    if (active) item.setAttribute("aria-current", "location");
    else item.removeAttribute("aria-current");
  });
}

function updateActiveNav() {
  if (Date.now() < navLockUntil) return;
  const marker = window.scrollY + 150;
  const tops = NAV_SECTIONS.map((id) => {
    const element = document.getElementById(id);
    return { id, top: element ? element.getBoundingClientRect().top + window.scrollY : Infinity };
  });
  const model = tops.find((entry) => entry.id === "model-section");
  const activity = tops.find((entry) => entry.id === "activity-section");
  const stacked = !model || !activity || Math.abs(activity.top - model.top) > 40;

  let active = "overview";
  for (const entry of tops) {
    if (entry.id === "activity-section" && !stacked) continue;
    if (entry.top <= marker) active = entry.id;
  }
  const atBottom = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4;
  if (atBottom) active = "activity-section";
  setActiveNav(active);
}

function onScroll() {
  if (scrollTicking) return;
  scrollTicking = true;
  requestAnimationFrame(() => {
    scrollTicking = false;
    updateActiveNav();
  });
}

function handleNavClick(event) {
  const sectionId = event.currentTarget.dataset.nav;
  const section = sectionId ? document.getElementById(sectionId) : null;
  if (!section) return;
  event.preventDefault();
  navLockUntil = Date.now() + 900;
  setActiveNav(sectionId);
  section.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
  if (window.history && window.history.replaceState) window.history.replaceState(null, "", `#${sectionId}`);
}

function setQueueFilter(filter) {
  if (!FILTERS.some((entry) => entry.value === filter)) return;
  state.queueFilter = filter;
  renderQueue();
  const nextChip = document.querySelector(`.filter-chip[data-filter="${filter}"]`);
  if (nextChip) nextChip.focus({ preventScroll: true });
}

function handleFilterClick(event) {
  const chip = event.target.closest(".filter-chip");
  if (chip) setQueueFilter(chip.dataset.filter);
}

function handleAction(action, trigger) {
  if (action === "clear-filter") {
    setQueueFilter("ALL");
    return;
  }
  if (action === "retry-connect") {
    if (!state.loading) loadInitial();
    return;
  }
  if (action === "resolve-approve") {
    resolveSelected("APPROVED_BY_ANALYST");
    return;
  }
  if (action === "resolve-fraud") {
    resolveSelected("CONFIRMED_FRAUD");
    return;
  }

  const selected = getCaseById(state.selectedCaseId);
  if (action === "score-case") {
    if (selected && !selected.result) openDrawer(selected.transaction, `${selected.name} · ${selected.customer}`, trigger);
    return;
  }
  if (action === "rescore-case") {
    if (selected && selected.result) openDrawer(selected.transaction, `${selected.name} · ${selected.customer}`, trigger);
    return;
  }
  if (action === "score-new") {
    openDrawer(null, "New transaction · Web console", trigger);
  }
}

function handleQueueListClick(event) {
  const actionButton = event.target.closest("[data-action]");
  if (actionButton) {
    handleAction(actionButton.dataset.action, actionButton);
    return;
  }
  const row = event.target.closest(".queue-row");
  if (row) selectCase(row.dataset.caseId, { scroll: true });
}

function handleInspectorClick(event) {
  const actionButton = event.target.closest("[data-action]");
  if (actionButton) handleAction(actionButton.dataset.action, actionButton);
}

function isTypingTarget(target) {
  if (!(target instanceof Element)) return false;
  if (target.isContentEditable) return true;
  const tag = target.tagName;
  if (tag === "TEXTAREA" || tag === "SELECT") return true;
  if (tag === "INPUT") {
    const type = (target.getAttribute("type") || "text").toLowerCase();
    return !["checkbox", "radio", "range", "button", "submit", "reset", "file", "color"].includes(type);
  }
  return false;
}

function handleGlobalKeydown(event) {
  if (event.key === "Escape" && state.drawerOpen) {
    event.preventDefault();
    closeDrawer();
    return;
  }
  if (event.key === "Tab") {
    trapDrawerFocus(event);
    return;
  }

  const key = String(event.key || "").toLowerCase();
  const modifier = event.ctrlKey || event.metaKey || event.altKey;
  if (modifier || state.drawerOpen || isTypingTarget(event.target)) return;

  if (key === "n") {
    event.preventDefault();
    openDrawer(null, "New transaction · Web console", event.target instanceof HTMLElement ? event.target : null);
    return;
  }
  if (key === "t") {
    const firstRow = document.querySelector(".queue-row");
    if (firstRow) {
      event.preventDefault();
      firstRow.focus({ preventScroll: false });
    }
  }
}

function bindEvents() {
  $("open-drawer-btn").addEventListener("click", (event) => openDrawer(null, "New transaction · Web console", event.currentTarget));
  $("close-drawer-btn").addEventListener("click", closeDrawer);
  $("cancel-drawer-btn").addEventListener("click", closeDrawer);
  $("drawer-scrim").addEventListener("click", closeDrawer);
  form.addEventListener("submit", handleFormSubmit);
  form.addEventListener("input", handleFormInput);
  form.addEventListener("change", handleFormInput);
  $("queue-filters").addEventListener("click", handleFilterClick);
  $("queue-list").addEventListener("click", handleQueueListClick);
  $("inspector-body").addEventListener("click", handleInspectorClick);
  $("rescore-btn").addEventListener("click", rescoreDemoCases);
  $("stream-toggle").addEventListener("click", toggleLiveStream);
  document.querySelectorAll(".nav-item[data-nav]").forEach((item) => item.addEventListener("click", handleNavClick));
  document.addEventListener("keydown", handleGlobalKeydown);
  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("resize", onScroll, { passive: true });
}

function init() {
  populateHours();
  startClock();
  bindEvents();
  updateActiveNav();
  window.setInterval(() => {
    if (stream.active) updateStreamMetrics();
  }, 500);
  loadInitial();
}

init();
