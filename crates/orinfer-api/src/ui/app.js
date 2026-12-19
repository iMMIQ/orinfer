import {
  renderChatView,
  renderRetrievalView,
  renderAudioView,
  renderTelemetryView,
  renderFleetView,
  refreshTelemetryLive,
} from "/ui/assets/views.js";

const STORAGE_SESSIONS = "orinfer.studio.sessions.v1";
const STORAGE_THEME = "orinfer.studio.theme.v1";
const STORAGE_APIKEY = "orinfer.studio.apikey.v1";

export const store = {
  tab: "chat",
  autoTabPicked: false,
  state: null,
  connected: false,
  pollPaused: false,
  pollIntervalMs: 1500,
  history: [], // { ts, active, queued, genTokPerSec, prefixHitPct, memUsedPct }
  prevSample: null,
  apiKey: sessionStorage.getItem(STORAGE_APIKEY) || "",
  sessions: loadSessions(),
  activeSessionId: null,
  chatParams: {
    model: "",
    system: "",
    temperature: 0.7,
    top_p: 0.95,
    top_k: 20,
    max_completion_tokens: 2048,
    seed: "",
    enable_thinking: true,
    thinking_token_budget: 0,
    logprobs: false,
    reuse_image_uuid: true,
    response_format_type: "text",
    response_schema: '{\n  "type": "object",\n  "properties": {\n    "answer": { "type": "string" }\n  },\n  "required": ["answer"],\n  "additionalProperties": false\n}',
  },
  chatPendingImages: [], // { uuid, name, dataUrl }
  chatAbort: null,
  retrieval: {
    embedModel: "",
    rerankModel: "",
    dimension: 2048,
    queryText: "Jetson AGX Orin edge inference latency benchmark chart",
    queryImages: [],
    docs: [],
    results: null,
    rerankResults: null,
    busy: false,
  },
  audio: {
    model: "",
    language: "",
    prompt: "",
    file: null,
    fileName: "",
    recording: false,
    result: null,
    busy: false,
  },
};

function loadSessions() {
  try {
    const parsed = JSON.parse(localStorage.getItem(STORAGE_SESSIONS) || "[]");
    if (Array.isArray(parsed) && parsed.length) return parsed;
  } catch {}
  return [createEmptySession()];
}

export function createEmptySession() {
  return {
    id: cryptoId(),
    title: "New Session",
    messages: [], // { role, text, images?: [{uuid, dataUrl, name, uploaded}], reasoning?, metrics?, logprobs?, thinkOpen? }
  };
}

export function saveSessions() {
  try {
    // Strip large inline base64 images when exceeding localStorage quota.
    const compact = store.sessions.slice(0, 20).map((s) => ({
      ...s,
      messages: s.messages.map((m) => ({
        ...m,
        images: m.images
          ? m.images.map((im) => ({
              uuid: im.uuid,
              name: im.name,
              uploaded: im.uploaded,
              dataUrl: im.dataUrl && im.dataUrl.length < 180000 ? im.dataUrl : "",
            }))
          : undefined,
      })),
    }));
    localStorage.setItem(STORAGE_SESSIONS, JSON.stringify(compact));
  } catch {}
}

export function getActiveSession() {
  let s = store.sessions.find((x) => x.id === store.activeSessionId);
  if (!s) {
    s = store.sessions[0] || createEmptySession();
    if (!store.sessions.length) store.sessions.push(s);
    store.activeSessionId = s.id;
  }
  return s;
}

export function cryptoId() {
  if (globalThis.crypto && crypto.randomUUID) return crypto.randomUUID();
  return "id-" + Math.random().toString(36).slice(2) + Date.now().toString(36);
}

export function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function fmtBytes(bytes) {
  if (bytes == null || !Number.isFinite(bytes)) return "—";
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let v = bytes;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2)} ${units[i]}`;
}

export function fmtDuration(sec) {
  if (sec == null || !Number.isFinite(sec)) return "—";
  if (sec < 60) return `${sec.toFixed(0)}s`;
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  if (m < 60) return `${m}m ${s}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

export function toast(message, kind = "info") {
  const root = document.getElementById("toast-root");
  const el = document.createElement("div");
  el.className = `toast ${kind === "err" ? "toast-err" : kind === "ok" ? "toast-ok" : ""}`;
  el.textContent = message;
  root.appendChild(el);
  setTimeout(() => el.remove(), 3800);
}

export function openModal(title, bodyHtml, buttons = []) {
  document.getElementById("modal-title").textContent = title;
  const body = document.getElementById("modal-body");
  body.innerHTML = bodyHtml;
  const foot = document.getElementById("modal-foot");
  foot.innerHTML = "";
  for (const b of buttons) {
    const btn = document.createElement("button");
    btn.className = `btn ${b.cls || ""}`;
    btn.textContent = b.label;
    btn.onclick = () => b.onClick(body, closeModal);
    foot.appendChild(btn);
  }
  document.getElementById("modal-backdrop").classList.remove("hidden");
}

export function closeModal() {
  document.getElementById("modal-backdrop").classList.add("hidden");
}

export function authHeaders(extra = {}) {
  const h = { ...extra };
  if (store.apiKey) h["Authorization"] = `Bearer ${store.apiKey}`;
  return h;
}

export async function apiFetch(url, options = {}) {
  const headers = authHeaders(options.headers || {});
  const resp = await fetch(url, { ...options, headers });
  if (resp.status === 401) {
    toast("Authentication required — configure API Key in top bar", "err");
    promptApiKey();
  }
  return resp;
}

export function promptApiKey() {
  openModal(
    "API Key Configuration",
    `<div class="field">
      <label>ORINFER_API_KEY (stored in sessionStorage for this browser tab)</label>
      <input type="password" id="modal-apikey-input" value="${escapeHtml(store.apiKey)}" placeholder="Enter Bearer token..." />
    </div>`,
    [
      {
        label: "Clear",
        cls: "btn-ghost",
        onClick: (_, close) => {
          store.apiKey = "";
          sessionStorage.removeItem(STORAGE_APIKEY);
          updateApiKeyLabel();
          close();
          toast("API key cleared");
        },
      },
      {
        label: "Save",
        cls: "btn-primary",
        onClick: (body, close) => {
          store.apiKey = body.querySelector("#modal-apikey-input").value.trim();
          if (store.apiKey) sessionStorage.setItem(STORAGE_APIKEY, store.apiKey);
          else sessionStorage.removeItem(STORAGE_APIKEY);
          updateApiKeyLabel();
          close();
          toast("API key saved", "ok");
        },
      },
    ],
  );
}

function updateApiKeyLabel() {
  const lbl = document.getElementById("apikey-label");
  const btn = document.getElementById("btn-apikey");
  if (store.apiKey) {
    lbl.textContent = "Key Set";
    btn.classList.add("badge-green");
  } else {
    lbl.textContent = store.state?.auth_required ? "Key Required" : "API Key";
    btn.classList.remove("badge-green");
  }
}

export function renderMarkdown(raw) {
  const src = String(raw || "");
  const blocks = [];
  let text = src.replace(/```([\w-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = blocks.length;
    blocks.push(
      `<pre><div class="field-row" style="margin-bottom:6px"><span class="muted small mono">${escapeHtml(lang || "code")}</span><button class="btn btn-ghost btn-sm copy-code-btn" data-code="${escapeHtml(code)}">Copy</button></div><code>${escapeHtml(code)}</code></pre>`,
    );
    return `@@BLOCK_${idx}@@`;
  });

  text = escapeHtml(text);
  // Inline code
  text = text.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  // Bold / Italic
  text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");

  const lines = text.split("\n");
  const out = [];
  let inList = false;
  for (const line of lines) {
    const trimmed = line.trim();
    if (/^@@BLOCK_\d+@@$/.test(trimmed)) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(trimmed);
      continue;
    }
    if (/^###\s+/.test(trimmed)) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<h3>${trimmed.slice(4)}</h3>`);
    } else if (/^##\s+/.test(trimmed)) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<h2>${trimmed.slice(3)}</h2>`);
    } else if (/^#\s+/.test(trimmed)) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<h1>${trimmed.slice(2)}</h1>`);
    } else if (/^[-*]\s+/.test(trimmed)) {
      if (!inList) { out.push("<ul>"); inList = true; }
      out.push(`<li>${trimmed.slice(2)}</li>`);
    } else if (trimmed === "") {
      if (inList) { out.push("</ul>"); inList = false; }
    } else {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<p>${line}</p>`);
    }
  }
  if (inList) out.push("</ul>");

  let html = out.join("\n");
  blocks.forEach((b, idx) => {
    html = html.replace(`@@BLOCK_${idx}@@`, b);
  });
  return html;
}

export async function fileToDataUrl(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = reject;
    r.readAsDataURL(file);
  });
}

export function makeSyntheticCardDataUrl(title, subtitle, accentColor, bars) {
  const c = document.createElement("canvas");
  c.width = 384;
  c.height = 240;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#0e131b";
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.strokeStyle = "#263244";
  ctx.lineWidth = 2;
  ctx.strokeRect(8, 8, c.width - 16, c.height - 16);
  ctx.fillStyle = accentColor;
  ctx.fillRect(22, 22, 8, 36);
  ctx.fillStyle = "#f1f5f9";
  ctx.font = "bold 20px sans-serif";
  ctx.fillText(title, 40, 42);
  ctx.fillStyle = "#94a3b8";
  ctx.font = "13px monospace";
  ctx.fillText(subtitle, 40, 62);
  bars.forEach((b, i) => {
    const y = 94 + i * 32;
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "12px monospace";
    ctx.fillText(b.label, 24, y + 14);
    ctx.fillStyle = "#1e293b";
    ctx.fillRect(128, y, 220, 18);
    ctx.fillStyle = accentColor;
    ctx.fillRect(128, y, Math.round(220 * b.pct), 18);
    ctx.fillStyle = "#0a0c10";
    ctx.font = "bold 11px monospace";
    ctx.fillText(b.val, 134, y + 13);
  });
  return c.toDataURL("image/png");
}

export async function blobToWav16k(blob) {
  const arr = await blob.arrayBuffer();
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const ctx = new AudioCtx();
  const decoded = await ctx.decodeAudioData(arr);
  const targetRate = 16000;
  const length = Math.ceil(decoded.duration * targetRate);
  const offline = new OfflineAudioContext(1, length, targetRate);
  const src = offline.createBufferSource();
  src.buffer = decoded;
  src.connect(offline.destination);
  src.start();
  const rendered = await offline.startRendering();
  await ctx.close();
  const samples = rendered.getChannelData(0);
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buf);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, targetRate, true);
  view.setUint32(28, targetRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);
  let off = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    off += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}

export async function streamChat(payload, { onDelta, signal }) {
  const t0 = performance.now();
  let tFirst = null;
  const resp = await apiFetch("/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!resp.ok) {
    let msg = `HTTP ${resp.status}`;
    try {
      const err = await resp.json();
      msg = err?.error?.message || msg;
    } catch {}
    throw new Error(msg);
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  let content = "";
  let reasoning = "";
  let usage = null;
  let finishReason = null;
  const logprobs = [];
  const toolCalls = [];

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n\n")) !== -1) {
      const frame = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      const dataLines = frame
        .split(/\r?\n/)
        .filter((l) => l.startsWith("data:"))
        .map((l) => l.slice(5).trimStart());
      if (!dataLines.length) continue;
      const raw = dataLines.join("\n");
      if (raw === "[DONE]") continue;
      let ev;
      try { ev = JSON.parse(raw); } catch { continue; }
      if (ev.error) throw new Error(ev.error.message || JSON.stringify(ev.error));
      if (ev.usage) usage = ev.usage;
      for (const ch of ev.choices || []) {
        if (ch.finish_reason) finishReason = ch.finish_reason;
        const d = ch.delta || {};
        if (d.reasoning_content) {
          if (tFirst == null) tFirst = performance.now();
          reasoning += d.reasoning_content;
        }
        if (d.content) {
          if (tFirst == null) tFirst = performance.now();
          content += d.content;
        }
        if (Array.isArray(d.tool_calls)) {
          for (const tc of d.tool_calls) {
            const i = tc.index ?? 0;
            if (!toolCalls[i]) toolCalls[i] = { id: tc.id || "", name: "", arguments: "" };
            if (tc.id) toolCalls[i].id = tc.id;
            if (tc.function?.name) toolCalls[i].name += tc.function.name;
            if (tc.function?.arguments) toolCalls[i].arguments += tc.function.arguments;
          }
        }
        if (ch.logprobs?.content) {
          logprobs.push(...ch.logprobs.content);
        }
      }
      onDelta({ content, reasoning, logprobs, toolCalls, usage, finishReason });
    }
  }
  const tEnd = performance.now();
  const ttftMs = tFirst != null ? tFirst - t0 : tEnd - t0;
  const decodeMs = tFirst != null ? Math.max(1, tEnd - tFirst) : 1;
  const completionTokens = usage?.completion_tokens ?? 0;
  const promptTokens = usage?.prompt_tokens ?? 0;
  const cachedTokens = usage?.prompt_tokens_details?.cached_tokens ?? 0;
  const tps = completionTokens > 0 ? (completionTokens * 1000) / decodeMs : 0;
  return {
    content,
    reasoning,
    logprobs,
    toolCalls: toolCalls.filter(Boolean),
    metrics: {
      ttftMs,
      totalMs: tEnd - t0,
      tps,
      promptTokens,
      cachedTokens,
      completionTokens,
      finishReason,
    },
  };
}

export function modelsByTask(tasks) {
  const models = store.state?.models || [];
  return models.filter((m) => tasks.includes(m.task));
}

function syncDefaultModels() {
  const models = store.state?.models || [];
  if (!models.length) return;
  const chatModels = modelsByTask(["chat", "vision"]);
  if (!store.chatParams.model && chatModels.length) {
    store.chatParams.model = chatModels[0].id;
  }
  const embedModels = modelsByTask(["embedding"]);
  if (!store.retrieval.embedModel && embedModels.length) {
    store.retrieval.embedModel = embedModels[0].id;
    const dims = embedModels[0].capabilities?.dimensions;
    if (Array.isArray(dims) && dims.length) {
      store.retrieval.dimension = dims[dims.length - 1];
    }
  }
  const rerankModels = modelsByTask(["rerank"]);
  if (!store.retrieval.rerankModel && rerankModels.length) {
    store.retrieval.rerankModel = rerankModels[0].id;
  }
  const asrModels = modelsByTask(["asr"]);
  if (!store.audio.model && asrModels.length) {
    store.audio.model = asrModels[0].id;
  }
  if (!store.autoTabPicked) {
    store.autoTabPicked = true;
    const first = models[0].task;
    if (first === "embedding" || first === "rerank") switchTab("retrieval");
    else if (first === "asr") switchTab("audio");
  }
}

function updateTopbar() {
  const pill = document.getElementById("conn-pill");
  const label = document.getElementById("conn-label");
  const badge = document.getElementById("mode-badge");
  const ver = document.getElementById("version-tag");
  if (!store.connected || !store.state) {
    pill.className = "pill pill-err";
    label.textContent = "Disconnected";
    return;
  }
  const models = store.state.models || [];
  const anyReady = models.some((m) => m.state === "ready");
  const anyLoading = models.some((m) => m.state === "loading" || m.state === "starting");
  pill.className = anyReady || store.state.mode === "managed" ? "pill pill-ok" : anyLoading ? "pill pill-warn" : "pill pill-muted";
  label.textContent = store.state.mode === "managed"
    ? `Managed · ${store.state.telemetry?.loaded_models ?? 0}/${models.length} loaded`
    : (models[0]?.state || "ready").toUpperCase();
  badge.textContent = store.state.mode.replace("_", " ");
  ver.textContent = `v${store.state.version || "—"}`;
  updateApiKeyLabel();

  const sys = store.state.system || {};
  const fill = document.getElementById("mem-mini-fill");
  const txt = document.getElementById("mem-mini-text");
  if (sys.mem_total_bytes && sys.mem_used_bytes != null) {
    const pct = Math.min(100, (sys.mem_used_bytes / sys.mem_total_bytes) * 100);
    fill.style.width = `${pct.toFixed(1)}%`;
    fill.style.background = pct > 88 ? "var(--red)" : pct > 72 ? "var(--amber)" : "var(--accent)";
    txt.textContent = `${fmtBytes(sys.mem_used_bytes)} / ${fmtBytes(sys.mem_total_bytes)}`;
  }
}

export async function pollState() {
  try {
    const resp = await fetch("/ui/api/state", { headers: authHeaders() });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    const prevModels = JSON.stringify((store.state?.models || []).map((m) => `${m.id}:${m.state}`));
    store.state = data;
    store.connected = true;

    const now = Date.now();
    const m = data.telemetry?.measurements || {};
    const genTotal = m.generated_tokens_total || 0;
    let tps = 0;
    if (store.prevSample && now > store.prevSample.ts && genTotal >= store.prevSample.genTotal) {
      tps = ((genTotal - store.prevSample.genTotal) * 1000) / (now - store.prevSample.ts);
    }
    store.prevSample = { ts: now, genTotal };
    const sys = data.system || {};
    const memPct = sys.mem_total_bytes ? (sys.mem_used_bytes / sys.mem_total_bytes) * 100 : 0;
    store.history.push({
      ts: now,
      active: data.telemetry?.active_requests || 0,
      queued: data.telemetry?.queued_requests || 0,
      genTokPerSec: tps,
      prefixHitPct: (m.prefix_cache_hit_ratio || 0) * 100,
      memUsedPct: memPct,
    });
    if (store.history.length > 60) store.history.shift();

    syncDefaultModels();
    updateTopbar();

    const curModels = JSON.stringify((data.models || []).map((x) => `${x.id}:${x.state}`));
    if (store.tab === "telemetry") {
      refreshTelemetryLive();
    } else if (store.tab === "fleet" && prevModels !== curModels) {
      renderCurrentTab();
    } else if (prevModels !== curModels) {
      renderCurrentTab();
    }
  } catch {
    store.connected = false;
    updateTopbar();
  }
}

export function switchTab(tab) {
  store.tab = tab;
  document.querySelectorAll(".rail-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tab);
  });
  renderCurrentTab();
}

export function renderCurrentTab() {
  const root = document.getElementById("main-view");
  if (store.tab === "chat") renderChatView(root);
  else if (store.tab === "retrieval") renderRetrievalView(root);
  else if (store.tab === "audio") renderAudioView(root);
  else if (store.tab === "telemetry") renderTelemetryView(root);
  else if (store.tab === "fleet") renderFleetView(root);
}

function initTheme() {
  const saved = localStorage.getItem(STORAGE_THEME) || "dark";
  document.documentElement.setAttribute("data-theme", saved);
  document.getElementById("btn-theme").onclick = () => {
    const cur = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", cur);
    localStorage.setItem(STORAGE_THEME, cur);
    if (store.tab === "telemetry") refreshTelemetryLive();
  };
}

function boot() {
  initTheme();
  document.getElementById("btn-apikey").onclick = promptApiKey;
  document.getElementById("modal-close").onclick = closeModal;
  document.getElementById("modal-backdrop").onclick = (e) => {
    if (e.target.id === "modal-backdrop") closeModal();
  };
  document.querySelectorAll(".rail-btn").forEach((btn) => {
    btn.onclick = () => switchTab(btn.dataset.tab);
  });
  document.addEventListener("click", (e) => {
    const copyBtn = e.target.closest(".copy-code-btn");
    if (copyBtn) {
      navigator.clipboard?.writeText(copyBtn.dataset.code || "");
      toast("Copied to clipboard", "ok");
    }
  });

  renderCurrentTab();
  pollState();
  setInterval(() => {
    if (!store.pollPaused) pollState();
  }, store.pollIntervalMs);
}

boot();
