import {
  store,
  createEmptySession,
  saveSessions,
  getActiveSession,
  cryptoId,
  escapeHtml,
  fmtBytes,
  fmtDuration,
  toast,
  openModal,
  apiFetch,
  renderMarkdown,
  fileToDataUrl,
  makeSyntheticCardDataUrl,
  blobToWav16k,
  streamChat,
  modelsByTask,
  pollState,
  renderCurrentTab,
} from "/ui/assets/app.js";

/* =========================================================================
   1. CHAT & VISION LAB
   ========================================================================= */

function buildApiMessages(session) {
  const msgs = [];
  if (store.chatParams.system.trim()) {
    msgs.push({ role: "system", content: store.chatParams.system.trim() });
  }
  for (const m of session.messages) {
    if (m.role === "user") {
      if (m.images && m.images.length) {
        const parts = [];
        for (const im of m.images) {
          if (store.chatParams.reuse_image_uuid && im.uploaded) {
            parts.push({ type: "image_url", uuid: im.uuid, image_url: null });
          } else if (im.dataUrl) {
            parts.push({
              type: "image_url",
              uuid: im.uuid,
              image_url: { url: im.dataUrl },
            });
          }
        }
        if (m.text) parts.push({ type: "text", text: m.text });
        msgs.push({ role: "user", content: parts });
      } else {
        msgs.push({ role: "user", content: m.text });
      }
    } else if (m.role === "assistant") {
      msgs.push({ role: "assistant", content: m.text || "" });
    }
  }
  return msgs;
}

function buildChatPayload(session, stream = true) {
  const p = store.chatParams;
  const payload = {
    model: p.model || store.state?.models?.[0]?.id || "qwen3.8-27b",
    messages: buildApiMessages(session),
    temperature: Number(p.temperature),
    top_p: Number(p.top_p),
    max_completion_tokens: Number(p.max_completion_tokens) || 1024,
    enable_thinking: Boolean(p.enable_thinking),
    stream,
  };
  if (stream) payload.stream_options = { include_usage: true };
  if (Number(p.top_k) > 0) payload.top_k = Number(p.top_k);
  if (String(p.seed).trim() !== "") payload.seed = Number(p.seed);
  if (p.enable_thinking && Number(p.thinking_token_budget) > 0) {
    payload.thinking_token_budget = Number(p.thinking_token_budget);
  }
  if (p.logprobs) {
    payload.logprobs = true;
    payload.top_logprobs = 5;
  }
  if (p.response_format_type === "json_object") {
    payload.response_format = { type: "json_object" };
  } else if (p.response_format_type === "json_schema") {
    payload.response_format = {
      type: "json_schema",
      json_schema: {
        name: "studio_schema",
        strict: true,
        schema: JSON.parse(p.response_schema),
      },
    };
  }
  return payload;
}

function renderLogprobsHtml(logprobs) {
  if (!Array.isArray(logprobs) || !logprobs.length) return "";
  const items = logprobs
    .map((lp) => {
      const prob = Math.exp(lp.logprob ?? 0);
      const pct = (prob * 100).toFixed(1);
      const bg =
        prob > 0.8
          ? "rgba(16,185,129,0.22)"
          : prob > 0.45
            ? "rgba(245,158,11,0.24)"
            : "rgba(239,68,68,0.28)";
      const alts = (lp.top_logprobs || [])
        .map((t) => `${t.token}: ${(Math.exp(t.logprob) * 100).toFixed(1)}%`)
        .join(" | ");
      const title = `p=${pct}% (logprob=${(lp.logprob ?? 0).toFixed(3)})${alts ? "\nTop: " + alts : ""}`;
      return `<span class="lp-tok" style="background:${bg}" title="${escapeHtml(title)}">${escapeHtml(lp.token)}</span>`;
    })
    .join("");
  return `<details style="margin-top:8px"><summary class="small muted" style="cursor:pointer">Logprobs heatmap (${logprobs.length} tokens)</summary><div class="lp-wrap">${items}</div></details>`;
}

function renderMessagesHtml(session) {
  if (!session.messages.length) {
    return `<div class="empty-state">
      <h2>Orinfer Chat &amp; Vision Lab</h2>
      <p class="small">Stream text, thinking budgets, multi-image UUID reuse, structured JSON Schema constraints, and token-level logprobs directly from the native engine.</p>
      <div style="display:flex;gap:8px;justify-content:center;margin-top:12px;flex-wrap:wrap">
        <button class="btn btn-sm quick-prompt" data-p="Explain how Radix Prefix Cache and MTP speculative decoding work together in 4 bullet points.">Prefix Cache + MTP</button>
        <button class="btn btn-sm quick-prompt" data-p="Compute 37 * 24 - 19 * 13 step by step.">Math Thinking Test</button>
        <button class="btn btn-sm quick-prompt" data-p="Return a JSON object listing 3 Jetson Orin specs.">Structured JSON</button>
      </div>
    </div>`;
  }
  const budget = Number(store.chatParams.thinking_token_budget) || 0;
  return session.messages
    .map((m, idx) => {
      const imgsHtml =
        m.images && m.images.length
          ? `<div class="msg-images">${m.images
              .map(
                (im) => `<div class="msg-img-card">
                  ${im.dataUrl ? `<img src="${im.dataUrl}" alt="${escapeHtml(im.name || "image")}" />` : `<div style="padding:18px" class="mono small muted">UUID Image</div>`}
                  <span class="msg-img-tag mono">${im.uploaded ? "UUID Cached" : "Upload"}</span>
                </div>`,
              )
              .join("")}</div>`
          : "";

      let thinkHtml = "";
      if (m.reasoning) {
        const approxTok = Math.max(1, Math.round(m.reasoning.length / 3.5));
        const pct = budget > 0 ? Math.min(100, (approxTok / budget) * 100) : 0;
        const open = m.thinkOpen ?? true;
        thinkHtml = `<div class="think-box">
          <div class="think-head" data-think-toggle="${idx}">
            <span>✦ Thinking · ~${approxTok} tok${budget > 0 ? ` / budget ${budget}` : ""}</span>
            <span>${open ? "▾" : "▸"}</span>
          </div>
          ${budget > 0 ? `<div class="think-bar"><div class="think-bar-fill" style="width:${pct.toFixed(0)}%"></div></div>` : ""}
          <div class="think-body ${open ? "" : "hidden"}">${escapeHtml(m.reasoning)}</div>
        </div>`;
      }

      let toolHtml = "";
      if (m.toolCalls && m.toolCalls.length) {
        toolHtml = m.toolCalls
          .map(
            (tc) => `<div class="card" style="margin-top:8px;padding:8px">
              <div class="small mono" style="color:var(--accent)">⚙ Tool Call: ${escapeHtml(tc.name)}</div>
              <pre style="margin:4px 0 0"><code>${escapeHtml(tc.arguments)}</code></pre>
            </div>`,
          )
          .join("");
      }

      let metricsHtml = "";
      if (m.metrics) {
        const mt = m.metrics;
        const hitPct =
          mt.promptTokens > 0 ? ((mt.cachedTokens / mt.promptTokens) * 100).toFixed(0) : "0";
        metricsHtml = `<div class="msg-metrics mono">
          <span class="metric-chip">TTFT ${mt.ttftMs.toFixed(0)} ms</span>
          ${mt.tps > 0 ? `<span class="metric-chip">${mt.tps.toFixed(1)} tok/s</span>` : ""}
          <span class="metric-chip">Prompt ${mt.promptTokens} · Out ${mt.completionTokens}</span>
          ${mt.cachedTokens > 0 ? `<span class="metric-chip metric-chip-hit">Prefix Cache ${mt.cachedTokens} (${hitPct}%)</span>` : ""}
          ${mt.finishReason ? `<span class="metric-chip">${escapeHtml(mt.finishReason)}</span>` : ""}
        </div>`;
      }

      return `<div class="msg msg-${m.role}">
        <div class="msg-role">
          <span>${m.role === "user" ? "User" : "Assistant"}</span>
        </div>
        <div class="msg-bubble">
          ${imgsHtml}
          ${thinkHtml}
          <div class="md">${m.role === "assistant" ? renderMarkdown(m.text || (m.streaming ? "▍" : "")) : escapeHtml(m.text).replaceAll("\n", "<br/>")}</div>
          ${toolHtml}
          ${renderLogprobsHtml(m.logprobs)}
        </div>
        ${metricsHtml}
      </div>`;
    })
    .join("");
}

export function renderChatView(root) {
  const session = getActiveSession();
  const chatModels = modelsByTask(["chat", "vision"]);
  const allModels = store.state?.models || [];
  const optionsModels = chatModels.length ? chatModels : allModels;
  const p = store.chatParams;

  root.innerHTML = `<div class="chat-layout">
    <aside class="chat-sidebar">
      <div class="panel-head">
        <span>Sessions</span>
        <button id="btn-new-session" class="btn btn-primary btn-sm">+ New</button>
      </div>
      <div class="panel-scroll" id="session-list">
        ${store.sessions
          .map(
            (s) => `<div class="session-item ${s.id === session.id ? "active" : ""}" data-sid="${s.id}">
              <span class="session-title">${escapeHtml(s.title)}</span>
              <button class="btn btn-ghost btn-sm del-session" data-del="${s.id}" title="Delete">✕</button>
            </div>`,
          )
          .join("")}
      </div>
    </aside>

    <section class="chat-center">
      <div class="chat-toolbar">
        <div style="display:flex;align-items:center;gap:8px;min-width:0;flex:1">
          <select id="chat-model-select" style="max-width:260px">
            ${
              optionsModels.length
                ? optionsModels
                    .map(
                      (m) =>
                        `<option value="${escapeHtml(m.id)}" ${m.id === p.model ? "selected" : ""}>${escapeHtml(m.id)} (${escapeHtml(m.task)})</option>`,
                    )
                    .join("")
                : `<option value="${escapeHtml(p.model || "default")}">No chat model detected</option>`
            }
          </select>
          <button id="btn-inspect-render" class="btn btn-sm" title="Preview chat template & tokens via /v1/chat/completions/render">Inspect Prompt</button>
        </div>
        <div style="display:flex;gap:6px">
          <button id="btn-export-chat" class="btn btn-ghost btn-sm">Export JSON</button>
          <button id="btn-clear-chat" class="btn btn-ghost btn-sm">Clear</button>
        </div>
      </div>

      <div id="chat-messages" class="chat-messages">${renderMessagesHtml(session)}</div>

      <div class="composer">
        <div id="composer-box" class="composer-box">
          <div id="composer-attachments" class="composer-attachments"></div>
          <textarea id="chat-input" class="composer-textarea" placeholder="Send a message… (Enter to send, Shift+Enter newline, paste or drop images)"></textarea>
          <div class="composer-actions">
            <div style="display:flex;align-items:center;gap:6px">
              <input type="file" id="chat-file-input" accept="image/png,image/jpeg,image/webp" multiple class="hidden" />
              <button id="btn-attach-img" class="btn btn-sm">+ Image</button>
              <label class="small muted" style="display:flex;align-items:center;gap:4px;cursor:pointer">
                <input type="checkbox" id="chk-reuse-uuid" ${p.reuse_image_uuid ? "checked" : ""} /> UUID reuse
              </label>
            </div>
            <div style="display:flex;gap:6px">
              <button id="btn-stop-chat" class="btn btn-danger btn-sm ${store.chatAbort ? "" : "hidden"}">■ Stop</button>
              <button id="btn-send-chat" class="btn btn-primary btn-sm">Send ↵</button>
            </div>
          </div>
        </div>
      </div>
    </section>

    <aside class="chat-inspector">
      <div class="panel-head"><span>Parameters &amp; Controls</span></div>
      <div class="panel-scroll">
        <div class="field">
          <label>System Prompt</label>
          <textarea id="param-system" rows="2" placeholder="Optional system instructions...">${escapeHtml(p.system)}</textarea>
        </div>
        <div class="field">
          <div class="field-row"><label>Enable Thinking</label><input type="checkbox" id="param-think" ${p.enable_thinking ? "checked" : ""} /></div>
        </div>
        <div class="field">
          <label>Thinking Token Budget (0 = unlimited)</label>
          <input type="number" id="param-think-budget" min="0" step="64" value="${p.thinking_token_budget}" />
        </div>
        <div class="grid-2" style="gap:8px">
          <div class="field">
            <label>Temperature</label>
            <input type="number" id="param-temp" min="0" max="2" step="0.05" value="${p.temperature}" />
          </div>
          <div class="field">
            <label>Top P</label>
            <input type="number" id="param-topp" min="0" max="1" step="0.05" value="${p.top_p}" />
          </div>
          <div class="field">
            <label>Top K</label>
            <input type="number" id="param-topk" min="0" step="1" value="${p.top_k}" />
          </div>
          <div class="field">
            <label>Max Tokens</label>
            <input type="number" id="param-maxtok" min="1" max="131072" step="128" value="${p.max_completion_tokens}" />
          </div>
        </div>
        <div class="field">
          <label>Seed (optional)</label>
          <input type="text" id="param-seed" value="${escapeHtml(p.seed)}" placeholder="Random" />
        </div>
        <div class="field">
          <div class="field-row"><label>Logprobs Heatmap (top-5)</label><input type="checkbox" id="param-logprobs" ${p.logprobs ? "checked" : ""} /></div>
        </div>
        <div class="field">
          <label>Response Format (llguidance)</label>
          <select id="param-rf-type">
            <option value="text" ${p.response_format_type === "text" ? "selected" : ""}>Text (unconstrained)</option>
            <option value="json_object" ${p.response_format_type === "json_object" ? "selected" : ""}>JSON Object</option>
            <option value="json_schema" ${p.response_format_type === "json_schema" ? "selected" : ""}>Strict JSON Schema</option>
          </select>
        </div>
        <div class="field ${p.response_format_type === "json_schema" ? "" : "hidden"}" id="param-schema-wrap">
          <label>JSON Schema</label>
          <textarea id="param-schema" rows="6" class="mono small">${escapeHtml(p.response_schema)}</textarea>
        </div>
      </div>
    </aside>
  </div>`;

  const msgsEl = root.querySelector("#chat-messages");
  const attachEl = root.querySelector("#composer-attachments");
  const inputEl = root.querySelector("#chat-input");

  function renderAttachments() {
    attachEl.innerHTML = store.chatPendingImages
      .map(
        (im, i) => `<div class="attach-thumb">
          <img src="${im.dataUrl}" alt="${escapeHtml(im.name)}" />
          <button class="attach-remove" data-rm="${i}">✕</button>
        </div>`,
      )
      .join("");
    attachEl.querySelectorAll(".attach-remove").forEach((b) => {
      b.onclick = () => {
        store.chatPendingImages.splice(Number(b.dataset.rm), 1);
        renderAttachments();
      };
    });
  }
  renderAttachments();

  async function addImageFiles(files) {
    for (const f of files) {
      if (!f.type.startsWith("image/")) continue;
      const dataUrl = await fileToDataUrl(f);
      store.chatPendingImages.push({ uuid: cryptoId(), name: f.name || "image.png", dataUrl, uploaded: false });
    }
    renderAttachments();
  }

  root.querySelector("#btn-attach-img").onclick = () => root.querySelector("#chat-file-input").click();
  root.querySelector("#chat-file-input").onchange = (e) => addImageFiles(e.target.files);
  inputEl.onpaste = (e) => {
    const imgs = [...(e.clipboardData?.items || [])].filter((i) => i.type.startsWith("image/")).map((i) => i.getAsFile()).filter(Boolean);
    if (imgs.length) addImageFiles(imgs);
  };
  const box = root.querySelector("#composer-box");
  box.ondragover = (e) => { e.preventDefault(); box.classList.add("dragover"); };
  box.ondragleave = () => box.classList.remove("dragover");
  box.ondrop = (e) => { e.preventDefault(); box.classList.remove("dragover"); addImageFiles(e.dataTransfer.files); };

  // Bind session controls
  root.querySelector("#btn-new-session").onclick = () => {
    const s = createEmptySession();
    store.sessions.unshift(s);
    store.activeSessionId = s.id;
    saveSessions();
    renderChatView(root);
  };
  root.querySelectorAll(".session-item").forEach((el) => {
    el.onclick = (e) => {
      if (e.target.closest(".del-session")) return;
      store.activeSessionId = el.dataset.sid;
      renderChatView(root);
    };
  });
  root.querySelectorAll(".del-session").forEach((el) => {
    el.onclick = () => {
      store.sessions = store.sessions.filter((s) => s.id !== el.dataset.del);
      if (!store.sessions.length) store.sessions.push(createEmptySession());
      store.activeSessionId = store.sessions[0].id;
      saveSessions();
      renderChatView(root);
    };
  });

  // Bind parameters
  root.querySelector("#chat-model-select").onchange = (e) => (p.model = e.target.value);
  root.querySelector("#chk-reuse-uuid").onchange = (e) => (p.reuse_image_uuid = e.target.checked);
  root.querySelector("#param-system").oninput = (e) => (p.system = e.target.value);
  root.querySelector("#param-think").onchange = (e) => (p.enable_thinking = e.target.checked);
  root.querySelector("#param-think-budget").oninput = (e) => (p.thinking_token_budget = Number(e.target.value) || 0);
  root.querySelector("#param-temp").oninput = (e) => (p.temperature = Number(e.target.value));
  root.querySelector("#param-topp").oninput = (e) => (p.top_p = Number(e.target.value));
  root.querySelector("#param-topk").oninput = (e) => (p.top_k = Number(e.target.value));
  root.querySelector("#param-maxtok").oninput = (e) => (p.max_completion_tokens = Number(e.target.value));
  root.querySelector("#param-seed").oninput = (e) => (p.seed = e.target.value);
  root.querySelector("#param-logprobs").onchange = (e) => (p.logprobs = e.target.checked);
  root.querySelector("#param-rf-type").onchange = (e) => {
    p.response_format_type = e.target.value;
    root.querySelector("#param-schema-wrap").classList.toggle("hidden", p.response_format_type !== "json_schema");
  };
  root.querySelector("#param-schema").oninput = (e) => (p.response_schema = e.target.value);

  root.querySelector("#btn-clear-chat").onclick = () => {
    session.messages = [];
    session.title = "New Session";
    saveSessions();
    renderChatView(root);
  };
  root.querySelector("#btn-export-chat").onclick = () => {
    const blob = new Blob([JSON.stringify(session, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `orinfer-chat-${session.id.slice(0, 8)}.json`;
    a.click();
  };

  root.querySelector("#btn-inspect-render").onclick = async () => {
    try {
      const payload = buildChatPayload(session, false);
      if (!payload.messages.length) {
        payload.messages = [{ role: "user", content: inputEl.value.trim() || "Hello" }];
      }
      const resp = await apiFetch("/v1/chat/completions/render", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data?.error?.message || `HTTP ${resp.status}`);
      openModal(
        "Prompt Render Inspector (/v1/chat/completions/render)",
        `<div class="grid-3" style="margin-bottom:10px">
          <div class="card"><div class="small muted">Prompt Tokens</div><div class="kpi-val mono">${data.prompt_tokens ?? data.token_ids?.length ?? "—"}</div></div>
          <div class="card"><div class="small muted">Model</div><div class="mono" style="margin-top:6px">${escapeHtml(payload.model)}</div></div>
          <div class="card"><div class="small muted">Images</div><div class="kpi-val mono">${data.image_count ?? 0}</div></div>
        </div>
        <label class="small muted">Rendered Prompt</label>
        <pre style="white-space:pre-wrap;max-height:360px;overflow:auto;background:var(--bg);padding:10px;border:1px solid var(--border);border-radius:6px" class="mono small">${escapeHtml(data.prompt || JSON.stringify(data, null, 2))}</pre>`,
        [{ label: "Close", cls: "btn-primary", onClick: (_, close) => close() }],
      );
    } catch (err) {
      toast(err.message || "Render inspect failed", "err");
    }
  };

  function bindMessageEvents() {
    msgsEl.querySelectorAll("[data-think-toggle]").forEach((el) => {
      el.onclick = () => {
        const idx = Number(el.dataset.thinkToggle);
        session.messages[idx].thinkOpen = !(session.messages[idx].thinkOpen ?? true);
        msgsEl.innerHTML = renderMessagesHtml(session);
        bindMessageEvents();
      };
    });
    msgsEl.querySelectorAll(".quick-prompt").forEach((b) => {
      b.onclick = () => {
        inputEl.value = b.dataset.p;
        sendMessage();
      };
    });
  }
  bindMessageEvents();

  async function sendMessage() {
    if (store.chatAbort) return;
    const text = inputEl.value.trim();
    if (!text && !store.chatPendingImages.length) return;
    const imgs = store.chatPendingImages.splice(0);
    renderAttachments();
    inputEl.value = "";

    const userMsg = { role: "user", text, images: imgs };
    session.messages.push(userMsg);
    if (session.messages.length === 1 && text) {
      session.title = text.slice(0, 32);
    }
    const asstMsg = { role: "assistant", text: "", reasoning: "", streaming: true, thinkOpen: true };
    session.messages.push(asstMsg);

    const stopBtn = root.querySelector("#btn-stop-chat");
    const sendBtn = root.querySelector("#btn-send-chat");
    const ctrl = new AbortController();
    store.chatAbort = ctrl;
    stopBtn.classList.remove("hidden");
    sendBtn.disabled = true;

    const refreshMsgs = () => {
      msgsEl.innerHTML = renderMessagesHtml(session);
      bindMessageEvents();
      msgsEl.scrollTop = msgsEl.scrollHeight;
    };
    refreshMsgs();

    try {
      // Build payload excluding the placeholder assistant message.
      const tempSession = { ...session, messages: session.messages.slice(0, -1) };
      const payload = buildChatPayload(tempSession, true);
      const res = await streamChat(payload, {
        signal: ctrl.signal,
        onDelta: ({ content, reasoning, logprobs, toolCalls }) => {
          asstMsg.text = content;
          asstMsg.reasoning = reasoning;
          asstMsg.logprobs = logprobs;
          asstMsg.toolCalls = toolCalls;
          refreshMsgs();
        },
      });
      asstMsg.text = res.content;
      asstMsg.reasoning = res.reasoning;
      asstMsg.logprobs = res.logprobs;
      asstMsg.toolCalls = res.toolCalls;
      asstMsg.metrics = res.metrics;
      asstMsg.streaming = false;
      for (const im of imgs) im.uploaded = true;
      saveSessions();
    } catch (err) {
      asstMsg.streaming = false;
      if (err.name === "AbortError") {
        toast("Generation stopped");
      } else {
        asstMsg.text = asstMsg.text || `Error: ${err.message}`;
        toast(err.message || "Request failed", "err");
      }
    } finally {
      store.chatAbort = null;
      stopBtn.classList.add("hidden");
      sendBtn.disabled = false;
      refreshMsgs();
    }
  }

  root.querySelector("#btn-send-chat").onclick = sendMessage;
  root.querySelector("#btn-stop-chat").onclick = () => store.chatAbort?.abort();
  inputEl.onkeydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };
  msgsEl.scrollTop = msgsEl.scrollHeight;
}

/* =========================================================================
   2. MULTIMODAL EMBEDDING & RERANK LAB
   ========================================================================= */

function ensureDemoDocs() {
  if (store.retrieval.docs.length) return;
  store.retrieval.docs = [
    {
      id: cryptoId(),
      label: "Doc 1 · Orin Latency Chart (Visual)",
      text: "Jetson AGX Orin 64GB SM87 end-to-end throughput benchmark card",
      image: makeSyntheticCardDataUrl(
        "ORIN 64GB BENCHMARK",
        "E8P Q4A8 · SM87 · MTP=3",
        "#38bdf8",
        [
          { label: "Translate-2B", pct: 0.92, val: "153.8 tok/s" },
          { label: "Qwen3.5-4B", pct: 0.72, val: "114.7 tok/s" },
          { label: "Qwen3.8-27B", pct: 0.35, val: "24.6 tok/s" },
        ],
      ),
    },
    {
      id: cryptoId(),
      label: "Doc 2 · Prefix Cache Memory Spec",
      text: "Radix prefix cache shares immutable CUDA VMM KV pages across requests and optionally spills evicted blocks to host CPU memory.",
      image: "",
    },
    {
      id: cryptoId(),
      label: "Doc 3 · Financial Q4 Slide (Visual)",
      text: "Quarterly revenue breakdown and operating margin summary",
      image: makeSyntheticCardDataUrl(
        "Q4 FINANCIAL SUMMARY",
        "Operating Margin & Growth",
        "#10b981",
        [
          { label: "Cloud API", pct: 0.85, val: "$42.1M" },
          { label: "Edge SDK", pct: 0.58, val: "$28.4M" },
          { label: "Enterprise", pct: 0.44, val: "$19.8M" },
        ],
      ),
    },
    {
      id: cryptoId(),
      label: "Doc 4 · 中文文档（多模态检索）",
      text: "WeMM-Embedding-2B 支持中英文文本、单图、多图及图文混排文档，并通过 Matryoshka 维度裁剪至 64–2048 维实现紧凑向量存储。",
      image: "",
    },
  ];
}

function dot(a, b) {
  let s = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

function normalize(v) {
  let n = Math.sqrt(dot(v, v));
  return n > 0 ? v.map((x) => x / n) : v;
}

export function renderRetrievalView(root) {
  ensureDemoDocs();
  const r = store.retrieval;
  const embedModels = modelsByTask(["embedding"]);
  const rerankModels = modelsByTask(["rerank"]);
  const activeEmbed = embedModels.find((m) => m.id === r.embedModel) || embedModels[0];
  const dims = activeEmbed?.capabilities?.dimensions || [64, 128, 256, 512, 1024, 2048];
  if (!dims.includes(r.dimension)) r.dimension = dims[dims.length - 1];

  root.innerHTML = `<div class="page-scroll">
    <div class="page-head">
      <div>
        <h1>Multimodal Embedding &amp; Rerank Lab</h1>
        <p>Test text, image, and interleaved document retrieval with Matryoshka dimension slicing (WeMM-Embedding-2B / Nemotron) and Qwen3-Reranker comparison.</p>
      </div>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
        <button id="btn-load-demo" class="btn btn-sm">Reset Demo Docs</button>
        <button id="btn-run-embed" class="btn btn-primary" ${r.busy ? "disabled" : ""}>${r.busy ? "Running…" : "▶ Compute Embeddings"}</button>
        ${rerankModels.length ? `<button id="btn-run-rerank" class="btn" ${r.busy ? "disabled" : ""}>⇅ Run Rerank</button>` : ""}
      </div>
    </div>

    <div class="card" style="margin-bottom:14px">
      <div class="grid-3">
        <div class="field" style="margin:0">
          <label>Embedding Model (/v1/embeddings)</label>
          <select id="ret-embed-model">
            ${
              embedModels.length
                ? embedModels.map((m) => `<option value="${escapeHtml(m.id)}" ${m.id === r.embedModel ? "selected" : ""}>${escapeHtml(m.id)}</option>`).join("")
                : `<option value="">No embedding model loaded</option>`
            }
          </select>
        </div>
        <div class="field" style="margin:0">
          <label>Reranker Model (/v1/rerank · optional)</label>
          <select id="ret-rerank-model">
            ${
              rerankModels.length
                ? rerankModels.map((m) => `<option value="${escapeHtml(m.id)}" ${m.id === r.rerankModel ? "selected" : ""}>${escapeHtml(m.id)}</option>`).join("")
                : `<option value="">None loaded</option>`
            }
          </select>
        </div>
        <div class="field" style="margin:0">
          <label>Matryoshka Output Dimension (${((r.dimension / dims[dims.length - 1]) * 100).toFixed(0)}% size)</label>
          <div class="seg-group" id="dim-picker">
            ${dims.map((d) => `<button class="seg-btn ${d === r.dimension ? "active" : ""}" data-dim="${d}">${d}</button>`).join("")}
          </div>
        </div>
      </div>
    </div>

    <div class="grid-2">
      <div style="display:flex;flex-direction:column;gap:14px">
        <div class="card">
          <div class="card-title">
            <span>Query (Text + Optional Images)</span>
            <div>
              <input type="file" id="ret-q-img-input" accept="image/png,image/jpeg,image/webp" multiple class="hidden" />
              <button id="btn-ret-q-img" class="btn btn-sm">+ Query Image</button>
            </div>
          </div>
          <textarea id="ret-query-text" rows="3" placeholder="Enter search query...">${escapeHtml(r.queryText)}</textarea>
          <div class="composer-attachments" style="margin-top:8px" id="ret-q-imgs">
            ${r.queryImages
              .map(
                (url, i) => `<div class="attach-thumb"><img src="${url}" /><button class="attach-remove" data-rmq="${i}">✕</button></div>`,
              )
              .join("")}
          </div>
        </div>

        <div class="card">
          <div class="card-title">
            <span>Candidate Corpus (${r.docs.length})</span>
            <div style="display:flex;gap:6px">
              <input type="file" id="ret-doc-img-input" accept="image/png,image/jpeg,image/webp" multiple class="hidden" />
              <button id="btn-add-img-doc" class="btn btn-sm">+ Image Doc</button>
              <button id="btn-add-text-doc" class="btn btn-sm">+ Text Doc</button>
            </div>
          </div>
          <div id="ret-docs-list">
            ${r.docs
              .map(
                (d, idx) => `<div class="doc-item">
                  <div class="field-row">
                    <span class="mono small" style="color:var(--accent)">#${idx + 1} · ${escapeHtml(d.label)}</span>
                    <button class="btn btn-ghost btn-sm rm-doc" data-idx="${idx}">✕</button>
                  </div>
                  <div style="display:flex;gap:10px;align-items:flex-start">
                    ${d.image ? `<img src="${d.image}" style="height:56px;border-radius:4px;border:1px solid var(--border)" />` : ""}
                    <textarea class="doc-text" data-idx="${idx}" rows="2">${escapeHtml(d.text)}</textarea>
                  </div>
                </div>`,
              )
              .join("")}
          </div>
        </div>
      </div>

      <div style="display:flex;flex-direction:column;gap:14px">
        <div class="card">
          <div class="card-title">
            <span>Retrieval Ranking</span>
            <span class="mono small muted">${r.results ? `${r.results.elapsedMs.toFixed(0)} ms · ${r.results.dim}d · ${r.results.tokens} tok` : "Not run yet"}</span>
          </div>
          <div id="ret-ranking">${renderRetrievalRankingHtml(r)}</div>
        </div>

        <div class="card">
          <div class="card-title">
            <span>Pairwise Cosine Similarity Matrix</span>
            <span class="small muted">Q + D1..D${r.docs.length}</span>
          </div>
          <div id="ret-heatmap">${renderHeatmapHtml(r)}</div>
        </div>
      </div>
    </div>
  </div>`;

  root.querySelector("#ret-embed-model").onchange = (e) => (r.embedModel = e.target.value);
  root.querySelector("#ret-rerank-model").onchange = (e) => (r.rerankModel = e.target.value);
  root.querySelectorAll("#dim-picker .seg-btn").forEach((b) => {
    b.onclick = () => {
      r.dimension = Number(b.dataset.dim);
      renderRetrievalView(root);
    };
  });
  root.querySelector("#ret-query-text").oninput = (e) => (r.queryText = e.target.value);
  root.querySelector("#btn-ret-q-img").onclick = () => root.querySelector("#ret-q-img-input").click();
  root.querySelector("#ret-q-img-input").onchange = async (e) => {
    for (const f of e.target.files) r.queryImages.push(await fileToDataUrl(f));
    renderRetrievalView(root);
  };
  root.querySelectorAll("[data-rmq]").forEach((b) => {
    b.onclick = () => { r.queryImages.splice(Number(b.dataset.rmq), 1); renderRetrievalView(root); };
  });
  root.querySelector("#btn-add-text-doc").onclick = () => {
    r.docs.push({ id: cryptoId(), label: `Text Doc ${r.docs.length + 1}`, text: "", image: "" });
    renderRetrievalView(root);
  };
  root.querySelector("#btn-add-img-doc").onclick = () => root.querySelector("#ret-doc-img-input").click();
  root.querySelector("#ret-doc-img-input").onchange = async (e) => {
    for (const f of e.target.files) {
      r.docs.push({ id: cryptoId(), label: f.name, text: "", image: await fileToDataUrl(f) });
    }
    renderRetrievalView(root);
  };
  root.querySelectorAll(".rm-doc").forEach((b) => {
    b.onclick = () => { r.docs.splice(Number(b.dataset.idx), 1); renderRetrievalView(root); };
  });
  root.querySelectorAll(".doc-text").forEach((ta) => {
    ta.oninput = (e) => { r.docs[Number(ta.dataset.idx)].text = e.target.value; };
  });
  root.querySelector("#btn-load-demo").onclick = () => {
    r.docs = [];
    r.results = null;
    r.rerankResults = null;
    ensureDemoDocs();
    renderRetrievalView(root);
  };

  root.querySelector("#btn-run-embed").onclick = async () => {
    if (!r.embedModel) return toast("No embedding model available", "err");
    if (!r.docs.length) return toast("Add at least one document", "err");
    r.busy = true;
    renderRetrievalView(root);
    try {
      const formatItem = (text, images) =>
        images && images.length ? { text: text || "", images } : text || " ";
      const inputs = [
        formatItem(r.queryText, r.queryImages),
        ...r.docs.map((d) => formatItem(d.text, d.image ? [d.image] : [])),
      ];
      const t0 = performance.now();
      const resp = await apiFetch("/v1/embeddings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: r.embedModel, input: inputs, dimensions: r.dimension }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data?.error?.message || `HTTP ${resp.status}`);
      const elapsedMs = performance.now() - t0;
      const vecs = data.data.sort((a, b) => a.index - b.index).map((x) => normalize(x.embedding));
      const qVec = vecs[0];
      const docVecs = vecs.slice(1);
      const ranked = docVecs
        .map((v, i) => ({ idx: i, score: dot(qVec, v) }))
        .sort((a, b) => b.score - a.score);
      const matrix = vecs.map((a) => vecs.map((b) => dot(a, b)));
      r.results = {
        elapsedMs,
        dim: qVec.length,
        tokens: data.usage?.total_tokens ?? 0,
        ranked,
        matrix,
      };
      toast(`Embedded ${inputs.length} items (${qVec.length}d) in ${elapsedMs.toFixed(0)} ms`, "ok");
    } catch (err) {
      toast(err.message || "Embedding failed", "err");
    } finally {
      r.busy = false;
      renderRetrievalView(root);
    }
  };

  const rerankBtn = root.querySelector("#btn-run-rerank");
  if (rerankBtn) {
    rerankBtn.onclick = async () => {
      if (!r.rerankModel) return toast("No reranker model available", "err");
      r.busy = true;
      renderRetrievalView(root);
      try {
        const t0 = performance.now();
        const resp = await apiFetch("/v1/rerank", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model: r.rerankModel,
            query: r.queryText,
            documents: r.docs.map((d) => d.text || d.label),
          }),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data?.error?.message || `HTTP ${resp.status}`);
        r.rerankResults = {
          elapsedMs: performance.now() - t0,
          results: data.results || [],
        };
        toast(`Reranked ${r.docs.length} docs in ${r.rerankResults.elapsedMs.toFixed(0)} ms`, "ok");
      } catch (err) {
        toast(err.message || "Rerank failed", "err");
      } finally {
        r.busy = false;
        renderRetrievalView(root);
      }
    };
  }
}

function renderRetrievalRankingHtml(r) {
  if (r.rerankResults?.results?.length) {
    const embedOrder = new Map((r.results?.ranked || []).map((x, rank) => [x.idx, rank]));
    return r.rerankResults.results
      .map((item, rank) => {
        const doc = r.docs[item.index];
        const prevRank = embedOrder.get(item.index);
        let deltaHtml = "";
        if (prevRank != null) {
          const d = prevRank - rank;
          deltaHtml =
            d > 0
              ? `<span class="badge badge-green">↑ +${d}</span>`
              : d < 0
                ? `<span class="badge badge-red">↓ ${d}</span>`
                : `<span class="badge">=</span>`;
        }
        const pct = Math.max(0, Math.min(100, item.relevance_score * 100));
        return `<div class="rank-row">
          <div class="rank-num">${rank + 1}</div>
          <div style="flex:1;min-width:0">
            <div class="field-row">
              <strong>${escapeHtml(doc?.label || `Doc ${item.index + 1}`)}</strong>
              <div style="display:flex;gap:6px;align-items:center">${deltaHtml}<span class="mono small">${item.relevance_score.toFixed(4)}</span></div>
            </div>
            <div class="small dim" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escapeHtml(doc?.text || "")}</div>
            <div class="score-bar-track"><div class="score-bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
          </div>
        </div>`;
      })
      .join("");
  }
  if (!r.results) {
    return `<p class="small muted">Click <strong>Compute Embeddings</strong> to score query against candidate documents and visualize similarity.</p>`;
  }
  return r.results.ranked
    .map((item, rank) => {
      const doc = r.docs[item.idx];
      const pct = Math.max(0, Math.min(100, ((item.score + 0.1) / 1.1) * 100));
      return `<div class="rank-row">
        <div class="rank-num">${rank + 1}</div>
        ${doc?.image ? `<img src="${doc.image}" style="height:40px;border-radius:4px;border:1px solid var(--border)" />` : ""}
        <div style="flex:1;min-width:0">
          <div class="field-row">
            <strong>${escapeHtml(doc?.label || `Doc ${item.idx + 1}`)}</strong>
            <span class="mono small" style="color:var(--green)">cos = ${item.score.toFixed(4)}</span>
          </div>
          <div class="small dim" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escapeHtml(doc?.text || "")}</div>
          <div class="score-bar-track"><div class="score-bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
        </div>
      </div>`;
    })
    .join("");
}

function renderHeatmapHtml(r) {
  if (!r.results?.matrix) {
    return `<p class="small muted">Similarity matrix appears here after computing embeddings.</p>`;
  }
  const m = r.results.matrix;
  const labels = ["Q", ...r.docs.map((_, i) => `D${i + 1}`)];
  const cols = labels.length + 1;
  let cells = `<div class="hm-cell muted"></div>` + labels.map((l) => `<div class="hm-cell muted">${l}</div>`).join("");
  for (let i = 0; i < m.length; i++) {
    cells += `<div class="hm-cell muted">${labels[i]}</div>`;
    for (let j = 0; j < m[i].length; j++) {
      const v = m[i][j];
      const alpha = Math.max(0.08, Math.min(0.85, (v + 0.1) * 0.85));
      const bg = i === j ? "rgba(56,189,248,0.22)" : `rgba(16,185,129,${alpha.toFixed(2)})`;
      cells += `<div class="hm-cell" style="background:${bg}" title="${labels[i]} × ${labels[j]} = ${v.toFixed(4)}">${v.toFixed(2)}</div>`;
    }
  }
  return `<div class="heatmap-grid" style="grid-template-columns:repeat(${cols}, minmax(44px, 1fr))">${cells}</div>`;
}

/* =========================================================================
   3. AUDIO STUDIO (ASR)
   ========================================================================= */

let mediaRecorder = null;
let recordChunks = [];

export function renderAudioView(root) {
  const a = store.audio;
  const asrModels = modelsByTask(["asr"]);
  const allModels = store.state?.models || [];
  const opts = asrModels.length ? asrModels : allModels;

  root.innerHTML = `<div class="page-scroll">
    <div class="page-head">
      <div>
        <h1>Audio Transcription Studio</h1>
        <p>Transcribe local audio files or record directly from your microphone via <code>/v1/audio/transcriptions</code> (Qwen3-ASR-1.7B).</p>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-title"><span>Input Source</span></div>
        <div class="field">
          <label>ASR Model</label>
          <select id="asr-model">
            ${opts.length ? opts.map((m) => `<option value="${escapeHtml(m.id)}" ${m.id === a.model ? "selected" : ""}>${escapeHtml(m.id)}</option>`).join("") : `<option value="qwen3-asr-1.7b">qwen3-asr-1.7b</option>`}
          </select>
        </div>
        <div class="grid-2" style="gap:8px">
          <div class="field">
            <label>Language Hint (optional, e.g. zh / en)</label>
            <input type="text" id="asr-lang" value="${escapeHtml(a.language)}" placeholder="Auto-detect" />
          </div>
          <div class="field">
            <label>Prompt / Vocabulary Hint</label>
            <input type="text" id="asr-prompt" value="${escapeHtml(a.prompt)}" placeholder="Domain terms..." />
          </div>
        </div>

        <input type="file" id="asr-file-input" accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a" class="hidden" />
        <div id="asr-dropzone" class="dropzone" style="margin:10px 0">
          ${a.fileName ? `<strong>${escapeHtml(a.fileName)}</strong><div class="small muted">${fmtBytes(a.file?.size)}</div>` : `Drop audio file here (WAV / MP3 / FLAC / OGG / M4A) or click to browse`}
        </div>

        <div style="display:flex;gap:8px;flex-wrap:wrap">
          <button id="btn-asr-rec" class="btn ${a.recording ? "btn-danger" : ""}">${a.recording ? "■ Stop Recording" : "● Record Mic"}</button>
          <button id="btn-asr-run" class="btn btn-primary" ${!a.file || a.busy ? "disabled" : ""}>${a.busy ? "Transcribing…" : "▶ Transcribe"}</button>
        </div>
      </div>

      <div class="card">
        <div class="card-title">
          <span>Transcript</span>
          ${a.result ? `<span class="mono small muted">${a.result.elapsedMs.toFixed(0)} ms</span>` : ""}
        </div>
        ${
          a.result
            ? `<div style="white-space:pre-wrap;font-size:14px;line-height:1.65;background:var(--bg);padding:12px;border-radius:6px;border:1px solid var(--border)">${escapeHtml(a.result.text)}</div>
               <div style="margin-top:10px"><button class="btn btn-sm copy-code-btn" data-code="${escapeHtml(a.result.text)}">Copy Transcript</button></div>`
            : `<p class="small muted">Upload an audio clip or record from your microphone to run native Rust audio decode + GPU transcription.</p>`
        }
      </div>
    </div>
  </div>`;

  root.querySelector("#asr-model").onchange = (e) => (a.model = e.target.value);
  root.querySelector("#asr-lang").oninput = (e) => (a.language = e.target.value);
  root.querySelector("#asr-prompt").oninput = (e) => (a.prompt = e.target.value);

  const dz = root.querySelector("#asr-dropzone");
  const fi = root.querySelector("#asr-file-input");
  dz.onclick = () => fi.click();
  dz.ondragover = (e) => { e.preventDefault(); dz.classList.add("dragover"); };
  dz.ondragleave = () => dz.classList.remove("dragover");
  dz.ondrop = (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    const f = e.dataTransfer.files[0];
    if (f) { a.file = f; a.fileName = f.name; renderAudioView(root); }
  };
  fi.onchange = (e) => {
    const f = e.target.files[0];
    if (f) { a.file = f; a.fileName = f.name; renderAudioView(root); }
  };

  root.querySelector("#btn-asr-rec").onclick = async () => {
    if (a.recording && mediaRecorder) {
      mediaRecorder.stop();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      recordChunks = [];
      mediaRecorder = new MediaRecorder(stream);
      mediaRecorder.ondataavailable = (e) => { if (e.data.size) recordChunks.push(e.data); };
      mediaRecorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        a.recording = false;
        try {
          const rawBlob = new Blob(recordChunks, { type: mediaRecorder.mimeType || "audio/webm" });
          const wav = await blobToWav16k(rawBlob);
          a.file = new File([wav], "recording-16k.wav", { type: "audio/wav" });
          a.fileName = a.file.name;
          toast("Captured 16 kHz WAV clip", "ok");
        } catch (err) {
          toast("Audio encoding failed: " + err.message, "err");
        }
        renderAudioView(root);
      };
      mediaRecorder.start();
      a.recording = true;
      renderAudioView(root);
    } catch (err) {
      toast("Microphone unavailable: " + err.message, "err");
    }
  };

  root.querySelector("#btn-asr-run").onclick = async () => {
    if (!a.file) return;
    a.busy = true;
    renderAudioView(root);
    try {
      const form = new FormData();
      form.append("model", a.model || opts[0]?.id || "qwen3-asr-1.7b");
      form.append("file", a.file, a.fileName || "audio.wav");
      if (a.language.trim()) form.append("language", a.language.trim());
      if (a.prompt.trim()) form.append("prompt", a.prompt.trim());
      const t0 = performance.now();
      const resp = await apiFetch("/v1/audio/transcriptions", { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data?.error?.message || `HTTP ${resp.status}`);
      a.result = { text: data.text || "", elapsedMs: performance.now() - t0 };
      toast("Transcription complete", "ok");
    } catch (err) {
      toast(err.message || "Transcription failed", "err");
    } finally {
      a.busy = false;
      renderAudioView(root);
    }
  };
}

/* =========================================================================
   4. TELEMETRY & MEMORY DECK
   ========================================================================= */

function drawSparkChart(canvas, series, color, maxValOverride = null, unit = "") {
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 320;
  const h = canvas.clientHeight || 140;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const padL = 38, padR = 10, padT = 10, padB = 18;
  const cw = w - padL - padR;
  const ch = h - padT - padB;
  const vals = series.length ? series : [0];
  const maxV = Math.max(maxValOverride ?? 1, ...vals, 1e-6);

  ctx.strokeStyle = "rgba(148,163,184,0.16)";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const y = padT + (ch * i) / 3;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillStyle = "#647287";
    ctx.font = "10px monospace";
    const lbl = ((maxV * (3 - i)) / 3).toFixed(maxV >= 10 ? 0 : 1) + unit;
    ctx.fillText(lbl, 2, y + 3);
  }

  if (vals.length < 2) return;
  ctx.beginPath();
  vals.forEach((v, i) => {
    const x = padL + (cw * i) / (vals.length - 1);
    const y = padT + ch - (Math.min(v, maxV) / maxV) * ch;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.lineTo(padL + cw, padT + ch);
  ctx.lineTo(padL, padT + ch);
  ctx.closePath();
  ctx.fillStyle = color.replace(")", ", 0.14)").replace("rgb", "rgba");
  ctx.fill();
}

export function renderTelemetryView(root) {
  root.innerHTML = `<div class="page-scroll">
    <div class="page-head">
      <div>
        <h1>Engine Telemetry &amp; Unified Memory</h1>
        <p>Live scheduler, Radix prefix cache, speculative decoding (MTP), and unified memory diagnostics.</p>
      </div>
      <div style="display:flex;gap:8px;align-items:center">
        <button id="btn-tel-pause" class="btn btn-sm">${store.pollPaused ? "▶ Resume" : "❚❚ Pause"}</button>
        <button id="btn-tel-refresh" class="btn btn-sm">↻ Refresh</button>
      </div>
    </div>

    <div class="grid-4" id="tel-kpis" style="margin-bottom:14px"></div>

    <div class="card" style="margin-bottom:14px" id="tel-mem-card"></div>

    <div class="grid-3" style="margin-bottom:14px">
      <div class="card">
        <div class="card-title"><span>Live Decode Throughput</span><span class="mono small" id="tel-tps-now">—</span></div>
        <canvas id="chart-tps" class="chart-canvas"></canvas>
      </div>
      <div class="card">
        <div class="card-title"><span>Active Requests</span><span class="mono small" id="tel-act-now">—</span></div>
        <canvas id="chart-active" class="chart-canvas"></canvas>
      </div>
      <div class="card">
        <div class="card-title"><span>Prefix Cache Hit Rate</span><span class="mono small" id="tel-hit-now">—</span></div>
        <canvas id="chart-hit" class="chart-canvas"></canvas>
      </div>
    </div>

    <div class="card" id="tel-details"></div>
  </div>`;

  root.querySelector("#btn-tel-pause").onclick = () => {
    store.pollPaused = !store.pollPaused;
    renderTelemetryView(root);
  };
  root.querySelector("#btn-tel-refresh").onclick = () => pollState();
  refreshTelemetryLive();
}

export function refreshTelemetryLive() {
  const kpis = document.getElementById("tel-kpis");
  if (!kpis || !store.state) return;
  const tel = store.state.telemetry || {};
  const m = tel.measurements || {};
  const sys = store.state.system || {};
  const last = store.history[store.history.length - 1] || {};
  const hitPct = ((m.prefix_cache_hit_ratio || 0) * 100).toFixed(1);

  kpis.innerHTML = `
    <div class="card">
      <div class="card-title"><span>Active / Queued</span></div>
      <div class="kpi-val mono">${tel.active_requests ?? 0} <span class="muted">/ ${tel.queued_requests ?? 0}</span></div>
      <div class="kpi-sub">Continuous batching slots</div>
    </div>
    <div class="card">
      <div class="card-title"><span>Generated Tokens</span></div>
      <div class="kpi-val mono">${(m.generated_tokens_total ?? 0).toLocaleString()}</div>
      <div class="kpi-sub">Prompt: ${(m.prompt_tokens_total ?? 0).toLocaleString()} · Cached: ${(m.cached_prompt_tokens_total ?? 0).toLocaleString()}</div>
    </div>
    <div class="card">
      <div class="card-title"><span>Prefix Cache Hit</span></div>
      <div class="kpi-val mono" style="color:var(--green)">${hitPct}%</div>
      <div class="kpi-sub">Dev ${fmtBytes(tel.device_prefix_bytes)} · CPU ${fmtBytes(tel.host_prefix_bytes)}</div>
    </div>
    <div class="card">
      <div class="card-title"><span>Avg TTFT / Decode</span></div>
      <div class="kpi-val mono">${(m.ttft_avg_ms ?? 0).toFixed(0)} <span class="small muted">ms</span></div>
      <div class="kpi-sub">Avg decode phase: ${(m.decode_avg_ms ?? 0).toFixed(0)} ms</div>
    </div>`;

  const total = sys.mem_total_bytes || 1;
  const used = sys.mem_used_bytes || 0;
  const avail = sys.mem_available_bytes || 0;
  const prefixBytes = (tel.device_prefix_bytes || 0) + (tel.host_prefix_bytes || 0);
  const otherUsed = Math.max(0, used - prefixBytes);
  const otherPct = Math.min(100, (otherUsed / total) * 100);
  const prefixPct = Math.min(100 - otherPct, (prefixBytes / total) * 100);

  document.getElementById("tel-mem-card").innerHTML = `
    <div class="card-title">
      <span>Unified / Host Memory Allocation</span>
      <span class="mono small">${fmtBytes(used)} used · ${fmtBytes(avail)} available · ${fmtBytes(total)} total</span>
    </div>
    <div class="stack-bar">
      <div class="stack-seg" style="width:${otherPct.toFixed(1)}%;background:var(--accent)" title="Weights + Runtime + OS"></div>
      <div class="stack-seg" style="width:${prefixPct.toFixed(1)}%;background:var(--green)" title="Prefix Cache"></div>
    </div>
    <div style="display:flex;gap:16px;font-size:11.5px;color:var(--text-dim);flex-wrap:wrap">
      <span><span style="color:var(--accent)">■</span> Resident Weights &amp; Runtime (${fmtBytes(otherUsed)})</span>
      <span><span style="color:var(--green)">■</span> Prefix Cache (${fmtBytes(prefixBytes)})</span>
      <span><span style="color:var(--text-muted)">■</span> Free Headroom (${fmtBytes(avail)})</span>
    </div>`;

  const tpsEl = document.getElementById("tel-tps-now");
  const actEl = document.getElementById("tel-act-now");
  const hitEl = document.getElementById("tel-hit-now");
  if (tpsEl) tpsEl.textContent = `${(last.genTokPerSec || 0).toFixed(1)} tok/s`;
  if (actEl) actEl.textContent = `${last.active || 0} active`;
  if (hitEl) hitEl.textContent = `${hitPct}%`;

  drawSparkChart(document.getElementById("chart-tps"), store.history.map((h) => h.genTokPerSec), "rgb(56, 189, 248)", null, "");
  drawSparkChart(document.getElementById("chart-active"), store.history.map((h) => h.active), "rgb(245, 158, 11)", 4, "");
  drawSparkChart(document.getElementById("chart-hit"), store.history.map((h) => h.prefixHitPct), "rgb(16, 185, 129)", 100, "%");

  const mtp = tel.mtp ? (tel.mtp.enabled ? `Enabled (max ${tel.mtp.max_drafts} drafts)` : "Disabled") : "—";
  const imgC = tel.image_cache;
  document.getElementById("tel-details").innerHTML = `
    <div class="card-title"><span>Runtime Configuration &amp; Caches</span></div>
    <div class="grid-3 small mono">
      <div><span class="muted">MTP Speculative:</span> ${escapeHtml(mtp)}</div>
      <div><span class="muted">Prompt Lookup:</span> ${tel.prompt_lookup ? "Enabled" : "Off"}</div>
      <div><span class="muted">Scheduler Policy:</span> ${escapeHtml(tel.scheduler?.policy || "—")}</div>
      <div><span class="muted">Max Active / Batch:</span> ${tel.scheduler?.max_active ?? "—"} / ${tel.scheduler?.max_batch_tokens ?? "—"}</div>
      <div><span class="muted">Image Cache:</span> ${imgC ? `${imgC.entries} entries (${fmtBytes(imgC.resident_bytes)}, ${imgC.hits} hits, ${imgC.reference_hits} UUID hits)` : "—"}</div>
      <div><span class="muted">Endpoint Metrics:</span> <a href="/metrics" target="_blank" style="color:var(--accent)">/metrics</a> · <a href="/health" target="_blank" style="color:var(--accent)">/health</a></div>
    </div>`;
}

/* =========================================================================
   5. MODEL FLEET
   ========================================================================= */

export function renderFleetView(root) {
  const models = store.state?.models || [];
  const managed = store.state?.mode === "managed";
  const admin = Boolean(store.state?.admin_enabled);

  root.innerHTML = `<div class="page-scroll">
    <div class="page-head">
      <div>
        <h1>Model Fleet</h1>
        <p>${managed ? "Managed multi-model catalog with lazy loading and memory-aware eviction." : "Single-model direct serving mode."}</p>
      </div>
      <div style="display:flex;gap:8px;align-items:center">
        ${managed && !admin ? `<span class="badge badge-amber" title="Restart with --ui-admin to enable load/stop/logs buttons">Read-Only (enable --ui-admin for controls)</span>` : ""}
        <button id="btn-fleet-refresh" class="btn btn-sm">↻ Refresh</button>
      </div>
    </div>

    ${
      !models.length
        ? `<div class="card"><p class="muted">No models registered yet. Register one via CLI:</p>
           <pre class="mono small" style="background:var(--bg);padding:10px;border-radius:6px;border:1px solid var(--border)">orinfer import qwen3.8-27b /path/to/prepared-model</pre></div>`
        : `<div class="grid-2">${models
            .map((m) => {
              const stateBadge =
                m.state === "ready"
                  ? "badge-green"
                  : m.state === "loading" || m.state === "starting" || m.state === "draining"
                    ? "badge-amber"
                    : m.state === "failed"
                      ? "badge-red"
                      : "";
              const mods = (m.capabilities?.modalities || []).join(" · ");
              const cliLoad = `orinfer load ${m.id}`;
              const cliStop = `orinfer stop ${m.id}`;
              return `<div class="card">
                <div class="field-row" style="margin-bottom:8px">
                  <strong style="font-size:15px">${escapeHtml(m.id)}</strong>
                  <div style="display:flex;gap:6px">
                    <span class="badge badge-accent">${escapeHtml(m.task || "model")}</span>
                    <span class="badge ${stateBadge}">${escapeHtml(m.state || "idle")}</span>
                  </div>
                </div>
                <div class="grid-2 small mono dim" style="gap:6px;margin-bottom:10px">
                  <div>Arch: ${escapeHtml(m.architecture || "native")}</div>
                  <div>Modalities: ${escapeHtml(mods || "text")}</div>
                  <div>Context: ${(m.max_context || 0).toLocaleString()}</div>
                  <div>Weights: ${fmtBytes(m.weight_bytes)}</div>
                  <div>Active / Queued: ${m.active_requests ?? 0} / ${m.queued_requests ?? 0}</div>
                  <div>${m.pid ? `PID ${m.pid} · Idle ${fmtDuration(m.idle_s)}` : `Keep-alive: ${m.keep_alive_s ? fmtDuration(m.keep_alive_s) : "default"}`}</div>
                </div>
                <div style="display:flex;gap:6px;flex-wrap:wrap">
                  ${
                    managed && admin
                      ? `<button class="btn btn-sm fleet-load" data-m="${escapeHtml(m.id)}">Load</button>
                         <button class="btn btn-sm btn-danger fleet-stop" data-m="${escapeHtml(m.id)}">Unload</button>
                         <button class="btn btn-sm fleet-logs" data-m="${escapeHtml(m.id)}">Logs</button>`
                      : managed
                        ? `<button class="btn btn-sm copy-code-btn" data-code="${escapeHtml(cliLoad)}">Copy: ${escapeHtml(cliLoad)}</button>
                           <button class="btn btn-sm copy-code-btn" data-code="${escapeHtml(cliStop)}">Copy: ${escapeHtml(cliStop)}</button>`
                        : `<span class="small muted">Direct single-model worker</span>`
                  }
                </div>
              </div>`;
            })
            .join("")}</div>`
    }
  </div>`;

  root.querySelector("#btn-fleet-refresh").onclick = () => pollState().then(() => renderCurrentTab());

  root.querySelectorAll(".fleet-load").forEach((b) => {
    b.onclick = async () => {
      const name = b.dataset.m;
      toast(`Loading ${name}…`);
      const resp = await apiFetch("/ui/api/admin/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) return toast(data?.error?.message || `Load failed (${resp.status})`, "err");
      toast(`${name} ready (PID ${data.pid})`, "ok");
      pollState();
    };
  });

  root.querySelectorAll(".fleet-stop").forEach((b) => {
    b.onclick = async () => {
      const name = b.dataset.m;
      const resp = await apiFetch("/ui/api/admin/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, force: false }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) return toast(data?.error?.message || `Stop failed (${resp.status})`, "err");
      toast(`Unloaded ${name}`, "ok");
      pollState();
    };
  });

  root.querySelectorAll(".fleet-logs").forEach((b) => {
    b.onclick = async () => {
      const name = b.dataset.m;
      const resp = await apiFetch("/ui/api/admin/logs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, tail: 150 }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) return toast(data?.error?.message || `Logs unavailable`, "err");
      openModal(
        `Worker Logs · ${name}`,
        `<pre class="mono small" style="background:var(--bg);padding:10px;border-radius:6px;border:1px solid var(--border);max-height:460px;overflow:auto;white-space:pre-wrap">${escapeHtml(data.text || "(empty)")}</pre>`,
        [{ label: "Close", cls: "btn-primary", onClick: (_, close) => close() }],
      );
    };
  });
}
