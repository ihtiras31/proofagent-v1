let chatHistory = [];
let lastAskResponse = null;

async function loadHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    document.getElementById("badge-device").textContent = data.device;
    document.getElementById("badge-chunks").textContent = data.indexed_chunks;
    document.getElementById("badge-reranker").textContent = data.reranker_enabled ? "ON" : "OFF";
    document.getElementById("badge-model").textContent = data.default_model;
    renderDocumentsList(data.documents || []);
  } catch (err) {
    console.error("Health check failed", err);
  }
}

function renderDocumentsList(docs) {
  const listEl = document.getElementById("docs-list");
  listEl.innerHTML = "";
  if (!docs.length) {
    listEl.innerHTML = '<div class="text-slate-500">No documents indexed.</div>';
    return;
  }
  for (const doc of docs) {
    const row = document.createElement("div");
    row.className = "flex items-center justify-between gap-2 rounded bg-slate-900/70 px-2.5 py-1.5 border border-slate-800";
    row.innerHTML = `
      <button type="button" class="truncate text-left text-slate-200 hover:text-sky-300" title="${escapeHtml(doc.source)}" onclick="inspectDocument('${encodeURIComponent(doc.source)}')">${escapeHtml(doc.source)} <span class="text-slate-500">(${doc.chunk_count})</span></button>
      <div class="flex items-center gap-2 shrink-0">
        <button type="button" class="text-sky-400 hover:text-sky-300" onclick="inspectDocument('${encodeURIComponent(doc.source)}')">View</button>
        <button type="button" class="text-rose-400 hover:text-rose-300" onclick="deleteDoc('${encodeURIComponent(doc.source)}')">Remove</button>
      </div>
    `;
    listEl.appendChild(row);
  }
}

async function deleteDoc(encodedSource) {
  const res = await fetch(`/documents?source=${encodedSource}`, { method: "DELETE" });
  if (res.ok) {
    document.getElementById("ingest-status").textContent = "Document removed from index.";
    await loadHealth();
  }
}

async function inspectDocument(encodedSource, encodedQuote = "") {
  const source = decodeURIComponent(encodedSource);
  let highlightQuote = "";
  try {
    highlightQuote = encodedQuote ? decodeURIComponent(encodedQuote) : "";
  } catch {
    highlightQuote = encodedQuote || "";
  }
  const res = await fetch(`/documents/view?source=${encodeURIComponent(source)}`);
  if (!res.ok) return;
  const data = await res.json();

  const panel = document.getElementById("source-inspector");
  const titleEl = document.getElementById("inspector-source-title");
  const listEl = document.getElementById("inspector-chunks");
  titleEl.textContent = data.source;
  listEl.innerHTML = "";

  const normNeedle = highlightQuote.trim().toLowerCase();
  for (const ch of data.chunks) {
    const isHit = normNeedle && ch.text.toLowerCase().includes(normNeedle);
    const card = document.createElement("div");
    card.className = `rounded border p-2.5 space-y-1 ${
      isHit ? "border-amber-400/60 bg-amber-500/10" : "border-slate-800 bg-slate-900/60"
    }`;
    let renderedText = escapeHtml(ch.text);
    if (isHit) {
      const idx = ch.text.toLowerCase().indexOf(normNeedle);
      const before = escapeHtml(ch.text.slice(0, idx));
      const match = escapeHtml(ch.text.slice(idx, idx + highlightQuote.trim().length));
      const after = escapeHtml(ch.text.slice(idx + highlightQuote.trim().length));
      renderedText = `${before}<mark class="bg-amber-400/35 text-amber-100 px-0.5 rounded">${match}</mark>${after}`;
    }
    card.innerHTML = `
      <div class="text-[11px] font-mono text-sky-400">${escapeHtml(ch.page_or_line)}</div>
      <div class="text-slate-200 whitespace-pre-wrap leading-relaxed">${renderedText}</div>
    `;
    listEl.appendChild(card);
  }
  panel.classList.remove("hidden");
  panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function closeInspector() {
  document.getElementById("source-inspector").classList.add("hidden");
}

document.getElementById("reset-docs-btn").addEventListener("click", async () => {
  const res = await fetch("/documents/reset", { method: "POST" });
  if (res.ok) {
    document.getElementById("ingest-status").textContent = "Sample docs restored.";
    await loadHealth();
  }
});

function switchTab(tab) {
  const sections = { ask: "tab-ask", bench: "tab-bench", lora: "tab-lora" };
  const buttons = { ask: "tab-btn-ask", bench: "tab-btn-bench", lora: "tab-btn-lora" };
  for (const key of Object.keys(sections)) {
    document.getElementById(sections[key]).classList.toggle("hidden", key !== tab);
    document.getElementById(buttons[key]).classList.toggle("active", key === tab);
  }
}

function setSampleQuery(text) {
  document.getElementById("question-input").value = text;
}

function updateContextBadge() {
  const turns = Math.floor(chatHistory.length / 2);
  document.getElementById("context-badge").textContent = `Context: ${turns} turns`;
}

document.getElementById("clear-ctx-btn").addEventListener("click", () => {
  chatHistory = [];
  updateContextBadge();
});

document.getElementById("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = document.getElementById("file-input");
  const statusEl = document.getElementById("ingest-status");
  if (!input.files.length) {
    statusEl.textContent = "Select at least one supported file first.";
    return;
  }
  const formData = new FormData();
  for (const file of input.files) {
    formData.append("files", file);
  }
  statusEl.textContent = "Indexing uploaded files...";
  const res = await fetch("/ingest", { method: "POST", body: formData });
  const data = await res.json();
  if (!res.ok) {
    statusEl.textContent = `Error: ${data.detail || "Upload failed"}`;
    return;
  }
  statusEl.textContent = `Indexed ${data.added_chunks} chunks (${data.total_chunks} total).`;
  loadHealth();
});

document.getElementById("note-btn").addEventListener("click", async () => {
  const source = document.getElementById("note-source").value || "note.txt";
  const text = document.getElementById("note-text").value;
  const statusEl = document.getElementById("ingest-status");
  if (!text.trim()) {
    statusEl.textContent = "Paste some text first.";
    return;
  }
  const res = await fetch("/ingest", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ source, text }),
  });
  const data = await res.json();
  if (!res.ok) {
    statusEl.textContent = `Error: ${data.detail || "Failed"}`;
    return;
  }
  statusEl.textContent = `Added ${data.added_chunks} chunks (${data.total_chunks} total).`;
  document.getElementById("note-text").value = "";
  loadHealth();
});

document.getElementById("github-ingest-btn").addEventListener("click", async () => {
  const repo = document.getElementById("github-repo-input").value.trim();
  const statusEl = document.getElementById("ingest-status");
  if (!repo) {
    statusEl.textContent = "Enter a GitHub repository (e.g. tiangolo/fastapi).";
    return;
  }
  statusEl.textContent = `Fetching files from ${repo}...`;
  const res = await fetch("/ingest/github", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ repo, max_files: 20 }),
  });
  const data = await res.json();
  if (!res.ok) {
    statusEl.textContent = `Error: ${data.detail || "GitHub ingest failed"}`;
    return;
  }
  statusEl.textContent = `Indexed ${data.added_chunks} chunks from ${data.sources.length} repo files.`;
  document.getElementById("github-repo-input").value = "";
  loadHealth();
});

document.getElementById("ask-btn").addEventListener("click", async () => {
  const question = document.getElementById("question-input").value.trim();
  if (!question) return;

  const modelName = document.getElementById("ask-model-select").value;
  const enableSelfCorrection = document.getElementById("self-correct-toggle").checked;
  const useLoraAuditor = document.getElementById("lora-auditor-toggle").checked;
  const streamBox = document.getElementById("ask-stream-box");
  const streamStatus = document.getElementById("stream-status-text");
  const streamSteps = document.getElementById("stream-steps-live");
  const resultsEl = document.getElementById("ask-results");

  streamBox.classList.remove("hidden");
  resultsEl.classList.add("hidden");
  streamSteps.innerHTML = "";
  streamStatus.textContent = "Connecting to local agent stream...";

  try {
    const res = await fetch("/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        model_name: modelName,
        chat_history: chatHistory,
        enable_self_correction: enableSelfCorrection,
        use_lora_auditor: useLoraAuditor,
      }),
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n\n");
      buffer = lines.pop() || "";

      for (const block of lines) {
        const line = block.trim();
        if (!line.startsWith("data: ")) continue;
        const evt = JSON.parse(line.slice(6));
        if (evt.type === "status") {
          streamStatus.textContent = evt.message;
        } else if (evt.type === "step") {
          const item = document.createElement("div");
          item.className = "rounded bg-slate-900/80 border border-slate-800 px-2.5 py-1.5";
          item.textContent = `Step ${evt.step.step_num} [${evt.step.tool_name || "error"}]: ${evt.step.thought}`;
          streamSteps.appendChild(item);
        } else if (evt.type === "self_correcting") {
          streamStatus.textContent = `Self-correcting ${evt.removed_claims.length} ungrounded claim(s)...`;
        } else if (evt.type === "final") {
          lastAskResponse = evt.response;
          chatHistory.push({ role: "user", content: question });
          chatHistory.push({ role: "assistant", content: evt.response.answer });
          updateContextBadge();
          renderAskResults(evt.response);
        } else if (evt.type === "error") {
          streamStatus.textContent = `Error: ${evt.detail}`;
        }
      }
    }
  } finally {
    streamBox.classList.add("hidden");
  }
});

function renderAskResults(data) {
  document.getElementById("ask-results").classList.remove("hidden");
  document.getElementById("answer-text").textContent = data.answer;
  document.getElementById("faithfulness-score").textContent = `${data.audit.faithfulness_score}%`;
  document.getElementById("claim-counts").textContent =
    `${data.audit.supported_count}/${data.audit.total_claims} supported`;

  document.getElementById("abstained-badge").classList.toggle("hidden", !data.abstained);

  const scBanner = document.getElementById("self-correct-banner");
  if (data.audit.was_self_corrected) {
    scBanner.classList.remove("hidden");
    document.getElementById("self-correct-detail").textContent =
      `Initial Faithfulness ${data.audit.initial_faithfulness_score}% -> Post-Correction ${data.audit.faithfulness_score}%. ` +
      `Removed ${data.audit.removed_claims.length} unsupported/contradicted claim(s).`;
  } else {
    scBanner.classList.add("hidden");
  }

  const tel = data.telemetry || {};
  document.getElementById("telemetry-line").textContent =
    `${tel.latency_sec || 0}s · ${tel.tokens_per_sec || 0} tok/s · ${tel.peak_memory_mb || 0} MB`;

  const claimsList = document.getElementById("claims-list");
  claimsList.innerHTML = "";
  if (!data.audit.claims.length) {
    claimsList.innerHTML =
      '<div class="text-xs text-slate-400">No factual claims extracted (clean abstention).</div>';
  } else {
    for (const c of data.audit.claims) {
      const colorMap = {
        SUPPORTED: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
        CONTRADICTED: "border-rose-500/30 bg-rose-500/10 text-rose-300",
        UNSUPPORTED: "border-amber-500/30 bg-amber-500/10 text-amber-300",
      };
      const badgeCls = colorMap[c.status] || colorMap.UNSUPPORTED;
      const card = document.createElement("div");
      card.className = "rounded-lg border border-slate-800 bg-slate-900/70 p-3 space-y-1.5";
      card.innerHTML = `
        <div class="flex items-start justify-between gap-2">
          <span class="text-xs text-slate-100">${escapeHtml(c.claim)}</span>
          <span class="text-[11px] px-2 py-0.5 rounded-full border shrink-0 ${badgeCls}">${c.status}</span>
        </div>
        ${
          c.evidence_quote
            ? `<div class="text-[11px] text-slate-400">Quote (${escapeHtml(c.source || "source")}): "${escapeHtml(c.evidence_quote)}" ${c.source ? `<button type="button" class="ml-1 text-sky-400 hover:underline" onclick="inspectDocument('${encodeURIComponent(c.source)}', '${encodeURIComponent(c.evidence_quote)}')">Inspect Source</button>` : ""}</div>`
            : ""
        }
      `;
      claimsList.appendChild(card);
    }
  }

  const traceList = document.getElementById("trace-list");
  traceList.innerHTML = "";
  for (const s of data.steps) {
    const row = document.createElement("div");
    row.className = "rounded border border-slate-800 bg-slate-900/60 p-2.5 space-y-1";
    row.innerHTML = `
      <div class="font-medium text-sky-300">Step ${s.step_num}: ${escapeHtml(s.tool_name || "error")}</div>
      <div class="text-slate-400">${escapeHtml(s.thought)}</div>
      ${s.observation ? `<pre class="text-[11px] text-slate-300 whitespace-pre-wrap mt-1">${escapeHtml(s.observation.slice(0, 400))}</pre>` : ""}
    `;
    traceList.appendChild(row);
  }
}

document.getElementById("export-md-btn").addEventListener("click", () => {
  if (!lastAskResponse) return;
  const r = lastAskResponse;
  const lines = [
    "# ProofAgent Verification Report",
    `**Model:** \`${r.model_name}\``,
    `**Faithfulness:** ${r.audit.faithfulness_score}% (${r.audit.supported_count}/${r.audit.total_claims})`,
    "",
    "## Verified Answer",
    r.answer,
    "",
    "## Claim Audit",
    ...r.audit.claims.map((c) => `- **[${c.status}]** ${c.claim}${c.evidence_quote ? ` — _"${c.evidence_quote}"_ (${c.source || "source"})` : ""}`),
  ];
  const blob = new Blob([lines.join("\n")], { type: "text/markdown" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "proofagent_audit_report.md";
  a.click();
});

function renderBenchmarkData(results) {
  if (!results || !results.length) return;
  const tbody = document.getElementById("bench-tbody");
  const charts = document.getElementById("bench-charts");
  tbody.innerHTML = "";
  charts.innerHTML = "";

  for (const r of results) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="py-3 pr-4 font-mono text-xs text-white">${escapeHtml(r.model_name)}</td>
      <td class="py-3 px-3 text-violet-300 font-semibold">${r.answer_correctness_pct ?? 0}%</td>
      <td class="py-3 px-3 text-emerald-400 font-semibold">${r.faithfulness_pct}%</td>
      <td class="py-3 px-3 text-sky-400">${r.recall_at_3_pct}%</td>
      <td class="py-3 px-3 text-amber-300">${r.trap_abstention_pct}%</td>
      <td class="py-3 px-3 text-slate-300">${r.avg_latency_sec}s</td>
      <td class="py-3 px-3 text-slate-300">${r.avg_tokens_per_sec} tok/s</td>
      <td class="py-3 pl-3 text-slate-300">${r.peak_memory_mb} MB</td>
    `;
    tbody.appendChild(tr);

    const card = document.createElement("div");
    card.className = "card space-y-2.5";
    card.innerHTML = `
      <div class="font-mono text-xs text-white font-semibold">${escapeHtml(r.model_name)}</div>
      ${metricBar("Answer Correctness", r.answer_correctness_pct ?? 0, "bg-violet-500")}
      ${metricBar("Faithfulness", r.faithfulness_pct, "bg-emerald-500")}
      ${metricBar("Recall@3", r.recall_at_3_pct, "bg-sky-500")}
      ${metricBar("Trap Abstention", r.trap_abstention_pct, "bg-amber-400")}
    `;
    charts.appendChild(card);
  }
  charts.classList.remove("hidden");
  document.getElementById("bench-results").classList.remove("hidden");
}

function metricBar(label, value, colorClass) {
  const clamped = Math.max(0, Math.min(100, Number(value) || 0));
  return `
    <div class="space-y-1">
      <div class="flex justify-between text-[11px] text-slate-300">
        <span>${label}</span><span>${clamped}%</span>
      </div>
      <div class="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
        <div class="h-full ${colorClass}" style="width: ${clamped}%"></div>
      </div>
    </div>
  `;
}

async function loadLatestBenchmark() {
  try {
    const res = await fetch("/benchmark/latest");
    const data = await res.json();
    if (data.available) renderBenchmarkData(data.results);
  } catch (err) {
    console.error("Failed loading latest benchmark", err);
  }
}

async function loadLoraStatus() {
  const el = document.getElementById("lora-content");
  try {
    const res = await fetch("/lora/status");
    const data = await res.json();
    if (!data.available || !data.report) {
      el.innerHTML =
        '<div class="text-xs text-slate-400">LoRA training report not found yet. Run <code>uv run proofagent-train-lora</code> to train and benchmark the adapter on Apple M5.</div>';
      return;
    }
    const r = data.report;
    el.innerHTML = `
      <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div class="rounded-lg border border-slate-800 bg-slate-900/70 p-4 space-y-2.5">
          <div class="text-xs font-semibold text-slate-300">Base Model (${escapeHtml(r.base_model)})</div>
          ${metricBar("Test Accuracy (30 Held-Out)", r.base_metrics.accuracy_pct, "bg-slate-400")}
          ${metricBar("Macro-F1", r.base_metrics.macro_f1_pct, "bg-slate-500")}
        </div>
        <div class="rounded-lg border border-emerald-500/30 bg-emerald-950/20 p-4 space-y-2.5">
          <div class="text-xs font-semibold text-emerald-300">LoRA Fine-Tuned Adapter</div>
          ${metricBar("Test Accuracy (30 Held-Out)", r.lora_metrics.accuracy_pct, "bg-emerald-500")}
          ${metricBar("Macro-F1", r.lora_metrics.macro_f1_pct, "bg-sky-400")}
        </div>
      </div>
      <div class="mt-4 text-xs text-slate-400 flex flex-wrap gap-4">
        <span>Trainable Params: <strong class="text-white">${r.trainable_params_pct}%</strong></span>
        <span>Epochs: <strong class="text-white">${r.epochs}</strong></span>
        <span>Train Time: <strong class="text-white">${r.train_duration_sec}s</strong></span>
        <span>Device: <strong class="text-emerald-400">${escapeHtml(r.device)}</strong></span>
      </div>
    `;
  } catch (err) {
    console.error("Failed loading LoRA status", err);
  }
}

document.getElementById("bench-btn").addEventListener("click", async () => {
  const loadingEl = document.getElementById("bench-loading");
  loadingEl.classList.remove("hidden");
  try {
    const res = await fetch("/benchmark", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    const data = await res.json();
    renderBenchmarkData(data.results);
  } finally {
    loadingEl.classList.add("hidden");
  }
});

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

loadHealth();
loadLatestBenchmark();
loadLoraStatus();
