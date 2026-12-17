async function loadHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    document.getElementById("badge-device").textContent = data.device;
    document.getElementById("badge-chunks").textContent = data.indexed_chunks;
    document.getElementById("badge-model").textContent = data.default_model;
  } catch (err) {
    console.error("Health check failed", err);
  }
}

function switchTab(tab) {
  const askSection = document.getElementById("tab-ask");
  const benchSection = document.getElementById("tab-bench");
  const askBtn = document.getElementById("tab-btn-ask");
  const benchBtn = document.getElementById("tab-btn-bench");

  if (tab === "ask") {
    askSection.classList.remove("hidden");
    benchSection.classList.add("hidden");
    askBtn.classList.add("active");
    benchBtn.classList.remove("active");
  } else {
    askSection.classList.add("hidden");
    benchSection.classList.remove("hidden");
    askBtn.classList.remove("active");
    benchBtn.classList.add("active");
  }
}

function setSampleQuery(text) {
  document.getElementById("question-input").value = text;
}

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

document.getElementById("ask-btn").addEventListener("click", async () => {
  const question = document.getElementById("question-input").value.trim();
  if (!question) return;
  const modelName = document.getElementById("ask-model-select").value;
  const loadingEl = document.getElementById("ask-loading");
  const resultsEl = document.getElementById("ask-results");

  loadingEl.classList.remove("hidden");
  resultsEl.classList.add("hidden");

  try {
    const res = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, model_name: modelName }),
    });
    const data = await res.json();
    renderAskResults(data);
  } finally {
    loadingEl.classList.add("hidden");
  }
});

function renderAskResults(data) {
  document.getElementById("ask-results").classList.remove("hidden");
  document.getElementById("answer-text").textContent = data.answer;
  document.getElementById("faithfulness-score").textContent = `${data.audit.faithfulness_score}%`;
  document.getElementById("claim-counts").textContent =
    `${data.audit.supported_count}/${data.audit.total_claims} supported`;

  const abstainedBadge = document.getElementById("abstained-badge");
  abstainedBadge.classList.toggle("hidden", !data.abstained);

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
            ? `<div class="text-[11px] text-slate-400">Quote (${escapeHtml(c.source || "source")}): "${escapeHtml(c.evidence_quote)}"</div>`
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

document.getElementById("bench-btn").addEventListener("click", async () => {
  const loadingEl = document.getElementById("bench-loading");
  const resultsEl = document.getElementById("bench-results");
  loadingEl.classList.remove("hidden");
  resultsEl.classList.add("hidden");

  try {
    const res = await fetch("/benchmark", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    const data = await res.json();
    const tbody = document.getElementById("bench-tbody");
    tbody.innerHTML = "";
    for (const r of data.results) {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td class="py-3 pr-4 font-mono text-xs text-white">${escapeHtml(r.model_name)}</td>
        <td class="py-3 px-3 text-emerald-400 font-semibold">${r.faithfulness_pct}%</td>
        <td class="py-3 px-3 text-sky-400">${r.recall_at_3_pct}%</td>
        <td class="py-3 px-3 text-amber-300">${r.trap_abstention_pct}%</td>
        <td class="py-3 px-3 text-slate-300">${r.avg_latency_sec}s</td>
        <td class="py-3 px-3 text-slate-300">${r.avg_tokens_per_sec} tok/s</td>
        <td class="py-3 pl-3 text-slate-300">${r.peak_memory_mb} MB</td>
      `;
      tbody.appendChild(tr);
    }
    resultsEl.classList.remove("hidden");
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
