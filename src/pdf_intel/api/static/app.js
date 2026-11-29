/* Agentic PDF Intelligence — Interactive Web App Client */

const state = {
  documents: [],
  activeDoc: null, // { doc_id, filename, total_pages, toc }
  selectedSection: null, // TOCSection
  currentJob: null,
  currentContract: null,
  extractedTables: [],
  pollTimer: null,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function showToast(message) {
  const toast = $("toast");
  toast.textContent = message;
  toast.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => toast.classList.add("hidden"), 3200);
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, options);
  const contentType = resp.headers.get("content-type") || "";
  const data = contentType.includes("application/json") ? await resp.json() : await resp.text();
  if (!resp.ok) {
    const detail = typeof data === "object" && data !== null && data.detail ? data.detail : String(data);
    throw new Error(detail || `HTTP ${resp.status}`);
  }
  return data;
}

function getRuntimeLlmConfig() {
  const provider = $("llmProvider").value;
  const model = $("llmModel").value.trim() || null;
  const apiKey = $("llmApiKey").value.trim() || null;
  const ollamaUrl = $("llmOllamaUrl").value.trim() || null;

  return {
    provider,
    model,
    api_key: provider === "openai" || provider === "gemini" ? apiKey : null,
    ollama_base_url: provider === "ollama" ? ollamaUrl : null,
  };
}

function updateLlmDrawerUI() {
  const provider = $("llmProvider").value;
  const labels = {
    mock: "Mock (Deterministico)",
    mock_self_heal: "Mock (Demo Auto-Repair)",
    openai: "OpenAI",
    gemini: "Google Gemini",
    ollama: "Ollama Locale",
  };
  $("llmModeLabel").textContent = labels[provider] || provider;

  const isLive = provider === "openai" || provider === "gemini" || provider === "ollama";
  $("llmModelGroup").classList.toggle("hidden", !isLive);
  $("llmKeyGroup").classList.toggle("hidden", provider !== "openai" && provider !== "gemini");
  $("llmOllamaGroup").classList.toggle("hidden", provider !== "ollama");

  if (provider === "openai" && !$("llmModel").value) $("llmModel").value = "gpt-4o-mini";
  if (provider === "gemini" && !$("llmModel").value) $("llmModel").value = "gemini-2.5-flash";
  if (provider === "ollama" && !$("llmModel").value) $("llmModel").value = "llama3.1";
}

/* ---------- Health Check ---------- */
async function checkHealth() {
  const badge = $("healthBadge");
  try {
    const data = await apiJson("/v1/health");
    badge.className = "pill pill-ok";
    badge.innerHTML = `<span class="dot"></span><span>API Online · Qdrant ${escapeHtml(data.qdrant)}</span>`;
  } catch (err) {
    badge.className = "pill pill-err";
    badge.innerHTML = `<span class="dot"></span><span>API Non Raggiungibile</span>`;
  }
}

/* ---------- Document Ingestion & TOC ---------- */
async function refreshDocumentList() {
  try {
    state.documents = await apiJson("/v1/documents");
    const wrap = $("docSelectorWrap");
    const sel = $("docSelect");
    if (!state.documents.length) {
      wrap.classList.add("hidden");
      return;
    }
    wrap.classList.remove("hidden");
    sel.innerHTML = state.documents
      .map(
        (d) =>
          `<option value="${escapeHtml(d.doc_id)}">${escapeHtml(d.filename)} (${d.total_pages}p)</option>`
      )
      .join("");
    if (state.activeDoc) {
      sel.value = state.activeDoc.doc_id;
    }
  } catch (err) {
    console.error("Failed to list documents:", err);
  }
}

async function selectDocumentById(docId) {
  const tocData = await apiJson(`/v1/documents/${encodeURIComponent(docId)}/toc`);
  setActiveDocument(tocData);
}

function flattenToc(nodes) {
  const out = [];
  for (const n of nodes || []) {
    out.push(n);
    if (n.children && n.children.length) {
      out.push(...flattenToc(n.children));
    }
  }
  return out;
}

function setActiveDocument(doc) {
  state.activeDoc = doc;
  state.selectedSection = null;

  $("activeDocBanner").classList.remove("hidden");
  $("bannerDocId").textContent = doc.doc_id;
  $("bannerFilename").textContent = doc.filename;
  $("bannerPageCount").textContent = `${doc.total_pages} pagine`;
  $("selectedSectionBanner").classList.add("hidden");

  $("runExtractionBtn").disabled = false;
  $("runSearchBtn").disabled = false;
  $("extractTablesBtn").disabled = false;
  $("readPagesBtn").disabled = false;

  $("tblStartPage").max = doc.total_pages;
  $("tblEndPage").max = doc.total_pages;
  $("tblStartPage").value = 1;
  $("tblEndPage").value = Math.min(doc.total_pages, 5);
  $("searchStartPage").max = doc.total_pages;
  $("searchEndPage").max = doc.total_pages;
  $("searchEndPage").value = Math.min(doc.total_pages, 10);

  const flat = flattenToc(doc.toc);
  $("tocStatsBadge").textContent = `${flat.length} sezioni`;
  renderTocTree(doc.toc, "");
  renderRecordSuggestions(flat);

  // Pre-fill sensible defaults if empty
  if (!$("extractionQuery").value.trim()) {
    $("extractionQuery").value =
      "Estrai il tracciato record completo con offset contigui e risolvi tutti i codici delle Appendici.";
  }

  refreshDocumentList();
}

function renderRecordSuggestions(flatSections) {
  const wrap = $("recordSuggestions");
  const codePattern = /\b([A-Z]{2,}-[A-Z0-9]{2,}(?:-[A-Z0-9]+)?)\b/;
  const suggestions = [];
  const seen = new Set();

  for (const sec of flatSections) {
    const m = sec.title.match(codePattern);
    if (m && !seen.has(m[1])) {
      seen.add(m[1]);
      suggestions.push({ code: m[1], sec });
    }
  }

  if (!suggestions.length) {
    wrap.classList.add("hidden");
    return;
  }

  wrap.classList.remove("hidden");
  wrap.innerHTML =
    `<span class="muted" style="font-size:0.78rem">Tracciati rilevati nel TOC:</span>` +
    suggestions
      .map(
        (item) =>
          `<button type="button" class="chip-btn" data-code="${escapeHtml(item.code)}" data-sec="${escapeHtml(
            item.sec.section_id
          )}">${escapeHtml(item.code)} (p.${item.sec.start_page}-${item.sec.end_page})</button>`
      )
      .join("");

  wrap.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const code = btn.dataset.code;
      const secId = btn.dataset.sec;
      $("targetRecordType").value = code;
      $("extractionQuery").value = `Estrai il tracciato completo ${code} con tutti i codici delle Appendici collegate.`;
      const found = flatSections.find((s) => s.section_id === secId);
      if (found) selectTocSection(found);
    });
  });

  if (!$("targetRecordType").value.trim()) {
    $("targetRecordType").value = suggestions[0].code;
  }
}

function renderTocTree(nodes, filterText) {
  const container = $("tocTreeContainer");
  const query = (filterText || "").trim().toLowerCase();

  function matchesFilter(node) {
    const selfHit =
      !query ||
      node.title.toLowerCase().includes(query) ||
      node.section_id.toLowerCase().includes(query);
    const childHits = (node.children || []).some(matchesFilter);
    return selfHit || childHits;
  }

  function buildHtml(list) {
    return list
      .filter(matchesFilter)
      .map((node) => {
        const isSel = state.selectedSection && state.selectedSection.section_id === node.section_id;
        const pageLabel =
          node.start_page === node.end_page
            ? `p.${node.start_page}`
            : `p.${node.start_page}-${node.end_page}`;
        const childrenHtml =
          node.children && node.children.length
            ? `<div class="toc-children">${buildHtml(node.children)}</div>`
            : "";
        return `
          <div class="toc-node">
            <button type="button" class="toc-item ${isSel ? "selected" : ""}" data-sec-id="${escapeHtml(node.section_id)}">
              <span class="toc-item-title">
                <span class="toc-item-id">${escapeHtml(node.section_id)}</span>${escapeHtml(node.title)}
              </span>
              <span class="toc-item-pages">${pageLabel}</span>
            </button>
            ${childrenHtml}
          </div>
        `;
      })
      .join("");
  }

  const html = buildHtml(nodes || []);
  container.innerHTML =
    html || `<div class="empty-state-sm">Nessuna sezione TOC corrisponde al filtro.</div>`;

  const flat = flattenToc(nodes || []);
  container.querySelectorAll(".toc-item").forEach((el) => {
    el.addEventListener("click", () => {
      const sec = flat.find((s) => s.section_id === el.dataset.secId);
      if (sec) selectTocSection(sec);
    });
  });
}

function selectTocSection(section) {
  state.selectedSection = section;
  $("selectedSectionBanner").classList.remove("hidden");
  $("selectedSectionLabel").textContent = `${section.section_id} — ${section.title} (p.${section.start_page}-${section.end_page})`;

  $("tblStartPage").value = section.start_page;
  $("tblEndPage").value = section.end_page;
  $("searchStartPage").value = section.start_page;
  $("searchEndPage").value = section.end_page;

  const codeMatch = section.title.match(/\b([A-Z]{2,}-[A-Z0-9]{2,}(?:-[A-Z0-9]+)?)\b/);
  if (codeMatch) {
    $("targetRecordType").value = codeMatch[1];
  }

  if (state.activeDoc) {
    renderTocTree(state.activeDoc.toc, $("tocFilterInput").value);
  }
}

async function uploadPdfFile(file) {
  if (!file) return;
  const statusEl = $("uploadStatus");
  statusEl.classList.remove("hidden");
  statusEl.textContent = `Caricamento ed estrazione TOC di "${file.name}"...`;

  try {
    const fd = new FormData();
    fd.append("file", file);
    const data = await apiJson("/v1/documents/ingest", { method: "POST", body: fd });
    statusEl.textContent = `Caricato: ${data.filename} (${data.total_pages} pagine)`;
    setActiveDocument(data);
    showToast(`PDF caricato (${data.total_pages} pagine)`);
  } catch (err) {
    statusEl.textContent = `Errore upload: ${err.message}`;
    showToast(`Errore: ${err.message}`);
  }
}

async function loadDemoManual() {
  const btn = $("loadDemoBtn");
  const statusEl = $("uploadStatus");
  btn.disabled = true;
  statusEl.classList.remove("hidden");
  statusEl.textContent = "Caricamento manuale demo SEPA (120 pagine)...";
  try {
    const data = await apiJson("/v1/documents/demo", { method: "POST" });
    statusEl.textContent = `Demo caricata: ${data.filename} (${data.total_pages} pagine)`;
    setActiveDocument(data);
    showToast("Manuale SEPA 120 pagine caricato!");
  } catch (err) {
    statusEl.textContent = `Errore demo: ${err.message}`;
    showToast(`Errore: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

/* ---------- Tab 1: Agentic Extraction ---------- */
async function startExtraction(event) {
  event.preventDefault();
  if (!state.activeDoc) return;

  const targetRecordType = $("targetRecordType").value.trim();
  const query = $("extractionQuery").value.trim();
  if (!targetRecordType || !query) return;

  const btn = $("runExtractionBtn");
  btn.disabled = true;
  const banner = $("extractionBanner");
  banner.className = "job-banner running";
  banner.classList.remove("hidden");
  banner.innerHTML = `<span>Avvio workflow LangGraph (TOC Planner → Selective Indexer → Extractor → Pydantic Guardrail)...</span>`;

  try {
    const created = await apiJson("/v1/extractions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        doc_id: state.activeDoc.doc_id,
        target_record_type: targetRecordType,
        query,
        llm_config: getRuntimeLlmConfig(),
      }),
    });
    pollJob(created.job_id);
  } catch (err) {
    banner.className = "job-banner failed";
    banner.textContent = `Errore avvio estrazione: ${err.message}`;
    btn.disabled = false;
  }
}

async function pollJob(jobId) {
  clearTimeout(state.pollTimer);
  try {
    const job = await apiJson(`/v1/extractions/${encodeURIComponent(jobId)}`);
    renderExtractionJob(job);

    if (job.status === "PENDING" || job.status === "RUNNING") {
      state.pollTimer = setTimeout(() => pollJob(jobId), 350);
    } else {
      $("runExtractionBtn").disabled = false;
      refreshRecentJobs();
    }
  } catch (err) {
    $("extractionBanner").className = "job-banner failed";
    $("extractionBanner").textContent = `Errore polling job: ${err.message}`;
    $("runExtractionBtn").disabled = false;
  }
}

function renderExtractionJob(job) {
  state.currentJob = job;
  state.currentContract = job.contract;

  const banner = $("extractionBanner");
  banner.classList.remove("hidden");
  if (job.status === "PENDING" || job.status === "RUNNING") {
    banner.className = "job-banner running";
    banner.innerHTML = `<span>Job <code>${escapeHtml(job.job_id)}</code> — Stato: <strong>${escapeHtml(job.status)}</strong>...</span>`;
    return;
  }

  if (job.status === "VERIFIED") {
    banner.className = "job-banner verified";
    banner.innerHTML = `<span>Job <code>${escapeHtml(job.job_id)}</code> — <strong>VERIFIED</strong> · Tutti gli invarianti Pydantic v2 rispettati!</span>`;
  } else {
    banner.className = "job-banner failed";
    banner.innerHTML = `<span>Job <code>${escapeHtml(job.job_id)}</code> — Stato: <strong>${escapeHtml(job.status)}</strong>${
      job.error_message ? `: ${escapeHtml(job.error_message)}` : ""
    }</span>`;
  }

  $("extractionResults").classList.remove("hidden");

  // KPI Metrics
  const m = job.metrics || {};
  const tok = m.token_usage || {};
  const pct = ((m.pages_read_ratio || 0) * 100).toFixed(1);
  $("kpiPagesRead").textContent = `${m.pages_read ?? 0} / ${m.total_pages ?? 0}`;
  $("kpiPagesRatio").textContent = `${pct}% del documento letto`;
  $("kpiTokens").textContent = (tok.total_tokens ?? 0).toLocaleString("it-IT");
  $("kpiTokensBreakdown").textContent = `Prompt ${(tok.prompt_tokens ?? 0).toLocaleString("it-IT")} · Out ${(tok.completion_tokens ?? 0).toLocaleString("it-IT")}`;
  $("kpiRetries").textContent = String(m.retry_count ?? 0);
  $("kpiGuardrailStatus").textContent =
    m.retry_count > 0 && job.status === "VERIFIED"
      ? "Auto-riparato via loop Pydantic!"
      : job.status === "VERIFIED"
      ? "Valido al 1° tentativo"
      : "Budget retry esaurito";
  $("kpiLatency").textContent = `${Math.round(m.latency_ms ?? 0)} ms`;
  $("kpiTotalBytes").textContent = job.contract
    ? `${job.contract.total_length} byte · ${job.contract.fields.length} campi`
    : "Nessun contratto emesso";

  // Validation errors
  const errCard = $("validationErrorsCard");
  if (job.validation_errors && job.validation_errors.length) {
    errCard.classList.remove("hidden");
    $("validationErrorsList").innerHTML = job.validation_errors
      .map((e) => `<li>${escapeHtml(e)}</li>`)
      .join("");
  } else {
    errCard.classList.add("hidden");
  }

  // Contract table
  const contractCard = $("contractCard");
  if (job.contract) {
    contractCard.classList.remove("hidden");
    $("contractTitle").textContent = `${job.contract.record_type} (v${job.contract.record_version}) — Contratto Verificato`;
    $("contractMeta").textContent = `Lunghezza totale: ${job.contract.total_length} byte · ${job.contract.fields.length} campi contigui · Tentativi guardrail: ${job.contract.validation_attempts}`;
    renderContractFields(job.contract.fields, $("fieldFilterInput").value);
  } else {
    contractCard.classList.add("hidden");
  }

  // Audit Trail
  const trace = job.audit_trace || [];
  $("auditCountBadge").textContent = `${trace.length} eventi`;
  $("auditTimeline").innerHTML = trace
    .map((ev) => {
      const label = ev.node || (ev.event === "tool_call" ? `tool: ${ev.tool}` : ev.event || "event");
      let badgeCls = "badge-indigo";
      if (ev.outcome === "VERIFIED") badgeCls = "badge-emerald";
      else if (ev.outcome === "RETRY_SCHEDULED") badgeCls = "badge-amber";
      else if (ev.outcome === "FAILED_VALIDATION") badgeCls = "badge-rose";
      else if (ev.event === "tool_call") badgeCls = "badge-sky";

      const details = Object.entries(ev)
        .filter(([k]) => !["timestamp", "node", "event", "tool"].includes(k))
        .map(([k, v]) => `${k}=${typeof v === "object" ? JSON.stringify(v) : v}`)
        .join(" · ");

      return `
        <li class="timeline-item">
          <div>
            <span class="badge ${badgeCls}">${escapeHtml(label)}</span>
            <div class="timeline-meta">${escapeHtml(details)}</div>
          </div>
          <span class="timeline-meta">${ev.timestamp ? escapeHtml(ev.timestamp.slice(11, 19)) : ""}</span>
        </li>
      `;
    })
    .join("");
}

function renderContractFields(fields, filterText) {
  const q = (filterText || "").trim().toLowerCase();
  const filtered = fields.filter((f) => {
    if (!q) return true;
    return (
      f.field_code.toLowerCase().includes(q) ||
      f.field_name.toLowerCase().includes(q) ||
      f.description.toLowerCase().includes(q) ||
      (f.referenced_appendix || "").toLowerCase().includes(q) ||
      (f.resolved_code_values || []).some((c) => c.toLowerCase().includes(q))
    );
  });

  const typeColors = {
    AN: "badge-muted",
    N: "badge-sky",
    D: "badge-indigo",
    AMT: "badge-emerald",
    CODE: "badge-amber",
  };

  $("contractTableBody").innerHTML = filtered
    .map((f) => {
      const endOffset = f.start_offset + f.length - 1;
      const appHtml = f.referenced_appendix
        ? `<div><span class="badge badge-amber">${escapeHtml(f.referenced_appendix)}</span></div>
           <div style="margin-top:4px">${(f.resolved_code_values || [])
             .map((c) => `<span class="code-chip">${escapeHtml(c)}</span>`)
             .join("")}</div>`
        : `<span class="muted">—</span>`;

      return `
        <tr>
          <td><span class="code-chip">${escapeHtml(f.field_code)}</span></td>
          <td>
            <strong>${escapeHtml(f.field_name)}</strong>
            <div class="field-desc-sub">${escapeHtml(f.description)}</div>
          </td>
          <td><code>${f.start_offset}..${endOffset}</code></td>
          <td><code>${f.length}</code></td>
          <td><span class="badge ${typeColors[f.data_type] || "badge-muted"}">${escapeHtml(f.data_type)}</span></td>
          <td>${f.mandatory ? `<span class="badge badge-emerald">Y</span>` : `<span class="badge badge-muted">N</span>`}</td>
          <td>${appHtml}</td>
          <td>
            <button type="button" class="prov-link" data-page="${f.source_page}" title="Ispeziona questa pagina">
              Pag. ${f.source_page} · §${escapeHtml(f.section_id)}
            </button>
          </td>
        </tr>
      `;
    })
    .join("");

  $("contractTableBody").querySelectorAll(".prov-link").forEach((btn) => {
    btn.addEventListener("click", () => {
      const pg = Number(btn.dataset.page);
      switchTab("tables");
      $("tblStartPage").value = pg;
      $("tblEndPage").value = pg;
      readDocumentPages();
    });
  });
}

async function refreshRecentJobs() {
  try {
    const jobs = await apiJson("/v1/extractions");
    const card = $("recentJobsCard");
    if (!jobs.length) {
      card.classList.add("hidden");
      return;
    }
    card.classList.remove("hidden");
    $("recentJobsList").innerHTML = jobs
      .slice(0, 8)
      .map((j) => {
        const cls =
          j.status === "VERIFIED"
            ? "badge-emerald"
            : j.status === "RUNNING" || j.status === "PENDING"
            ? "badge-indigo"
            : "badge-rose";
        return `
          <button type="button" class="job-row" data-job-id="${escapeHtml(j.job_id)}">
            <div>
              <strong>${escapeHtml(j.target_record_type)}</strong>
              <span class="muted" style="margin-left:8px">${escapeHtml(j.job_id)}</span>
            </div>
            <div class="btn-group">
              <span class="muted">${j.metrics.pages_read}/${j.metrics.total_pages}p · ${Math.round(j.metrics.latency_ms)}ms</span>
              <span class="badge ${cls}">${escapeHtml(j.status)}</span>
            </div>
          </button>
        `;
      })
      .join("");

    $("recentJobsList").querySelectorAll(".job-row").forEach((row) => {
      row.addEventListener("click", async () => {
        const job = await apiJson(`/v1/extractions/${encodeURIComponent(row.dataset.jobId)}`);
        renderExtractionJob(job);
      });
    });
  } catch (err) {
    console.error("Failed to list jobs:", err);
  }
}

/* ---------- Tab 2: Hybrid Search & Q&A ---------- */
async function runHybridSearch(event) {
  event.preventDefault();
  if (!state.activeDoc) return;

  const query = $("searchQuery").value.trim();
  if (!query) return;

  const scope = $("searchScope").value;
  const payload = {
    query,
    exact_code_filter: $("exactCodeFilter").value.trim() || null,
    limit: 8,
    llm_config: getRuntimeLlmConfig(),
  };

  if (scope === "section") {
    if (!state.selectedSection) {
      showToast("Seleziona prima una sezione dall'indice TOC a sinistra.");
      return;
    }
    payload.section_id = state.selectedSection.section_id;
  } else if (scope === "range") {
    payload.start_page = Number($("searchStartPage").value) || 1;
    payload.end_page = Number($("searchEndPage").value) || payload.start_page;
  }

  const btn = $("runSearchBtn");
  btn.disabled = true;
  btn.textContent = "Indicizzazione selettiva & Ricerca RRF...";
  try {
    const res = await apiJson(`/v1/documents/${encodeURIComponent(state.activeDoc.doc_id)}/search`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    $("searchResults").classList.remove("hidden");
    $("searchAnswerModeBadge").textContent = res.answer_mode;
    $("searchIndexedBadge").textContent = `${res.pages_indexed}/${res.total_pages} pagine indicizzate`;
    $("searchAnswerText").textContent = res.answer;
    $("searchHitsCount").textContent = `${res.hits.length} passaggi`;

    $("searchHitsList").innerHTML = res.hits.length
      ? res.hits
          .map(
            (h) => `
            <article class="hit-card">
              <div class="hit-header">
                <div class="btn-group">
                  <span class="badge ${h.content_type === "table" ? "badge-amber" : "badge-sky"}">${escapeHtml(
                    h.content_type.toUpperCase()
                  )}</span>
                  <span class="badge badge-indigo">Pag. ${h.page_number} · §${escapeHtml(h.section_id)}</span>
                  ${(h.field_codes || [])
                    .slice(0, 6)
                    .map((c) => `<span class="code-chip">${escapeHtml(c)}</span>`)
                    .join("")}
                </div>
                <span class="badge badge-muted">RRF ${h.score.toFixed(4)}</span>
              </div>
              <p class="hit-body">${escapeHtml(h.text)}</p>
            </article>
          `
          )
          .join("")
      : `<div class="empty-state-sm">Nessun risultato trovato per questa query.</div>`;
  } catch (err) {
    showToast(`Errore ricerca: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Cerca con Qdrant Hybrid RRF";
  }
}

/* ---------- Tab 3: Multi-Page Table Stitcher & Page Reader ---------- */
async function extractStitchedTables() {
  if (!state.activeDoc) return;
  const startPage = Number($("tblStartPage").value) || 1;
  const endPage = Number($("tblEndPage").value) || startPage;

  const statusEl = $("tablesStatus");
  statusEl.classList.remove("hidden");
  statusEl.textContent = `Estrazione e stitching tabelle sulle pagine ${startPage}-${endPage}...`;
  $("extractTablesBtn").disabled = true;

  try {
    const res = await apiJson(`/v1/documents/${encodeURIComponent(state.activeDoc.doc_id)}/tables`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ start_page: startPage, end_page: endPage }),
    });
    state.extractedTables = res.tables;
    statusEl.textContent = `Trovate ${res.tables.length} tabelle su ${res.pages_read} pagine (${
      res.tables.filter((t) => t.was_stitched).length
    } unite multi-pagina).`;

    const out = $("tablesOutput");
    if (!res.tables.length) {
      out.innerHTML = `<section class="card"><p class="muted">Nessuna tabella strutturata rilevata nelle pagine ${res.start_page}-${res.end_page}.</p></section>`;
      return;
    }

    out.innerHTML = res.tables
      .map(
        (tbl, idx) => `
        <section class="card" style="margin-top:12px">
          <div class="card-header wrap">
            <div>
              <h3>Tabella ${escapeHtml(tbl.table_id)} · §${escapeHtml(tbl.section_id)}</h3>
              <p class="card-desc">Pagine ${tbl.start_page}-${tbl.end_page} · ${tbl.rows.length} righe · ${tbl.headers.length} colonne</p>
            </div>
            <div class="btn-group">
              ${
                tbl.was_stitched
                  ? `<span class="badge badge-emerald">STITCHED MULTI-PAGINA</span>`
                  : `<span class="badge badge-muted">SINGOLA PAGINA</span>`
              }
              <button type="button" class="btn btn-secondary btn-xs dl-tbl-csv" data-idx="${idx}">CSV</button>
              <button type="button" class="btn btn-ghost btn-xs dl-tbl-json" data-idx="${idx}">JSON</button>
            </div>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Pag.</th>
                  ${tbl.headers.map((h) => `<th>${escapeHtml(h)}</th>`).join("")}
                </tr>
              </thead>
              <tbody>
                ${tbl.rows
                  .map(
                    (row) => `
                    <tr>
                      <td><code>${row.source_page}</code></td>
                      ${tbl.headers.map((h) => `<td>${escapeHtml(row.cells[h] ?? "")}</td>`).join("")}
                    </tr>
                  `
                  )
                  .join("")}
              </tbody>
            </table>
          </div>
        </section>
      `
      )
      .join("");

    out.querySelectorAll(".dl-tbl-csv").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tbl = state.extractedTables[Number(btn.dataset.idx)];
        downloadCsv(
          `${tbl.table_id}.csv`,
          ["source_page", ...tbl.headers],
          tbl.rows.map((r) => [r.source_page, ...tbl.headers.map((h) => r.cells[h] ?? "")])
        );
      });
    });

    out.querySelectorAll(".dl-tbl-json").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tbl = state.extractedTables[Number(btn.dataset.idx)];
        downloadBlob(`${tbl.table_id}.json`, JSON.stringify(tbl, null, 2), "application/json");
      });
    });
  } catch (err) {
    statusEl.textContent = `Errore estrazione tabelle: ${err.message}`;
    showToast(`Errore: ${err.message}`);
  } finally {
    $("extractTablesBtn").disabled = false;
  }
}

async function readDocumentPages() {
  if (!state.activeDoc) return;
  const startPage = Number($("tblStartPage").value) || 1;
  const endPage = Number($("tblEndPage").value) || startPage;

  $("readPagesBtn").disabled = true;
  try {
    const res = await apiJson(`/v1/documents/${encodeURIComponent(state.activeDoc.doc_id)}/pages`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ start_page: startPage, end_page: endPage }),
    });
    const out = $("pagesOutput");
    out.innerHTML = Object.entries(res.pages)
      .map(
        ([pg, text]) => `
        <section class="card page-text-card">
          <div class="card-header">
            <h3>Testo Estratto — Pagina ${escapeHtml(pg)}</h3>
            <span class="badge badge-muted">${text.length} caratteri</span>
          </div>
          <pre class="page-text-pre">${escapeHtml(text)}</pre>
        </section>
      `
      )
      .join("");
  } catch (err) {
    showToast(`Errore lettura pagine: ${err.message}`);
  } finally {
    $("readPagesBtn").disabled = false;
  }
}

/* ---------- Exports & Tabs ---------- */
function downloadBlob(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function csvEscape(value) {
  const str = String(value ?? "");
  return /[",\n]/.test(str) ? `"${str.replace(/"/g, '""')}"` : str;
}

function downloadCsv(filename, headers, rows) {
  const lines = [headers.map(csvEscape).join(","), ...rows.map((r) => r.map(csvEscape).join(","))];
  downloadBlob(filename, lines.join("\n"), "text/csv;charset=utf-8");
}

function switchTab(tabName) {
  document.querySelectorAll(".tab").forEach((t) => {
    const active = t.dataset.tab === tabName;
    t.classList.toggle("active", active);
    t.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".tab-pane").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
}

/* ---------- Bootstrap & Listeners ---------- */
document.addEventListener("DOMContentLoaded", () => {
  checkHealth();
  refreshDocumentList();
  refreshRecentJobs();
  updateLlmDrawerUI();

  $("toggleLlmBtn").addEventListener("click", () => {
    $("llmDrawer").classList.toggle("hidden");
  });
  $("llmProvider").addEventListener("change", updateLlmDrawerUI);

  // Tabs
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // Upload & Drag/Drop
  const dropZone = $("dropZone");
  const fileInput = $("pdfFileInput");
  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      uploadPdfFile(fileInput.files[0]);
      fileInput.value = "";
    }
  });
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
      uploadPdfFile(e.dataTransfer.files[0]);
    }
  });

  $("loadDemoBtn").addEventListener("click", loadDemoManual);
  $("docSelect").addEventListener("change", (e) => selectDocumentById(e.target.value));
  $("tocFilterInput").addEventListener("input", (e) => {
    if (state.activeDoc) renderTocTree(state.activeDoc.toc, e.target.value);
  });
  $("clearSectionBtn").addEventListener("click", () => {
    state.selectedSection = null;
    $("selectedSectionBanner").classList.add("hidden");
    if (state.activeDoc) renderTocTree(state.activeDoc.toc, $("tocFilterInput").value);
  });

  // Extraction Tab
  $("extractionForm").addEventListener("submit", startExtraction);
  $("fieldFilterInput").addEventListener("input", (e) => {
    if (state.currentContract) renderContractFields(state.currentContract.fields, e.target.value);
  });
  $("exportJsonBtn").addEventListener("click", () => {
    if (!state.currentContract) return;
    downloadBlob(
      `${state.currentContract.record_type}_contract.json`,
      JSON.stringify(state.currentContract, null, 2),
      "application/json"
    );
  });
  $("exportCsvBtn").addEventListener("click", () => {
    if (!state.currentContract) return;
    const headers = [
      "field_code",
      "field_name",
      "start_offset",
      "length",
      "data_type",
      "mandatory",
      "referenced_appendix",
      "resolved_code_values",
      "source_page",
      "section_id",
      "table_id",
      "description",
    ];
    const rows = state.currentContract.fields.map((f) => [
      f.field_code,
      f.field_name,
      f.start_offset,
      f.length,
      f.data_type,
      f.mandatory,
      f.referenced_appendix || "",
      (f.resolved_code_values || []).join("|"),
      f.source_page,
      f.section_id,
      f.table_id,
      f.description,
    ]);
    downloadCsv(`${state.currentContract.record_type}_fields.csv`, headers, rows);
  });
  $("copyJsonBtn").addEventListener("click", async () => {
    if (!state.currentContract) return;
    await navigator.clipboard.writeText(JSON.stringify(state.currentContract, null, 2));
    showToast("JSON copiato negli appunti!");
  });

  // Search Tab
  $("searchScope").addEventListener("change", (e) => {
    $("searchRangeFields").classList.toggle("hidden", e.target.value !== "range");
  });
  $("searchForm").addEventListener("submit", runHybridSearch);

  // Tables Tab
  $("extractTablesBtn").addEventListener("click", extractStitchedTables);
  $("readPagesBtn").addEventListener("click", readDocumentPages);
});
