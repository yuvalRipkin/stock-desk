// StockDesk UI. Plain JS, no build step. Every value from the API goes into the page through
// textContent or element attributes, never innerHTML.
"use strict";

const EXAMPLES = [
  { kind: "FinanceBench", question: "What drove revenue change as of the FY22 for AMD?" },
  {
    kind: "Live filing",
    question: "What were Apple's total net sales in its most recent quarterly report (10-Q)?",
  },
  {
    kind: "Price",
    question: "How has NVIDIA's share price moved over the last 3 months, and what is its 14-day RSI?",
  },
];

const SOURCE_LABELS = {
  xbrl: "XBRL fact",
  market_data: "market data",
  filing_text: "filing text",
  calculation: "calculation",
  question: "the question",
  unverified: "not traced",
};

const $ = (id) => document.getElementById(id);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  for (const child of children) {
    if (child === null || child === undefined) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

// --- filings and examples ---------------------------------------------------------------------

async function loadFilings() {
  const select = $("filing");
  try {
    const response = await fetch("/filings");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const { filings } = await response.json();
    const groups = {};
    for (const f of filings) {
      const source = f.source || "financebench";
      (groups[source] ||= []).push(f);
    }
    const names = { financebench: "FinanceBench (PDF)", edgar: "Live from EDGAR" };
    for (const [source, list] of Object.entries(groups)) {
      const group = el("optgroup", { label: names[source] || source });
      for (const f of list) group.append(el("option", { value: f.doc_name, text: f.doc_name }));
      select.append(group);
    }
  } catch (err) {
    select.append(el("option", { disabled: "", text: `could not load filings (${err.message})` }));
  }
}

function renderExamples() {
  const box = $("examples");
  for (const ex of EXAMPLES) {
    box.append(
      el(
        "button",
        {
          type: "button",
          class: "chip",
          title: ex.question,
          onclick: () => {
            $("question").value = ex.question;
            $("filing").value = "";
            $("question").focus();
          },
        },
        el("span", { class: "kind", text: ex.kind }),
        ex.question.length > 60 ? ex.question.slice(0, 57) + "…" : ex.question,
      ),
    );
  }
}

// --- asking -----------------------------------------------------------------------------------

let timer = null;

function setBusy(busy) {
  $("ask-button").disabled = busy;
  $("ask-button").textContent = busy ? "Asking…" : "Ask";
}

function showStatus(kind, ...children) {
  const status = $("status");
  status.hidden = false;
  status.className = `panel status ${kind}`;
  status.replaceChildren(...children);
}

function hideStatus() {
  $("status").hidden = true;
  $("status").replaceChildren();
}

function startLoading(mode) {
  const start = performance.now();
  const label = el("span", { text: "" });
  const tick = () => {
    const s = ((performance.now() - start) / 1000).toFixed(1);
    label.textContent = `${mode === "agent" ? "The agent is working" : "Answering"}… ${s} s`;
  };
  tick();
  timer = setInterval(tick, 100);
  showStatus("", el("div", { class: "spinner", "aria-hidden": "true" }), label);
}

function stopLoading() {
  clearInterval(timer);
  timer = null;
}

async function ask(docName) {
  const question = $("question").value.trim();
  if (!question) {
    $("question").focus();
    return;
  }
  const mode = document.querySelector('input[name="mode"]:checked').value;
  const body = { question, mode };
  if (docName) body.doc_name = docName;

  setBusy(true);
  $("result").hidden = true;
  startLoading(mode);
  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await response.json().catch(() => null);
    stopLoading();
    if (response.ok && data) {
      hideStatus();
      renderResult(data);
    } else {
      renderError(response.status, data && data.error);
    }
  } catch (err) {
    stopLoading();
    showStatus("error", el("div", { text: `Could not reach the service: ${err.message}` }));
  } finally {
    setBusy(false);
  }
}

function renderError(status, error) {
  const message = (error && error.message) || `HTTP ${status}`;
  const rid = error && error.request_id ? `request ${error.request_id}` : "";
  if (status === 422 && error && error.code === "ambiguous_filing") {
    const buttons = el("div", { class: "candidates" });
    for (const c of error.details || []) {
      const period = c.quarter ? `FY${c.fiscal_year} Q${c.quarter}` : `FY${c.fiscal_year}`;
      buttons.append(
        el("button", {
          type: "button",
          class: "candidate",
          title: c.doc_name,
          text: `${c.company} ${c.report_type} ${period}${c.date ? " · " + c.date : ""}`,
          onclick: () => {
            $("filing").value = c.doc_name;
            ask(c.doc_name);
          },
        }),
      );
    }
    showStatus(
      "warn",
      el(
        "div",
        { class: "status-body" },
        el("div", { text: "The question matches several filings. Pick one:" }),
        buttons,
      ),
    );
    return;
  }
  const hint = status === 422 && error && error.code === "unresolved_filing"
    ? " Name the company (and period), or pick a filing."
    : "";
  showStatus(
    "error",
    el("div", { class: "status-body" }, el("div", { text: message + hint }), el("div", { class: "small", text: rid })),
  );
}

// --- the answer -------------------------------------------------------------------------------

function renderAnswer(text) {
  const box = $("answer");
  box.replaceChildren();
  const lines = text.split("\n");
  let finalIndex = -1;
  lines.forEach((line, i) => {
    if (/^\s*\**answer:/i.test(line)) finalIndex = i;
  });
  lines.forEach((line, i) => {
    if (i === finalIndex) box.append(el("span", { class: "final", text: line.replace(/\*\*/g, "") }));
    else box.append(document.createTextNode(line + (i < lines.length - 1 ? "\n" : "")));
  });
}

function renderFilingUsed(data) {
  const line = $("filing-used");
  line.replaceChildren();
  const f = data.resolved_filing;
  if (f) {
    const period = f.quarter ? `fiscal ${f.fiscal_year} Q${f.quarter}` : `fiscal ${f.fiscal_year}`;
    line.append("Routed to ", el("strong", { text: data.doc_name }), ` · ${f.company}, ${f.report_type}, ${period}`);
    if (f.source === "edgar") line.append(f.fetched ? " · fetched live from SEC EDGAR" : " · from SEC EDGAR");
  } else {
    line.append("Filing: ", el("strong", { text: data.doc_name }));
  }
  const others = (data.filings_searched || []).filter((d) => d !== data.doc_name);
  if (others.length) line.append(` · also searched ${others.join(", ")}`);
}

function fillList(list, items, empty) {
  list.replaceChildren();
  list.classList.toggle("empty", items.length === 0);
  if (items.length === 0) list.append(el("li", { text: empty }));
  else list.append(...items);
}

function renderCitations(citations) {
  const items = citations.map((c) =>
    el(
      "li",
      {},
      c.url
        ? el("a", { href: c.url, target: "_blank", rel: "noopener", text: `${c.doc_name}, ${c.label}` })
        : `${c.doc_name}, ${c.label}`,
    ),
  );
  fillList($("citations"), items, "No checked citations.");
}

function renderSources(sources) {
  const items = sources.map((s) =>
    el(
      "li",
      {},
      el("span", { class: `badge ${s.source}`, text: SOURCE_LABELS[s.source] || s.source }),
      el("strong", { text: s.figure }),
      s.detail ? el("span", { class: "small", text: ` · ${s.detail}` }) : null,
    ),
  );
  fillList($("sources"), items, "No figures in the answer.");
}

function renderTools(calls) {
  $("tools-panel").hidden = calls.length === 0;
  const items = calls.map((c) => {
    const args = Object.entries(c.args || {})
      .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
      .join(", ");
    const ms = c.ms !== null && c.ms !== undefined ? ` · ${Math.round(c.ms)} ms` : "";
    return el(
      "li",
      {},
      el("code", { text: `${c.name}(${args})` }),
      el("div", { class: "summary", text: `→ ${c.summary}${ms}` }),
    );
  });
  $("tools").replaceChildren(...items);
}

function renderMeta(data) {
  const meta = $("meta");
  const part = (label, value) => el("span", {}, `${label} `, el("strong", { text: value }));
  const tokens = data.input_tokens === null ? "n/a"
    : `${data.input_tokens} in (${data.cached_input_tokens ?? 0} cached) / ${data.output_tokens} out`;
  meta.replaceChildren(
    part("mode", data.mode),
    part("model", data.model),
    part("latency", `${(data.latency_ms / 1000).toFixed(1)} s`),
    part("cost", data.cost_usd === null ? "n/a" : `$${data.cost_usd.toFixed(4)}`),
    part("tokens", tokens),
    data.trace_url
      ? el("a", { href: data.trace_url, target: "_blank", rel: "noopener", text: "view trace" })
      : el("span", { class: "small", text: "tracing off" }),
    el("span", { class: "small", text: `request ${data.request_id}` }),
  );
}

function renderResult(data) {
  renderFilingUsed(data);
  renderAnswer(data.answer);
  renderCitations(data.citations || []);
  renderSources(data.figure_sources || []);
  renderTools(data.tool_calls || []);
  renderMeta(data);
  $("result").hidden = false;
}

// --- start ------------------------------------------------------------------------------------

document.addEventListener("DOMContentLoaded", () => {
  renderExamples();
  loadFilings();
  $("ask-form").addEventListener("submit", (event) => {
    event.preventDefault();
    ask($("filing").value || null);
  });
  $("question").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
      event.preventDefault();
      ask($("filing").value || null);
    }
  });
});
