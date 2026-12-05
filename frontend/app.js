const API = new URLSearchParams(location.search).get("api") || "http://localhost:8000/api";
const $ = s => document.querySelector(s);
const j = async (path, body, method) => {
  const r = await fetch(API + path, body !== undefined ? {method: method || "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {});
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
};
const esc = s => String(s ?? "").replace(/[&<>]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;"}[c]));
const pct = v => v == null ? "—" : (v * 100).toFixed(0) + "%";
const ms = v => v == null ? "—" : v.toFixed(0) + " ms";
let status = {}, params = {}, lastRun = {}, lastQuery = "", charts = {};

/* ---------- tabs ---------- */
document.querySelectorAll("#tabs button").forEach(b => b.onclick = () => {
  document.querySelectorAll("#tabs button,.tab").forEach(e => e.classList.remove("on"));
  b.classList.add("on"); $("#" + b.dataset.tab).classList.add("on");
  if (b.dataset.tab === "t2") loadGraph();
  if (b.dataset.tab === "t3") loadWorkflow();
  if (b.dataset.tab === "t4") renderKpis();
});

async function refreshStatus() {
  status = await j("/status");
  params = {...status.params};
  $("#status").textContent = `${status.llm} · ${status.ready ? "corpus ready" : "no corpus"}`;
  if (!$("#area").options.length) Object.entries(status.areas).forEach(([k, v]) => $("#area").add(new Option(v, k)));
  const s = status.ingest;
  if (s && s.chunks) $("#ingestInfo").textContent =
    `${s.documents} docs · ${s.sections} sections · ${s.chunks} chunks\nHybrid index: ${ms(s.hybrid_index_ms)}\n` +
    `Graph index: ${ms(s.graph_index_ms)} (LLM entity/relation extraction ${ms(s.kg_extract_ms)})\n` +
    `KG: ${s.nodes} nodes, ${s.edges} edges${s.kg_llm_extraction ? "" : " (rule-based fallback: LLM unavailable)"}`;
  buildSliders(); loadPrompt();
}
async function loadPrompt() { $("#promptView").textContent = (await j("/prompt/" + $("#area").value)).prompt; }
$("#area").onchange = loadPrompt;

async function ingest(fn, btn) {
  btn.disabled = true; const old = btn.textContent; btn.textContent = "Indexing… (LLM extraction)";
  try { await fn(); await refreshStatus(); } catch (e) { alert(e.message); }
  btn.disabled = false; btn.textContent = old;
}
$("#samples").onclick = e => ingest(() => j("/ingest/samples", {}), e.target);
$("#upload").onclick = e => ingest(() => {
  const fd = new FormData(); [...$("#files").files].forEach(f => fd.append("files", f));
  return fetch(API + "/ingest", {method: "POST", body: fd}).then(r => { if (!r.ok) throw new Error("upload failed"); });
}, e.target);

/* ---------- chat ---------- */
const mode = () => document.querySelector("input[name=mode]:checked").value;
function renderAnswer(t) { return esc(t).replace(/\[Source:[^\]]*\]/g, m => `<span class="cite">${m.slice(1, -1)}</span>`); }
function addMsg(cls, html) { const d = document.createElement("div"); d.className = "msg " + cls; d.innerHTML = html; $("#chat").append(d); $("#chat").scrollTop = 1e9; return d; }
async function ask() {
  const q = $("#q").value.trim(); if (!q) return; $("#q").value = ""; lastQuery = q;
  addMsg("u", esc(q)); const w = addMsg("a", "…thinking (" + mode() + ")");
  try {
    const r = await j("/query", {query: q, mode: mode(), area: $("#area").value, params});
    lastRun[r.mode] = r;
    w.className = "msg " + (r.error ? "err" : "a");
    w.innerHTML = (r.error ? esc(r.error) : renderAnswer(r.answer || "(no answer: synthesizer bypassed)")) +
      `<div class="meta">${r.mode} · ${ms(r.timings.total_ms)} · faithfulness ${pct(r.kpis.faithfulness)} · ${r.context.length} chunks` +
      (r.graph ? ` · seeds: ${esc(r.graph.seeds.join(", ") || "none")} · ${Object.keys(r.graph.nodes).length} subgraph nodes` : "") +
      `<details><summary>retrieved context</summary>${r.context.map(c => `<p><b>[${esc(c.doc_id)}, ${esc(c.section)}]</b> ${esc(c.text)}</p>`).join("")}</details></div>`;
  } catch (e) { w.className = "msg err"; w.textContent = e.message; }
}
$("#ask").onclick = ask; $("#q").onkeydown = e => e.key === "Enter" && ask();

/* ---------- tab 2: 3D sphere KG ---------- */
const TYPE_COL = {Code: "#f6c344", Protocol: "#4fc3f7", Policy: "#b388ff", Organization: "#81c784", Entity: "#ff8a65"};
let fg, gdata, offN = new Set(), offE = new Set();
async function loadGraph() {
  if (!status.ready) { $("#g3d").innerHTML = "<p style='color:#fff;padding:20px'>Ingest documents first.</p>"; return; }
  gdata = await j("/graph"); offN = new Set(gdata.deselected_nodes); offE = new Set(gdata.deselected_edges);
  $("#legend").innerHTML = Object.entries(TYPE_COL).map(([k, c]) => `<span><i style="background:${c}"></i>${k}</span>`).join("");
  const nodes = gdata.nodes.map(n => ({...n, fx: n.x, fy: n.y, fz: n.z}));
  const links = gdata.edges.map(e => ({...e}));
  $("#g3d").innerHTML = "";
  fg = ForceGraph3D()($("#g3d")).graphData({nodes, links}).backgroundColor("#0b1020")
    .nodeLabel(n => `${n.label} (${n.type}) · ${n.docs.join(", ")}`).nodeVal(n => 2 + n.degree)
    .nodeColor(n => offN.has(n.id) ? "#3a3f4b" : TYPE_COL[n.type] || "#fff")
    .nodeOpacity(0.95).linkLabel(l => l.relation)
    .linkColor(l => offE.has(l.id) ? "#2b3040" : "#8fa6c9").linkWidth(l => offE.has(l.id) ? 0 : 0.6)
    .linkDirectionalArrowLength(3).linkOpacity(0.6)
    .onNodeClick(n => { offN.has(n.id) ? offN.delete(n.id) : offN.add(n.id); pushSel(); })
    .onLinkClick(l => { offE.has(l.id) ? offE.delete(l.id) : offE.add(l.id); pushSel(); })
    .width($("#g3d").clientWidth).height(620);
  fg.cameraPosition({z: 320}); selInfo();
}
function selInfo() { $("#selInfo").textContent = ` deselected: ${offN.size} nodes, ${offE.size} edges`; }
async function pushSel() {
  fg.nodeColor(fg.nodeColor()).linkColor(fg.linkColor()).linkWidth(fg.linkWidth()); selInfo();
  await j("/graph/selection", {nodes: [...offN], edges: [...offE]});
}
$("#resetSel").onclick = () => { offN.clear(); offE.clear(); pushSel(); };

/* ---------- tab 3: LangGraph DAG ---------- */
let cy, wf;
async function loadWorkflow() {
  wf = await j("/workflow/" + $("#wfmode").value);
  const dis = new Set(wf.disabled);
  const els = [...wf.nodes.map(n => ({data: {id: n.id, label: n.label}})),
    {data: {id: "end", label: "END"}}, {data: {id: "start", label: "START"}},
    {data: {id: "s0", source: "start", target: "router"}},
    ...wf.edges.map(e => ({data: {id: e.id, source: e.source, target: e.target, cond: e.conditional,
      label: e.conditional ? (e.id.endsWith("?pass") ? "pass" : "blocked") : ""}}))];
  cy = cytoscape({container: $("#cy"), elements: els, layout: {name: "breadthfirst", directed: true, roots: "#start", spacingFactor: 1.15},
    style: [
      {selector: "node", style: {label: "data(label)", "text-valign": "center", color: "#fff", "font-size": 11, shape: "round-rectangle",
        width: 150, height: 38, "background-color": "#2f6fdb", "text-wrap": "wrap", "text-max-width": 140}},
      {selector: "#start,#end", style: {"background-color": "#667085", width: 60}},
      {selector: "node.off", style: {"background-color": "#c7cdd6", color: "#667085", "border-width": 2, "border-style": "dashed", "border-color": "#99a"}},
      {selector: "node.ran", style: {"border-width": 4, "border-color": "#d9822b"}},
      {selector: "edge", style: {width: 2, "line-color": "#99a3b3", "target-arrow-color": "#99a3b3", "target-arrow-shape": "triangle", "curve-style": "bezier", label: "data(label)", "font-size": 10}},
      {selector: "edge[?cond]", style: {"line-style": "dashed", "line-color": "#d9822b", "target-arrow-color": "#d9822b"}},
      {selector: "edge.off", style: {opacity: 0.25}}]});
  const apply = () => { cy.elements().removeClass("off"); wf.disabled.forEach(id => cy.getElementById(id).addClass("off")); markTrace(); };
  cy.on("tap", "node,edge", ev => {
    const id = ev.target.id(); if (["start", "end", "s0"].includes(id)) return;
    if (ev.target.isEdge() && !ev.target.data("cond")) return;   // only conditional edges toggle
    const i = wf.disabled.indexOf(id); i >= 0 ? wf.disabled.splice(i, 1) : wf.disabled.push(id);
    apply(); j("/workflow/toggle", {mode: wf.mode, disabled: wf.disabled});
  });
  apply();
}
function markTrace() {
  const r = lastRun[wf.mode]; if (!r || !cy) return;
  r.trace.forEach(t => t.status === "ok" && cy.getElementById(t.node).addClass("ran"));
  $("#traceInfo").textContent = "Last run: " + r.trace.map(t => `${t.node}${t.status === "bypassed" ? " (bypassed)" : " " + t.ms + "ms"}`).join(" → ") +
    (r.graph ? "\n" + r.graph.cypher : "");
}
$("#wfmode").onchange = loadWorkflow;

/* ---------- tab 4: hyperparameters + KPIs ---------- */
function buildSliders() {
  $("#sliders").innerHTML = Object.entries(status.bounds).map(([k, [lo, hi, st]]) =>
    `<div class="slider"><label><span>${k}</span><b id="v_${k}">${params[k]}</b></label>
     <input type="range" id="s_${k}" min="${lo}" max="${hi}" step="${st}" value="${params[k]}"></div>`).join("");
  Object.keys(status.bounds).forEach(k => $("#s_" + k).oninput = e => {
    params[k] = +e.target.value; $("#v_" + k).textContent = params[k]; j("/params", {params: {[k]: params[k]}});
  });
}
function gauge(label, v, fmt) {
  const f = v == null ? 0 : Math.max(0, Math.min(1, v)), a = Math.PI * (1 - f), x = 100 + 80 * Math.cos(a), y = 100 - 80 * Math.sin(a);
  const col = f > .8 ? "#1f9d6b" : f > .5 ? "#d9822b" : "#d64545";
  return `<div class="gauge"><svg viewBox="0 0 200 120"><path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="#e1e5ea" stroke-width="16"/>
   <path d="M20 100 A80 80 0 0 ${f > .5 ? 1 : 1} ${x} ${y}" fill="none" stroke="${col}" stroke-width="16"/>
   <text x="100" y="95" text-anchor="middle" font-size="26" font-weight="700">${fmt}</text></svg><b>${label}</b></div>`;
}
function renderKpis() {
  const r = lastRun[$("#kmode").value];
  if (!r) { $("#gauges").innerHTML = "<p class='hint'>Run a query to see live KPIs.</p>"; return; }
  const k = r.kpis, lat = Math.max(0, 1 - k.latency_ms / 15000);
  $("#gauges").innerHTML = gauge("Retrieval accuracy", k.retrieval_accuracy, pct(k.retrieval_accuracy)) +
    gauge("Multi-hop accuracy", k.multi_hop_accuracy, pct(k.multi_hop_accuracy)) +
    gauge("Faithfulness", k.faithfulness, pct(k.faithfulness)) + gauge("Latency (lower is better)", lat, ms(k.latency_ms));
  const stages = Object.entries(r.timings).filter(([s]) => s !== "total_ms");
  chart("lat", "latChart", {type: "bar", data: {labels: stages.map(s => s[0]), datasets: [{label: r.mode + " stage ms", data: stages.map(s => +s[1].toFixed(1)), backgroundColor: r.mode === "hybrid" ? "#2f6fdb" : "#1f9d6b"}]}, options: {plugins: {legend: {display: false}}}});
}
function chart(key, id, cfg) { charts[key]?.destroy(); charts[key] = new Chart($("#" + id), cfg); }
$("#kmode").onchange = renderKpis;
$("#krun").onclick = async e => {
  const q = $("#kq").value || lastQuery || "Does CPT 93000 require pre-authorization?"; e.target.disabled = true;
  try { const r = await j("/query", {query: q, mode: $("#kmode").value, area: $("#area").value, params}); lastRun[r.mode] = r; renderKpis(); }
  catch (er) { alert(er.message); } e.target.disabled = false;
};

/* ---------- tab 5: comparison ---------- */
$("#cmp").onclick = async e => {
  e.target.disabled = true; $("#cmpOut").innerHTML = "Running both pipelines simultaneously…";
  try {
    const q = $("#cq").value, r = await j("/compare", {query: q, area: $("#area").value, params});
    lastRun.hybrid = r.hybrid; lastRun.graph = r.graph; lastQuery = q;
    const H = r.hybrid, G = r.graph, rows = [
      ["Answer", renderAnswer(H.answer || H.error), renderAnswer(G.answer || G.error)],
      ["Retrieved context", H.context.map(c => `${esc(c.doc_id)} ${esc(c.section)}`).join("<br>"),
        G.context.map(c => `${esc(c.doc_id)} ${esc(c.section)}`).join("<br>") + (G.graph ? `<br><i>subgraph: ${Object.keys(G.graph.nodes).length} nodes, ${G.graph.edges.length} edges</i>` : "")],
      ["Answer completeness", pct(H.kpis.completeness), pct(G.kpis.completeness)],
      ["Retrieval accuracy", pct(H.kpis.retrieval_accuracy), pct(G.kpis.retrieval_accuracy)],
      ["Multi-hop accuracy", pct(H.kpis.multi_hop_accuracy), pct(G.kpis.multi_hop_accuracy)],
      ["Faithfulness", pct(H.kpis.faithfulness), pct(G.kpis.faithfulness)],
      ["Latency", ms(H.kpis.latency_ms), ms(G.kpis.latency_ms)]];
    $("#cmpOut").innerHTML = `<table><tr><th></th><th class="h">Hybrid RAG</th><th class="g">Graph RAG</th></tr>` +
      rows.map(r => `<tr><th>${r[0]}</th><td>${r[1]}</td><td>${r[2]}</td></tr>`).join("") + "</table>";
    const f = v => v == null ? 0 : +(v * 100).toFixed(1);
    const ks = ["completeness", "retrieval_accuracy", "multi_hop_accuracy", "faithfulness"];
    chart("kpi", "kpiChart", {type: "bar", data: {labels: ["Completeness", "Retrieval", "Multi-hop", "Faithfulness"], datasets: [
      {label: "Hybrid RAG", data: ks.map(k => f(H.kpis[k])), backgroundColor: "#2f6fdb"}, {label: "Graph RAG", data: ks.map(k => f(G.kpis[k])), backgroundColor: "#1f9d6b"}]},
      options: {scales: {y: {max: 100, title: {display: true, text: "%"}}}}});
    const all = [...new Set([...Object.keys(H.timings), ...Object.keys(G.timings)])].filter(s => s !== "total_ms");
    chart("cl", "cmpLat", {type: "bar", data: {labels: [...all, "total (wall)"], datasets: [
      {label: "Hybrid RAG ms", data: [...all.map(s => +(H.timings[s] || 0).toFixed(1)), +H.timings.total_ms.toFixed(1)], backgroundColor: "#2f6fdb"},
      {label: "Graph RAG ms", data: [...all.map(s => +(G.timings[s] || 0).toFixed(1)), +G.timings.total_ms.toFixed(1)], backgroundColor: "#1f9d6b"}]}});
  } catch (er) { $("#cmpOut").innerHTML = `<div class="msg err">${esc(er.message)}</div>`; }
  e.target.disabled = false;
};
$("#bench").onclick = async e => {
  e.target.disabled = true; $("#benchOut").innerHTML = "Running labelled benchmark on both pipelines (≈1 min)…";
  try {
    const b = await j("/benchmark", {}), S = b.summary, I = b.ingest;
    const c = (m, t, k, f) => f(S[`${m}:${t}`][k]);
    $("#benchOut").innerHTML = `<h3>Measured evaluation matrix</h3><table><tr><th>Dimension</th><th class="h">Hybrid RAG</th><th class="g">Graph RAG</th></tr>
      <tr><th>Exact code / clause lookup (retrieval acc., n=3)</th><td>${c("hybrid", "single", "retrieval_accuracy", pct)}</td><td>${c("graph", "single", "retrieval_accuracy", pct)}</td></tr>
      <tr><th>Multi-hop relational (multi-hop acc., n=3)</th><td>${c("hybrid", "multi", "multi_hop_accuracy", pct)}</td><td>${c("graph", "multi", "multi_hop_accuracy", pct)}</td></tr>
      <tr><th>Multi-hop faithfulness / completeness</th><td>${c("hybrid", "multi", "faithfulness", pct)} / ${c("hybrid", "multi", "completeness", pct)}</td><td>${c("graph", "multi", "faithfulness", pct)} / ${c("graph", "multi", "completeness", pct)}</td></tr>
      <tr><th>Ingestion &amp; indexing overhead</th><td>${ms(I.hybrid_index_ms)}</td><td>${ms(I.graph_index_ms)}</td></tr>
      <tr><th>Inference latency (single / multi)</th><td>${c("hybrid", "single", "latency_ms", ms)} / ${c("hybrid", "multi", "latency_ms", ms)}</td><td>${c("graph", "single", "latency_ms", ms)} / ${c("graph", "multi", "latency_ms", ms)}</td></tr></table>
      <p class="hint">Small sample corpus: differences between pipelines are modest here; use larger corpora for discriminating results.</p>`;
  } catch (er) { $("#benchOut").innerHTML = `<div class="msg err">${esc(er.message)}</div>`; }
  e.target.disabled = false;
};
refreshStatus().catch(e => $("#status").textContent = "backend unreachable: " + e.message);
