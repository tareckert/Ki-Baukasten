// Netz-Editor: Schichten aus der Palette auf die Fläche ziehen, per Anschluss verbinden, Einstellungen im Inspektor.
import { h, svg, api, icon, toast, guard, clear, tooltip, state, debounce, fmtNum } from "./util.js";
import { control } from "./settings.js";

const NODE_W = 190, NODE_H = 92, GAP_X = 50, GAP_Y = 56;     // Fluss von oben (Eingang) nach unten (Ausgang)
const clone = (x) => JSON.parse(JSON.stringify(x));

export async function graphPage(root) {
  clear(root);
  const [pal, graph] = await Promise.all([guard(() => api("/api/palette")), guard(() => api("/api/graph"))]);
  if (!pal || !graph) return;
  if (!graph.editierbar) return readOnly(root, graph);
  new GraphEditor(root, pal, graph);
}

function readOnly(root, graph) {
  const tree = (n) => h("li", {}, h("span", { class: "tn" }, h("b", { text: n.name || "Modell" }), h("span", { class: "muted", text: n.type }),
    n.params_total ? h("span", { class: "badge", text: `${n.params_total.toLocaleString("de-DE")} Param.` }) : null,
    (n.out_shapes && n.out_shapes[0]) ? h("span", { class: "mono faint", text: `→ [${n.out_shapes[0].join(", ")}]` }) : null),
    (n.children && n.children.length) ? h("ul", {}, n.children.slice(0, 60).map(tree)) : null);
  root.append(h("div", { class: "page" },
    h("div", { class: "page-head" }, h("div", {}, h("h1", { text: "Modell-Aufbau" }),
      h("p", { text: `Das Projekt nutzt das Modell „${graph.modell}“ – hier die Struktur zum Ansehen. Für frei ziehbare Schichten in ein „freies Netz“ wechseln (Gewichte gehen dabei verloren).` })),
      h("button", { class: "btn primary", onclick: async () => { await guard(() => api("/api/graph/frei", { body: {} })); toast("Freies Netz angelegt – jetzt Schichten ziehen.", "ok"); graphPage(root); } },
        icon("network", 16), "In freies Netz umwandeln")),
    h("div", { class: "card tree-view" }, h("ul", {}, tree(graph.baum)))));
}

class GraphEditor {
  constructor(root, pal, graph) {
    this.root = root; this.pal = pal;
    this.doc = { eingaenge: graph.eingaenge, knoten: graph.knoten, ausgaenge: graph.ausgaenge || [] };
    this.layout = graph.layout || {};
    this.view = { x: 120, y: 40, k: 1 };
    this.selected = null; this.selectedEdge = null; this.shapes = {}; this.problems = []; this.params = null;
    this.history = []; this.future = []; this.dirty = false; this.els = new Map(); this.drag = null;
    this.layers = Object.fromEntries(pal.gruppen.flatMap((g) => g.schichten).map((s) => [s.name, s]));
    this.build();
    if (!Object.keys(this.layout).length) this.autoLayout(false);
    this.render();
    this.validate();
    requestAnimationFrame(() => { if (this.root.isConnected) this.fit(); });          // alles sichtbar, auch bei langen Netzen
  }

  // ------------------------------------------------------------------ Aufbau der Seite
  build() {
    const search = h("input", { type: "search", placeholder: "Schicht suchen …", "aria-label": "Schicht suchen" });
    this.paletteBox = h("div", {});
    search.addEventListener("input", () => this.renderPalette(search.value.trim().toLowerCase()));
    this.palette = h("aside", { class: "palette", "aria-label": "Schicht-Palette" },
      h("h3", { text: "Schichten" }), h("p", { class: "muted", style: { fontSize: "12.5px", margin: "4px 0 10px" }, text: "Auf die Fläche ziehen – oder anklicken, um sie anzufügen." }),
      h("div", { class: "search" }, icon("search", 16), search), this.paletteBox);
    this.world = h("div", { class: "world" });
    this.edgesSvg = svg("svg", { class: "edges" });
    this.world.append(this.edgesSvg);
    this.canvas = h("div", { class: "canvas", tabindex: "0", "aria-label": "Zeichenfläche des Netzes" }, this.world);
    this.banner = h("div", { class: "canvas-banner" });
    this.statusBox = h("div", { class: "canvas-info" });
    const tools = h("div", { class: "canvas-tools" },
      this.btn("plus", "Vergrößern", () => this.zoomBy(1.2)), this.btn("minus", "Verkleinern", () => this.zoomBy(1 / 1.2)),
      this.btn("fit", "Alles zeigen", () => this.fit()), this.btn("wand", "Automatisch anordnen", () => { this.autoLayout(true); }),
      this.btn("undo", "Rückgängig (Strg+Z)", () => this.undo()), this.btn("redo", "Wiederholen (Strg+Y)", () => this.redo()));
    this.wrap = h("div", { class: "canvas-wrap" }, this.canvas, this.banner, tools, this.statusBox);
    this.inspector = h("aside", { class: "inspector", "aria-label": "Eigenschaften" });
    this.root.append(h("div", { class: "page wide" }, h("div", { class: "editor" }, this.palette, this.wrap, this.inspector)));
    this.renderPalette("");
    this.bindCanvas();
    this.renderInspector();
  }

  btn(name, title, fn) {
    const b = h("button", { class: "btn icon", title, "aria-label": title, type: "button", onclick: fn }, icon(name, 17));
    return b;
  }

  renderPalette(filter) {
    clear(this.paletteBox);
    const item = (c, kind) => {
      const el = h("div", { class: "pal-item", draggable: "true", tabindex: "0", role: "button", dataset: { kind, name: c.name }, "aria-label": `${c.name} hinzufügen` },
        h("span", { class: "dot", style: kind === "merge" ? { background: "var(--accent-2)" } : {} }), h("span", { text: c.name }));
      tooltip(el, c.name, c.tooltip);
      el.addEventListener("dragstart", (e) => { e.dataTransfer.setData("text/plain", `${kind}:${c.name}`); e.dataTransfer.effectAllowed = "copy"; });
      el.addEventListener("click", () => this.addNode(c.name, null));
      el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); this.addNode(c.name, null); } });
      return el;
    };
    for (const g of this.pal.gruppen) {
      const list = g.schichten.filter((s) => !filter || s.name.includes(filter) || (s.tooltip.was || "").toLowerCase().includes(filter));
      if (!list.length) continue;
      this.paletteBox.append(h("h4", { text: g.titel }), ...list.map((s) => item(s, "layer")));
    }
    if (!filter) this.paletteBox.append(h("h4", { text: "Eingang" }), h("div", { class: "pal-item", draggable: "true", tabindex: "0", role: "button",
      onclick: () => this.addInput(), ondragstart: (e) => { e.dataTransfer.setData("text/plain", "input:x"); } }, h("span", { class: "dot", style: { background: "var(--ok)" } }), "Eingang (weiterer)"));
  }

  // ------------------------------------------------------------------ Zeichnen
  pos(name) { return this.layout[name] || (this.layout[name] = { x: 40, y: 40 }); }

  render() {
    for (const el of this.els.values()) el.remove();
    this.els.clear();
    const make = (name, isInput) => {
      const node = isInput ? this.doc.eingaenge.find((i) => i.name === name) : this.doc.knoten.find((n) => n.name === name);
      const spec = isInput ? null : this.layers[node.schicht];
      const p = this.pos(name);
      const shape = this.shapes[name];
      const prob = this.problems.find((x) => x.knoten === name);
      const el = h("div", { class: `node${isInput ? " is-input" : ""}${this.doc.ausgaenge.includes(name) ? " is-output" : ""}${prob ? " error" : ""}${this.selected === name ? " selected" : ""}`,
        style: { left: `${p.x}px`, top: `${p.y}px` }, dataset: { node: name }, tabindex: "0", role: "group", "aria-label": `Knoten ${name}` },
        h("header", {}, h("span", { class: "badge", style: { background: isInput ? "var(--ok-soft)" : "var(--accent-soft)", color: isInput ? "var(--ok)" : "var(--accent)" }, text: isInput ? "IN" : (node.wiederholen > 1 ? `${node.wiederholen}×` : "▣") }), h("b", { text: name })),
        h("div", { class: "kind", text: isInput ? `Eingang · ${node.dtype || "float"}` : `${node.schicht}${node.eingaenge.length > 1 ? " · " + (node.zusammenfuehren || "concat") : ""}` }),
        prob ? h("div", { class: "shape bad", text: prob.text.slice(0, 90) }) : h("div", { class: "shape", text: shape ? `[${shape.join(", ")}]` : (isInput ? `[${node.shape.join(", ")}]` : "") }));
      if (!isInput) el.append(h("div", { class: "port in", dataset: { port: "in", node: name }, title: "Eingang – hier eine Verbindung ablegen" }));
      el.append(h("div", { class: "port out", dataset: { port: "out", node: name }, title: "Ausgang – ziehen, um zu verbinden" }));
      if (spec) tooltip(el.querySelector("header b"), name, spec.tooltip);
      this.world.append(el);
      this.els.set(name, el);
    };
    this.doc.eingaenge.forEach((i) => make(i.name, true));
    this.doc.knoten.forEach((n) => make(n.name, false));
    this.drawEdges();
    this.applyView();
    this.renderStatus();
  }

  edges() {
    const out = [];
    this.doc.knoten.forEach((n, i) => {
      const prev = i === 0 ? this.doc.eingaenge[0]?.name : this.doc.knoten[i - 1].name;
      const srcs = n.eingaenge.length ? n.eingaenge : (prev ? [prev] : []);
      srcs.forEach((s) => out.push({ from: s, to: n.name, implicit: !n.eingaenge.length }));
    });
    return out;
  }

  portPoint(name, side) {
    const p = this.pos(name);
    const el = this.els.get(name);
    const w = el ? el.offsetWidth : NODE_W, hgt = el ? el.offsetHeight : NODE_H;
    return { x: p.x + w / 2, y: p.y + (side === "out" ? hgt : 0) };
  }

  curve(a, b) {
    const dy = Math.max(46, Math.abs(b.y - a.y) * 0.5);
    const skip = b.y - a.y > NODE_H + 90 && Math.abs(b.x - a.x) < NODE_W * 0.6;      // Überbrückung: seitlich an den Knoten vorbei
    const lift = skip ? NODE_W * 0.95 : 0;
    return `M${a.x},${a.y} C${a.x + lift},${a.y + dy} ${b.x + lift},${b.y - dy} ${b.x},${b.y}`;
  }

  drawEdges() {
    clear(this.edgesSvg);
    for (const e of this.edges()) {
      if (!this.els.has(e.from) || !this.els.has(e.to)) continue;
      const d = this.curve(this.portPoint(e.from, "out"), this.portPoint(e.to, "in"));
      const sel = this.selectedEdge && this.selectedEdge.from === e.from && this.selectedEdge.to === e.to;
      const bad = this.problems.some((p) => p.knoten === e.to);
      this.edgesSvg.append(svg("path", { d, class: `edge${sel ? " hot" : ""}${bad ? " err" : ""}`, "stroke-dasharray": e.implicit ? "6 5" : null }));
      const hit = svg("path", { d, class: "edge-hit", "data-from": e.from, "data-to": e.to });
      hit.addEventListener("click", (ev) => { ev.stopPropagation(); this.canvas.focus({ preventScroll: true }); this.selectedEdge = e; this.selected = null; this.drawEdges(); this.renderInspector(); });
      this.edgesSvg.append(hit);
    }
    if (this.drag && this.drag.type === "link") {
      this.edgesSvg.append(svg("path", { d: this.curve(this.portPoint(this.drag.from, "out"), this.drag.to), class: "edge hot", "stroke-dasharray": "4 4" }));
    }
  }

  renderStatus() {
    clear(this.statusBox);
    const bad = this.problems.length;
    this.statusBox.append(
      bad ? h("span", { class: "badge danger" }, icon("alert", 13), `${bad} Problem${bad > 1 ? "e" : ""}`)
        : h("span", { class: "badge ok" }, icon("check", 13), this.params !== null ? `gültig · ${this.params.toLocaleString("de-DE")} Parameter` : "gültig"),
      this.dirty ? h("span", { class: "badge warn", text: "nicht übernommen" }) : h("span", { class: "badge", text: "übernommen" }),
      h("button", { class: "btn primary small", onclick: () => this.apply(), title: "Prüft den Graphen und speichert ihn im Projekt" }, icon("save", 14), "Übernehmen"));
    clear(this.banner);
    if (bad) this.banner.append(h("div", { class: "card flat", style: { padding: "9px 12px", borderColor: "var(--danger)" } },
      this.problems.slice(0, 3).map((p) => h("div", { text: `${p.knoten ? p.knoten + ": " : ""}${p.text.slice(0, 160)}` }))));
  }

  // ------------------------------------------------------------------ Ansicht
  applyView() { this.world.style.transform = `translate(${this.view.x}px, ${this.view.y}px) scale(${this.view.k})`; }
  zoomBy(f, cx, cy) {
    const r = this.wrap.getBoundingClientRect();
    cx = cx ?? r.width / 2; cy = cy ?? r.height / 2;
    const k = Math.min(2.2, Math.max(0.3, this.view.k * f));
    const real = k / this.view.k;
    this.view.x = cx - (cx - this.view.x) * real; this.view.y = cy - (cy - this.view.y) * real; this.view.k = k;
    this.applyView();
  }
  fit() {
    const names = [...this.els.keys()];
    if (!names.length) return;
    const xs = names.map((n) => this.pos(n).x), ys = names.map((n) => this.pos(n).y);
    const minX = Math.min(...xs), maxX = Math.max(...xs) + NODE_W, minY = Math.min(...ys), maxY = Math.max(...ys) + NODE_H;
    const r = this.wrap.getBoundingClientRect();
    const k = Math.min(1.3, Math.max(0.3, Math.min((r.width - 80) / (maxX - minX), (r.height - 80) / (maxY - minY))));
    this.view = { k, x: (r.width - (maxX - minX) * k) / 2 - minX * k, y: (r.height - (maxY - minY) * k) / 2 - minY * k };
    this.applyView();
  }
  toWorld(clientX, clientY) {
    const r = this.wrap.getBoundingClientRect();
    return { x: (clientX - r.left - this.view.x) / this.view.k, y: (clientY - r.top - this.view.y) / this.view.k };
  }

  autoLayout(record) {
    if (record) this.snapshot();
    const depth = {};
    const names = [...this.doc.eingaenge.map((i) => i.name), ...this.doc.knoten.map((n) => n.name)];
    names.forEach((n) => { depth[n] = 0; });
    const edges = this.edges();
    for (let pass = 0; pass < names.length; pass++) for (const e of edges) depth[e.to] = Math.max(depth[e.to], (depth[e.from] ?? 0) + 1);
    const rows = {};
    for (const n of names) {
      const d = depth[n];
      rows[d] = (rows[d] || 0);
      this.layout[n] = { x: 40 + rows[d] * (NODE_W + GAP_X), y: 40 + d * (NODE_H + GAP_Y) };
      rows[d]++;
    }
    if (record) { this.markDirty(); this.render(); this.fit(); }
  }

  // Nach dem Einfügen: liegt etwas außerhalb des sichtbaren Bereichs, wird die Ansicht neu eingepasst.
  keepInView() {
    const r = this.wrap.getBoundingClientRect();
    const outside = [...this.els.values()].some((el) => { const b = el.getBoundingClientRect(); return b.right > r.right - 8 || b.left < r.left + 8 || b.bottom > r.bottom - 64 || b.top < r.top + 8; });
    if (outside) this.fit();
  }

  // Verbindung unter dem Mauszeiger (zum Einfügen einer Schicht mitten in eine Verbindung)
  edgeUnder(e) {
    if (!e) return null;
    const hit = document.elementsFromPoint(e.clientX, e.clientY).find((el) => el.classList && el.classList.contains("edge-hit"));
    return hit ? { from: hit.getAttribute("data-from"), to: hit.getAttribute("data-to") } : null;
  }
  markEdgeUnder(e) {
    const hit = this.edgeUnder(e);
    for (const el of this.edgesSvg.querySelectorAll(".edge-hit")) {
      el.classList.toggle("drop-target", !!hit && el.getAttribute("data-from") === hit.from && el.getAttribute("data-to") === hit.to);
    }
  }

  // ------------------------------------------------------------------ Bedienung der Fläche
  bindCanvas() {
    const c = this.canvas;
    c.addEventListener("dragover", (e) => { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; this.markEdgeUnder(e); });
    c.addEventListener("dragleave", () => this.markEdgeUnder(null));
    c.addEventListener("drop", (e) => {
      e.preventDefault();
      const hit = this.edgeUnder(e);
      this.markEdgeUnder(null);
      const data = e.dataTransfer.getData("text/plain");
      const [kind, name] = data.split(":");
      const p = this.toWorld(e.clientX, e.clientY);
      const at = { x: p.x - NODE_W / 2, y: p.y - 30 };
      if (kind === "layer") { if (hit) this.insertOnEdge(name, hit, at); else this.addNode(name, at); }
      else if (kind === "input") this.addInput(at);
    });
    c.addEventListener("wheel", (e) => { e.preventDefault(); const r = this.wrap.getBoundingClientRect(); this.zoomBy(e.deltaY < 0 ? 1.1 : 1 / 1.1, e.clientX - r.left, e.clientY - r.top); }, { passive: false });
    c.addEventListener("pointerdown", (e) => this.pointerDown(e));
    c.addEventListener("pointermove", (e) => this.pointerMove(e));
    c.addEventListener("pointerup", (e) => this.pointerUp(e));
    c.addEventListener("pointercancel", (e) => this.pointerUp(e));
    c.addEventListener("keydown", (e) => this.keyDown(e));
    document.addEventListener("keydown", this.docKey = (e) => {
      if (!this.root.isConnected) { document.removeEventListener("keydown", this.docKey); return; }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); this.undo(); }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") { e.preventDefault(); this.redo(); }
    });
  }

  keyDown(e) {
    if (e.key === "Delete" || e.key === "Backspace") {
      if (this.selectedEdge) { this.disconnect(this.selectedEdge.from, this.selectedEdge.to); e.preventDefault(); }
      else if (this.selected) { this.removeNode(this.selected); e.preventDefault(); }
    }
  }

  pointerDown(e) {
    const port = e.target.closest(".port");
    const nodeEl = e.target.closest(".node");
    this.canvas.focus({ preventScroll: true });
    if (port && port.dataset.port === "out") {
      this.drag = { type: "link", from: port.dataset.node, to: this.toWorld(e.clientX, e.clientY) };
      this.canvas.setPointerCapture(e.pointerId);
      e.stopPropagation();
      return;
    }
    if (nodeEl && !port) {
      const name = nodeEl.dataset.node;
      this.select(name);
      const p = this.pos(name), w = this.toWorld(e.clientX, e.clientY);
      this.drag = { type: "node", name, dx: w.x - p.x, dy: w.y - p.y, moved: false, before: clone(this.layout) };
      this.canvas.setPointerCapture(e.pointerId);
      return;
    }
    if (!e.target.closest(".edge-hit")) {
      this.select(null);
      this.drag = { type: "pan", sx: e.clientX, sy: e.clientY, ox: this.view.x, oy: this.view.y };
      this.canvas.classList.add("panning");
      this.canvas.setPointerCapture(e.pointerId);
    }
  }

  pointerMove(e) {
    const d = this.drag;
    if (!d) return;
    if (d.type === "pan") { this.view.x = d.ox + e.clientX - d.sx; this.view.y = d.oy + e.clientY - d.sy; this.applyView(); }
    else if (d.type === "node") {
      const w = this.toWorld(e.clientX, e.clientY);
      this.layout[d.name] = { x: Math.round((w.x - d.dx) / 4) * 4, y: Math.round((w.y - d.dy) / 4) * 4 };
      d.moved = true;
      const el = this.els.get(d.name);
      el.style.left = `${this.layout[d.name].x}px`; el.style.top = `${this.layout[d.name].y}px`;
      this.drawEdges();
    } else if (d.type === "link") {
      d.to = this.toWorld(e.clientX, e.clientY);
      document.querySelectorAll(".port.hot").forEach((p) => p.classList.remove("hot"));
      const under = document.elementFromPoint(e.clientX, e.clientY);
      const target = under && under.closest(".node");
      if (target && target.dataset.node !== d.from && target.querySelector(".port.in")) target.querySelector(".port.in").classList.add("hot");
      this.drawEdges();
    }
  }

  pointerUp(e) {
    const d = this.drag;
    this.drag = null;
    this.canvas.classList.remove("panning");
    if (!d) return;
    if (d.type === "node" && d.moved) { this.history.push({ doc: clone(this.doc), layout: d.before }); this.future = []; this.markDirty(); }
    if (d.type === "link") {
      document.querySelectorAll(".port.hot").forEach((p) => p.classList.remove("hot"));
      const under = document.elementFromPoint(e.clientX, e.clientY);
      const target = under && under.closest(".node");
      if (target && target.dataset.node !== d.from) this.connect(d.from, target.dataset.node);
      this.drawEdges();
    }
  }

  // ------------------------------------------------------------------ Änderungen am Graphen
  snapshot() { this.history.push({ doc: clone(this.doc), layout: clone(this.layout) }); if (this.history.length > 80) this.history.shift(); this.future = []; }
  restore(s) { this.doc = clone(s.doc); this.layout = clone(s.layout); this.selected = null; this.selectedEdge = null; this.render(); this.renderInspector(); this.markDirty(); }
  undo() { if (!this.history.length) return; this.future.push({ doc: clone(this.doc), layout: clone(this.layout) }); this.restore(this.history.pop()); }
  redo() { if (!this.future.length) return; this.history.push({ doc: clone(this.doc), layout: clone(this.layout) }); this.restore(this.future.pop()); }

  markDirty() { this.dirty = true; this.renderStatus(); this.validateSoon(); }

  uniqueName(base) {
    const used = new Set([...this.doc.eingaenge.map((i) => i.name), ...this.doc.knoten.map((n) => n.name)]);
    const stem = base.replace(/\d+$/, "") || "knoten";
    let i = 1;
    while (used.has(`${stem}${i}`)) i++;
    return `${stem}${i}`;
  }

  addNode(layer, at) {
    this.snapshot();
    const name = this.uniqueName(layer.replace(/_/g, ""));
    const last = this.doc.knoten[this.doc.knoten.length - 1];
    let where = at;
    if (!where) { const r = this.wrap.getBoundingClientRect(); where = this.toWorld(r.left + r.width / 2, r.top + r.height / 2); where = { x: where.x - NODE_W / 2, y: where.y - 30 }; }
    this.layout[name] = { x: Math.round(where.x / 4) * 4, y: Math.round(where.y / 4) * 4 };
    const source = this.selected && this.doc.knoten.concat(this.doc.eingaenge).some((n) => n.name === this.selected) ? this.selected : (last ? last.name : this.doc.eingaenge[0].name);
    this.doc.knoten.push({ name, schicht: layer, einstellungen: {}, eingaenge: [source], zusammenfuehren: "concat", wiederholen: 1, teilt: null });
    this.select(name);
    this.render();
    this.keepInView();
    this.markDirty();
    toast(`„${layer}“ angefügt und mit „${source}“ verbunden – Anschlüsse ziehen, um das zu ändern.`, "ok", 3200);
  }

  // Schicht mitten in eine bestehende Verbindung setzen: from → neu → to
  insertOnEdge(layer, edge, at) {
    const to = this.doc.knoten.find((n) => n.name === edge.to);
    if (!to) { this.addNode(layer, at); return; }
    this.snapshot();
    const name = this.uniqueName(layer.replace(/_/g, ""));
    const slot = NODE_H + GAP_Y, toPos = { ...this.pos(edge.to) }, fromPos = this.pos(edge.from);
    for (const [n, q] of Object.entries(this.layout)) if (q.y >= toPos.y - 1) this.layout[n] = { x: q.x, y: q.y + slot };        // Platz schaffen
    this.layout[name] = { x: Math.round((toPos.x + fromPos.x) / 8) * 4, y: toPos.y };
    to.eingaenge = to.eingaenge.length ? to.eingaenge.map((s) => (s === edge.from ? name : s)) : [name];
    this.doc.knoten.splice(this.doc.knoten.indexOf(to), 0, { name, schicht: layer, einstellungen: {}, eingaenge: [edge.from], zusammenfuehren: "concat", wiederholen: 1, teilt: null });
    this.select(name);
    this.render();
    this.keepInView();
    this.markDirty();
    toast(`„${layer}“ zwischen „${edge.from}“ und „${edge.to}“ eingefügt.`, "ok", 3200);
  }

  addInput(at) {
    this.snapshot();
    const name = this.uniqueName("eingang");
    this.layout[name] = at || { x: 40 + this.doc.eingaenge.length * (NODE_W + GAP_X), y: 40 };
    this.doc.eingaenge.push({ name, shape: [16], dtype: "float", max_value: 1 });
    this.select(name); this.render(); this.markDirty();
  }

  reaches(from, to) {
    const seen = new Set();
    const go = (n) => { if (n === to) return true; if (seen.has(n)) return false; seen.add(n); return this.edges().filter((e) => e.from === n).some((e) => go(e.to)); };
    return go(from);
  }

  connect(from, to) {
    const node = this.doc.knoten.find((n) => n.name === to);
    if (!node) { toast("Eingänge des Netzes können keine Verbindung empfangen.", "warn"); return; }
    if (this.reaches(to, from)) { toast("Diese Verbindung würde einen Kreis bilden – ein Netz darf keine Schleifen haben.", "warn"); return; }
    if (node.eingaenge.includes(from)) { toast("Diese Verbindung gibt es schon.", "info"); return; }
    this.snapshot();
    // Implizite Verbindung (kein Eingang gesetzt) wird ausdrücklich, damit nichts „stillschweigend“ gilt.
    if (!node.eingaenge.length) {
      const i = this.doc.knoten.indexOf(node);
      const prev = i === 0 ? this.doc.eingaenge[0]?.name : this.doc.knoten[i - 1].name;
      if (prev && prev !== from) node.eingaenge.push(prev);
    }
    node.eingaenge.push(from);
    this.selectedEdge = { from, to };
    this.render(); this.markDirty(); this.renderInspector();
  }

  disconnect(from, to) {
    const node = this.doc.knoten.find((n) => n.name === to);
    if (!node) return;
    this.snapshot();
    if (!node.eingaenge.length) {                     // implizite Kante: ausdrücklich machen, dann entfernen (→ frei)
      const i = this.doc.knoten.indexOf(node);
      const prev = i === 0 ? this.doc.eingaenge[0]?.name : this.doc.knoten[i - 1].name;
      if (prev) node.eingaenge = [prev];
    }
    node.eingaenge = node.eingaenge.filter((s) => s !== from);
    this.selectedEdge = null;
    this.render(); this.markDirty(); this.renderInspector();
  }

  removeNode(name) {
    if (this.doc.eingaenge.some((i) => i.name === name)) {
      if (this.doc.eingaenge.length < 2) { toast("Ein Netz braucht mindestens einen Eingang.", "warn"); return; }
      this.snapshot();
      this.doc.eingaenge = this.doc.eingaenge.filter((i) => i.name !== name);
    } else {
      this.snapshot();
      this.doc.knoten = this.doc.knoten.filter((n) => n.name !== name);
    }
    this.doc.knoten.forEach((n) => { n.eingaenge = n.eingaenge.filter((s) => s !== name); if (n.teilt === name) n.teilt = null; });
    this.doc.ausgaenge = this.doc.ausgaenge.filter((o) => o !== name);
    delete this.layout[name];
    this.selected = null;
    this.render(); this.markDirty(); this.renderInspector();
  }

  rename(old, name) {
    name = name.trim();
    if (!name || name === old) return old;
    const used = new Set([...this.doc.eingaenge.map((i) => i.name), ...this.doc.knoten.map((n) => n.name)]);
    if (used.has(name)) { toast("Dieser Name ist schon vergeben.", "warn"); return old; }
    this.snapshot();
    this.doc.eingaenge.forEach((i) => { if (i.name === old) i.name = name; });
    this.doc.knoten.forEach((n) => { if (n.name === old) n.name = name; n.eingaenge = n.eingaenge.map((s) => (s === old ? name : s)); if (n.teilt === old) n.teilt = name; });
    this.doc.ausgaenge = this.doc.ausgaenge.map((o) => (o === old ? name : o));
    this.layout[name] = this.layout[old]; delete this.layout[old];
    if (this.selected === old) this.selected = name;
    this.render(); this.markDirty();
    return name;
  }

  select(name) {
    this.selected = name; this.selectedEdge = null;
    this.els.forEach((el, n) => el.classList.toggle("selected", n === name));
    this.drawEdges();
    this.renderInspector();
  }

  // ------------------------------------------------------------------ Prüfen & Übernehmen
  payload() { return { eingaenge: this.doc.eingaenge, knoten: this.ordered(), ausgaenge: this.doc.ausgaenge }; }

  // Reihenfolge so, dass jede Quelle vor ihrem Ziel steht; implizite Eingänge werden vorher ausdrücklich gemacht.
  ordered() {
    const nodes = clone(this.doc.knoten);
    nodes.forEach((n, i) => { if (!n.eingaenge.length) { const prev = i === 0 ? this.doc.eingaenge[0]?.name : nodes[i - 1].name; if (prev) n.eingaenge = [prev]; } });
    const known = new Set(this.doc.eingaenge.map((i) => i.name)), out = [], pending = [...nodes];
    let guardCount = 0;
    while (pending.length && guardCount++ < 10000) {
      const idx = pending.findIndex((n) => n.eingaenge.every((s) => known.has(s) || !nodes.some((x) => x.name === s)));
      const [n] = pending.splice(idx < 0 ? 0 : idx, 1);
      out.push(n); known.add(n.name);
    }
    return out;
  }

  validateSoon = debounce(() => this.validate(), 500);
  async validate() {
    const r = await guard(() => api("/api/graph/pruefen", { body: { graph: this.payload() } }));
    if (!r) return;
    this.shapes = r.formen || {}; this.problems = r.probleme || []; this.params = r.parameter ?? null;
    this.render();
    if (!this.selected && !this.selectedEdge) this.renderInspector(); else this.refreshShapeLine();
  }

  refreshShapeLine() {
    const line = this.inspector.querySelector(".shape-line");
    const shape = this.selected && this.shapes[this.selected];
    if (line) line.textContent = shape ? `Ausgabeform: [${shape.map((x) => fmtNum(x)).join(", ")}]` : "";
  }

  async apply() {
    const r = await guard(() => api("/api/graph/speichern", { body: { graph: this.payload(), layout: this.layout } }));
    if (!r) return;
    this.dirty = false; this.shapes = r.formen || {}; this.problems = []; this.params = r.parameter ?? null;
    state.project = r.zustand;
    this.render();
    toast(`Netz übernommen · ${this.params?.toLocaleString("de-DE")} Parameter`, "ok");
  }

  // ------------------------------------------------------------------ Inspektor
  async renderInspector() {
    const box = this.inspector;
    const token = this.inspectorToken = (this.inspectorToken || 0) + 1;
    clear(box);
    if (this.selectedEdge) {
      const e = this.selectedEdge;
      box.append(h("h3", { text: "Verbindung" }), h("p", { class: "muted", text: `${e.from} → ${e.to}` }),
        h("button", { class: "btn danger", style: { marginTop: "12px" }, onclick: () => this.disconnect(e.from, e.to) }, icon("trash", 15), "Verbindung lösen"));
      return;
    }
    const name = this.selected;
    if (!name) {
      box.append(h("h3", { text: "Netz" }), h("p", { class: "muted", style: { margin: "6px 0 14px" }, text: "Schicht auf die Fläche ziehen, Knoten anklicken, um sie zu bearbeiten. Anschluss rechts ziehen, um zu verbinden." }),
        h("dl", { class: "kv" }, h("dt", { text: "Knoten" }), h("dd", { text: String(this.doc.knoten.length) }), h("dt", { text: "Eingänge" }), h("dd", { text: String(this.doc.eingaenge.length) }),
          h("dt", { text: "Ausgänge" }), h("dd", { text: (this.doc.ausgaenge.length ? this.doc.ausgaenge : ["(letzter Knoten)"]).join(", ") }),
          h("dt", { text: "Parameter" }), h("dd", { text: this.params === null ? "–" : this.params.toLocaleString("de-DE") })),
        h("div", { class: "row wrap", style: { marginTop: "16px" } }, h("button", { class: "btn", onclick: () => this.addInput() }, icon("plus", 15), "Eingang"),
          h("button", { class: "btn", onclick: () => this.fit() }, icon("fit", 15), "Alles zeigen")));
      return;
    }
    const inp = this.doc.eingaenge.find((i) => i.name === name);
    const node = inp ? null : this.doc.knoten.find((n) => n.name === name);
    if (!inp && !node) return;
    const nameField = h("input", { type: "text", value: name, "aria-label": "Name" });
    nameField.addEventListener("change", () => { nameField.value = this.rename(name, nameField.value); });
    box.append(h("h3", { text: inp ? "Eingang" : "Schicht" }), h("div", { class: "field" }, h("div", { class: "lab" }, h("b", { text: "Name" })), nameField));
    if (inp) {
      const shape = h("input", { type: "text", value: inp.shape.join(", "), "aria-label": "Form" });
      shape.addEventListener("change", () => { const v = shape.value.split(/[,\s]+/).filter(Boolean).map(Number); if (v.length && v.every((x) => Number.isInteger(x) && x > 0)) { this.snapshot(); inp.shape = v; this.markDirty(); this.render(); } else toast("Form: positive ganze Zahlen, z. B. 3, 32, 32", "warn"); });
      const dtype = h("select", { "aria-label": "Datentyp" }, h("option", { value: "float", text: "Gleitkomma" }), h("option", { value: "long", text: "Ganzzahlen (Token-IDs)" }));
      dtype.value = inp.dtype || "float";
      dtype.addEventListener("change", () => { this.snapshot(); inp.dtype = dtype.value; this.markDirty(); this.render(); });
      box.append(h("div", { class: "field" }, h("div", { class: "lab" }, h("b", { text: "Form (ohne Batch)" })), shape),
        h("div", { class: "field" }, h("div", { class: "lab" }, h("b", { text: "Datentyp" })), dtype),
        h("button", { class: "btn danger", onclick: () => this.removeNode(name) }, icon("trash", 15), "Eingang löschen"));
      return;
    }
    // Schicht-Typ
    const typeSel = h("select", { "aria-label": "Schicht-Typ" }, Object.keys(this.layers).map((n) => h("option", { value: n, text: n })));
    typeSel.value = node.schicht;
    typeSel.addEventListener("change", () => { this.snapshot(); node.schicht = typeSel.value; node.einstellungen = {}; this.markDirty(); this.render(); this.renderInspector(); });
    box.append(h("div", { class: "field" }, h("div", { class: "lab" }, tooltip(h("b", { text: "Schicht", tabindex: "0" }), node.schicht, this.layers[node.schicht]?.tooltip)), typeSel,
      h("div", { class: "help", text: this.layers[node.schicht]?.tooltip.was || "" })));
    // Eingänge & Zusammenführung
    const ins = h("div", { class: "col" });
    const srcs = node.eingaenge.length ? node.eingaenge : [(() => { const i = this.doc.knoten.indexOf(node); return i === 0 ? this.doc.eingaenge[0]?.name : this.doc.knoten[i - 1].name; })()];
    srcs.filter(Boolean).forEach((s) => ins.append(h("div", { class: "row" }, h("span", { class: "badge", text: s }), node.eingaenge.length ? h("button", { class: "btn small ghost", "aria-label": `${s} lösen`, onclick: () => this.disconnect(s, name) }, icon("trash", 13)) : h("span", { class: "faint", text: "(automatisch: Vorgänger)" }))));
    box.append(h("div", { class: "field" }, h("div", { class: "lab" }, h("b", { text: `Eingänge (${srcs.length})` })), ins));
    if (srcs.length > 1) {
      const merge = h("select", { "aria-label": "Zusammenführen" }, ["concat", "add", "mul", "mean", "max", "stack", "weighted_sum", "gated", "first"].map((m) => h("option", { value: m, text: m })));
      merge.value = node.zusammenfuehren || "concat";
      merge.addEventListener("change", () => { this.snapshot(); node.zusammenfuehren = merge.value; this.markDirty(); this.render(); });
      box.append(h("div", { class: "field" }, h("div", { class: "lab" }, h("b", { text: "Zusammenführen" })), merge, h("div", { class: "help", text: "concat = verketten · add = Summe (Residual) · mul · mean · gated …" })));
    }
    // Einstellungen der Schicht (Schema der Komponente)
    const rows = await guard(() => api("/api/komponente", { query: { art: "layer", name: node.schicht, werte: JSON.stringify(node.einstellungen || {}) } }), []);
    if (token !== this.inspectorToken || this.selected !== name) return;
    const sec = h("div", {}, h("h4", { text: "Einstellungen", style: { margin: "14px 0 2px", color: "var(--accent)" } }));
    for (const meta of rows.filter((r) => r.art !== "nested")) {
      const commit = async (wert) => { this.snapshot(); node.einstellungen = { ...node.einstellungen, [meta.name]: wert }; this.markDirty(); this.render(); return wert; };
      sec.append(h("div", { class: "field" }, h("div", { class: "lab" }, tooltip(h("b", { text: meta.name, tabindex: "0" }), meta.name, meta.tooltip)), control(meta, commit, { compact: true }),
        h("div", { class: "help", text: meta.tooltip.was })));
    }
    box.append(sec);
    // Wiederholen, Gewichte teilen, Ausgang
    const rep = h("input", { type: "number", min: 1, step: 1, value: node.wiederholen || 1, "aria-label": "Wiederholen" });
    rep.addEventListener("change", () => { this.snapshot(); node.wiederholen = Math.max(1, Math.round(Number(rep.value)) || 1); this.markDirty(); this.render(); });
    const share = h("select", { "aria-label": "Gewichte teilen mit" }, h("option", { value: "", text: "– eigene Gewichte –" }), this.doc.knoten.filter((n) => n.name !== name && this.doc.knoten.indexOf(n) < this.doc.knoten.indexOf(node)).map((n) => h("option", { value: n.name, text: n.name })));
    share.value = node.teilt || "";
    share.addEventListener("change", () => { this.snapshot(); node.teilt = share.value || null; this.markDirty(); });
    const isOut = this.doc.ausgaenge.includes(name);
    const out = h("button", { class: "toggle", role: "switch", "aria-checked": String(isOut), "aria-label": "Ausgang des Netzes", onclick: () => {
      this.snapshot(); this.doc.ausgaenge = isOut ? this.doc.ausgaenge.filter((o) => o !== name) : [...this.doc.ausgaenge, name]; this.markDirty(); this.render(); this.renderInspector(); } });
    box.append(h("div", { class: "field" }, h("div", { class: "lab" }, h("b", { text: "Wiederholen" })), rep, h("div", { class: "help", text: "Schicht n-mal hintereinander (je eigene Gewichte)." })),
      h("div", { class: "field" }, h("div", { class: "lab" }, h("b", { text: "Gewichte teilen mit" })), share),
      h("div", { class: "field" }, h("div", { class: "lab" }, h("b", { text: "Ausgang des Netzes" })), h("div", { class: "row" }, out, h("span", { class: "muted", text: "ohne Auswahl zählt der letzte Knoten" }))),
      h("button", { class: "btn danger", onclick: () => this.removeNode(name) }, icon("trash", 15), "Schicht löschen"));
    box.append(h("p", { class: "muted shape-line", style: { marginTop: "12px" } }));
    this.refreshShapeLine();
  }
}
