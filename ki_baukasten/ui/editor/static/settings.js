// Einstellungen: jede Einstellung mit Erklärung, passendem Eingabeelement und An/Aus/Eigen-Schalter.
import { h, api, icon, tooltip, toast, guard, state, notify, clear, LEVELS, debounce } from "./util.js";

const LEVEL_LABEL = { basic: "Basis", advanced: "Fortgeschritten", expert: "Experte", experimental: "Experimentell" };

export function isBool(meta) { return meta.typ.length === 1 && meta.typ[0] === "bool"; }
export function isNumber(meta) { return meta.typ.some((t) => t === "int" || t === "float") && !meta.typ.includes("bool"); }
export function isList(meta) { return meta.typ.some((t) => ["list", "tuple", "dict", "set"].includes(t)) || Array.isArray(meta.wert) || (meta.wert && typeof meta.wert === "object"); }

// Ein Eingabeelement für `meta`; `commit(wert)` speichert (Promise) und liefert den übernommenen Wert.
export function control(meta, commit, { compact = false } = {}) {
  const wrap = h("div", { class: "ctl" });
  const err = h("div", { class: "help", style: { color: "var(--danger)" }, hidden: true });
  const save = async (value) => {
    try { const v = await commit(value); err.hidden = true; return v; }
    catch (e) { err.textContent = e.message; err.hidden = false; toast(e.message, "err"); return undefined; }
  };
  const nullable = meta.leer_erlaubt;
  if (meta.auswahl && meta.auswahl.length && !meta.kinder) {
    const sel = h("select", { "aria-label": meta.name });
    if (nullable) sel.append(h("option", { value: "__null__", text: "– (nicht gesetzt / automatisch)" }));
    for (const o of meta.auswahl) sel.append(h("option", { value: JSON.stringify(o.wert), text: String(o.wert) }));
    const cur = meta.wert === null || meta.wert === undefined ? "__null__" : JSON.stringify(meta.wert);
    sel.value = [...sel.options].some((o) => o.value === cur) ? cur : sel.options[0].value;
    const help = h("div", { class: "opt-help" });
    const show = () => {
      const o = meta.auswahl.find((x) => JSON.stringify(x.wert) === sel.value);
      help.textContent = o && o.hilfe ? o.hilfe : "";
      help.hidden = !help.textContent;
    };
    sel.addEventListener("change", async () => { await save(sel.value === "__null__" ? null : JSON.parse(sel.value)); show(); });
    show();
    wrap.append(sel, compact ? null : help, err);
  } else if (isBool(meta)) {
    const t = h("button", { class: "toggle", role: "switch", "aria-checked": String(!!meta.wert), "aria-label": meta.name, type: "button" });
    t.addEventListener("click", async () => {
      const next = t.getAttribute("aria-checked") !== "true";
      const v = await save(next);
      if (v !== undefined) t.setAttribute("aria-checked", String(!!v));
    });
    wrap.append(h("div", { class: "row" }, t, h("span", { class: "muted", text: meta.wert ? "an" : "aus" })), err);
  } else if (isNumber(meta) && !isList(meta)) {
    const isInt = meta.typ.includes("int") && !meta.typ.includes("float");
    const inp = h("input", { type: "number", step: isInt ? "1" : "any", "aria-label": meta.name,
      min: meta.min ?? undefined, max: meta.max ?? undefined, placeholder: nullable ? "automatisch" : undefined });
    inp.value = meta.wert === null || meta.wert === undefined ? "" : String(meta.wert);
    const apply = async () => {
      if (inp.value === "") { if (nullable) await save(null); return; }
      const n = Number(inp.value);
      if (Number.isNaN(n)) return;
      await save(isInt ? Math.round(n) : n);
    };
    inp.addEventListener("change", apply);
    wrap.append(inp);
    if (meta.min !== null && meta.max !== null && meta.max - meta.min > 0 && meta.max - meta.min <= 1000 && !compact) {
      const r = h("input", { type: "range", min: meta.min, max: meta.max, step: isInt ? 1 : (meta.max - meta.min) / 200, "aria-hidden": "true", tabindex: "-1" });
      r.value = meta.wert ?? meta.min;
      r.addEventListener("input", () => { inp.value = r.value; });
      r.addEventListener("change", apply);
      wrap.append(r);
    }
    wrap.append(err);
  } else if (isList(meta)) {
    const ta = h("textarea", { "aria-label": meta.name, spellcheck: "false", rows: 2 });
    ta.value = JSON.stringify(meta.wert, null, meta.wert && typeof meta.wert === "object" && JSON.stringify(meta.wert).length > 60 ? 2 : 0) ?? "null";
    ta.addEventListener("change", async () => {
      let v;
      try { v = JSON.parse(ta.value); } catch { err.textContent = "Kein gültiges JSON (z. B. [1, 2] oder {\"a\": 1})."; err.hidden = false; return; }
      await save(v);
    });
    wrap.append(ta, err);
  } else {
    const inp = h("input", { type: "text", "aria-label": meta.name, placeholder: nullable ? "(leer = nicht gesetzt)" : undefined });
    inp.value = meta.wert === null || meta.wert === undefined ? "" : String(meta.wert);
    inp.addEventListener("change", async () => { await save(inp.value === "" && nullable ? null : inp.value); });
    wrap.append(inp, err);
  }
  return wrap;
}

function switchControl(meta, reload) {
  const sw = meta.schalter;
  const mk = (label, zustand, pressed, disabled, title) => h("button", { type: "button", "aria-pressed": String(pressed), disabled, text: label, title,
    onclick: async () => { await guard(() => api("/api/schalter", { body: { pfad: meta.pfad, zustand } })); await reload(); notify(); } });
  const hint = sw.herkunft === "geraten" ? "Wert aus Typ/Name abgeleitet" : sw.herkunft === "hardware" ? "An-Wert aus Ihrer Hardware" : "";
  return h("div", { class: "switch3", role: "group", "aria-label": `Schalter ${meta.name}` },
    mk("Aus", "aus", sw.zustand === "aus", !sw.schaltbar, sw.schaltbar ? `Aus = ${JSON.stringify(sw.aus)}` : "Pflicht-Einstellung"),
    mk("An", "an", sw.zustand === "an", false, `An = ${JSON.stringify(sw.an)} ${hint}`),
    mk("Eigen", "eigen", sw.zustand === "eigen", true, "Eigener Wert: im Feld eingeben"));
}

export function fieldRow(meta, { commit, reload, openChild }) {
  const changed = JSON.stringify(meta.wert) !== JSON.stringify(meta.standard);
  const lab = h("div", { class: "lab" },
    tooltip(h("b", { text: meta.name, tabindex: "0" }), meta.name, meta.tooltip),
    h("span", { class: "path", text: meta.pfad }),
    h("div", { class: "row wrap" }, meta.stufe !== "basic" ? h("span", { class: "badge", text: LEVEL_LABEL[meta.stufe] || meta.stufe }) : null,
      meta.einheit ? h("span", { class: "badge", text: meta.einheit }) : null));
  const ctl = h("div", { class: "ctl" });
  if (meta.schalter && meta.schalter.schaltbar !== undefined && (meta.schalter.schaltbar || meta.schalter.zustand !== "an")) ctl.append(switchControl(meta, reload));
  if (meta.art === "component" || meta.art === "component_list") {
    ctl.append(componentControl(meta, commit));
  } else if (!meta.kinder || meta.art === "value") {
    ctl.append(control(meta, commit));
  }
  if (meta.kinder && openChild) ctl.append(h("button", { class: "btn small", style: { alignSelf: "flex-start" }, onclick: () => openChild(meta.pfad) }, "Untereinstellungen ", icon("chevron", 14)));
  if (meta.tooltip && meta.tooltip.was) ctl.append(h("div", { class: "help", text: meta.tooltip.was }));
  const row = h("div", { class: `field${changed ? " changed" : ""}`, id: `f-${meta.pfad.replace(/\W+/g, "_")}` }, lab, ctl);
  if (changed) {
    const reset = h("button", { class: "btn small reset", title: `Auf den Standard zurücksetzen: ${JSON.stringify(meta.standard)}`, onclick: async () => {
      await guard(() => commit(meta.standard)); await reload(); } }, icon("undo", 12), "Standard");
    lab.append(reset);
  }
  return row;
}

let componentCache = {};
async function componentsOf(kind) {
  if (!componentCache[kind]) componentCache[kind] = await api("/api/komponenten", { query: { art: kind } });
  return componentCache[kind];
}

function componentControl(meta, commit) {
  const wrap = h("div", { class: "ctl" });
  if (meta.art === "component_list") {
    const ta = h("textarea", { spellcheck: "false", rows: 3, "aria-label": meta.name });
    ta.value = JSON.stringify(meta.wert, null, 2);
    ta.addEventListener("change", async () => {
      try { await commit(JSON.parse(ta.value)); } catch (e) { toast(e.message, "err"); }
    });
    wrap.append(ta);
    return wrap;
  }
  const sel = h("select", { "aria-label": meta.name }, h("option", { text: "lädt …" }));
  componentsOf(meta.register).then((list) => {
    clear(sel);
    if (meta.leer_erlaubt) sel.append(h("option", { value: "__null__", text: "– (keine)" }));
    for (const c of list) sel.append(h("option", { value: c.name, text: c.name + (c.verfuegbar ? "" : "  (Paket fehlt)"), title: c.tooltip.was }));
    sel.value = meta.komponente || (meta.wert && meta.wert.name) || (typeof meta.wert === "string" ? meta.wert : "__null__");
    const help = h("div", { class: "opt-help" });
    const show = () => { const c = list.find((x) => x.name === sel.value); help.textContent = c ? c.tooltip.was : ""; help.hidden = !help.textContent; };
    show();
    sel.addEventListener("change", async () => { await commit(sel.value === "__null__" ? null : { name: sel.value }); show(); });
    wrap.append(help);
  });
  wrap.prepend(sel);
  return wrap;
}

// ---------------------------------------------------------------------------------------------- Seite „Einstellungen“
export function settingsPage(root) {
  const query = new URLSearchParams(location.hash.split("?")[1] || "");
  let prefix = query.get("bereich") || "";
  let search = query.get("suche") || "";
  const form = h("div", { class: "form" });
  const tree = h("div", { class: "tree-list", role: "tree", "aria-label": "Bereiche" });
  const searchBox = h("input", { type: "search", placeholder: "Alle Einstellungen durchsuchen …", "aria-label": "Einstellungen suchen" });
  searchBox.value = search;

  const commitAt = (pfad) => async (wert) => {
    const r = await api("/api/setzen", { body: { pfad, wert } });
    state.project = r.zustand;
    notify();
    return r.wert;
  };

  async function renderTree(parent, base, depth) {
    const data = await guard(() => api("/api/schema", { query: { prefix: base, stufe: state.level } }), { eintraege: [] });
    for (const e of data.eintraege.filter((x) => x.kinder && x.art !== "component_list")) {
      const item = h("button", { class: "tree-item", role: "treeitem", "aria-current": String(prefix === e.pfad), style: { paddingLeft: `${8 + depth * 14}px` },
        onclick: () => { prefix = e.pfad; search = ""; searchBox.value = ""; refresh(); } }, icon("chevron", 13), e.name);
      parent.append(item);
      if (depth < 1) await renderTree(parent, e.pfad, depth + 1);
    }
  }

  async function loadTree() {
    clear(tree);
    tree.append(h("button", { class: "tree-item", "aria-current": String(prefix === ""), onclick: () => { prefix = ""; refresh(); } }, icon("home", 14), "Alle Bereiche"));
    await renderTree(tree, "", 0);
  }

  async function refresh() {
    const data = await guard(() => api("/api/schema", { query: { prefix, stufe: state.level, suche: search } }), { eintraege: [] });
    clear(form);
    const crumbs = h("div", { class: "row wrap", style: { marginBottom: "10px" } });
    crumbs.append(h("button", { class: "btn small ghost", onclick: () => { prefix = ""; refresh(); } }, "Projekt"));
    let acc = "";
    for (const part of prefix ? prefix.split(".") : []) {
      acc = acc ? `${acc}.${part}` : part;
      const target = acc;
      crumbs.append(icon("chevron", 12), h("button", { class: "btn small ghost", text: part, onclick: () => { prefix = target; refresh(); } }));
    }
    form.append(h("div", { class: "page-head" }, h("div", {}, h("h2", { text: search ? `Suche: „${search}“` : (prefix || "Alle Bereiche") }),
      h("p", { text: `${data.eintraege.length} Einstellungen${data.abgeschnitten ? " (Liste gekürzt – genauer suchen)" : ""}. Maus über einen Namen zeigt die Erklärung.` })), crumbs));
    if (!data.eintraege.length) form.append(h("div", { class: "empty", text: "Keine Einstellungen auf dieser Stufe. Oben die Stufe auf „Alles“ stellen." }));
    const groups = new Map();
    for (const e of data.eintraege) {
      const g = e.gruppe || "Allgemein";
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push(e);
    }
    for (const [name, list] of groups) {
      if (groups.size > 1) form.append(h("h3", { text: name, style: { margin: "20px 0 4px", color: "var(--accent)" } }));
      for (const meta of list) form.append(fieldRow(meta, { commit: commitAt(meta.pfad), reload: refresh, openChild: (p) => { prefix = p; search = ""; searchBox.value = ""; refresh(); } }));
    }
    form.scrollTop = 0;
  }

  searchBox.addEventListener("input", debounce(() => { search = searchBox.value.trim(); refresh(); }, 250));
  const side = h("div", { class: "tree" }, h("div", { class: "search", style: { marginBottom: "10px" } }, icon("search", 16), searchBox), tree);
  clear(root);
  root.append(h("div", { class: "page wide" }, h("div", { class: "settings" }, side, form)));
  const listener = () => { loadTree(); refresh(); };
  state.levelListener = listener;
  loadTree();
  refresh();
}
export { LEVELS };
