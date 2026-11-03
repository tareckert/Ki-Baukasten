// Hilfsfunktionen: DOM-Aufbau (ohne innerHTML – Daten werden nie als Markup gedeutet), API, Meldungen, Tooltips.
export const state = { level: "advanced", project: null, info: null, listeners: new Set() };
export function notify() { state.listeners.forEach((f) => f()); }

export function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === "dataset") Object.assign(el.dataset, v);
    else if (v === true) el.setAttribute(k, "");
    else el.setAttribute(k, String(v));
  }
  append(el, children);
  return el;
}
export function append(el, children) {
  for (const c of children.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}
export function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); return el; }
export function svg(tag, attrs, ...children) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v !== undefined && v !== null) el.setAttribute(k, String(v));
  append(el, children);
  return el;
}

const ICONS = {
  home: "M3 11l9-8 9 8M5 10v10h5v-6h4v6h5V10", network: "M6 6a2 2 0 100-4 2 2 0 000 4zM6 22a2 2 0 100-4 2 2 0 000 4zM18 14a2 2 0 100-4 2 2 0 000 4zM8 5l8 6M8 19l8-6",
  sliders: "M4 6h9M17 6h3M4 12h3M11 12h9M4 18h11M19 18h1M13 4v4M7 10v4M17 16v4", database: "M4 6c0-1.7 3.6-3 8-3s8 1.3 8 3-3.6 3-8 3-8-1.3-8-3zM4 6v6c0 1.7 3.6 3 8 3s8-1.3 8-3V6M4 12v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6",
  play: "M7 4l13 8-13 8z", stop: "M6 6h12v12H6z", chart: "M4 20V4M4 20h16M8 16l4-5 3 3 5-7", gauge: "M4 18a8 8 0 1116 0M12 18l4-6",
  rocket: "M5 15c-1.5 1.5-2 5-2 5s3.5-.5 5-2M12 15l-3-3c1-4 4-8 11-9-1 7-5 10-9 11zM9 12l-4-1 2-3 4 0M12 15l1 4 3-2 0-4",
  box: "M3 7l9-4 9 4v10l-9 4-9-4zM3 7l9 4 9-4M12 11v10", search: "M11 18a7 7 0 100-14 7 7 0 000 14zM20 20l-4-4", undo: "M9 14L4 9l5-5M4 9h10a6 6 0 010 12h-3",
  redo: "M15 14l5-5-5-5M20 9H10a6 6 0 000 12h3", save: "M5 3h11l3 3v15H5zM8 3v6h8V3M8 21v-7h8v7", sun: "M12 17a5 5 0 100-10 5 5 0 000 10zM12 1v3M12 20v3M4 4l2 2M18 18l2 2M1 12h3M20 12h3M4 20l2-2M18 6l2-2",
  moon: "M20 14A8 8 0 019 3a8 8 0 1011 11z", plus: "M12 5v14M5 12h14", minus: "M5 12h14", trash: "M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13",
  check: "M5 12l5 5 9-10", alert: "M12 3l10 18H2zM12 10v5M12 18v.5", info: "M12 22a10 10 0 100-20 10 10 0 000 20zM12 11v6M12 7.5v.5",
  upload: "M12 16V4M7 9l5-5 5 5M4 20h16", download: "M12 4v12M7 11l5 5 5-5M4 20h16", zap: "M13 2L4 14h7l-1 8 9-12h-7z", layers: "M12 3l9 5-9 5-9-5zM3 13l9 5 9-5M3 17l9 5 9-5",
  fit: "M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5", wand: "M5 19L17 7M14 4l1-2 1 2 2 1-2 1-1 2-1-2-2-1zM18 12l.7-1.4L20 10l-1.3-.6L18 8l-.7 1.4L16 10l1.3.6z",
  chevron: "M9 6l6 6-6 6", folder: "M3 6a2 2 0 012-2h5l2 3h7a2 2 0 012 2v9a2 2 0 01-2 2H5a2 2 0 01-2-2z", cpu: "M7 7h10v10H7zM9 3v4M15 3v4M9 17v4M15 17v4M3 9h4M3 15h4M17 9h4M17 15h4",
  chat: "M4 5h16v11H9l-5 4z", link: "M10 14a4 4 0 005.7 0l3-3a4 4 0 00-5.7-5.7l-1 1M14 10a4 4 0 00-5.7 0l-3 3a4 4 0 005.7 5.7l1-1",
};
export function icon(name, size = 18) {
  return svg("svg", { width: size, height: size, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": 1.8,
    "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true" }, svg("path", { d: ICONS[name] || ICONS.info }));
}

export async function api(path, { method = "GET", body, query, raw } = {}) {
  const url = new URL(path, location.origin);
  for (const [k, v] of Object.entries(query || {})) if (v !== undefined && v !== null && v !== "") url.searchParams.set(k, v);
  const headers = { "X-Requested-With": "ki-editor" };
  let payload = raw;
  if (body !== undefined) { headers["Content-Type"] = "application/json"; payload = JSON.stringify(body); }
  const res = await fetch(url, { method: raw || body !== undefined ? "POST" : method, headers, body: payload, credentials: "same-origin" });
  let data = null;
  try { data = await res.json(); } catch { /* keine JSON-Antwort */ }
  if (!res.ok) {
    const err = new Error((data && data.fehler) || `Fehler ${res.status}`);
    err.status = res.status;
    throw err;
  }
  return data;
}

export function toast(text, kind = "info", ms = 4600) {
  const box = document.getElementById("toasts");
  const el = h("div", { class: `toast ${kind}`, role: kind === "err" ? "alert" : "status", text });
  box.append(el);
  setTimeout(() => el.remove(), kind === "err" ? Math.max(ms, 8000) : ms);
}
export async function guard(fn, fallback) {
  try { return await fn(); } catch (e) { toast(e.message || String(e), "err"); return fallback; }
}

// Erklär-Tooltip mit den vier Teilen (Was / Warum / Wofür / Tipp)
const tipBox = () => document.getElementById("tip");
export function tooltip(el, title, tip) {
  if (!tip || !(tip.was || tip.warum)) return el;
  const show = (ev) => {
    const box = tipBox();
    clear(box);
    const dl = h("dl", {});
    for (const [label, key] of [["Was ist das?", "was"], ["Warum / Wirkung", "warum"], ["Wofür wichtig", "wofuer"], ["Tipp", "tipp"]]) {
      if (tip[key]) dl.append(h("dt", { text: label }), h("dd", { text: tip[key] }));
    }
    box.append(h("h4", { text: title }), dl);
    box.hidden = false;
    const r = el.getBoundingClientRect();
    const x = Math.min(window.innerWidth - box.offsetWidth - 12, Math.max(8, r.left));
    let y = r.bottom + 8;
    if (y + box.offsetHeight > window.innerHeight - 8) y = Math.max(8, r.top - box.offsetHeight - 8);
    box.style.left = `${x}px`; box.style.top = `${y}px`;
  };
  const hide = () => { tipBox().hidden = true; };
  el.addEventListener("mouseenter", show);
  el.addEventListener("focus", show);
  el.addEventListener("mouseleave", hide);
  el.addEventListener("blur", hide);
  return el;
}

export function modal({ title, body, actions }) {
  const root = document.getElementById("modal-root");
  const close = () => clear(root);
  const dialog = h("div", { class: "modal", role: "dialog", "aria-modal": "true", "aria-label": title },
    h("h2", { text: title }), h("div", { style: { margin: "12px 0 16px" } }, body),
    h("div", { class: "row", style: { justifyContent: "flex-end" } }, (actions || []).map((a) => h("button", {
      class: `btn ${a.primary ? "primary" : ""}`, text: a.text, onclick: async () => { if (!a.keep) close(); await (a.run && a.run()); } }))));
  const back = h("div", { class: "modal-back", onclick: (e) => { if (e.target === back) close(); } }, dialog);
  root.append(back);
  const first = dialog.querySelector("input,select,button");
  if (first) first.focus();
  return close;
}

export function fmtBytes(n) {
  if (n === null || n === undefined) return "–";
  const u = ["B", "KB", "MB", "GB", "TB"];
  let i = 0, v = Number(n);
  while (Math.abs(v) >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return `${v.toFixed(v >= 100 || i === 0 ? 0 : 1)} ${u[i]}`;
}
export function fmtNum(n, digits = 4) {
  if (n === null || n === undefined || Number.isNaN(n)) return "–";
  if (Number.isInteger(n)) return n.toLocaleString("de-DE");
  const a = Math.abs(n);
  return a !== 0 && (a < 1e-3 || a >= 1e6) ? n.toExponential(2) : Number(n.toPrecision(digits)).toLocaleString("de-DE", { maximumFractionDigits: 8 });
}
export function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }
export const LEVELS = [["basic", "Basis"], ["advanced", "Fortgeschritten"], ["expert", "Experte"], ["experimental", "Alles"]];

// ---------------------------------------------------------------------------------------------- weitere Helfer
export function go(route) { location.hash = `#/${route}`; }
export async function reloadProject() {
  try { state.project = await api("/api/projekt"); } catch { state.project = null; }
  notify();
  return state.project;
}
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Datei hochladen (mit Fortschritt) – der Server bereinigt den Namen und prüft Typ und Größe.
export function upload(file, folder, onProgress, subfolder) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/hochladen?name=${encodeURIComponent(file.name)}&ordner=${encodeURIComponent(folder)}${subfolder ? `&unterordner=${encodeURIComponent(subfolder)}` : ""}`);
    xhr.setRequestHeader("X-Requested-With", "ki-editor");
    xhr.upload.onprogress = (e) => { if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total); };
    xhr.onload = () => {
      let data = null;
      try { data = JSON.parse(xhr.responseText); } catch { /* keine JSON-Antwort */ }
      if (xhr.status >= 200 && xhr.status < 300) resolve(data);
      else reject(new Error((data && data.fehler) || `Fehler ${xhr.status}`));
    };
    xhr.onerror = () => reject(new Error("Netzwerkfehler beim Hochladen."));
    xhr.send(file);
  });
}

// Ablagefläche: Dateien hineinziehen oder anklicken. `onFiles(FileList)`.
export function dropzone({ title, hint, accept, multiple = true, onFiles }) {
  const input = h("input", { type: "file", multiple, accept, class: "sr", tabindex: "-1", "aria-hidden": "true" });
  const zone = h("div", { class: "dropzone", role: "button", tabindex: "0", "aria-label": title }, icon("upload", 30),
    h("div", { style: { fontWeight: "620", margin: "8px 0 2px", color: "var(--text)" }, text: title }), h("div", { class: "muted", text: hint }), input);
  const pick = () => input.click();
  zone.addEventListener("click", (e) => { if (e.target !== input) pick(); });
  zone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
  input.addEventListener("change", () => { if (input.files.length) onFiles(input.files); input.value = ""; });
  for (const ev of ["dragenter", "dragover"]) zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add("over"); });
  for (const ev of ["dragleave", "drop"]) zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.remove("over"); });
  zone.addEventListener("drop", (e) => { if (e.dataTransfer && e.dataTransfer.files.length) onFiles(e.dataTransfer.files); });
  return zone;
}

// Reiter: items = [{ key, label, render(box) }]
export function tabs(items, initial) {
  const bar = h("div", { class: "row wrap tabs", role: "tablist" });
  const box = h("div", { class: "tab-box", role: "tabpanel", style: { marginTop: "16px" } });
  let current = null;
  const show = async (key) => {
    current = key;
    for (const b of bar.children) b.setAttribute("aria-pressed", String(b.dataset.key === key));
    clear(box);
    const item = items.find((i) => i.key === key);
    try { await item.render(box, () => show(key)); } catch (e) { clear(box); box.append(errorCard(e)); }
  };
  for (const it of items) bar.append(h("button", { class: "chip", type: "button", role: "tab", "aria-pressed": "false", dataset: { key: it.key },
    onclick: () => { if (current !== it.key) show(it.key); } }, it.label));
  show(initial || items[0].key);
  return h("div", {}, bar, box);
}

export async function copyText(text) {
  try { await navigator.clipboard.writeText(text); toast("In die Zwischenablage kopiert.", "ok", 2200); }
  catch { toast("Kopieren nicht möglich – bitte den Text markieren und Strg+C drücken.", "warn"); }
}
export function errorCard(e) {
  return h("div", { class: "page" }, h("div", { class: "card", style: { borderColor: "var(--danger)" } },
    h("h3", { text: "Das hat nicht geklappt" }), h("p", { class: "muted", style: { marginTop: "6px" }, text: (e && e.message) || String(e) })));
}
export function emptyProject(text = "Zuerst eine Vorlage wählen oder ein Projekt öffnen.") {
  return h("div", { class: "page" }, h("div", { class: "empty" }, icon("home", 28),
    h("p", { style: { margin: "10px 0 14px" }, text }), h("button", { class: "btn primary", onclick: () => go("start") }, "Zur Startseite")));
}
export function statCard(value, label, extra) {
  return h("div", { class: "card flat stat" }, h("b", { text: value }), h("span", { text: label }), extra);
}
export function setTheme(theme) {
  if (theme === "dark" || theme === "light") document.documentElement.dataset.theme = theme;
  else delete document.documentElement.dataset.theme;
  try { if (theme) localStorage.setItem("ki-editor-theme", theme); } catch { /* ohne Speicher ok */ }
}
export function storedTheme() { try { return localStorage.getItem("ki-editor-theme"); } catch { return null; } }
export function remember(key, value) { try { if (value === undefined) return localStorage.getItem(`ki-editor-${key}`); localStorage.setItem(`ki-editor-${key}`, value); } catch { /* ohne Speicher ok */ } return null; }
