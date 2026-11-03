// KI-Editor – Rahmen: Kopfleiste, Navigation, Router, Detailstufe, Hell/Dunkel, Tastenkürzel.
import { h, api, icon, toast, guard, state, notify, clear, LEVELS, setTheme, storedTheme, remember, errorCard } from "./util.js";
import { settingsPage } from "./settings.js";
import { graphPage } from "./graph.js";
import { startPage, dataPage, trainPage, analysisPage, deployPage, catalogPage } from "./pages.js";

const ROUTES = [
  { key: "start", label: "Start", icon: "home", group: "Projekt", page: startPage },
  { key: "daten", label: "Daten", icon: "database", group: "Projekt", page: dataPage },
  { key: "netz", label: "Netz-Editor", icon: "network", group: "Bauen", page: graphPage },
  { key: "einstellungen", label: "Einstellungen", icon: "sliders", group: "Bauen", page: settingsPage },
  { key: "training", label: "Training", icon: "play", group: "Trainieren", page: trainPage },
  { key: "analyse", label: "Analyse", icon: "gauge", group: "Prüfen", page: analysisPage },
  { key: "einsatz", label: "Einsatz", icon: "rocket", group: "Nutzen", page: deployPage },
  { key: "modelle", label: "Modelle", icon: "box", group: "Nutzen", page: catalogPage },
];
const LEVEL_HELP = {
  basic: "Nur die wichtigsten Einstellungen – ideal zum Einstieg.",
  advanced: "Mehr Einstellungen für gezieltes Feintuning.",
  expert: "Fast alle Einstellungen, auch tiefe technische.",
  experimental: "Wirklich alles, auch Experimentelles.",
};

const top = document.getElementById("topbar"), nav = document.getElementById("sidenav"), main = document.getElementById("main");
let currentRoute = null, renderSerial = 0;

// ------------------------------------------------------------------------------------------------ Kopfleiste
const nameInput = h("input", { class: "project-name", type: "text", "aria-label": "Projektname", placeholder: "Kein Projekt" });
const levelBox = h("div", { class: "switch3 levels", role: "group", "aria-label": "Detailstufe der Einstellungen" }, LEVELS.map(([key, label]) =>
  h("button", { type: "button", dataset: { level: key }, "aria-pressed": "false", title: LEVEL_HELP[key], text: label, onclick: () => setLevel(key) })));
const searchBox = h("input", { type: "search", class: "top-search", placeholder: "Einstellung suchen (/)", "aria-label": "Einstellung suchen" });
const undoBtn = h("button", { class: "btn icon ghost", type: "button", title: "Rückgängig (Strg+Z)", "aria-label": "Rückgängig", onclick: () => stepHistory(false) }, icon("undo", 18));
const redoBtn = h("button", { class: "btn icon ghost", type: "button", title: "Wiederholen (Strg+Y)", "aria-label": "Wiederholen", onclick: () => stepHistory(true) }, icon("redo", 18));
const saveBtn = h("button", { class: "btn", type: "button", title: "Projekt speichern (Strg+S)", "aria-label": "Speichern", onclick: () => saveProject() }, icon("save", 16), h("span", { class: "btn-label", text: "Speichern" }));
const themeBtn = h("button", { class: "btn icon ghost", type: "button", "aria-label": "Hell/Dunkel umschalten", onclick: () => toggleTheme() });
const jobBadge = h("a", { class: "badge accent", href: "#/training", hidden: true, title: "Ein Training läuft" }, icon("zap", 13), "Training läuft …");

function buildTopbar() {
  clear(top);
  top.append(h("a", { class: "brand", href: "#/start", "aria-label": "KI-Editor – Start" }, h("span", { class: "logo" }, icon("network", 17)), h("span", { class: "brand-text", text: "KI-Editor" })),
    nameInput, jobBadge, h("span", { class: "spacer" }),
    h("div", { class: "search top-search-wrap" }, icon("search", 16), searchBox), levelBox, undoBtn, redoBtn, saveBtn, themeBtn);
  nameInput.addEventListener("change", async () => {
    if (!state.project) return;
    const wert = nameInput.value.trim();
    if (!wert || wert === state.project.name) { nameInput.value = state.project.name; return; }
    const r = await guard(() => api("/api/setzen", { body: { pfad: "name", wert } }));
    if (r) { state.project = r.zustand; notify(); } else nameInput.value = state.project.name;
  });
  nameInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") nameInput.blur();
    if (e.key === "Escape") { nameInput.value = state.project ? state.project.name : ""; nameInput.blur(); }
  });
  searchBox.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" || !searchBox.value.trim()) return;
    location.hash = `#/einstellungen?suche=${encodeURIComponent(searchBox.value.trim())}`;
    searchBox.value = "";
    searchBox.blur();
  });
}

function updateTopbar() {
  const p = state.project;
  if (document.activeElement !== nameInput) nameInput.value = p ? p.name : "";
  nameInput.disabled = !p;
  undoBtn.disabled = !p || !p.kann_rueckgaengig;
  redoBtn.disabled = !p || !p.kann_wiederholen;
  saveBtn.disabled = !p;
  jobBadge.hidden = !(p && p.auftrag);
  for (const b of levelBox.children) b.setAttribute("aria-pressed", String(b.dataset.level === state.level));
}

function setLevel(key) {
  state.level = key;
  remember("level", key);
  updateTopbar();
  if (state.levelListener) state.levelListener();
}

const isDark = () => (document.documentElement.dataset.theme ? document.documentElement.dataset.theme === "dark"
  : window.matchMedia("(prefers-color-scheme: dark)").matches);
function paintThemeIcon() { clear(themeBtn); themeBtn.append(icon(isDark() ? "sun" : "moon", 18)); themeBtn.title = isDark() ? "Helles Design" : "Dunkles Design"; }
function toggleTheme() { setTheme(isDark() ? "light" : "dark"); paintThemeIcon(); }

async function stepHistory(redo) {
  const r = await guard(() => api(redo ? "/api/wiederholen" : "/api/rueckgaengig", { body: {} }));
  if (!r) return;
  state.project = r.zustand;
  notify();
  toast(r.ok ? (redo ? "Wiederholt." : "Rückgängig gemacht.") : (redo ? "Nichts zu wiederholen." : "Nichts rückgängig zu machen."), r.ok ? "ok" : "warn", 1800);
  if (r.ok) renderRoute();
}

async function saveProject() {
  if (!state.project) { toast("Es gibt noch kein Projekt zum Speichern.", "warn"); return; }
  const r = await guard(() => api("/api/projekt/speichern", { body: {} }));
  if (r) { state.project = r; notify(); toast(`Projekt als „${r.gespeichert}“ gespeichert.`, "ok"); }
}

// ------------------------------------------------------------------------------------------------ Navigation
function buildNav() {
  clear(nav);
  let group = null;
  for (const r of ROUTES) {
    if (r.group !== group) { group = r.group; nav.append(h("div", { class: "nav-group", text: group })); }
    nav.append(h("a", { class: "nav-item", href: `#/${r.key}`, dataset: { route: r.key }, "aria-current": "false" }, icon(r.icon, 18), r.label));
  }
  const info = state.info || {};
  nav.append(h("div", { class: "nav-foot" },
    h("span", { class: `badge ${info.offline ? "ok" : "warn"}`, title: `Netzwerksperre: ${info.netzwerksperre || "–"}`, text: info.offline ? "Offline-Modus" : "Online erlaubt" }),
    h("span", { text: `Version ${info.version || ""}` })));
}

async function renderRoute() {
  const key = location.hash.replace(/^#\/?/, "").split("?")[0] || "start";
  const route = ROUTES.find((r) => r.key === key) || ROUTES[0];
  currentRoute = route.key;
  const mine = ++renderSerial;
  state.levelListener = null;
  for (const a of nav.querySelectorAll(".nav-item")) a.setAttribute("aria-current", a.dataset.route === route.key ? "page" : "false");
  const rootEl = h("div", { class: "route-root", dataset: { route: route.key } });
  clear(main);
  main.append(rootEl);
  main.scrollTop = 0;
  document.title = `${route.label} – KI-Editor`;
  try { await route.page(rootEl); }
  catch (e) { if (mine === renderSerial) { clear(rootEl); rootEl.append(errorCard(e)); } }
}

function onKey(e) {
  const mod = e.ctrlKey || e.metaKey, k = (e.key || "").toLowerCase();
  const tag = (e.target && e.target.tagName) || "";
  const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(tag) || (e.target && e.target.isContentEditable);
  if (mod && k === "s") { e.preventDefault(); saveProject(); return; }
  if (mod && !typing && currentRoute !== "netz") {                 // im Netz-Editor hat der Graph seinen eigenen Verlauf
    if (k === "z" && !e.shiftKey) { e.preventDefault(); stepHistory(false); } else if (k === "y" || (k === "z" && e.shiftKey)) { e.preventDefault(); stepHistory(true); }
  }
  if (!mod && !typing && e.key === "/") { e.preventDefault(); searchBox.focus(); }
}

// ------------------------------------------------------------------------------------------------ Start
async function boot() {
  const theme = storedTheme();
  if (theme) setTheme(theme);
  const level = remember("level");
  if (level && LEVELS.some((l) => l[0] === level)) state.level = level;
  buildTopbar();
  paintThemeIcon();
  state.listeners.add(updateTopbar);
  updateTopbar();
  main.append(h("div", { class: "page" }, h("div", { class: "empty", role: "status" }, h("div", { class: "spinner" }),
    h("p", { style: { marginTop: "12px" }, text: "Der Editor wird vorbereitet … (beim ersten Start lädt PyTorch, das dauert einige Sekunden)" }))));
  try {
    state.info = await api("/api/info");
    state.project = state.info.projekt;
  } catch (e) {
    buildNav();
    clear(main);
    main.append(h("div", { class: "page" }, h("div", { class: "card", style: { borderColor: "var(--danger)" } }, h("h2", { text: e.status === 401 || e.status === 403 ? "Kein Zugriff" : "Der Editor ist nicht erreichbar" }),
      h("p", { class: "muted", style: { margin: "8px 0" }, text: e.status === 401 || e.status === 403
        ? "Bitte die vollständige Adresse mit „?token=…“ öffnen – sie steht im Terminal, in dem der Editor gestartet wurde."
        : e.message }))));
    return;
  }
  buildNav();
  updateTopbar();
  document.addEventListener("keydown", onKey);
  window.addEventListener("hashchange", renderRoute);
  await renderRoute();
}
boot();
