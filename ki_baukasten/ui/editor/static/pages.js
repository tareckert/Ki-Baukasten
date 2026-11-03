// Seiten des KI-Editors: Start, Daten, Training, Analyse, Einsatz, Modelle.
import { h, api, icon, tooltip, toast, guard, state, notify, clear, modal, fmtBytes, fmtNum, debounce, go, reloadProject,
  upload, dropzone, tabs, copyText, emptyProject, statCard, errorCard } from "./util.js";
import { lineChart, COLORS } from "./charts.js";
import { fieldRow } from "./settings.js";

const GEBIETE = [["sprache", "Sprache"], ["bild", "Bild"], ["audio", "Audio"], ["zeitreihen", "Zeitreihen"], ["tabellen", "Tabellen"],
  ["generativ", "Erzeugen"], ["graph", "Graphen"], ["rl", "Verstärkendes Lernen"], ["praeferenz", "Präferenzen"],
  ["anomalie", "Anomalien"], ["kombination", "Kombinationen"], ["forschung", "Forschung"]];
const gebietName = (k) => (GEBIETE.find((g) => g[0] === k) || [k, k])[1];
const gebietRang = (k) => { const i = GEBIETE.findIndex((g) => g[0] === k); return i < 0 ? 99 : i; };
const when = (s) => new Date(s * 1000).toLocaleString("de-DE", { dateStyle: "medium", timeStyle: "short" });
const commitPath = (pfad) => async (wert) => {
  const r = await api("/api/setzen", { body: { pfad, wert } });
  state.project = r.zustand;
  notify();
  return r.wert;
};
const pageOf = (root, title, text, right) => {
  clear(root);
  const page = h("div", { class: "page" });
  page.append(h("div", { class: "page-head" }, h("div", {}, h("h1", { text: title }), text ? h("p", { text }) : null), right || null));
  root.append(page);
  return page;
};

// ================================================================================================ Start
export async function startPage(root) {
  const page = pageOf(root, "Was möchten Sie bauen?",
    "Eine Vorlage wählen – danach lässt sich alles bis ins Detail ändern: Daten, Netz (per Drag-and-drop), jede einzelne Einstellung, Training und Einsatz. Alles läuft lokal, ohne Internet.");
  const currentBox = h("div", {});
  const savedBox = h("div", {});
  const galleryBox = h("div", {});
  page.append(currentBox, savedBox, galleryBox);
  const [presets, saved] = await Promise.all([guard(() => api("/api/presets"), []), guard(() => api("/api/projekte"), [])]);

  function adopt(zustand, text) {
    state.project = zustand;
    state.serial = (state.serial || 0) + 1;
    notify();
    renderCurrent();
    if (text) toast(text, "ok");
    document.getElementById("main").scrollTop = 0;
  }
  function confirmReplace(proceed) {
    const p = state.project;
    if (!p || (p.gespeichert_als && !p.kann_rueckgaengig)) return proceed();
    return modal({ title: "Aktuelles Projekt ersetzen?",
      body: h("p", { text: `„${p.name}“ hat Änderungen, die noch nicht gespeichert sind. Sie gehen verloren, wenn Sie jetzt ein anderes Projekt öffnen.` }),
      actions: [{ text: "Abbrechen" },
        { text: "Erst speichern", run: async () => { const r = await guard(() => api("/api/projekt/speichern", { body: {} })); if (r) proceed(); } },
        { text: "Ersetzen", primary: true, run: proceed }] });
  }
  const createFrom = (name) => confirmReplace(async () => {
    const r = await guard(() => api("/api/projekt/neu", { body: { vorlage: name } }));
    if (r) adopt(r, `Projekt aus Vorlage „${name.replace(/_/g, " ")}“ angelegt.`);
  });
  const openSaved = (name) => confirmReplace(async () => {
    const r = await guard(() => api("/api/projekt/laden", { body: { name } }));
    if (r) adopt(r, `Projekt „${name}“ geöffnet.`);
  });

  // ---- aktuelles Projekt + Schritte
  function renderCurrent() {
    clear(currentBox);
    const p = state.project;
    if (!p) return;
    const steps = [["daten", "database", "Daten", "Datei hochladen oder Datensatz wählen"], ["netz", "network", "Netz", "Schichten per Drag-and-drop"],
      ["einstellungen", "sliders", "Einstellungen", "Jede Einstellung mit Erklärung"], ["training", "play", "Training", "Starten und live zuschauen"],
      ["einsatz", "rocket", "Einsatz", "Testen, exportieren, Modellkarte"]];
    currentBox.append(h("section", { class: "card", style: { marginBottom: "22px" }, "aria-label": "Aktuelles Projekt" },
      h("div", { class: "row wrap", style: { justifyContent: "space-between" } },
        h("div", {}, h("div", { class: "faint", style: { fontSize: "12px", textTransform: "uppercase", letterSpacing: ".07em", fontWeight: 650 }, text: "Aktuelles Projekt" }),
          h("h2", { text: p.name, style: { fontSize: "21px", marginTop: "2px" } }),
          p.beschreibung ? h("p", { class: "muted", style: { marginTop: "3px", maxWidth: "70ch" }, text: p.beschreibung }) : null),
        h("div", { class: "row wrap" }, h("span", { class: "badge accent", text: `Modell: ${p.modell}` }), h("span", { class: "badge", text: `Daten: ${p.daten}` }),
          h("span", { class: "badge", text: p.paradigma }), p.parameter ? h("span", { class: "badge", text: `${fmtNum(p.parameter)} Parameter` }) : null,
          h("span", { class: `badge ${p.trainiert ? "ok" : ""}`, text: p.trainiert ? "trainiert" : "noch nicht trainiert" }))),
      (p.probleme || []).length ? h("div", { class: "opt-help", style: { marginTop: "12px", background: "var(--danger-soft)", color: "var(--danger)" } },
        icon("alert", 15), " ", p.probleme.join(" · ")) : null,
      h("div", { class: "steps" }, steps.map((s, i) => h("a", { class: "step", href: `#/${s[0]}` }, h("span", { class: "num", text: String(i + 1) }),
        h("span", { class: "col", style: { gap: "1px" } }, h("b", { text: s[2] }), h("span", { class: "muted", text: s[3] })))))));
  }
  renderCurrent();

  // ---- gespeicherte Projekte
  if (saved.length) {
    savedBox.append(h("h2", { text: "Gespeicherte Projekte", style: { margin: "6px 0 12px" } }),
      h("div", { class: "cards", style: { marginBottom: "26px" } }, [...saved].sort((a, b) => b.geaendert - a.geaendert).map((s) =>
        h("button", { class: "card preset", type: "button", onclick: () => openSaved(s.name) }, h("h3", { text: s.name, style: { textTransform: "none" } }),
          h("p", { text: `Zuletzt geändert: ${when(s.geaendert)}` }),
          h("div", { class: "row" }, s.modell ? h("span", { class: "badge ok", text: "Modell gespeichert" }) : h("span", { class: "badge", text: "nur Einstellungen" }),
            h("span", { class: "badge accent", text: "Öffnen" }))))));
  }

  // ---- Vorlagen
  let domain = "alle", query = "";
  const search = h("input", { type: "search", placeholder: "Vorlagen suchen – z. B. „Text“, „Bild“, „Prognose“ …", "aria-label": "Vorlagen suchen" });
  const chips = h("div", { class: "row wrap", style: { margin: "12px 0 16px" } });
  const grid = h("div", { class: "cards" });
  function renderChips() {
    clear(chips);
    const domains = [...new Set(presets.map((x) => x.gebiet))].sort((a, b) => gebietRang(a) - gebietRang(b));
    for (const key of ["alle", ...domains]) {
      const n = key === "alle" ? presets.length : presets.filter((x) => x.gebiet === key).length;
      chips.append(h("button", { class: "chip", type: "button", "aria-pressed": String(domain === key), onclick: () => { domain = key; renderChips(); renderGrid(); } },
        `${key === "alle" ? "Alle" : gebietName(key)} (${n})`));
    }
  }
  function renderGrid() {
    clear(grid);
    const q = query.toLowerCase();
    const list = presets.filter((x) => (domain === "alle" || x.gebiet === domain) && (!q || `${x.titel} ${x.was} ${x.warum} ${x.wofuer} ${gebietName(x.gebiet)}`.toLowerCase().includes(q)));
    if (!list.length) grid.append(h("div", { class: "empty", style: { gridColumn: "1 / -1" }, text: "Keine passende Vorlage – anderen Suchbegriff versuchen." }));
    for (const x of list) {
      grid.append(h("button", { class: "card preset", type: "button", onclick: () => createFrom(x.name), "data-preset": x.name },
        h("div", { class: "row", style: { justifyContent: "space-between" } }, h("h3", { text: x.titel }), h("span", { class: "badge accent", text: gebietName(x.gebiet) })),
        h("p", { text: x.was }), h("p", { class: "faint", style: { fontSize: "12px" }, text: x.wofuer }),
        x.stufe && x.stufe !== "basic" ? h("div", { class: "row" }, h("span", { class: "badge", text: x.stufe === "advanced" ? "Fortgeschritten" : x.stufe === "expert" ? "Experte" : "Experimentell" })) : null));
    }
  }
  search.addEventListener("input", debounce(() => { query = search.value.trim(); renderGrid(); }, 150));
  galleryBox.append(h("h2", { text: "Vorlagen" }), h("div", { class: "search", style: { marginTop: "10px", maxWidth: "520px" } }, icon("search", 16), search), chips, grid);
  renderChips();
  renderGrid();
}

// ================================================================================================ Daten
const USABLE = /\.(csv|tsv|txt|md)$/i;

export async function dataPage(root) {
  if (!state.project) { clear(root); root.append(emptyProject()); return; }
  const page = pageOf(root, "Daten", "Eigene Dateien einfach hineinziehen – CSV-Tabellen mit Zielspalte, Texte, Bilder, Audio – oder einen eingebauten Datensatz wählen.");
  const grid = h("div", { class: "grid cols-2", style: { alignItems: "start" } });
  const left = h("div", { class: "col" }), right = h("div", { class: "col" });
  const dataCard = h("div", { class: "card" }), upCard = h("div", { class: "card" }), filesCard = h("div", { class: "card" });
  left.append(dataCard, upCard);
  right.append(filesCard);
  grid.append(left, right);
  page.append(grid);

  async function renderData() {
    const d = await guard(() => api("/api/schema", { query: { prefix: "", stufe: "experimental" } }), { eintraege: [] });
    const meta = d.eintraege.find((e) => e.pfad === "data");
    clear(dataCard);
    dataCard.append(h("h3", { text: "Datensatz im Projekt", style: { marginBottom: "4px" } }),
      h("p", { class: "muted", text: "Aktuell: " + (state.project.daten || "–") + ". Unter „Untereinstellungen“ stehen Aufteilung, Skalierung, fehlende Werte und mehr." }));
    if (meta) dataCard.append(fieldRow(meta, { commit: commitPath("data"), reload: async () => { await reloadProject(); await renderData(); },
      openChild: (p) => { location.hash = `#/einstellungen?bereich=${encodeURIComponent(p)}`; } }));
  }

  async function renderFiles() {
    const files = await guard(() => api("/api/dateien", { query: { ordner: "daten" } }), []);
    clear(filesCard);
    filesCard.append(h("h3", { text: `Hochgeladene Dateien (${files.length})`, style: { marginBottom: "8px" } }));
    if (!files.length) { filesCard.append(h("div", { class: "empty", text: "Noch keine Dateien – links hineinziehen." })); return; }
    filesCard.append(h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", { text: "Datei" }), h("th", { text: "Größe" }), h("th", { text: "Geändert" }), h("th", {}))),
      h("tbody", {}, files.map((f) => h("tr", {}, h("td", { class: "mono", text: f.name }), h("td", { text: fmtBytes(f.bytes) }), h("td", { text: when(f.geaendert) }),
        h("td", {}, USABLE.test(f.name) ? h("button", { class: "btn small", onclick: () => openFile(f.name) }, "Verwenden …") : h("span", { class: "faint", text: "über Einstellungen" })))))));
  }

  async function openFile(name) {
    const info = await guard(() => api("/api/datenvorschau", { query: { datei: name, zeilen: 8 } }));
    if (!info) return;
    let close;
    const body = h("div", { class: "col" });
    let targetSel = null, taskSel = null;
    if (info.spalten) {
      body.append(h("p", { class: "muted", text: `${fmtNum(info.anzahl_zeilen)} Zeilen · ${info.spalten.length} Spalten · Trennzeichen „${info.trennzeichen === "\t" ? "Tab" : info.trennzeichen}“` }));
      body.append(h("div", { style: { overflow: "auto", maxHeight: "220px", border: "1px solid var(--border)", borderRadius: "8px" } },
        h("table", { class: "t" }, h("thead", {}, h("tr", {}, info.spalten.map((c, i) => h("th", {}, c, h("div", { class: "badge", style: { marginLeft: "6px" }, text: info.typen[i] }))))),
          h("tbody", {}, info.zeilen.map((r) => h("tr", {}, info.spalten.map((_, i) => h("td", { text: r[i] ?? "" }))))))));
      targetSel = h("select", { "aria-label": "Zielspalte" }, info.spalten.map((c) => h("option", { value: c, text: c })));
      targetSel.value = info.vorschlag_ziel || info.spalten[info.spalten.length - 1];
      taskSel = h("select", { "aria-label": "Aufgabe" }, h("option", { value: "auto", text: "Automatisch erkennen" }), h("option", { value: "classification", text: "Klassifikation (Kategorie vorhersagen)" }),
        h("option", { value: "regression", text: "Regression (Zahl vorhersagen)" }));
      body.append(h("div", { class: "grid cols-2" }, h("label", { class: "col" }, h("b", { text: "Zielspalte – das soll vorhergesagt werden" }), targetSel),
        h("label", { class: "col" }, h("b", { text: "Aufgabe" }), taskSel)));
    } else {
      body.append(h("pre", { class: "log", text: info.text || "(keine Vorschau)" }));
    }
    close = modal({ title: `„${info.datei}“ als Datensatz verwenden`, body, actions: [{ text: "Abbrechen" },
      { text: "Als Datensatz verwenden", primary: true, keep: true, run: async () => {
        const r = await guard(() => api("/api/daten/nutzen", { body: { datei: info.datei, ziel: targetSel && targetSel.value, aufgabe: taskSel && taskSel.value } }));
        if (!r) return;
        close();
        state.project = r.zustand;
        notify();
        toast(`Datensatz „${r.daten}“ aus ${info.datei} eingestellt.`, "ok");
        await renderData();
      } }] });
  }

  const list = h("div", { class: "col", style: { marginTop: "12px", gap: "8px" } });
  async function handleFiles(files) {
    const single = files.length === 1;
    for (const file of files) {
      const fill = h("span", { style: { width: "0%", background: "var(--accent)" } });
      const note = h("span", { class: "muted", text: "…" });
      list.prepend(h("div", { class: "col", style: { gap: "4px" } }, h("div", { class: "row", style: { justifyContent: "space-between" } }, h("span", { class: "mono", text: file.name }), note), h("div", { class: "bar" }, fill)));
      try {
        const res = await upload(file, "daten", (f) => { fill.style.width = `${Math.round(f * 100)}%`; });
        fill.style.width = "100%";
        note.textContent = `${fmtBytes(res.bytes)} ✓`;
        await renderFiles();
        if (single && USABLE.test(res.datei)) openFile(res.datei);
      } catch (e) { note.textContent = e.message; note.style.color = "var(--danger)"; toast(e.message, "err"); }
    }
  }
  upCard.append(h("h3", { text: "Eigene Dateien hinzufügen", style: { marginBottom: "10px" } }),
    dropzone({ title: "Dateien hierher ziehen", hint: "oder klicken · CSV, TSV, TXT, JSON, Bilder, Audio, NumPy", multiple: true,
      accept: ".csv,.tsv,.txt,.md,.json,.jsonl,.png,.jpg,.jpeg,.wav,.npy,.pt", onFiles: handleFiles }), list);
  await renderData();
  await renderFiles();
}

// ================================================================================================ Training
const run = { serial: null, jobId: null, since: 0, series: new Map(), log: [], status: "bereit", shown: null, logY: false, seconds: 0, step: 0, error: null };
const resetRun = () => Object.assign(run, { serial: state.serial || 0, jobId: null, since: 0, series: new Map(), log: [], status: "bereit", shown: null, logY: false, seconds: 0, step: 0, error: null });
let followToken = 0;

function ingest(events) {
  for (const ev of events) {
    if (ev.art === "werte") {
      run.step = Math.max(run.step, ev.schritt || 0);
      for (const [k, v] of Object.entries(ev.werte || {})) {
        if (typeof v !== "number" || !Number.isFinite(v)) continue;
        const key = `${ev.phase}·${k}`;
        if (!run.series.has(key)) run.series.set(key, { metric: k, phase: ev.phase, points: [] });
        run.series.get(key).points.push([ev.schritt, v]);
      }
    } else if (ev.art === "meldung") run.log.push(`[${ev.art_meldung}] ${ev.text}`);
    else if (ev.art === "start") run.log.push(`Start: ${ev.name || ""}`);
    else if (ev.art === "ende") run.log.push(ev.status === "fehler" ? `Fehler: ${ev.fehler}` : `Ende: ${ev.status}`);
  }
  if (run.log.length > 500) run.log.splice(0, run.log.length - 500);
}

export async function trainPage(root) {
  if (!state.project) { clear(root); root.append(emptyProject()); return; }
  if (run.serial !== (state.serial || 0)) resetRun();
  const epochsInput = h("input", { type: "number", min: "1", step: "1", style: { width: "84px" }, "aria-label": "Epochen" });
  const startBtn = h("button", { class: "btn primary", type: "button", onclick: () => start() }, icon("play", 16), "Training starten");
  const stopBtn = h("button", { class: "btn danger", type: "button", onclick: () => stop(), disabled: true }, icon("stop", 16), "Stoppen");
  const page = pageOf(root, "Training", "Starten, live zuschauen, jederzeit stoppen. Die Kurve zeigt jede Messgröße – oben auswählen, was sichtbar sein soll.",
    h("div", { class: "row wrap" }, h("label", { class: "row muted" }, "Epochen", epochsInput), startBtn, stopBtn));
  const statusEl = h("span", { class: "badge" }), timeEl = h("span", { class: "muted" });
  const chipsEl = h("div", { class: "row wrap" }), chartEl = h("div", {}), legendEl = h("div", { class: "legend" });
  const statsEl = h("div", { class: "cards", style: { gridTemplateColumns: "repeat(auto-fill, minmax(150px, 1fr))" } });
  const logEl = h("pre", { class: "log", "aria-live": "off" });
  const nextEl = h("div", {});
  const quick = h("div", { class: "compact" });
  page.append(h("div", { class: "split" },
    h("div", { class: "col" },
      h("section", { class: "card" }, h("div", { class: "row wrap", style: { justifyContent: "space-between", marginBottom: "10px" } }, h("div", { class: "row" }, h("h3", { text: "Verlauf" }), statusEl, timeEl), chipsEl),
        chartEl, legendEl),
      statsEl, nextEl, h("section", { class: "card" }, h("h3", { text: "Protokoll", style: { marginBottom: "8px" } }), logEl)),
    h("aside", { class: "card" }, h("h3", { text: "Schnelleinstellungen", style: { marginBottom: "2px" } }),
      h("p", { class: "muted", style: { marginBottom: "6px" }, text: "Die wichtigsten Trainingswerte. Alle weiteren stehen unter Einstellungen → training." }), quick,
      h("button", { class: "btn small", style: { marginTop: "10px" }, onclick: () => { location.hash = "#/einstellungen?bereich=training"; } }, "Alle Trainingseinstellungen ", icon("chevron", 13)))));

  function paint() {
    const running = run.status === "läuft";
    statusEl.className = `badge ${running ? "accent" : run.status === "fertig" ? "ok" : run.status === "fehler" ? "danger" : run.status === "gestoppt" ? "warn" : ""}`;
    statusEl.textContent = running ? "läuft …" : run.status === "bereit" ? "bereit" : run.status;
    timeEl.textContent = run.jobId ? `${run.seconds.toFixed(1)} s · Schritt ${fmtNum(run.step)}` : "";
    startBtn.disabled = running;
    stopBtn.disabled = !running;
    epochsInput.disabled = running;
    // Messgrößen-Auswahl und Diagramm
    const names = [...new Set([...run.series.values()].map((s) => s.metric))];
    if (!run.shown && names.length) run.shown = new Set(names.includes("loss") ? ["loss"] : names.slice(0, 1));
    clear(chipsEl);
    for (const n of names) chipsEl.append(h("button", { class: "chip", type: "button", "aria-pressed": String(run.shown.has(n)),
      onclick: () => { if (run.shown.has(n)) run.shown.delete(n); else run.shown.add(n); paint(); } }, n));
    if (names.length) chipsEl.append(h("button", { class: "chip", type: "button", "aria-pressed": String(run.logY), title: "Logarithmische Achse", onclick: () => { run.logY = !run.logY; paint(); } }, "log"));
    const keys = [...run.series.keys()];
    const series = keys.filter((k) => run.shown && run.shown.has(run.series.get(k).metric)).map((k) => ({ name: k, points: run.series.get(k).points, color: COLORS[keys.indexOf(k) % COLORS.length] }));
    lineChart(chartEl, series, { logY: run.logY && series.every((s) => s.points.every((p) => p[1] > 0)) });
    clear(legendEl);
    for (const s of series) legendEl.append(h("span", {}, h("i", { style: { background: s.color } }), s.name));
    // letzte Werte
    clear(statsEl);
    for (const k of keys) {
      const s = run.series.get(k);
      if (!run.shown || !run.shown.has(s.metric)) continue;
      statsEl.append(statCard(fmtNum(s.points[s.points.length - 1][1]), k.replace("·", " · ")));
    }
    logEl.textContent = run.log.join("\n") || "Noch nichts – „Training starten“ drücken.";
    logEl.scrollTop = logEl.scrollHeight;
  }

  async function finished(r) {
    await reloadProject();
    const ok = r.status === "fertig";
    toast(ok ? "Training fertig." : r.status === "gestoppt" ? "Training gestoppt." : `Training fehlgeschlagen: ${r.fehler || ""}`, ok ? "ok" : r.status === "gestoppt" ? "warn" : "err");
    clear(nextEl);
    if (ok || r.status === "gestoppt") {
      nextEl.append(h("section", { class: "card", style: { borderColor: "var(--ok)" } }, h("h3", { text: "Weiter geht’s" }),
        h("div", { class: "row wrap", style: { marginTop: "10px" } },
          h("a", { class: "btn", href: "#/analyse" }, icon("gauge", 16), "Analysieren"), h("a", { class: "btn primary", href: "#/einsatz" }, icon("rocket", 16), "Testen & exportieren"))));
    }
  }

  async function follow() {
    const token = ++followToken;
    while (token === followToken && root.isConnected) {
      let r;
      try { r = await api("/api/auftrag", { query: { id: run.jobId, seit: run.since, warten: 6 } }); }
      catch (e) { toast(e.message, "err"); break; }
      if (token !== followToken || !root.isConnected) break;
      run.since = r.naechster;
      ingest(r.ereignisse);
      Object.assign(run, { status: r.status, seconds: r.dauer_s, error: r.fehler });
      paint();
      if (r.status !== "läuft") { await finished(r); break; }
    }
  }

  async function start() {
    const n = Number(epochsInput.value);
    const r = await guard(() => api("/api/training/start", { body: { epochen: Number.isFinite(n) && n >= 1 ? Math.round(n) : null } }));
    if (!r) return;
    resetRun();
    Object.assign(run, { jobId: r.auftrag, status: "läuft" });
    clear(nextEl);
    paint();
    reloadProject();
    follow();
  }
  async function stop() {
    const r = await guard(() => api("/api/training/stopp", { body: { id: run.jobId } }));
    if (r) toast("Stopp angefordert – das Training endet nach dem aktuellen Schritt.", "warn");
  }

  async function renderQuick() {
    const d = await guard(() => api("/api/schema", { query: { prefix: "training", stufe: "basic" } }), { eintraege: [] });
    clear(quick);
    const epochs = d.eintraege.find((e) => e.pfad === "training.epochs");
    if (epochs && !epochsInput.value) epochsInput.value = epochs.wert;
    for (const meta of d.eintraege) {
      if (meta.pfad === "training.epochs" || (meta.kinder && meta.art !== "component")) continue;
      quick.append(fieldRow(meta, { commit: commitPath(meta.pfad), reload: renderQuick }));
    }
    if (!quick.children.length) quick.append(h("div", { class: "muted", text: "Keine Einstellungen auf dieser Stufe." }));
  }

  paint();
  renderQuick();
  if (state.project.auftrag && state.project.auftrag !== run.jobId) {         // Seite neu geladen, Training läuft noch
    resetRun();
    Object.assign(run, { jobId: state.project.auftrag, status: "läuft" });
    paint();
  }
  if (run.status === "läuft" && run.jobId) follow();
}

// ================================================================================================ Analyse
export async function analysisPage(root) {
  if (!state.project) { clear(root); root.append(emptyProject()); return; }
  const page = pageOf(root, "Analyse", "Passt das Projekt auf Ihren Rechner? Gibt es Widersprüche? Was lässt sich verbessern? Alles prüfen, bevor das Training startet.");
  const initial = (location.hash.split("?")[1] || "").match(/tab=(\w+)/)?.[1];
  page.append(tabs([
    { key: "hardware", label: "Hardware", render: renderHardware },
    { key: "speicher", label: "Speicher", render: renderMemory },
    { key: "kompatibilitaet", label: "Kompatibilität", render: renderCompat },
    { key: "ratgeber", label: "Ratgeber", render: renderAdvice },
    { key: "techniken", label: "Techniken", render: renderTechniques },
  ], initial));
}

async function renderHardware(box) {
  const d = await api("/api/hardware");
  const g = d.geraet;
  const mem = g.device === "cuda" ? g.memory_gb : g.ram_gb;
  box.append(h("div", { class: "cards", style: { gridTemplateColumns: "repeat(auto-fill, minmax(200px, 1fr))" } },
    statCard(g.name, "Rechengerät"), statCard(mem ? `${mem.toFixed(1)} GB` : "–", g.device === "cuda" ? "GPU-Speicher" : "Arbeitsspeicher"),
    statCard(`${g.physical_cores || g.cpu_cores} / ${g.cpu_cores}`, "Kerne / Threads"),
    statCard(g.disk_free_gb != null ? `${g.disk_free_gb.toFixed(1)} GB` : "–", "Plattenplatz frei")));
  const flags = h("div", { class: "row wrap", style: { marginTop: "8px" } });
  const cpuBf16 = (g.cpu_flags || []).some((f) => f === "avx512_bf16" || f === "amx_bf16");
  flags.append(h("span", { class: `badge ${g.bf16 || cpuBf16 ? "ok" : ""}`, text: g.bf16 ? "bfloat16 ✓" : cpuBf16 ? "bfloat16 (CPU) ✓" : "kein bfloat16" }));
  if (g.tf32) flags.append(h("span", { class: "badge ok", text: "TF32 ✓" }));
  for (const f of g.cpu_flags || []) flags.append(h("span", { class: "badge", text: f }));
  const info = state.info || {};
  box.append(h("section", { class: "card", style: { marginTop: "14px" } }, h("h3", { text: "Fähigkeiten" }), flags,
    h("div", { class: "row wrap", style: { marginTop: "10px" } }, h("span", { class: `badge ${info.offline ? "ok" : "warn"}`, text: info.offline ? "Offline-Modus aktiv" : "Offline-Modus aus" }),
      h("span", { class: "badge", text: `Netzwerksperre: ${info.netzwerksperre || "–"}` })),
    (g.notes || []).length ? h("ul", { class: "muted", style: { marginTop: "10px" } }, g.notes.map((n) => h("li", { text: n }))) : null));
  box.append(h("section", { class: "card", style: { marginTop: "14px" } }, h("h3", { text: "Bericht", style: { marginBottom: "8px" } }), h("pre", { class: "log", text: d.bericht })));
}

async function renderMemory(box) {
  const m = await api("/api/speicher");
  const ratio = m.budget_bytes ? m.gesamt_bytes / m.budget_bytes : 0;
  box.append(h("div", { class: "cards", style: { gridTemplateColumns: "repeat(auto-fill, minmax(190px, 1fr))" } },
    statCard(fmtNum(m.parameter), "Parameter"), statCard(fmtNum(m.trainierbar), "davon trainierbar"), statCard(fmtBytes(m.gesamt_bytes), "geschätzter Bedarf"),
    statCard(fmtBytes(m.budget_bytes), "verfügbares Budget")));
  box.append(h("section", { class: "card", style: { marginTop: "14px" } },
    h("div", { class: "row", style: { justifyContent: "space-between", marginBottom: "8px" } }, h("h3", { text: "Auslastung" }),
      h("span", { class: `badge ${m.passt ? "ok" : "danger"}`, text: m.passt ? `passt (${Math.round(ratio * 100)} %)` : `passt nicht (${Math.round(ratio * 100)} %)` })),
    h("div", { class: "bar", role: "progressbar", "aria-valuenow": Math.round(ratio * 100), "aria-valuemin": 0, "aria-valuemax": 100 },
      h("span", { style: { width: `${Math.min(100, ratio * 100)}%`, background: ratio > 1 ? "var(--danger)" : ratio > 0.8 ? "var(--warn)" : "var(--ok)" } }))));
  if ((m.empfehlungen || []).length) {
    box.append(h("section", { class: "card", style: { marginTop: "14px" } }, h("h3", { text: "Empfehlungen" }),
      h("ul", { style: { margin: "8px 0 0", paddingLeft: "20px" } }, m.empfehlungen.map((r) => h("li", { text: String(r) })))));
  }
  box.append(h("section", { class: "card", style: { marginTop: "14px" } }, h("h3", { text: "Aufschlüsselung", style: { marginBottom: "8px" } }), h("pre", { class: "log", text: m.text })));
}

const GRAD = { fehler: ["danger", "Fehler"], warnung: ["warn", "Warnung"], hinweis: ["accent", "Hinweis"] };
async function renderCompat(box, reload) {
  const d = await api("/api/kompatibilitaet");
  if (!d.probleme.length) {
    box.append(h("div", { class: "card", style: { borderColor: "var(--ok)" } }, h("div", { class: "row" }, icon("check", 20), h("h3", { text: "Keine Widersprüche gefunden" })),
      h("p", { class: "muted", style: { marginTop: "6px" }, text: "Alle Einstellungen passen zusammen – Modell, Daten, Präzision, Optimierer und Hardware." })));
    return;
  }
  const auto = d.probleme.filter((p) => p.automatisch).length;
  box.append(h("div", { class: "row wrap", style: { marginBottom: "12px", justifyContent: "space-between" } },
    h("p", { class: "muted", text: `${d.probleme.length} Punkt(e) gefunden, davon ${auto} automatisch behebbar.` }),
    auto ? h("button", { class: "btn primary", onclick: async () => {
      const r = await guard(() => api("/api/kompatibilitaet/anwenden", { body: {} }));
      if (r) { await reloadProject(); toast("Automatische Korrekturen angewendet.", "ok"); reload(); }
    } }, icon("wand", 16), "Automatisch beheben") : null));
  box.append(h("div", { class: "col" }, d.probleme.map((p) => h("div", { class: "card flat" },
    h("div", { class: "row wrap", style: { justifyContent: "space-between" } }, h("span", { class: "badge " + (GRAD[p.grad] || ["", ""])[0], text: (GRAD[p.grad] || ["", p.grad])[1] }),
      h("span", { class: "mono faint", text: p.pfad })),
    h("p", { style: { marginTop: "6px" }, text: p.text }), p.abhilfe ? h("p", { class: "muted", style: { marginTop: "4px" }, text: `So beheben: ${p.abhilfe}` }) : null,
    p.automatisch ? h("span", { class: "badge ok", style: { marginTop: "6px" }, text: "automatisch behebbar" }) : null))));
}

const PRIO = { 1: ["danger", "wichtig"], 2: ["warn", "empfohlen"], 3: ["", "optional"] };
async function renderAdvice(box, reload) {
  const list = await api("/api/ratgeber");
  if (!list.length) {
    box.append(h("div", { class: "card", style: { borderColor: "var(--ok)" } }, h("div", { class: "row" }, icon("check", 20), h("h3", { text: "Keine Verbesserungsvorschläge" })),
      h("p", { class: "muted", style: { marginTop: "6px" }, text: "Das Projekt ist für Ihre Hardware und Ihre Daten bereits gut eingestellt." })));
    return;
  }
  const picked = new Set();
  const apply = h("button", { class: "btn primary", disabled: true, onclick: async () => {
    const r = await guard(() => api("/api/ratgeber/anwenden", { body: { schluessel: [...picked] } }));
    if (r) { state.project = r.zustand; notify(); toast(`${r.angewendet.length} Vorschlag/Vorschläge angewendet.`, "ok"); reload(); }
  } }, icon("check", 16), "Ausgewählte anwenden");
  const sync = () => { apply.disabled = picked.size === 0; apply.lastChild.textContent = picked.size ? `Ausgewählte anwenden (${picked.size})` : "Ausgewählte anwenden"; };
  box.append(h("div", { class: "row wrap", style: { marginBottom: "12px", justifyContent: "space-between" } }, h("p", { class: "muted", text: `${list.length} Vorschläge – nach Wichtigkeit sortiert. Häkchen setzen und anwenden; jede Änderung ist mit Rückgängig (oben) umkehrbar.` }), apply));
  box.append(h("div", { class: "col" }, [...list].sort((a, b) => a.prioritaet - b.prioritaet).map((a) => {
    const cb = h("input", { type: "checkbox", id: `adv-${a.schluessel}`, "aria-label": a.titel, onchange: () => { if (cb.checked) picked.add(a.schluessel); else picked.delete(a.schluessel); sync(); } });
    return h("label", { class: "card flat advice", for: `adv-${a.schluessel}` }, cb, h("div", { class: "col", style: { gap: "5px" } },
      h("div", { class: "row wrap" }, h("b", { text: a.titel }), h("span", { class: "badge " + (PRIO[a.prioritaet] || ["", ""])[0], text: (PRIO[a.prioritaet] || ["", "Vorschlag"])[1] }), h("span", { class: "badge", text: a.kategorie })),
      a.text ? h("span", { class: "muted", text: a.text }) : null, a.effekt ? h("span", { text: a.effekt, style: { color: "var(--ok)" } }) : null,
      Object.keys(a.aenderungen || {}).length ? h("code", { class: "mono faint", text: Object.entries(a.aenderungen).map(([k, v]) => `${k} = ${JSON.stringify(v)}`).join("   ") }) : null));
  })));
}

const TSTATE = { an: ["ok", "an"], aus: ["", "aus"], teilweise: ["warn", "teilweise"], nicht_anwendbar: ["", "passt nicht"] };
async function renderTechniques(box) {
  let items = await api("/api/techniken");
  let cat = "alle", st = "alle", q = "";
  const search = h("input", { type: "search", placeholder: "Techniken suchen – z. B. „Dropout“, „Speicher“, „schneller“ …", "aria-label": "Techniken suchen" });
  const chips = h("div", { class: "row wrap", style: { margin: "12px 0" } }), listEl = h("div", { class: "col", style: { gap: "8px" } });
  const cats = () => { const m = new Map(); for (const t of items) m.set(t.kategorie, t.kategorie_titel); return m; };
  function renderChips() {
    clear(chips);
    for (const [key, label] of [["alle", `Alle (${items.length})`], ...[...cats()].map(([k, t]) => [k, `${t} (${items.filter((i) => i.kategorie === k).length})`])]) {
      chips.append(h("button", { class: "chip", type: "button", "aria-pressed": String(cat === key), onclick: () => { cat = key; renderChips(); renderList(); } }, label));
    }
    chips.append(h("span", { class: "spacer" }));
    for (const [key, label] of [["alle", "alle Zustände"], ["an", "nur an"], ["aus", "nur aus"]]) {
      chips.append(h("button", { class: "chip", type: "button", "aria-pressed": String(st === key), onclick: () => { st = key; renderChips(); renderList(); } }, label));
    }
  }
  async function toggle(t, zustand) {
    const r = await guard(() => api("/api/technik", { body: { schluessel: t.schluessel, zustand } }));
    if (!r) return;
    state.project = r.zustand;
    notify();
    toast(`„${t.titel}“ ${zustand === "an" ? "eingeschaltet" : "ausgeschaltet"} (${(r.geaendert || []).length} Einstellung(en) geändert).`, "ok");
    items = await api("/api/techniken");
    renderChips();
    renderList();
  }
  function renderList() {
    clear(listEl);
    const needle = q.toLowerCase();
    const shown = items.filter((t) => (cat === "alle" || t.kategorie === cat) && (st === "alle" || t.zustand === st)
      && (!needle || `${t.titel} ${t.schluessel} ${t.kategorie_titel} ${t.genutzt_von} ${(t.tooltip || {}).was || ""}`.toLowerCase().includes(needle)));
    if (!shown.length) listEl.append(h("div", { class: "empty", text: "Keine Technik passt zu dieser Auswahl." }));
    for (const t of shown) {
      const [cls, label] = TSTATE[t.zustand] || ["", t.zustand];
      const off = t.zustand === "nicht_anwendbar";
      listEl.append(h("div", { class: "card flat tech" }, h("div", { class: "col", style: { gap: "3px", minWidth: 0 } },
        h("div", { class: "row wrap" }, tooltip(h("b", { text: t.titel, tabindex: "0", style: { cursor: "help" } }), t.titel, t.tooltip), h("span", { class: `badge ${cls}`, text: label }),
          h("span", { class: "badge", text: t.kategorie_titel }), t.stufe !== "basic" ? h("span", { class: "badge", text: t.stufe === "advanced" ? "Fortgeschritten" : t.stufe === "expert" ? "Experte" : "Experimentell" }) : null),
        (t.tooltip || {}).was ? h("span", { class: "muted", text: t.tooltip.was }) : null, t.genutzt_von ? h("span", { class: "faint", style: { fontSize: "12px" }, text: `Genutzt von: ${t.genutzt_von}` }) : null),
        h("div", { class: "switch3", role: "group", "aria-label": `Schalter ${t.titel}` },
          h("button", { type: "button", "aria-pressed": String(t.zustand === "aus"), disabled: off, text: "Aus", onclick: () => toggle(t, "aus") }),
          h("button", { type: "button", "aria-pressed": String(t.zustand === "an"), disabled: off, text: "An", onclick: () => toggle(t, "an") }))));
    }
  }
  search.addEventListener("input", debounce(() => { q = search.value.trim(); renderList(); }, 150));
  box.append(h("p", { class: "muted", text: "Fertige Bausteine für Stabilität, Tempo, Speicher, Datenschutz und mehr – jede Technik ändert mehrere Einstellungen auf einmal und lässt sich wieder ausschalten." }),
    h("div", { class: "search", style: { margin: "10px 0", maxWidth: "520px" } }, icon("search", 16), search), chips, listEl);
  renderChips();
  renderList();
}

// ================================================================================================ Einsatz
export async function deployPage(root) {
  if (!state.project) { clear(root); root.append(emptyProject()); return; }
  const page = pageOf(root, "Einsatz", "Das Modell ausprobieren, exportieren und dokumentieren – und prüfen, auf welchen Zielgeräten es läuft.");
  page.append(tabs([
    { key: "testen", label: "Ausprobieren", render: renderPlayground },
    { key: "export", label: "Exportieren", render: renderExport },
    { key: "karte", label: "Modellkarte", render: (box) => textBlock(box, "/api/modellkarte", "Dokumentation des Modells: Zweck, Daten, Training, Grenzen.", "Modellkarte") },
    { key: "ziele", label: "Zielsysteme", render: (box) => textBlock(box, "/api/zielsysteme", "Passt das Modell auf Raspberry Pi, Handy, Laptop, Server …? Mit Empfehlung zur Verkleinerung.", "Zielsysteme") },
  ]));
}

async function textBlock(box, url, text, title) {
  const d = await api(url);
  box.append(h("p", { class: "muted", text }), h("section", { class: "card", style: { marginTop: "10px" } },
    h("div", { class: "row", style: { justifyContent: "space-between", marginBottom: "8px" } }, h("h3", { text: title }), h("button", { class: "btn small", onclick: () => copyText(d.text) }, "Kopieren")),
    h("pre", { class: "log", style: { maxHeight: "520px" }, text: d.text })));
}

function predictionView(r) {
  const out = h("div", { class: "col" });
  const preds = Array.isArray(r.vorhersage) ? r.vorhersage : null;
  if (preds) {
    preds.forEach((p, i) => {
      const probs = r.wahrscheinlichkeiten && r.wahrscheinlichkeiten[i];
      const best = Array.isArray(r.wahrscheinlichkeit) ? r.wahrscheinlichkeit[i] : null;
      out.append(h("div", { class: "card flat" }, h("div", { class: "row wrap", style: { justifyContent: "space-between" } },
        h("div", {}, h("span", { class: "muted", text: `Zeile ${i + 1}: ` }), h("b", { style: { fontSize: "18px" }, text: String(p) })),
        best !== null && best !== undefined ? h("span", { class: "badge ok", text: `${(best * 100).toFixed(1)} % sicher` }) : null),
        Array.isArray(probs) ? h("div", { class: "col", style: { gap: "5px", marginTop: "8px" } }, probs.map((v, j) => h("div", { class: "row" },
          h("span", { class: "muted", style: { width: "70px" }, text: `Klasse ${j}` }), h("div", { class: "bar", style: { flex: 1 } }, h("span", { style: { width: `${v * 100}%`, background: "var(--accent)" } })),
          h("span", { class: "mono", style: { width: "56px", textAlign: "right" }, text: `${(v * 100).toFixed(1)} %` })))) : null));
    });
  }
  const rest = Object.fromEntries(Object.entries(r).filter(([k]) => !["vorhersage", "wahrscheinlichkeit", "wahrscheinlichkeiten"].includes(k)));
  if (!preds || Object.keys(rest).length) out.append(h("pre", { class: "log", text: JSON.stringify(preds ? rest : r, null, 2) }));
  return out;
}

async function renderPlayground(box) {
  const ex = await guard(() => api("/api/beispieleingabe"), { art: "unbekannt", beispiel: null });
  if (!state.project.trainiert) {
    box.append(h("div", { class: "opt-help", style: { marginBottom: "12px", background: "var(--warn-soft)", color: "var(--warn)" } }, icon("alert", 15),
      " Das Modell ist noch nicht trainiert – die Ausgaben sind zufällig. ", h("a", { href: "#/training", text: "Zum Training" })));
  }
  const result = h("div", { style: { marginTop: "14px" } });
  if (ex.art === "text") {
    const prompt = h("textarea", { rows: 3, "aria-label": "Anfang des Textes", spellcheck: "false" });
    prompt.value = ex.beispiel || "";
    const length = h("input", { type: "number", min: "1", max: "2000", value: "80", "aria-label": "Länge" });
    const temp = h("input", { type: "range", min: "0.1", max: "1.5", step: "0.05", value: "0.8", "aria-label": "Temperatur" });
    const tempLabel = h("span", { class: "mono", text: "0.80" });
    temp.addEventListener("input", () => { tempLabel.textContent = Number(temp.value).toFixed(2); });
    const go1 = h("button", { class: "btn primary", onclick: async () => {
      go1.disabled = true;
      const r = await guard(() => api("/api/vorhersage", { body: { prompt: prompt.value, max_new_tokens: Number(length.value) || 60, temperature: Number(temp.value) } }));
      go1.disabled = false;
      if (r) { clear(result); result.append(h("section", { class: "card" }, h("h3", { text: "Ergebnis", style: { marginBottom: "8px" } }), h("p", { style: { whiteSpace: "pre-wrap", fontSize: "15px" }, text: r.text }))); }
    } }, icon("zap", 16), "Text erzeugen");
    box.append(h("div", { class: "card" }, h("label", { class: "col" }, h("b", { text: "Textanfang" }), prompt),
      h("div", { class: "grid cols-2", style: { marginTop: "10px" } }, h("label", { class: "col" }, h("b", { text: "Länge (Zeichen/Token)" }), length),
        h("label", { class: "col" }, h("b", {}, "Temperatur ", tempLabel), temp, h("span", { class: "muted", text: "niedrig = vorsichtig, hoch = kreativ" }))),
      h("div", { style: { marginTop: "12px" } }, go1)), result);
    return;
  }
  const area = h("textarea", { rows: 9, spellcheck: "false", "aria-label": "Eingabe als JSON" });
  area.value = ex.beispiel === null ? "" : JSON.stringify(ex.beispiel, null, 2);
  const go2 = h("button", { class: "btn primary", onclick: async () => {
    let daten;
    try { daten = JSON.parse(area.value); } catch { toast("Das ist kein gültiges JSON – bitte „Beispiel einfügen“ nutzen und die Werte ändern.", "err"); return; }
    go2.disabled = true;
    const r = await guard(() => api("/api/vorhersage", { body: { daten } }));
    go2.disabled = false;
    if (r) { clear(result); result.append(predictionView(r)); }
  } }, icon("zap", 16), "Vorhersagen");
  box.append(h("div", { class: "card" }, h("label", { class: "col" }, h("b", { text: "Eingabe (JSON)" }),
    h("span", { class: "muted", text: ex.art === "zeilen" ? "Eine Liste von Zeilen – Spaltenname: Wert. Die Zielspalte entfällt." : "Eine Liste von Eingaben in der Form, die das Modell erwartet." }), area),
    h("div", { class: "row", style: { marginTop: "12px" } }, go2, ex.beispiel === null ? null : h("button", { class: "btn", onclick: () => { area.value = JSON.stringify(ex.beispiel, null, 2); } }, "Beispiel einfügen"))), result);
}

const FORMATS = [["export", "torch.export – PyTorch 2, für Python-Dienste"], ["torchscript", "TorchScript – ohne Python-Quellcode ladbar"],
  ["onnx", "ONNX – für andere Laufzeiten (benötigt das Paket onnx)"], ["state_dict", "Nur Gewichte (state_dict)"]];
async function renderExport(box) {
  const sel = h("select", { "aria-label": "Format" }, FORMATS.map(([k, t]) => h("option", { value: k, text: t })));
  const result = h("div", { style: { marginTop: "14px" } }), files = h("div", { style: { marginTop: "18px" } });
  async function listFiles() {
    const list = await guard(() => api("/api/dateien", { query: { ordner: "exporte" } }), []);
    clear(files);
    files.append(h("h3", { text: `Bisherige Exporte (${list.length})`, style: { marginBottom: "8px" } }));
    if (!list.length) { files.append(h("div", { class: "empty", text: "Noch nichts exportiert." })); return; }
    files.append(h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", { text: "Datei" }), h("th", { text: "Größe" }), h("th", { text: "Geändert" }))),
      h("tbody", {}, list.map((f) => h("tr", {}, h("td", { class: "mono", text: f.name }), h("td", { text: f.ordner ? "Ordner" : fmtBytes(f.bytes) }), h("td", { text: when(f.geaendert) }))))));
  }
  const btn = h("button", { class: "btn primary", onclick: async () => {
    btn.disabled = true;
    const r = await guard(() => api("/api/export", { body: { format: sel.value } }));
    btn.disabled = false;
    if (!r) return;
    clear(result);
    result.append(h("div", { class: "card", style: { borderColor: "var(--ok)" } }, h("div", { class: "row" }, icon("check", 20), h("h3", { text: "Exportiert" })),
      h("p", { class: "mono", style: { margin: "8px 0", wordBreak: "break-all" }, text: r.pfad }), h("button", { class: "btn small", onclick: () => copyText(r.pfad) }, "Pfad kopieren")));
    listFiles();
  } }, icon("download", 16), "Exportieren");
  box.append(h("div", { class: "card" }, h("p", { class: "muted", text: "Der Export entfernt Trainings-Hüllen, rechnet LoRA ein, faltet BatchNorm und lässt Ungenutztes weg – jeder Schritt ist einzeln unter Einstellungen → deployment.export schaltbar." }),
    h("label", { class: "col", style: { marginTop: "12px" } }, h("b", { text: "Format" }), sel), h("div", { style: { marginTop: "12px" } }, btn)), result, files);
  listFiles();
}

// ================================================================================================ Modelle (Katalog)
const bigNum = (n) => (n >= 1e9 ? `${(n / 1e9).toFixed(2)} Mrd.` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} Mio.` : n ? fmtNum(n) : "?");
export async function catalogPage(root) {
  const page = pageOf(root, "Modelle", "Lokale Modelle (safetensors, GGUF, PyTorch) werden gelesen, ohne sie zu laden: Größe, Architektur, Genauigkeit, Vollständigkeit. Ablage: Ordner „modelle“ im Arbeitsordner.");
  const box = h("div", { style: { marginTop: "16px" } });
  async function render() {
    const list = await guard(() => api("/api/katalog"), []);
    clear(box);
    if (!list.length) { box.append(h("div", { class: "empty", text: "Noch keine Modelle im Ordner „modelle“ – oben Dateien hineinziehen." })); return; }
    box.append(h("div", { class: "card", style: { overflow: "auto", padding: "4px" } }, h("table", { class: "t" },
      h("thead", {}, h("tr", {}, ["Name", "Art", "Parameter", "Genauigkeit", "Architektur", "Kontext", "Größe", "Status"].map((t) => h("th", { text: t })))),
      h("tbody", {}, list.map((m) => {
        const dominant = Object.entries(m.dtypes || {}).sort((a, b) => b[1] - a[1])[0];
        return h("tr", {}, h("td", { class: "mono", text: m.name }), h("td", { text: m.kind }), h("td", { text: bigNum(m.parameters) }),
          h("td", { text: m.quantization || (dominant ? dominant[0] : "–") }), h("td", { text: m.architecture || "–" }), h("td", { text: m.context ? fmtNum(m.context) : "–" }),
          h("td", { text: fmtBytes(m.size_bytes) }), h("td", {}, m.complete ? h("span", { class: "badge ok", text: "vollständig" }) :
            h("span", { class: "badge danger", title: (m.problems || []).join("\n"), text: `unvollständig${(m.problems || []).length ? ` (${m.problems.length})` : ""}` })));
      })))));
  }
  const nameField = h("input", { type: "text", placeholder: "Modellname (Ordner) – leer = aus dem Dateinamen", "aria-label": "Modellname" });
  async function handle(files) {
    const sub = nameField.value.trim();
    for (const file of files) {
      try {
        const r = await upload(file, "modelle", null, sub);
        toast(`„${r.datei}“ (${fmtBytes(r.bytes)}) im Modell „${r.unterordner}“ abgelegt.`, "ok");
      } catch (e) { toast(e.message, "err"); }
    }
    render();
  }
  page.append(h("div", { class: "card flat", style: { marginBottom: "12px" } }, h("label", { class: "col" }, h("b", { text: "Modellname" }), nameField,
    h("span", { class: "muted", text: "Alle zusammengehörigen Dateien (Gewichte, Teile „…-00001-of-00002“, config.json, Tokenizer) gemeinsam hineinziehen – sie bilden ein Modell." }))),
  dropzone({ title: "Modelldateien hierher ziehen", hint: ".safetensors · .gguf · .pt · .pth · .bin · .json · .model · .txt", accept: ".safetensors,.gguf,.pt,.pth,.bin,.json,.model,.txt", onFiles: handle }), box);
  render();
}
export { errorCard, go };
