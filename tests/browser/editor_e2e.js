// Ende-zu-Ende-Test des KI-Editors im echten Browser (Chromium über Playwright).
// Aufruf (macht tests/test_round7_editor_browser.py):  EDITOR_URL=http://127.0.0.1:PORT/?token=… EDITOR_FILES=<Ordner> node editor_e2e.js
// Exit-Code 0 = alles ok, 1 = Fehler, 77 = Browser nicht startbar (Test wird übersprungen).
const { chromium } = require('playwright');

const URL = process.env.EDITOR_URL;
const FILES = process.env.EDITOR_FILES;
const SHOTS = process.env.EDITOR_SHOTS || '';
const ALLOWED = [/api\/hochladen\?name=boese\.exe/, /status of 400/];        // der abgelehnte .exe-Upload ist gewollt

const assert = (cond, msg) => { if (!cond) throw new Error('ASSERT: ' + msg); console.log('  ok:', msg); };
const origin = new globalThis.URL(URL).origin;

(async () => {
  let browser;
  try { browser = await chromium.launch({ args: ['--no-sandbox'] }); }
  catch (e) { console.error('Browser nicht startbar:', e.message); process.exit(77); }
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  const page = await ctx.newPage();
  const problems = [];
  const watch = (pg) => {
    pg.on('console', m => { if (['error', 'warning'].includes(m.type()) && !ALLOWED.some(r => r.test(m.text()))) problems.push(`[console.${m.type()}] ${m.text()}`); });
    pg.on('pageerror', e => problems.push(`[pageerror] ${e.message}`));
    pg.on('response', r => { if (r.status() >= 400 && !ALLOWED.some(a => a.test(r.url()))) problems.push(`[http ${r.status()}] ${r.url()}`); });
  };
  watch(page);
  const shot = async (pg, name) => { if (SHOTS) await pg.screenshot({ path: `${SHOTS}/${name}.png` }); };
  const api = (pg, path) => pg.evaluate(async (p) => (await fetch(p, { headers: { 'X-Requested-With': 'ki-editor' } })).json(), path);
  const nav = async (pg, route, sel) => { await pg.click(`a.nav-item[data-route="${route}"]`); await pg.waitForSelector(sel, { timeout: 30000 }); };
  const startProject = async (pg, preset) => {
    await pg.click('a.nav-item[data-route="start"]');
    await pg.waitForSelector(`.preset[data-preset="${preset}"]`, { timeout: 30000 });
    await pg.click(`.preset[data-preset="${preset}"]`);
    await pg.waitForTimeout(300);
    if (await pg.locator('.modal').count()) await pg.click('.modal button:has-text("Ersetzen")');
    await pg.waitForSelector('section[aria-label="Aktuelles Projekt"]');
  };

  await page.goto(URL);
  await page.waitForSelector('.preset', { timeout: 120000 });
  assert((await page.title()).includes('KI-Editor'), 'Editor lädt mit Token (Titel „KI-Editor“)');
  assert(await page.locator('.preset').count() >= 30, 'Vorlagen-Galerie zeigt mindestens 30 Vorlagen');
  await page.fill('input[aria-label="Vorlagen suchen"]', 'text');
  await page.waitForTimeout(400);
  assert(await page.locator('.preset').count() < 30, 'Vorlagen-Suche filtert');
  await page.fill('input[aria-label="Vorlagen suchen"]', '');

  // ---------------------------------------------------------------- Netz-Editor
  console.log('Netz-Editor');
  await startProject(page, 'tabellen_klassifikation');
  await shot(page, '01_projekt');
  await nav(page, 'netz', 'button:has-text("In freies Netz umwandeln")');
  await page.click('button:has-text("In freies Netz umwandeln")');
  await page.waitForSelector('.palette');
  await page.waitForTimeout(500);
  assert(await page.locator('.node').count() === 4, 'freies Netz hat 4 Knoten (Eingang + 3 Schichten)');
  const canvas = page.locator('.canvas');
  const mid = await page.locator('.edge-hit[data-from="dense1"][data-to="act1"]').evaluate((el) => {
    const pt = el.getPointAtLength(el.getTotalLength() / 2), m = el.getScreenCTM();
    return { x: pt.x * m.a + m.e, y: pt.y * m.d + m.f };
  });
  const cb = await canvas.boundingBox();
  await page.locator('.pal-item', { hasText: 'dropout' }).first().dragTo(canvas, { targetPosition: { x: mid.x - cb.x, y: mid.y - cb.y } });
  await page.waitForTimeout(400);
  assert(await page.locator('.node').count() === 5, 'Drag-and-drop aus der Palette fügt einen Knoten hinzu');
  const inspector = page.locator('.inspector');
  const pInput = inspector.locator('input[aria-label="p"]');
  await pInput.waitFor({ timeout: 10000 });
  await pInput.fill('0.3');
  await pInput.dispatchEvent('change');
  await page.waitForTimeout(400);
  const a = await page.locator('.node[data-node="x"] .port.out').boundingBox();
  const b = await page.locator('.node[data-node="out"]').boundingBox();
  await page.mouse.move(a.x + a.width / 2, a.y + a.height / 2);
  await page.mouse.down();
  await page.mouse.move(b.x + b.width / 2, b.y + b.height / 2, { steps: 10 });
  await page.mouse.up();
  await page.waitForTimeout(500);
  await shot(page, '02_netz');
  await page.click('button:has-text("Übernehmen")');
  await page.waitForTimeout(1200);
  const g = await api(page, '/api/graph');
  const dropout = g.knoten.find(n => n.schicht === 'dropout');
  assert(dropout && dropout.eingaenge.join() === 'dense1', 'Schicht wurde mitten in die Verbindung eingefügt');
  assert(g.knoten.find(n => n.name === 'act1').eingaenge.join() === dropout.name, 'die nachfolgende Schicht hängt jetzt am neuen Knoten');
  assert(Math.abs(dropout.einstellungen.p - 0.3) < 1e-9, 'Einstellung im Inspektor (p = 0,3) ist gespeichert');
  assert(g.knoten.find(n => n.name === 'out').eingaenge.includes('x'), 'per Anschluss gezogene Überbrückung ist gespeichert');
  assert((await api(page, '/api/projekt')).probleme.length === 0, 'Projekt ist gültig');
  await page.locator('.edge-hit[data-from="x"][data-to="out"]').evaluate((el) => el.dispatchEvent(new MouseEvent('click', { bubbles: true })));
  await page.keyboard.press('Delete');
  await page.waitForTimeout(300);
  assert(await page.locator('.edge-hit[data-from="x"][data-to="out"]').count() === 0, 'Entf löscht die ausgewählte Verbindung');
  await page.keyboard.press('Control+z');
  await page.waitForTimeout(300);
  assert(await page.locator('.edge-hit[data-from="x"][data-to="out"]').count() === 1, 'Strg+Z stellt sie wieder her');

  // ---------------------------------------------------------------- Daten + Training
  console.log('Daten und Training');
  await startProject(page, 'tabellen_klassifikation');
  await nav(page, 'daten', '.dropzone');
  await page.setInputFiles('.dropzone input[type=file]', `${FILES}/kunden.csv`);
  await page.waitForSelector('.modal', { timeout: 15000 });
  assert(/300 Zeilen/.test(await page.locator('.modal').innerText()), 'CSV-Vorschau zeigt Zeilenzahl');
  assert(await page.locator('.modal select[aria-label="Zielspalte"]').inputValue() === 'gekauft', 'Zielspalte wird vorgeschlagen');
  await shot(page, '03_daten_vorschau');
  await page.click('.modal button:has-text("Als Datensatz verwenden")');
  await page.waitForSelector('.modal', { state: 'detached', timeout: 15000 });
  await page.waitForTimeout(600);
  assert((await api(page, '/api/projekt')).daten === 'csv', 'CSV ist jetzt der Datensatz des Projekts');
  await page.setInputFiles('.dropzone input[type=file]', `${FILES}/boese.exe`);
  await page.waitForTimeout(700);
  assert(await page.locator('.toast.err').count() >= 1, 'unerlaubter Dateityp wird abgelehnt');
  await nav(page, 'training', '.split');
  await page.fill('input[aria-label="Epochen"]', '3');
  await page.click('button:has-text("Training starten")');
  await page.waitForSelector('svg.chart path', { timeout: 90000 });
  assert(true, 'Live-Kurve erscheint während des Trainings');
  await page.waitForSelector('.badge.ok:has-text("fertig")', { timeout: 240000 });
  assert((await page.locator('pre.log').innerText()).length > 20, 'Protokoll wurde mitgeschrieben');
  await page.waitForSelector('a:has-text("Testen & exportieren")', { timeout: 15000 });
  await shot(page, '04_training');

  // ---------------------------------------------------------------- Analyse
  console.log('Analyse');
  await nav(page, 'analyse', '.tabs');
  await page.waitForSelector('.cards .stat');
  await page.click('.tabs button:has-text("Speicher")');
  await page.waitForSelector('.bar[role=progressbar]');
  await page.click('.tabs button:has-text("Kompatibilität")');
  await page.waitForSelector('.card');
  await page.click('.tabs button:has-text("Ratgeber")');
  await page.waitForSelector('label.advice, .card:has-text("Keine Verbesserungsvorschläge")');
  if (await page.locator('label.advice').count()) {
    await page.locator('label.advice input[type=checkbox]').first().check();
    assert(await page.locator('button:has-text("Ausgewählte anwenden (1)")').count() === 1, 'Ratgeber: Auswahl aktiviert „anwenden“');
  }
  await page.click('.tabs button:has-text("Techniken")');
  await page.waitForSelector('.tech');
  const all = await page.locator('.tech').count();
  await page.fill('input[aria-label="Techniken suchen"]', 'Dropout');
  await page.waitForTimeout(400);
  const some = await page.locator('.tech').count();
  assert(some > 0 && some < all, `Techniken-Suche filtert (${all} → ${some})`);
  const first = page.locator('.tech').first();
  const was = await first.locator('.switch3 button[aria-pressed="true"]').first().innerText();
  await first.locator('.switch3 button:not([disabled])', { hasText: was === 'An' ? 'Aus' : 'An' }).first().click();
  await page.waitForTimeout(800);
  assert(await page.locator('.tech').first().locator('.switch3 button[aria-pressed="true"]').first().innerText() !== was, 'Technik lässt sich umschalten');

  // ---------------------------------------------------------------- Einsatz
  console.log('Einsatz');
  await nav(page, 'einsatz', '.tabs');
  await page.waitForSelector('textarea[aria-label="Eingabe als JSON"]');
  await page.click('button:has-text("Vorhersagen")');
  await page.waitForSelector('.card.flat:has-text("Zeile 1")', { timeout: 30000 });
  await shot(page, '05_einsatz');
  await page.click('.tabs button:has-text("Exportieren")');
  await page.selectOption('select[aria-label="Format"]', 'state_dict');
  await page.click('button:has-text("Exportieren") >> nth=-1');
  await page.waitForSelector('.card:has-text("Exportiert")', { timeout: 60000 });
  await page.click('.tabs button:has-text("Modellkarte")');
  await page.waitForSelector('pre.log');
  assert(/Modellkarte/.test(await page.locator('pre.log').innerText()), 'Modellkarte wird angezeigt');

  // ---------------------------------------------------------------- Modelle
  console.log('Modelle');
  await nav(page, 'modelle', '.dropzone');
  await page.setInputFiles('.dropzone input[type=file]', `${FILES}/mini.safetensors`);
  await page.waitForSelector('table.t td:has-text("mini")', { timeout: 15000 });
  assert(await page.locator('table.t .badge.ok:has-text("vollständig")').count() >= 1, 'hochgeladenes Modell steht vollständig im Katalog');

  // ---------------------------------------------------------------- Einstellungen, Verlauf, Projekte
  console.log('Einstellungen und Projekte');
  await startProject(page, 'tabellen_klassifikation');
  await page.fill('input.top-search', 'batch_size');
  await page.press('input.top-search', 'Enter');
  await page.waitForSelector('#f-training_batch_size', { timeout: 15000 });
  const field = page.locator('#f-training_batch_size');
  const num = field.locator('input[type=number]');
  await num.fill('48');
  await num.dispatchEvent('change');
  await page.waitForTimeout(500);
  assert((await api(page, '/api/konfiguration')).training.batch_size === 48, 'Zahlenfeld speichert den Wert');
  await field.locator('b').first().hover();
  await page.waitForSelector('#tip:not([hidden])', { timeout: 3000 });
  assert(/Was ist das/i.test(await page.locator('#tip').innerText()), 'Tooltip erklärt die Einstellung');
  await page.click('button[aria-label="Rückgängig"]');
  await page.waitForTimeout(700);
  assert((await api(page, '/api/konfiguration')).training.batch_size !== 48, 'Rückgängig nimmt die Änderung zurück');
  await page.fill('input.top-search', 'max_steps');
  await page.press('input.top-search', 'Enter');
  await page.waitForSelector('#f-training_max_steps');
  await page.locator('#f-training_max_steps .switch3 button:has-text("An")').click();
  await page.waitForTimeout(600);
  assert((await api(page, '/api/konfiguration')).training.max_steps !== null, 'Schalter „An“ setzt einen Wert');
  await page.locator('#f-training_max_steps .switch3 button:has-text("Aus")').click();
  await page.waitForTimeout(600);
  assert((await api(page, '/api/konfiguration')).training.max_steps === null, 'Schalter „Aus“ schaltet ab');
  await page.click('button[aria-label="Hell/Dunkel umschalten"]');
  assert(await page.evaluate(() => document.documentElement.dataset.theme) === 'dark', 'Dunkles Design');
  await page.waitForTimeout(250);
  await shot(page, '06_dunkel');
  await page.click('button[aria-label="Hell/Dunkel umschalten"]');
  await page.click('.levels button:has-text("Basis")');
  await nav(page, 'einstellungen', '.field');
  const nBasis = await page.locator('.field').count();
  await page.click('.levels button:has-text("Alles")');
  await page.waitForTimeout(900);
  assert(await page.locator('.field').count() > nBasis, 'Stufe „Alles“ zeigt mehr Einstellungen als „Basis“');
  await page.fill('input.project-name', 'e2e_projekt');
  await page.press('input.project-name', 'Enter');
  await page.waitForTimeout(500);
  await page.click('button[aria-label="Speichern"]');
  await page.waitForSelector('.toast.ok:has-text("e2e_projekt")', { timeout: 15000 });
  await page.click('a.nav-item[data-route="start"]');
  await page.waitForSelector('.card.preset:has-text("e2e_projekt")');
  await page.click('.card.preset:has-text("e2e_projekt")');
  await page.waitForTimeout(300);
  if (await page.locator('.modal').count()) await page.click('.modal button:has-text("Ersetzen")');
  await page.waitForSelector('.toast.ok:has-text("geöffnet")', { timeout: 15000 });
  assert(await page.locator('input.project-name').inputValue() === 'e2e_projekt', 'gespeichertes Projekt lässt sich wieder öffnen');

  // ---------------------------------------------------------------- Handy
  console.log('Handy');
  const phone = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true });
  const p2 = await phone.newPage();
  watch(p2);
  await p2.goto(URL);
  await p2.waitForSelector('.preset', { timeout: 30000 });
  const fits = (pg) => pg.evaluate(() => { const m = document.getElementById('main').getBoundingClientRect(), t = document.getElementById('topbar'); return Math.max(Math.round(m.right - window.innerWidth), t.scrollWidth - t.clientWidth, document.documentElement.scrollWidth - window.innerWidth); });
  for (const route of ['start', 'einstellungen', 'netz', 'training', 'analyse']) {
    await p2.click(`a.nav-item[data-route="${route}"]`);
    await p2.waitForTimeout(700);
    assert(await fits(p2) <= 1, `Handy: Seite „${route}“ passt in die Breite`);
  }
  await shot(p2, '07_handy');

  assert(problems.length === 0, 'keine Konsolen-, Skript- oder HTTP-Fehler: ' + JSON.stringify(problems));
  await browser.close();
  console.log('ALLES OK');
})().catch(e => { console.error('FEHLER', e.message); process.exit(1); });
