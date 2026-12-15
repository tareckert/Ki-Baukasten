# Verbesserungsvorschläge für den Ki-Baukasten

Beim Bau der KI-Schmiede auf dem Ki-Baukasten (v1.8.0) ist aufgefallen, was ein **selbstlernendes System**, das
tausende KIs automatisch zusammenstellt, vom Baukasten noch brauchen könnte. Die Vorschläge sind nach Nutzen für
automatische KI-Entwicklung geordnet. Bei jedem steht, was die Schmiede heute als Notlösung selbst macht. Wird der
Vorschlag im Baukasten umgesetzt, kann diese Notlösung wegfallen.

Legende: 🔴 großer Hebel · 🟠 deutlicher Gewinn · 🟢 klein, aber nützlich

## Umsetzungsstand (Version 1.10)

| Vorschlag | Stand | Wo / wie |
|---|---|---|
| 🔴 **A1** Suchraum aus den `Param`-Metadaten | ✅ umgesetzt | `projekt.search_space(level=…, groups=[…], components=…)`, `workflow/space.py`; Such-Hinweise `Param(search=Choice/Range/IntRange/NO_SEARCH)`, Wirk-Bedingungen `Param(active_if="pfad == 'wert'")` (auch `_.geschwister`, oder Funktion) plus die vorhandene Wirkungsprüfung; Komponentenwechsel mit `components=True` (nur Alternativen, die die mitdurchsuchten Einstellungen auch haben); jeder Wert wird vorab einzeln gegen Querprüfungen und Regelwerk geprüft. `tune()`/TPE/NSGA-II nutzen den Raum automatisch (`workflow.search.auto_space` = basis · standard · erweitert · experte · komponenten); CLI `suchraum` |
| 🔴 **A2** Deklarative Verträglichkeit | ✅ umgesetzt | `core/rules.py`: Regeln mit festen Codes (KB-2xx Zusammenstellung, KB-3xx Techniken), Registry-Angaben `register(..., arity=2, conflicts=[("positional", "alibi")], needs={"daten": (…)})` (statt `requires=`, das schon für Zusatzpakete steht) mit generischen Regeln KB-220–KB-223; `config.check_compat()` als Trockenlauf ohne Bau, `projekt.check(apply=True)`; `train()` bricht vor dem Bauen mit `IncompatibleSettingsError(code, paths, issues)` ab; auch `ConfigError` (KB-001 … KB-010) und die Erstschritt-Diagnose (`CompositionError(code="KB-25x", paths=[…])`) tragen Code und Pfade; CLI `regeln`, `pruefen` |
| 🔴 **A3** Strukturiertes Trainingsergebnis | ✅ umgesetzt | `train()` gibt `TrainResult` zurück (weiterhin die Liste der Protokollzeilen) und legt es in `projekt.last_result` ab: `final`, `best`, `best_step`, `steps`, `seconds`, `params`, `trainable_params`, `macs_per_sample`, `stopped_by` (max_steps · epochs · time_limit · early_stopping · nan · user · callback), `nan_steps_skipped`, `loss_spikes`, `curve` (Start, Ende, Minimum, Steigung), `data_fingerprint`; nach einem Fehler auch `exc.result` |
| 🟠 A4 Isolierte Ausführung mit hartem Limit | ⏳ offen | – |
| 🟠 **A5** Daten aus Tensoren im Speicher | ✅ umgesetzt | `Project.from_tensors(x, y, task=…, preset=…)`, `projekt.use_data(…)`, Datensatz `tensors` (nicht serialisiert, Formen werden gemerkt); `train(train_data=…)` passt die Größen jetzt ebenfalls an |
| 🟠 A6 Numerisches Datenprofil | ⏳ offen | – |
| 🟢 A7 Experiment-Datenbank für Meta-Lernen | ⏳ offen | Bausteine dafür da: `TrainResult.as_dict()` (seit 1.10 mit Anpassungsprotokoll der Regler und Trainingsart), Fehlercodes mit Pfaden |
| 🔴 **B1** Gewichtsvererbung bei Mutationen | ✅ umgesetzt | `projekt.morph_from(eltern)` (`tensor/morph.py`): gleiche Tensoren kopiert, breiter funktionserhaltend (neue Neuronen mit ausgehenden Gewichten 0), schmaler übernimmt die vorderen Neuronen, neue Schichten aus der nächstliegenden Schicht; Evolution erbt automatisch (`workflow.search.inherit_weights`). Noch nicht: Identitäts-Initialisierung neuer Schichten (Net2Deeper), Auswahl nach Wichtigkeit beim Verkleinern |
| 🟠 B2 Mehrstufige Bewertung mit Fortsetzen | ✅ teilweise | 1.10: Regler `stop_hopeless` (`training.autopilot`) beendet aussichtslose Läufe früh (zu wenig Rückgang seit Beginn oder Divergenz, Abbruchgrund `autopilot`); Bewertungsarten mit Konfidenzintervallen (`projekt.assess`). Offen: Fortsetzen je Stufe in ASHA/Hyperband, Extrapolation der Lernkurve |
| 🟢 **B3** Kosten als Messgröße | ✅ umgesetzt | `macs_per_sample` in jedem Ergebnis, als Ziel `macs` für `nsga2` |
| 🔴 **C1** Formel-Bausteine für weitere Registries | ✅ teilweise | `optimizer` (Regel aus `g`, `w`, `m`, `v`, `m_prev`, `v_prev`, `m_hat`, `v_hat`, `step`, `lr` …), `attention_kernel` (`s`, `pos`, `i`, `j`, `n`, `d`, `h` + lernbar je Kopf), `normalization` (`x`, `mean`, `var`, `std`, `rms`, `ms`, `absmax` + lernbar). Offen: Residual, Positionskodierung, Belohnung |
| 🟠 **C2** `per_neuron="auto"` | ✅ umgesetzt | Breite beim Probelauf während des Bauens |
| 🟠 C3 Neue Struktur-Bausteine | ⏳ offen | – |
| 🟢 **C4** Mehr Funktionen in der Formelsprache | ✅ umgesetzt | `softsign`, `tanhshrink`, `heaviside` (Straight-Through), `sinc`, `gauss`, `square`, `cube`, `pwl(x, k1, k2, …)` |
| 🟠 D1 Gelernte Ratgeber als Erweiterung | ⏳ offen | – |
| 🟢 D2 Erfundene Funktionen als Paket | ⏳ offen | Plugin-Infrastruktur vorhanden (`ki_baukasten.plugins`) |
| 🟢 E Kleinigkeiten (quiet, Tags, detect_data) | ⏳ offen | – |

Beispiel: `examples/34_automatische_ki_entwicklung.py`, Tests: `tests/test_round9_automation.py`.

Version 1.10 ergänzt darüber hinaus: **Regler zur Selbstoptimierung** (`training.autopilot`), **Trainingsarten**
(`training.procedure`), **Bewertungsarten** (`evaluation`, `projekt.assess`) und die **Umsetzung** bei Vorhersagen
(`execution`) – siehe README „Neu in Version 1.10“, `examples/35_selbstoptimierung_und_bewertung.py` und
`tests/test_round10_selbstoptimierung.py`. Die Bereichsregeln des automatischen Suchraums sind jetzt Einstellungen
(`workflow.search.space_*`).

---

---

## A. Automatisierbarkeit: Suchraum, Verträglichkeit, Ergebnisse

### 🔴 A1. Suchraum direkt aus den `Param`-Metadaten

**Heute:** Jede `Param` kennt Typ, `min`, `max` und `choices`, aber keinen *sinnvollen Suchbereich* und keine
Bedingung, wann sie überhaupt wirkt. `workflow.search.default_space()` deckt nur 4 Einstellungen ab (Lernrate,
Weight Decay, ein Dropout, Batchgröße). Die Schmiede pflegt deshalb ihre ~45 Gene von Hand (`bauplan.GENE`).

**Vorschlag:**

```python
class AttentionConfig(BaseConfig):
    num_heads = Param(8, min=1, search=Choice(1, 2, 4, 8, 16),              # sinnvolle Werte für Suche
                      active_if="model.block.mixer.name == 'attention'")     # wirkt nur dann
    lr = Param(3e-4, min=0.0, search=Range(1e-5, 1e-1, log=True))

space = project.search_space(level="fortgeschritten", groups=["struktur", "training"])  # → typisierter Suchraum
```

* `search=` als Hinweis je Param (`Choice`, `Range(log=…)`, `IntRange`), Standard aus `choices`/`min`/`max`
* `active_if=` (oder die vorhandene Wirkungsprüfung `inactive_settings` als Funktion) → **bedingte** Suchräume
* `ProjectConfig.search_space()` liefert alle Dimensionen inklusive Komponentenwechsel (Mixer, FFN, Norm …).
  Dann können Schmiede, `tune()`, TPE und NSGA-II alle 1.900 Einstellungen durchsuchen statt einer Handvoll.

### 🔴 A2. Deklarative Verträglichkeit statt Fehler beim Bauen

**Heute:** Viele Unverträglichkeiten zeigen sich erst beim Bau oder im ersten Schritt, zum Beispiel
„Zusammenführung 'gated' braucht genau 2 Eingänge“. Die Schmiede lernt sie mühsam aus Fehlschlägen und
erkennt die Ursache am Text der Fehlermeldung.

**Vorschlag:**

* Registry-Einträge bekommen Bedingungen: `register(..., arity=2, requires={"input": "float"},
  conflicts=[("positional", "alibi")])`
* `config.check_compat()` als **Trockenlauf ohne Bau**: liefert alle Konflikte mit Pfaden
* Fehler mit **Code und Pfaden**: `CompositionError(code="MERGE_ARITY", paths=["model.nodes.7.merge"])`.
  `ConfigError.path` gibt es schon, `CompositionError` sollte ebenfalls strukturierte Pfade tragen. Ein
  Meta-Lerner kann den Fehler dann genau den beteiligten Einstellungen zuordnen.

### 🔴 A3. Strukturiertes Trainingsergebnis

**Heute:** `train()` liefert eine Liste von dicts, `evaluate()` die Endwerte. Parameterzahl, Wandzeit und
Abbruchgrund (Zeitlimit? Early Stopping? NaN?) muss man selbst ermitteln. Die Schmiede zählt Parameter selbst
und erkennt ein Zeitlimit nur daran, dass weniger Schritte als `max_steps` gelaufen sind.

**Vorschlag:** `TrainResult` mit `final`, `best`, `best_step`, `steps`, `seconds`, `params`, `trainable_params`,
`macs_per_sample`, `stopped_by` (`max_steps` · `time_limit` · `early_stopping` · `nan`), `nan_steps_skipped`,
`loss_spikes`, Zusammenfassung der Lernkurve (Start, Ende, Minimum, Steigung) und Datenfingerabdruck.
`train()` könnte es zusätzlich als `project.last_result` ablegen, damit sich nichts an der Schnittstelle ändert.

### 🟠 A4. Isolierte Ausführung mit hartem Limit

**Heute:** `training.max_minutes` wirkt kooperativ. Die Schmiede startet für Parallelität und harte Limits eigene
Prozesse (`pruefstand.Pruefstand`).

**Vorschlag:** `ki_baukasten.run_isolated(config, timeout_s, max_rss_mb, threads=1) -> TrainResult` als Teil des
Baukastens (Spawn-Prozess, Abbruch bei Speicher- oder Zeitüberschreitung, Rückgabe als JSON). Auch die
eingebaute Suche (`tune`, ASHA, PBT) würde davon profitieren.

### 🟠 A5. Daten aus Tensoren im Speicher, mit automatischer Größenanpassung

**Heute:** `p.train(train_data=…)` überspringt `auto_fit_dims` (die Daten-Infos fehlen). Die Schmiede registriert
deshalb einen eigenen Datensatz (`schmiede_aufgabe`) und schreibt für das Meta-Modell `.pt`-Dateien.

**Vorschlag:** ein Datensatz `tensors` (`{"name": "tensors", "inputs": x, "targets": y, "task": "regression"}`,
nicht serialisiert) oder `Project.from_tensors(x, y, task=…, preset=…)`, das die Infos (`input_dim`,
`output_dim`, `vocab_size` …) aus den Formen ableitet.

### 🟠 A6. Numerisches Datenprofil (Meta-Merkmale)

**Heute:** `data_check()` findet Probleme, liefert aber kein Zahlenprofil. Die Schmiede berechnet eigene
Meta-Merkmale (lineare Lösbarkeit, Nachbar-Güte, Klassenbalance, Korrelation, Schiefe …).

**Vorschlag:** `project.data_profile() -> dict[str, float]`. Damit lässt sich Wissen über Projekte hinweg
übertragen, und auch der Ziel-Assistent und `advise()` könnten es nutzen.

### 🟢 A7. Experiment-Datenbank für Meta-Lernen

**Heute:** `ExperimentStore` speichert Läufe mit Status, Konfiguration und Fingerabdruck.

**Vorschlag:** Fehlschläge mit Fehlercode und Pfaden (A2), Datenprofil (A6), `TrainResult` (A3) und Konfiguration
*relativ zur Vorlage* speichern. Dazu `ExperimentStore.as_dataset()` zum direkten Training eines Meta-Modells.
Dann könnten Schmiede, `tune()` und Editor **eine** gemeinsame Wissensbasis nutzen.

---

## B. Schneller und billiger suchen

### 🔴 B1. Gewichtsvererbung bei Mutationen (Netzwerk-Morphismen)

**Heute:** Jede Mutation trainiert von vorn. Der Baukasten hat schon Tensor- und Modul-Chirurgie, `upcycle` und
`distill`.

**Vorschlag:** `Project.morph_from(eltern_projekt)`. Gleich benannte und gleich geformte Tensoren werden übernommen,
breitere Schichten funktionserhaltend erweitert (Net2Wider), neue Schichten als Identität eingefügt (Net2Deeper),
entfernte Neuronen nach Wichtigkeit gewählt (gibt es schon bei `prune_ffn`). Evolution und PBT würden damit um ein
Vielfaches billiger, und die Schmiede könnte Nachkommen vom trainierten Elternteil aus starten.

### 🟠 B2. Mehrstufige Bewertung mit Fortsetzen

**Heute:** ASHA und Hyperband trainieren je Stufe von vorn (steht ehrlich unter „Grenzen“).

**Vorschlag:** Checkpoint je Stufe und `train(keep_trainer=True)` für das Befördern (gibt es schon). Dazu ein
Callback `learning_curve_stop`, der aussichtslose Läufe früh abbricht (Extrapolation der Lernkurve gegen die
bisher Besten).

### 🟢 B3. Kosten als Messgröße

MACs/FLOPs je Beispiel werden bei der Kompression schon gemessen. Gehören sie in jedes Ergebnis (A3), lässt sich
direkt mehrkriteriell suchen: Güte, Größe und Latenz (NSGA-II ist schon eingebaut).

---

## C. Mehr Einstellbarkeit, die eine Schmiede ausnutzen kann

### 🔴 C1. Formel-Bausteine für weitere Registries

**Heute** gibt es `"formel"` für Aktivierung, Verlust, Zeitplan, Metrik, Initialisierung, Tensor-Funktion und
Zusammenführung. Die Schmiede erfindet damit neue Aktivierungen.

**Vorschlag**, damit die Schmiede auch erfinden kann:

| Registry | Formel-Variablen | Was dadurch erfindbar wird |
|---|---|---|
| `optimizer` | `g` (Gradient), `m`, `v` (Momente), `w`, `step`, `lr` | **eigene Update-Regeln** (so wurde z. B. Lion per Suche gefunden) |
| `attention`-Kernel | `s` (Score q·k/√d), `pos` | eigene Score-Funktionen statt softmax/sigmoid/relu |
| `normalization` | `x`, `mean`, `var`, `rms` + lernbare | eigene Normalisierungen (DyT-artig) |
| Residual (`block`) | `x`, `f` (Zweig), lernbar | eigene Restverbindungen, z. B. `x + sigmoid(a) * f` |
| `positional` | `i` (Position), `d` (Dimension) | eigene Positionskodierungen |
| `reward` (RL) | Zustandsgrößen | eigene Belohnungsterme |

### 🟠 C2. `per_neuron="auto"` bei Formel-Aktivierungen

Heute muss `per_neuron` die Schichtbreite genau kennen und schlägt bei verschieden breiten Schichten fehl.
Mit `"auto"` (Breite beim ersten Vorwärtslauf übernehmen) könnten neuronenweise lernbare Aktivierungen in jedem
Bauplan eingesetzt werden.

### 🟠 C3. Neue Struktur-Bausteine

* **Mischung von Operationen** (DARTS-Prinzip): `activation: {"name": "mischung", "args": {"kandidaten": [...]}}`,
  dasselbe für Mixer und FFN, mit gelernten Gewichten. Eine *differenzierbare* Architektursuche in einem Lauf
  würde die Schmiede ideal ergänzen.
* **Dichte Verbindungen** im MLP (`residual="dense"`: jede Schicht sieht alle vorherigen) und **Highway/Gated
  Residual** (`residual="gated"`)
* **Zufallsverdrahtete Netze** als Generator für das freie Netz (`graph`): `{"name": "zufallsnetz", "args":
  {"knoten": 16, "modell": "watts_strogatz", "k": 4, "p": 0.25}}`
* **Schichtweise Breite/Kopfzahl im Transformer** über `layer_overrides` gibt es schon. Ergänzend wären Profile
  (`"profil": "pyramide"`) wie in der Schmiede nützlich.

### 🟢 C4. Mehr Funktionen in der Formelsprache

`softsign`, `tanhshrink`, `heaviside` (mit Straight-Through-Gradient), `sinc`, `gauss`, `square`, `cube`,
stückweise lineare Funktionen mit lernbaren Knickstellen (`pwl(x, k1, k2, …)`). Das erweitert den Raum der
Funktionen, die erfunden werden können, ohne die Sicherheit zu berühren.

---

## D. Wissen zurück in den Baukasten

### 🟠 D1. Gelernte Ratgeber als Erweiterung

Ziel-Assistent (`from_goals`) und `advise()` sind nachvollziehbare Regelwerke. Vorschlag: eine Registry
`advisor`, in die Erweiterungen (Plugins) eigene Empfehlungen einhängen. Die Schmiede könnte ihr Wissen dann
direkt als Erweiterung exportieren („für Tabellen mit stark nichtlinearer Struktur: MLP mit Profil *pyramide*,
gelu, layernorm; meide `batchnorm + residual=identity`“). `from_goals()` würde damit mit jeder Schmiede-Generation
besser.

### 🟢 D2. Erfundene Funktionen als Paket

`FunktionsBibliothek.im_baukasten_registrieren()` registriert bewährte Formeln schon zur Laufzeit. Ein
Export als Erweiterungspaket (Entry Point `ki_baukasten.plugins`) würde sie dauerhaft in GUI, Editor und CLI
verfügbar machen. Die Plugin-Infrastruktur dafür ist schon da.

---

## E. Kleinigkeiten, die beim Bau aufgefallen sind

* 🟢 Ein globaler Schalter `runtime.quiet = True`, der alle Ausgaben **und** Warnungen eines Projekts
  unterdrückt. Im Massenbetrieb laufen tausende Projekte, die Schmiede filtert Warnungen derzeit global.
* 🟢 Registry-Tags für Verträglichkeit mit Aufgaben, z. B. `task:classification`, `input:tokens`,
  `needs:attention`. Damit kann man gültige Kombinationen filtern, ohne sie auszuprobieren.
* 🟢 `detect_data` unterstützt Tabellen, Bild-/Audio-Ordner, JSONL und TXT. Ein Rückgabewert mit
  *Datenart + Datensatz + Infos* (statt Vorlagenname) würde Fremdsystemen die Zuordnung erleichtern.
