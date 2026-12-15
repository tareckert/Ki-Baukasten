# KI-Baukasten – Architektur und Eingriffspunkte

Dieses Dokument erklärt, **wie eine KI im Baukasten aufgebaut ist**, wie die Teile zusammenspielen und **wo man
eingreifen kann** – von der ganzen Architektur bis zum einzelnen Gewicht. Am Ende steht eine automatisch erzeugte,
vollständige Aufbau-Darstellung eines Beispielmodells (so sieht die Ausgabe von `Project.architecture()` aus).

---

## 1. Vom Text zur trainierten KI

```mermaid
flowchart LR
  Z["Ziele<br/>goals · from_goals"] -->|empfiehlt Vorlage + Techniken| A
  T["Techniken-Katalog<br/>enable / disable"] -->|setzt Einstellungen| A
  P["Anforderungs-Katalog<br/>perfection_check · apply_perfection"] -->|prüft + schaltet Techniken| T
  DQ["Daten<br/>CSV · Texte · Bilder · Masken · WAV · Anweisungen<br/>data_check · Aufteilung · Testmenge"] --> B
  A["ProjectConfig<br/>(JSON/YAML/Python)"] --> B["Validierung<br/>+ auto_fit_dims"]
  B --> C["Registry 'model'<br/>baut das Modell"]
  C --> D["Modul-Chirurgie<br/>module_rules"]
  D --> E["Tensor-Chirurgie<br/>tensor_rules"]
  E --> F["MemoryManager<br/>Präzision · Quantisierung · LoRA ·<br/>Checkpointing · Streaming/Offload"]
  F --> G["Trainer<br/>Paradigma · Optimierer · Zeitplan ·<br/>Verluste · Callbacks · Logger · Cluster"]
  W["Ablauf (workflow)<br/>Suche · föderiert · Model Soup"] -->|run| G
  G --> M["Bewertung<br/>Metriken · test · baseline · error_analysis"]
  M --> V["Vertrauen<br/>calibrate · Conformal · MC-Dropout · TTA ·<br/>explain · fairness · robustness"]
  V --> R["Zielsystem-Übersicht<br/>recommend_for · reduce_for"]
  R --> K["Kompression<br/>Pruning · Low-Rank · Quantisierung ·<br/>Heilen / Lehrer-Schüler"]
  K --> EX["Export-Vorbereitung (Kopie)<br/>Hüllen weg · EMA · LoRA · BatchNorm falten ·<br/>Ungenutztes entfernen · geprüft"]
  EX --> H["Projekt speichern<br/>projekt.json (kompakt) · modell.pt · vorverarbeitung.json ·<br/>MODELLKARTE.md · umgebung.json"]
  H --> I["Inferenz / Generierung (Cache, Beam Search)<br/>predict_raw · HTTP-Dienst · Export (torch.export, ONNX …)"]
  I --> DR["Betrieb<br/>drift_report · continue_training"]
  X["Fremdes Modell<br/>.pt2 · TorchScript · state_dict · HF"] -->|import_model| D
```

| Schritt | Code | Eingriff über |
|---|---|---|
| Konfiguration | `core/config.py` (`Param`, `BaseConfig`) | `Project.set/set_all/update`, Datei, GUI |
| Komponenten | `core/registry.py`, `core/component.py` | Komponentenname + Argumente, eigene Registrierung |
| Modellbau | `models/*` | `model.*`, `model.block.*`, `model.layer_overrides` |
| Modul-Chirurgie | `tensor/modules.py` | `module_rules` |
| Tensor-Chirurgie | `tensor/surgery.py` | `tensor_rules` |
| Speicher | `memory/*` | `memory.*` |
| Training | `training/*` | `training.*` |
| Analyse | `analysis/*` | `architecture()`, `advise()`, `export()`, Probelauf (`analysis/probe.py`) |
| Kompression | `compress/*` | `compress()`, `compression.steps`, `distill()` |
| Zielsysteme | `analysis/targets.py` | `deployment.*`, `recommend_for()`, `reduce_for()` |
| Import | `models/external.py` | `Project.import_model()`, Modell `extern` |
| Ziele | `analysis/goals.py` | `goals.*`, `Project.from_goals()`, `set_goals()`, `goal_check()` |
| Techniken | `techniques.py` | `Project.enable()/disable()/techniques()` |
| Schalter | `core/switches.py` | `Project.switch()`, `set(pfad, "aus")`, `switches()` |
| Notfall-Ausführung | `analysis/fallback.py`, `memory/streaming.py`, `memory/offload.py`, `memory/execution.py` | `fallback_options()`, `apply_fallback()`, `memory.offload.*`, `memory.oom_strategy` |
| Cluster | `training/distributed.py` | `training.distributed.*`, CLI `verteilt` |
| Logger | `training/logger.py` | `training.logging.*`, `Project.add_logger()` |
| Ablauf | `workflow/*` | `workflow.*`, `Project.run()`, `tune()`, `federated_train()`, `model_soup()` |
| Anforderungen | `requirements.py` | `Project.perfection_check()`, `apply_perfection()`, CLI `perfektion` |
| Daten | `data/files.py`, `data/tokenizers.py`, `data/domains.py`, `training/data_utils.py` | `data.*`, `training.validation_strategy`, `training.test_split` |
| Datenprüfung & Drift | `analysis/datacheck.py`, `analysis/drift.py` | `data_check()`, `apply_data_fixes()`, `drift_report()`, `workflow.check_data` |
| Metriken | `training/metrics.py` | `training.metrics`, `training.auto_metrics`, `evaluate()`, `test()`, `baseline()`, `error_analysis()` |
| Vertrauen | `analysis/inference.py`, `analysis/explain.py`, `analysis/fairness.py`, `analysis/robustness.py` | `inference.*`, `calibrate()`, `predict_with_uncertainty()`, `explain_prediction()`, `feature_importance()`, `fairness_report()`, `training.adversarial`, `robustness_report()` |
| Wenige Labels | `workflow/active.py` | `select_for_labeling()`, `pseudo_label()` |
| Hardware-Automatik | `memory/hardware.py`, `training/optimizers.py` (`_fast`) | `memory.mixed_precision/matmul_precision = 'auto'`, `cudnn_benchmark`/`channels_last`/`training.pin_memory` = None, `hardware_report()` |
| Schlanker Export | `analysis/export.py` | `deployment.export.*`, `export(...)`, `last_export` |
| Ein-Aufruf-Einstieg | `project.py` (`Project.auto`, `detect_data`) | CLI `auto`, GUI „Datei → Automatisch aus Daten…“ |
| Diagnose & Verbessern | `analysis/diagnosis.py` | `diagnose()`, `apply_diagnosis()`, `improve()`, `Project.auto(improve=…)`, CLI `diagnose` |
| Wirkungsprüfung | `analysis/effects.py`, `core/config.py` (`__omit__`) | `inactive_settings()`, Meldung vor `train()` |
| Einsatz | `analysis/modelcard.py`, `data/artifacts.py`, `ui/serve.py` | `model_card()`, `save()/load()`, `predict_raw()`, `serve()`, `deployment.server.*`, `generation.*` |

---

## 2. Ebenen der Anpassung

Ganz oben stehen drei Bedien-Ebenen: **Ziele** (der Assistent wählt Vorlage und Techniken), **Techniken** (benannte
Bündel von Einstellungen mit Status an/aus/teilweise) und **Schalter** je Einstellung (an = empfohlener Wert, aus =
wirkungslos, eigen = eigener Wert). Darunter liegen die Werkzeuge für feinste Eingriffe.

Von grob nach fein – jede Ebene kann **für alle**, **nur bestimmte** oder **genau ein** Element gelten:

| Ebene | Werkzeug | Für alle | Nur bestimmte | Genau eines |
|---|---|---|---|---|
| Einstellung | `set_all(muster, wert, scope, pick)` | `"dropout"` | `scope="nur_auswahl", pick="0,2"` | `scope="nur_einer"` |
| Schicht (vor dem Bau) | `model.block` + `model.layer_overrides` | `model.block.*` | Selektor `"::2"`, `"2-5"` | Selektor `"-1"` |
| Übernahme zwischen Schichten | `@von`, `@nur`, `@ausser` | `{"@von": 0}` | `{"@von": 0, "@nur": [...]}` | `{"@von": 0, "@nur": "mixer.num_heads"}` |
| Gebautes Modul | `module_rules` | `module_type="Dropout"` | `layers="0:4"`, `scope="nur_auswahl"` | `match="exact"` / `scope="nur_einer"` |
| Tensor / Ausschnitt | `tensor_rules` | `target=".*"` | `layers`, `pick`, `alle_ausser` | `match="exact"` + `index="0:8, :"` |

Faustregel: **Was die Architektur bestimmt** (Kopfzahl, Mixer, FFN-Art) gehört in `layer_overrides`, **was am gebauten
Netz passiert** (ersetzen, einfrieren, LoRA, Hooks, Präzision einzelner Module) in `module_rules`, **was einzelne
Gewichte betrifft** (Initialisierung, Pruning, Lernraten, Beschränkungen, Werte kopieren) in `tensor_rules`.

---

## 3. Aufbau eines Transformer-Blocks

```mermaid
flowchart TD
  x["x  [B, T, D]"] --> n1["norm1"]
  n1 --> mix["mixer<br/>attention · ssm · rnn · conv · fourier · none"]
  mix --> d1["Dropout · LayerScale · DropPath"]
  x --> add1(("+"))
  d1 --> add1
  add1 --> n2["norm2"]
  n2 --> ffn["ffn<br/>mlp · glu · moe · kan · none"]
  ffn --> d2["Dropout · LayerScale · DropPath"]
  add1 --> add2(("+"))
  d2 --> add2
  add2 --> y["Ausgabe [B, T, D]"]
```

* `norm_position`: pre (Bild oben), post, sandwich, none; `parallel`: Mixer und FFN gleichzeitig (GPT-J).
* Encoder-Decoder: zusätzlicher Cross-Attention-Zweig zwischen Mixer und FFN.
* Pfade der Module (für Regeln): `blocks.<i>.norm1`, `blocks.<i>.mixer` (bei Attention: `blocks.<i>.mixer.attn.q_proj` …),
  `blocks.<i>.ffn` (`.gate`, `.up`, `.down` bei GLU), `blocks.<i>.norm2`.

### Mixer im Detail

| Mixer | Kern | Cache bei Generierung | Speicher/Tempo-Schalter |
|---|---|---|---|
| attention | Q/K/V-Projektionen → (QK-Norm) → RoPE → Kernel → O-Projektion | Keys/Values (bzw. MLA-Latent) | `num_kv_heads`, `kv_compression_dim`, `window_size`, Kernel-`backend` |
| ssm | in_proj → kausale Faltung → (Δ, B, C) → selektiver Scan → Gate → out_proj | Faltungsfenster + Zustand h | `scan_mode`, `scan_backward`, `scan_chunk_size`, `d_state` |
| rnn | GRU/LSTM/RNN/minGRU | versteckter Zustand | `cell = mingru` (paralleler Scan) |
| conv | Tiefenfaltung über die Zeit | letzte k−1 Eingaben | `kernel_size` |

---

## 4. Speicher: wo er hingeht und welche Weiche hilft

| Posten | Größe (Training) | Weichen |
|---|---|---|
| Gewichte | N · Bytes | `param_dtype`, `quantization` (int8/int4/nf4), `offload.mode = stream` |
| Gradienten | N_trainierbar · Bytes | Einfrieren, `lora`, `offload.mode = stream` |
| Optimierer | 0–2 · N_trainierbar · 4 B | `adamw8bit`, `lion`, `adafactor`, `lora`, `stream` (liegt im RAM) |
| Aktivierungen | ∝ Batch · Länge · Breite · Tiefe | `mixed_precision`, `gradient_checkpointing`, `activation_offload`, `scan_backward = fused` (SSM), Akkumulation |
| KV-Cache (Generierung) | 2 · B · T · H_kv · hd pro Schicht | `num_kv_heads`, `kv_compression_dim`, `cache.dtype`, `cache.max_length` |

Ablauf in `MemoryManager.prepare_model`: Datentyp → Quantisierung → LoRA → Fake-Quantisierung → Checkpointing →
Platzierung (Streaming / Swapping / Gerät) → `channels_last` → `torch.compile`.

### Trainierbares Streaming (RAM)

```mermaid
sequenceDiagram
  participant RAM as CPU-RAM (Gewichte, Gradienten, Adam-Zustände)
  participant GPU as Rechengerät
  RAM->>GPU: Kopie Block i (Forward, ohne Autograd)
  GPU-->>GPU: Ausgabe; nur Block-Eingabe gemerkt
  Note over GPU: … alle Blöcke …
  RAM->>GPU: Kopie Block i (Backward)
  GPU-->>GPU: Neuberechnung (gleicher RNG/autocast) + Gradienten
  GPU->>RAM: Gewichts-Gradienten (summiert in param.grad)
  RAM-->>RAM: Optimierer-Schritt auf der CPU
```

---

## 5. Modelle verkleinern – was dabei passiert

| Verfahren | Wirkt auf | Wie die Form gespeichert wird |
|---|---|---|
| `prune_heads` | `q_proj`/`o_proj` (+ `k/v_proj` bei Gruppen) jeder Attention | Modul-Regel `resize_attention` |
| `prune_ffn` | `up`/`gate`/`down` jedes MLP-/GLU-FFN (auch MoE-Experten) | Modul-Regeln `resize_linear` |
| `drop_layers` | Einträge der Block-Liste | Modul-Regel `drop_items` |
| `prune_mlp` | versteckte Schichten des Modells `mlp` (+ Normen, Projektionen) | `resize_linear`, `resize_norm` |
| `low_rank` | `nn.Linear` → zwei schmale Schichten | Modul-Regel `factorize` |
| `quantize` | `nn.Linear` → `QuantLinear` | Modul-Regel `quantize` |

Beim Laden baut der Baukasten das Original, wendet diese Regeln an (gleiche Formen) und lädt dann die gespeicherten
Gewichte – so bleibt jede Kombination aus Umbau, Kompression und Training reproduzierbar.

## 5b. Bewertung und Vertrauen – wie die Teile zusammenspielen

1. **Sammeln statt mitteln**: Paradigmen melden in der Evaluierung ihre Vorhersagen über `trainer.collect(pred, ziel,
   art)`; ein `Collector` sammelt sie kompakt (Sprachmodelle nur Token-IDs + Verlust je Token, Segmentierung nur die
   Klassenkarte) und berechnet danach alle Metriken über **alle** Beispiele. Skalierte Regressionsziele werden vorher
   zurückgerechnet (`trainer.target_inverse`) – Fehler erscheinen in echten Einheiten.
2. **Aufteilen ohne Leck**: `split_indices` (zufall/stratifiziert/zeitlich) teilt Validierung und Testmenge ab; die
   CSV-Vorverarbeitung und Tokenizer lernen nur auf Trainingszeilen. Die Testmenge bleibt beim Neutrainieren dieselbe.
3. **Nach dem Training**: `calibrate()` stellt `inference.temperature`, `threshold` und `conformal_q` auf der
   Validierung ein; `predict_proba/predict_with_uncertainty` wenden sie an (plus MC-Dropout/TTA). Einstellungen unter
   `inference`, `generation`, `deployment`, `goals`, `workflow` verwerfen ein trainiertes Modell nicht.
4. **Speichern für den Einsatz**: `data/artifacts.py` schreibt Tokenizer, Tabellen-Vorverarbeitung, Klassen und
   Normierung als JSON; `predict_raw` und der HTTP-Dienst verarbeiten Rohdaten damit genau wie im Training.
5. **Perfektions-Check**: `requirements.py` ordnet jeder Anforderung Techniken (Status aus dem Katalog), eigene
   Prüfungen (z. B. „wurde `test()` ausgeführt?“) oder einen Hinweis auf eine Lücke zu.

## 5c. Tempo und schlanker Export – wie es funktioniert

1. **Ein Trainingsschritt ohne versteckte Wartezeiten**: Paradigmen geben Kennzahlen als Tensoren zurück; der
   Trainer sammelt sie auf dem Gerät und wandelt sie erst beim Protokollieren um (`mean_metrics`, eine
   Synchronisation). NaN-Prüfung und Gradient-Clipping laufen gebündelt (`clip_grad_norm_(foreach=True)` liefert die
   Norm, eine Prüfung). Der Optimierer wird fusioniert gebaut, wenn das Gerät es kann (`optimizers._fast`).
2. **Daten**: `make_loader` erkennt Tensor-Daten im Speicher (`DictDataset` und verschachtelte `Subset`s) und baut
   einen `TensorBatchLoader` – Unterklasse von `DataLoader` mit gleichem Sampler, gleicher Länge und gleicher
   Zufallsfolge, aber einem Index-Zugriff je Tensor statt Einzelzugriffen und `collate`.
3. **Export-taugliche Modelle**: Modelle fragen `core.runtime.is_exporting()` ab (MoE rechnet dann dicht, GNN-Pooling
   nutzt eine symbolische Graphanzahl, Scans den reinen PyTorch-Pfad); Längenprüfungen laufen in Python.
4. **`prepare_for_export`** arbeitet auf einer Kopie: Hüllen entfernen → EMA → LoRA → BatchNorm falten → ungenutzte
   Tensoren entfernen (Platzhalter ohne Verwendung im `torch.export`-Graphen, sonst Parameter ohne Gradient) →
   Präzision. Jeder riskante Schritt wird mit dem Original verglichen und bei Abweichung zurückgenommen.

## 5d. Nichts geht stillschweigend verloren – Diagnose und Verbessern

1. **Wirkungsprüfung** (`analysis/effects.py`): eine Regeltabelle *Muster → Schalter* (z. B. `memory.lora.*` braucht
   `memory.lora.enabled`). Gemeldet werden nur Einstellungen, die der Nutzer gegenüber der Vorlage geändert hat.
2. **Aufbau-Signatur**: `build()` merkt sich Modell, Regeln und strukturbestimmende Speicher-Einstellungen; weicht die
   Konfiguration vor `train()` davon ab (direkte Zuweisung statt `set`), wird neu gebaut.
3. **`__omit__`** in einer Konfigurationsklasse entfernt geerbte Einstellungen, die dort nichts bewirken; `update`
   überspringt sie beim Laden alter Dateien mit Warnung, `set` meldet einen Fehler.
4. **Techniken**: `Project.technique` vergleicht den Status aller Techniken vor/nach dem Einschalten und meldet, was
   dadurch ausgeschaltet wurde. Techniken mit eigenem `off` (MC-Dropout/TTA) schalten nur ihren Anteil aus.
5. **Diagnose** (`analysis/diagnosis.py`) liest `history` (Trainings- und Validierungseinträge), die Zähler
   `trainer.skipped_steps`/`loss_spikes` und `last_baseline`/`last_test`; Maßnahmen sind Techniken (nur, wenn
   anwendbar und aus) oder Einstellungen. `improve()` sichert vor jeder Runde Konfiguration, Modell, Trainer und
   Verlauf und stellt sie wieder her, wenn die Validierung nicht besser wird.

## 5e. Offline, Katalog, Ressourcenplan und Kompatibilität

1. **`runtime`** (`core/offline.py`): `Project.__init__` ruft `apply_runtime` – Offline-Schalter (Bibliotheken per
   Umgebungsvariablen auf Offline, Online-Logger gesperrt) und optional eine **Socket-Sperre** (`lan`/`lokal`), die
   jede Verbindung außerhalb des erlaubten Bereichs mit `OfflineError` abbricht. Die ganze Testsuite läuft unter `lan`.
2. **Modellkatalog** (`core/catalog.py`, `core/tensorfile.py`): ein eigener safetensors-Leser (Kopf, ohne Tensoren zu
   laden) und GGUF-Kopf-Parser liefern Größe, Datentypen, Architektur-Felder; Vollständigkeit (Teile `…-of-…`,
   Konfiguration, Tokenizer) und Prüfsumme (`.sha256`/`SHA256SUMS`) werden gegengeprüft.
3. **Ressourcenplan** (`memory/resources.py`): Gewichte (nach Datentyp/Quantisierung) + **gemessener KV-Bedarf je Token**
   (aus der echten Cache-Struktur) + Aktivierungen gegen das **Hardware-Profil** (`memory/hardware.py`: physische Kerne,
   Befehlssätze, cgroup-bewusster RAM, freier Platz) → größte passende Kontextlänge/Batchgröße.
4. **Kompatibilitäts-Engine** (`analysis/compat.py`): eine Regeltabelle *Bedingung → Befund → Korrektur* (z. B.
   bf16 auf Turing-GPU → fp16 mit Loss-Scaling); eindeutige Korrekturen lassen sich automatisch anwenden.
5. **Präzision** (`memory/precision.py`): Rezepte setzen Autocast/Parameter-Datentyp/fp32-Inseln/Hauptgewichte
   zusammen; `engaged_report` zeigt **Soll gegen Ist** (was wirklich greift).

## 5f. Suche, Experimente, Ereignisse, Ablauf-Journal

1. **Suche** (`workflow/search.py`, `search_extra.py`): jede Einstellung wird auf `[0, 1]` abgebildet (`Dim`); ein Verfahren
   bekommt nur `evaluate(einheitspunkt, generation, steps=None, seed=None) → Trial`. Dahinter liegt **ein** Weg für alle
   Verfahren: Journal-Zugriff (Schlüssel = Parameter + Schritte + Seed) → sonst Training einer Projektkopie
   (`training.max_minutes` als Zeitlimit) → Bewertung (`_score_note`: fehlende Metrik wird gemeldet, nie ersetzt).
   Deshalb funktioniert die **Wiederaufnahme** für jedes Verfahren: Seed und Reihenfolge sind deterministisch, also
   holt ein erneuter Start die fertigen Versuche aus dem Journal und rechnet erst ab dem Abbruch.
2. **Finalisten** werden mit `repeats` weiteren Seeds bewertet; `SearchResult.best` wählt nach dem **Mittelwert**.
   Bei Successive Halving/Hyperband zählen nur Versuche mit vollem Budget (`full_steps`).
3. **PBT** behält je Mitglied den Trainer (`train(keep_trainer=True)`); Exploit überträgt Gewichte, Optimierer-Zustand
   **je Parameter** (Gruppen dürfen abweichen) und EMA; neue Optimierer-Einstellungen werden in die laufenden
   `param_groups` geschrieben (sonst wirkten sie erst bei einem neuen Optimierer).
4. **Experiment-Datenbank** (`workflow/experiments.py`): SQLite (`runs`, `metrics`, `artifacts`, `meta.schema_version`
   mit Migrationshaken, WAL, ein Schloss je Verbindung). Das Logger-Ziel `sqlite` bekommt über
   `Trainer.fit → RunLogger.close(status)` den Ausgang (`fertig`/`fehler`/`abgebrochen`).
5. **Ereignisbus** (`core/events.py`): Themen mit Punkten, `*`-Muster, Hörer laufen im Thread des Absenders und können
   das Training nie stören; `runtime.events_file` hängt höchstens einen JSONL-Hörer je Datei an.
6. **Stufen-Journal** (`workflow/journal.py`): `Project.run()` schreibt je fertiger Stufe eine Zeile (Konfigurations-Hash
   ohne Journal-Einstellungen). Suche + Training werden als **eine** Stufe „modell“ mit Zwischenstand (`Project.save`)
   gesichert; bei Wiederaufnahme lädt `_restore_stand` Modell/Verlauf und stellt die Testmenge her (festes Seed).

## 5g. Daten für Sprachmodelle: Tokenizer, Packing, Dokument-Masken, Ströme

1. **Tokenizer** (`data/tokenizers.py`): `_Base` mit `to_dict`/`tokenizer_from_dict`; `ByteBPETokenizer` hat die 256 Bytes
   als Alphabet (GPT-2-Abbildung Byte→Zeichen), Spezial-Tokens werden vor der Zerlegung herausgeschnitten, Chat-Vorlagen
   fügen ihre Spezial-Tokens bei Bedarf an (das Vokabular wächst – das Modell braucht die passende Größe).
2. **Packing** (`data/packing.py`): Best-Fit-Decreasing oder ein Strom; Ergebnis `inputs`, `doc_ids` (je Zeile ab 0,
   Auffüllung −1) und `attention_mask`. `CausalLM.compute` blendet den Verlust dort aus, wo `doc_ids[t+1] ≠ doc_ids[t]`
   (das erste Token eines Dokuments wird nicht aus dem Ende des vorigen vorhergesagt).
3. **Dokument-Masken**: `document_attention(doc_ids)` setzt eine `ContextVar`; `MultiHeadAttention.forward` übernimmt sie
   in `MaskInfo.doc_ids` (nur Selbst-Attention über die ganze Folge, nie mit Cache) – `combined()` fügt
   `doc_i == doc_j` hinzu. So braucht keine Block-/Mixer-Signatur einen neuen Parameter. `shared_masks()` lässt die
   Schichten eines Vorwärtslaufs dieselbe Maske teilen (Schlüssel: Form, Fenster, `id` von Auffüllung/Dokumenten).
4. **Ströme**: `Trainer._loaders` erkennt `IterableDataset`; `_fit` hält den Iterator über Epochen (`_stream_iter`) und
   beendet eine „Epoche“ nach `training.steps_per_epoch` Schritten. `MemmapWindows` liest Fenster aus einer
   per `mmap` eingebundenen Token-Datei (kopierend-beim-Schreiben, Datei bleibt unverändert).
5. **Aufteilung & Kreuzvalidierung**: `make_folds` (zufall/stratifiziert/gruppe/vorwärts-zeitlich) und
   `bundle_from_table` – bei CSV wird die Vorverarbeitung je Fold nur aus dessen Trainingszeilen neu gelernt.

## 5h. Inferenz-Stack

`generate_stream` (Generator) ist die Grundlage von `generate`, der `InferenceEngine` (ein Arbeiter-Thread, begrenzte
Warteschlange, Streaming, Abbruch, Stopp-Folgen, Zeitlimit) und der OpenAI-kompatiblen Schnittstelle (`ui/openai_api.py`,
SSE). Caches lassen sich klonen, auf eine Länge zurückschneiden (nur reine Attention-Caches: `supports_rollback`) und für
Beam Search umsortieren. `PrefixCache` (LRU) hält fertig berechnete Prompt-Teile; **spekulatives Dekodieren**
(`inference/speculative.py`) prüft die Vorschläge eines Entwurfsmodells oder eines Prompt-Lookups mit **Rejection
Sampling** (verteilungstreu; bei Temperatur 0 identisch zum normalen Dekodieren).

## 5i. KI-Editor (Browser)

`ui/editor/service.py` (**ohne HTTP**, direkt testbar): Schema-getriebene Einstellungen (`Param`-Metadaten, Schalterzustand,
Stufe), Graph-Dokument ↔ Modell „graph“ (Prüfung durch schrittweises Bauen, Formen je Knoten), Aufträge als `Job` mit
nummerierter Ereignisliste (Long-Poll mit `seit`/`warten`), Upload mit Typ-/Größenprüfung. `server.py`: `ThreadingHTTPServer`
mit Token-Cookie, Host-/Origin-/`X-Requested-With`-Prüfung und strenger CSP; statische Dateien nur aus `static/`.
`static/*.js` sind ES-Module ohne Bauschritt (DOM-Aufbau mit `h()`, nie `innerHTML` mit Daten): `graph.js` (Fläche, Ports,
Inspektor), `settings.js` (Eingabeelemente je `Param`), `pages.js`, `app.js` (Router per `#/…`).

## 5j. Bis zum einzelnen Neuron, Formeln, Erweiterungen

**Neuronen.** Modul-Regeln mit Datenfluss-Operation hängen einen Forward-Hook an das Modul. Mit `neurons` wird nur
der gewählte Ausschnitt der (ersten) Ausgabe verändert: Die Ausgabe wird kopiert, der Ausschnitt ersetzt, der Rest
bleibt bitgleich – so bleibt Autograd korrekt (`stop_gradient` auf Neuron 0:4 nullt genau deren Gradienten).
`neuron_activation` rechnet bei Aktivierungs-Modulen aus der *Eingabe* neu (ersetzt die Nichtlinearität je Neuron),
bei Schichten mit Gewichten wirkt sie zusätzlich auf die Ausgabe.

**Gewichte.** Tensor-Regeln laufen in vier Phasen: Aufbau (einmal), Gradient (Hook), **vor dem Schritt** (neu) und
nach dem Schritt. Parametergruppen kennen nur ganze Tensoren – `lr_scale`/`weight_decay` mit `index` merken sich
deshalb vor dem Schritt den Ausschnitt und skalieren danach die Änderung des Optimierers
(`neu = alt + Faktor·(neu − alt)`, bzw. ziehen `lr·Wert·alt` ab). Bei float32-Hauptgewichten (reines 16-Bit-Training)
bleiben diese während des ganzen Schritts eingetauscht: Nachbearbeitungen (Masken, Beschränkungen, festgehaltene
Ausschnitte, Lookahead) wirken auf die echten Gewichte; ein Rücksprung bei Verlust-Spitzen verwirft sie.

**Formeln.** `core/formula.py` zerlegt den Text mit `ast` und übersetzt nur erlaubte Knoten in einen Baum aus
Python-Funktionen (kein `eval`). Die Bausteine (`components/formulas.py`, `training/formulas.py`, Tensor-Funktion in
`tensor/surgery.py`) liefern die Variablen: z. B. bereitet der Formel-Verlust bei Klassifikation `logp`, `prob`,
`correct` … aus Logits und Zielen auf (auch `[B, T, V]` und `[B, C, H, W]`, Polsterung wird ignoriert).

**Erweiterungen.** `core/plugins.py` lädt Entry Points der Gruppe `ki_baukasten.plugins` – nur die in
`runtime.plugins` genannten. `ProjectConfig` lädt sie, *bevor* Modell-Einstellungen geprüft werden (sonst würde
`Project.load` an einem Baustein aus der Erweiterung scheitern). `registry_scope()` macht Registrierungen in allen
Registries rückgängig.

**Erstschritt-Diagnose.** `training/step_diagnosis.py`: Scheitert der erste Trainingsschritt mit einer
PyTorch-Ausnahme (Formen, Datentypen, Aufruf), wird sie zur `CompositionError` mit Modell, Paradigma,
Batch-Beschreibung und Hinweisen; die Originalausnahme hängt als Ursache daran.

**Aufteilung der Fassade.** `project.py` enthält nur noch das Anlegen von Projekten; die Methoden stehen nach
Fachbereich in `project_parts/` (Einstellungen, Daten, Bauen, Training, Zielsysteme, Ablauf, Vertrauen, Benutzen,
Analyse, Speichern) und werden als Mixins eingemischt. Ein Test stellt sicher, dass keine Methode doppelt
vorkommt und die Teile `Project` nie direkt beim Namen nennen (`type(self)`).

## 5k. Automatische KI-Entwicklung: Suchraum, Regeln, Ergebnis, Vererbung

Für Systeme, die viele KIs selbst zusammenstellen (Vorschläge: `docs/VERBESSERUNGEN_KI_BAUKASTEN.md`):

* **Suchraum** (`workflow/space.py`): `auto_space()` läuft mit `config.walk()` über alle Einstellungen und leitet je
  `Param` eine Dimension ab – aus `search=` (Such-Hinweis `Choice`/`Range`/`IntRange`, `core/config.py`), sonst aus
  Typ, `min`/`max`, `choices` und dem aktuellen Wert. Ausgelassen werden Ablauf/Infrastruktur (`SKIP_NAMES`),
  Datengrößen, Einstellungen mit unerfüllter Wirk-Bedingung (`Param(active_if=…)`, `condition_holds`) und solche,
  die laut `analysis/effects.RULES` gerade nichts bewirken. Jeder Wert wird auf einer Kopie gesetzt und gegen
  `problems()` + `core/rules` geprüft; was schon allein scheitert, fällt heraus. `run_search` nutzt den Raum, wenn
  `workflow.search.space` leer ist (`auto_space` = basis · standard · erweitert · experte · komponenten).
* **Regelwerk** (`core/rules.py`): `@rule(code, titel, paths=…, why=…, fix=…)` registriert eine Prüfung, die nur die
  Konfiguration liest (`_Ctx`: Modell, Paradigma, Datenart laut `DATA_KINDS`/`data.kind`). Generische Regeln
  werten Angaben an den Registry-Einträgen aus (`register(..., arity=…, conflicts=[(registry, name)], needs=…)`,
  landen in `Component.extra`). `Project.train()` ruft `_preflight()` **vor** `build()` →
  `IncompatibleSettingsError` (erbt von `ConfigError` und `CompositionError`) mit `issues`, `code`, `paths`.
  Fehlercodes der Grundprüfungen stehen in `core/errors.ERROR_CODES`, die der Erstschritt-Diagnose in
  `training/step_diagnosis.DIAGNOSIS_CODES`.
* **Ergebnis** (`training/result.py`): der Trainer hält `stop_reason` fest (gesetzt an den Stopp-Stellen: Zeitlimit,
  Early Stopping, NaN, Editor-Stopp, natürliches Ende); `build_result()` baut daraus `TrainResult` (eine Liste mit
  Feldern) – `Project.train()` gibt es zurück und legt es in `last_result` ab, bei einem Fehler zusätzlich an die
  Ausnahme (`exc.result`). `count_macs` liefert den Rechenaufwand je Beispiel.
* **Daten aus dem Speicher** (`data/tensors.py`): `infer_info()` leitet Datenart, Aufgabe und Größen aus den Formen ab,
  `make_bundle()` trennt Validierung ab; die Tensoren liegen schwach referenziert in `_STORE` (Schlüssel in
  `data.key`), die Konfiguration merkt sich nur Art, Aufgabe und Formen. `build(data_info=…)` passt Größen auch für
  `train(train_data=…)` an.
* **Gewichtsvererbung** (`tensor/morph.py`): `morph_state()` kopiert gleiche Tensoren, passt verschieden große
  blockweise an (neue Eingangsspalten von Linear/Conv = 0 → funktionserhaltend) und füllt neue Schichten aus der
  nächstliegenden gleichen Schicht. `evaluate_params(parent_state=…)` erbt vor dem Training; `_evolution` reicht den
  besseren Elternteil weiter und gibt Zustände nicht mehr lebender Individuen frei.
* **Formel-Bausteine** (`components/formulas.py`, `training/formulas.py`): Kernel `formel` (Score aus `s`, `pos` …),
  Normalisierung `formel` (Statistiken der letzten Achse), Optimierer `formel` (Regel aus `g`, `m`, `v` …, Momente nur,
  wenn die Regel sie nutzt). `per_neuron="auto"` nutzt `UninitializedParameter`; `BuildMixin._materialize_lazy`
  macht vor Optimierer und Chirurgie einen Probelauf mit zwei Beispielen.

## 5l. Selbstoptimierung, Trainingsarten, Bewertungsarten, Umsetzung

* **Regler** (`training/autopilot.py`): Registry `controller`; jeder Regler ist ein `Callback` (Basis `Controller`)
  mit eigener Konfiguration. `build_controllers()` erzeugt sie aus `training.autopilot.controllers` (oder, wenn leer,
  aus der Trainingsart `selbstoptimierend`), der `Trainer` hängt sie hinter die konfigurierten Callbacks. Regler
  ändern nie die Konfiguration, sondern nur den laufenden Zustand: `trainer.live` (`lr_scale`, `max_norm`,
  `clip_mode`, `accumulation_factor` – vom Trainer an den jeweiligen Stellen gelesen), Optimierer-Gruppen und die
  `base_lrs` der Zeitpläne (`apply_lr_factor`, sonst setzte der nächste Zeitplan-Schritt die Lernrate zurück) sowie
  Modulwerte wie Dropout-Raten (am Ende zurückgesetzt). Jede Änderung geht über `trainer.record_adjustment()` ins
  Protokoll `trainer.adjustments` → `TrainResult.adjustments`; `live`, `adjustments` und die `state_dict`s der
  Regler stehen im Checkpoint. Grenzen (`start_step`, `max_adjustments`, `lr_min_scale`/`lr_max_scale`) prüft
  `Controller.allowed()` bzw. `scale_lr()`.
* **Trainingsarten** (`training/procedures.py`): Registry `procedure`; `Project.train()` ruft für `standard` direkt
  `_train_once()` (den bisherigen Einzellauf), sonst `build_procedure(...).run(project, …)`. Trainingsarten setzen
  Einstellungen nur vorübergehend (`temporary_settings`, im `finally` zurückgesetzt), bauen Teilprojekte per
  `_child()` (Kopie der Konfiguration, Trainingsart `standard`, gemeinsame Daten und Testmenge) und erben Gewichte
  mit `morph_from`. `Procedure.nested_ok = False` heißt: innerhalb von Kreuzvalidierung, Model Soup oder Föderation
  wird stattdessen `standard` trainiert. `note()` schreibt in `TrainResult.procedure`.
* **Bewertungsarten** (`analysis/assess.py`, `analysis/stats.py`): `Project.assess()` kopiert `evaluation`, setzt
  Überschreibungen und ruft `run_assessment()`. Punktbewertungen nutzen `trainer.evaluate()` und – für Intervalle –
  den `Collector` der letzten Auswertung (`trainer.last_collector`): Bootstrap zieht mit Zurücklegen aus den
  gesammelten Vorhersagen und rechnet die Kennzahlen neu (`compute_metrics`). Kreuzvalidierungen nutzen
  `cross_validate()`; die Intervalle kommen aus der t-Verteilung (eigene Implementierung über die unvollständige
  Beta-Funktion, ohne SciPy) mit Varianzkorrektur nach Nadeau & Bengio. Berichte rufen die vorhandenen Werkzeuge
  (`baseline`, `fairness_report`, `benchmark` …) auf derselben Datenmenge auf.
* **Umsetzung** (`inference/runtime.py`): `Project.predict()` holt über `ExecutionRuntime.base_model()` das Modell
  (ggf. als Kopie auf `execution.device`) und ruft es über `runtime.call()` auf. Die vorbereitete Form
  (`torch.compile`, `torch.export` mit dynamischer Batchgröße, `torch.jit.trace`, quantisierte Kopie) wird
  zwischengespeichert; der Schlüssel enthält die `_version`-Zähler der Gewichte, nach weiterem Training wird neu
  gebaut. Beim ersten Aufruf vergleicht `call()` gegen die direkte Ausführung (`verify`/`tolerance`), Fehler führen
  je nach `fallback` zu Rückfall mit Hinweis oder Abbruch. `execution`/`evaluation` stehen in `_KEEP_MODEL`:
  Umstellen verwirft das trainierte Modell nicht.
* **Vorab-Prüfungen** KB-310 … KB-314 (`core/rules.py`) beschreiben die bekannten Fallstricke dieser Teile;
  `train()` prüft sie vor jeder Trainingsart.

## 6. Eigene Bausteine integrieren

1. **Komponente registrieren** (Aktivierung, Mixer, FFN, Verlust, Metrik, Belohnung, Modul-Operation …):
   ```python
   from ki_baukasten import register, BaseConfig, Param, T
   class MeinMixerConfig(BaseConfig):
       staerke = Param(1.0, tooltip=T("Was?", "Warum?", "Wofür?"))
   @register("sequence_mixer", "mein_mixer", config=MeinMixerConfig, tooltip=T("…", "…", "…"))
   def _bau(args, d_model):
       return MeinMixer(d_model, args.staerke)        # forward(x, key_padding_mask, positional, positions, causal)
   ```
   Danach überall nutzbar: `{"model.layer_overrides": {"-1": {"mixer": "mein_mixer"}}}`.
2. **Cache-Unterstützung**: `supports_cache = True` setzen und `forward(..., cache=None)` annehmen; im `LayerCache`
   (ein dict) den eigenen Zustand ablegen. `LayerCache.append(key, tensor, dim)` übernimmt Datentyp/int8/Fenster.
3. **Streaming, Checkpointing, LoRA, Quantisierung** funktionieren automatisch für jedes Modul, das in
   `checkpointable_blocks()` gemeldet wird bzw. `nn.Linear` enthält – die Klassen werden ausgetauscht, Parameternamen
   bleiben gleich (Regeln, `state_dict` und Speichern/Laden bleiben gültig).
4. **Analyse**: `Project.architecture("json")` liefert den kompletten Baum (Pfad, Typ, Parameter, Formen, Markierungen)
   zum Einbinden in eigene Werkzeuge.

---

## 7. Beispiel: automatisch erzeugte Aufbau-Darstellung

Erzeugt mit:

```python
p = Project.from_preset("sprachmodell_hybrid")
p.set("model.layer_overrides", {"1::2": {"mixer": "attention"}, "-1": {"mixer.num_kv_heads": 2}})
p.architecture("markdown", max_depth=2)
```

<!-- AUTO-AUFBAU-START -->
### Aufbau: Transformer

* Parameter: **870.144** (870.144 trainierbar)
* Gewichtsspeicher: 3,32 MiB
* Eingabe: `[[1, 65]]` → Ausgabe: `[[1, 65, 45]]`

#### Datenfluss

```mermaid
flowchart TD
  eingabe(["Eingabe [1, 65]"])
  m_embed["embed<br/><i>Embedding</i><br/>5.760 P.<br/>1×65×128"]
  m_embed_norm["embed_norm<br/><i>Identity</i><br/>0 P.<br/>1×65×128"]
  m_embed_drop["embed_drop<br/><i>Dropout</i><br/>0 P.<br/>1×65×128"]
  subgraph m_blocks_g["blocks · ModuleList"]
    m_blocks_0["0<br/><i>TransformerBlock</i><br/>247.680 P.<br/>1×65×128"]
    m_blocks_1["1<br/><i>TransformerBlock</i><br/>196.736 P.<br/>1×65×128"]
    m_blocks_2["2<br/><i>TransformerBlock</i><br/>247.680 P.<br/>1×65×128"]
    m_blocks_3["3<br/><i>TransformerBlock</i><br/>172.160 P.<br/>1×65×128"]
  end
  m_final_norm["final_norm<br/><i>RMSNorm</i><br/>128 P.<br/>1×65×128"]
  m_head_mlp["head_mlp<br/><i>Sequential</i><br/>0 P.<br/>1×65×128"]
  m_lm_head["lm_head<br/><i>Linear</i><br/>5.760 P.<br/>1×65×45"]
  eingabe --> m_embed
  m_embed --> m_embed_norm
  m_embed_norm --> m_embed_drop
  m_embed_drop --> m_blocks_0
  m_blocks_0 --> m_blocks_1
  m_blocks_1 --> m_blocks_2
  m_blocks_2 --> m_blocks_3
  m_blocks_3 --> m_final_norm
  m_final_norm --> m_head_mlp
  m_head_mlp --> m_lm_head
  ausgabe(["Ausgabe [1, 65, 45]"])
  m_lm_head --> ausgabe
```

#### Module

| Pfad | Typ | Parameter | Ausgabe | Details |
|---|---|---:|---|---|
| `embed` | Embedding | 5.760 | 1×65×128 | num_embeddings=45, embedding_dim=128 |
| `embed_norm` | Identity | 0 | 1×65×128 |  |
| `embed_drop` | Dropout | 0 | 1×65×128 | p=0.0 |
| `positional` | RotaryPositional | 0 |  |  |
| `blocks` | ModuleList | 864.256 |  |  |
| `blocks.0` | TransformerBlock | 247.680 | 1×65×128 |  |
| `blocks.1` | TransformerBlock | 196.736 | 1×65×128 |  |
| `blocks.2` | TransformerBlock | 247.680 | 1×65×128 |  |
| `blocks.3` | TransformerBlock | 172.160 | 1×65×128 |  |
| `final_norm` | RMSNorm | 128 | 1×65×128 | eps=1e-06 |
| `head_mlp` | Sequential | 0 | 1×65×128 |  |
| `lm_head` | Linear | 5.760 | 1×65×45 | in_features=128, out_features=45 |

#### Schichten

| # | Modul | Typ | Aufbau | Parameter | Abweichungen von der Basis | Anpassen über |
|---:|---|---|---|---:|---|---|
| 0 | `blocks.0` | TransformerBlock | mixer=SelectiveSSM, ffn=GLUFeedForward, norm1=RMSNorm | 247.680 | – | `model.layer_overrides.0.<einstellung>` |
| 1 | `blocks.1` | TransformerBlock | mixer=AttentionMixer(H=8, KV=8, hd=16), ffn=GLUFeedForward, norm1=RMSNorm | 196.736 | `mixer=attention` | `model.layer_overrides.1.<einstellung>` |
| 2 | `blocks.2` | TransformerBlock | mixer=SelectiveSSM, ffn=GLUFeedForward, norm1=RMSNorm | 247.680 | – | `model.layer_overrides.2.<einstellung>` |
| 3 | `blocks.3` | TransformerBlock | mixer=AttentionMixer(H=8, KV=2, hd=16), ffn=GLUFeedForward, norm1=RMSNorm | 172.160 | `mixer=attention`, `mixer.num_kv_heads=2` | `model.layer_overrides.3.<einstellung>` |

#### Tensoren

| Name | Form | Anzahl | trainierbar |
|---|---|---:|:---:|
| `embed.weight` | (45, 128) | 5.760 | ✓ |
| `blocks.0.mixer.A_log` | (256, 16) | 4.096 | ✓ |
| `blocks.0.mixer.D` | (256,) | 256 | ✓ |
| `blocks.0.mixer.in_proj.weight` | (512, 128) | 65.536 | ✓ |
| `blocks.0.mixer.conv.weight` | (256, 1, 4) | 1.024 | ✓ |
| `blocks.0.mixer.conv.bias` | (256,) | 256 | ✓ |
| `blocks.0.mixer.x_proj.weight` | (40, 256) | 10.240 | ✓ |
| `blocks.0.mixer.dt_proj.weight` | (256, 8) | 2.048 | ✓ |
| `blocks.0.mixer.dt_proj.bias` | (256,) | 256 | ✓ |
| `blocks.0.mixer.out_proj.weight` | (128, 256) | 32.768 | ✓ |
| `blocks.0.ffn.gate.weight` | (341, 128) | 43.648 | ✓ |
| `blocks.0.ffn.up.weight` | (341, 128) | 43.648 | ✓ |
| `blocks.0.ffn.down.weight` | (128, 341) | 43.648 | ✓ |
| `blocks.0.norm1.weight` | (128,) | 128 | ✓ |
| `blocks.0.norm2.weight` | (128,) | 128 | ✓ |
| `blocks.1.mixer.attn.q_proj.weight` | (128, 128) | 16.384 | ✓ |
| `blocks.1.mixer.attn.k_proj.weight` | (128, 128) | 16.384 | ✓ |
| `blocks.1.mixer.attn.v_proj.weight` | (128, 128) | 16.384 | ✓ |
| `blocks.1.mixer.attn.o_proj.weight` | (128, 128) | 16.384 | ✓ |
| `blocks.1.ffn.gate.weight` | (341, 128) | 43.648 | ✓ |
| `blocks.1.ffn.up.weight` | (341, 128) | 43.648 | ✓ |
| `blocks.1.ffn.down.weight` | (128, 341) | 43.648 | ✓ |
| `blocks.1.norm1.weight` | (128,) | 128 | ✓ |
| `blocks.1.norm2.weight` | (128,) | 128 | ✓ |
| `blocks.2.mixer.A_log` | (256, 16) | 4.096 | ✓ |
| `blocks.2.mixer.D` | (256,) | 256 | ✓ |
| `blocks.2.mixer.in_proj.weight` | (512, 128) | 65.536 | ✓ |
| `blocks.2.mixer.conv.weight` | (256, 1, 4) | 1.024 | ✓ |
| `blocks.2.mixer.conv.bias` | (256,) | 256 | ✓ |
| `blocks.2.mixer.x_proj.weight` | (40, 256) | 10.240 | ✓ |
| `blocks.2.mixer.dt_proj.weight` | (256, 8) | 2.048 | ✓ |
| `blocks.2.mixer.dt_proj.bias` | (256,) | 256 | ✓ |
| `blocks.2.mixer.out_proj.weight` | (128, 256) | 32.768 | ✓ |
| `blocks.2.ffn.gate.weight` | (341, 128) | 43.648 | ✓ |
| `blocks.2.ffn.up.weight` | (341, 128) | 43.648 | ✓ |
| `blocks.2.ffn.down.weight` | (128, 341) | 43.648 | ✓ |
| `blocks.2.norm1.weight` | (128,) | 128 | ✓ |
| `blocks.2.norm2.weight` | (128,) | 128 | ✓ |
| `blocks.3.mixer.attn.q_proj.weight` | (128, 128) | 16.384 | ✓ |
| `blocks.3.mixer.attn.k_proj.weight` | (32, 128) | 4.096 | ✓ |
| `blocks.3.mixer.attn.v_proj.weight` | (32, 128) | 4.096 | ✓ |
| `blocks.3.mixer.attn.o_proj.weight` | (128, 128) | 16.384 | ✓ |
| `blocks.3.ffn.gate.weight` | (341, 128) | 43.648 | ✓ |
| `blocks.3.ffn.up.weight` | (341, 128) | 43.648 | ✓ |
| `blocks.3.ffn.down.weight` | (128, 341) | 43.648 | ✓ |
| `blocks.3.norm1.weight` | (128,) | 128 | ✓ |
| `blocks.3.norm2.weight` | (128,) | 128 | ✓ |
| `final_norm.weight` | (128,) | 128 | ✓ |
| `lm_head.weight` | (45, 128) | 5.760 | ✓ |

#### Anpassen

* **Ganze Schichtart / alle Schichten**: Basis-Block `model.block.…` ändern.
* **Bestimmte Schichten**: `model.layer_overrides` mit Selektor (`"0"`, `"-1"`, `"::2"`) – Übernahme von anderen Schichten mit `@von`, `@nur`, `@ausser`.
* **Gebaute Module jeder Art**: `module_rules` mit `target`/`module_type`, `layers` und `scope` (alle / nur_auswahl / nur_einer / alle_ausser).
* **Einzelne Tensoren oder Ausschnitte**: `tensor_rules` (Namen siehe Tabelle oben).
<!-- AUTO-AUFBAU-ENDE -->
