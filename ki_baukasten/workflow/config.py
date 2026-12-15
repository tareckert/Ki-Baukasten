"""
ki_baukasten.workflow.config
============================

Der **Ablauf** eines Projekts: was ``Project.run()`` nacheinander ausführt – jede Stufe an- und abschaltbar.

::

    Suche (Zufall · Gitter · Evolution · Partikelschwarm · PBT · TPE · CMA-ES · ASHA/Hyperband · NSGA-II · Inseln · MAP-Elites)
      → Training  (normal · föderiert · Model Soup aus mehreren Läufen)
      → Kreuzvalidierung (optional)
      → Kompression (optional) → Export (optional)
"""

from __future__ import annotations

from ..core import BaseConfig, Level, NestedParam, Param, T


class SearchConfig(BaseConfig):
    __title__ = "Automatische Suche (AutoML)"
    __tooltip__ = T(
        "Hyperparameter (und Architektur-Werte) automatisch suchen.",
        "Findet gute Einstellungen ohne Handarbeit – mit Zufall, Gitter, Evolution, Partikelschwarm oder "
        "Population Based Training.",
        "Neue Aufgaben, Feinabstimmung vor dem großen Lauf.",
    )
    method = Param("none", choices={
        "none": "keine Suche",
        "random": "Zufallssuche (starke, einfache Basis)",
        "grid": "Gittersuche (alle Kombinationen, wenige Werte)",
        "evolution": "genetischer Algorithmus (Selektion, Kreuzung, Mutation)",
        "pso": "Partikelschwarm-Optimierung (Schwarmintelligenz)",
        "pbt": "Population Based Training (DeepMind): Population trainiert parallel, schlechte kopieren gute",
        "tpe": "TPE (Bayes-artig): lernt, wo gute und schlechte Einstellungen liegen, und probiert dort, wo Gutes wahrscheinlich ist",
        "cmaes": "CMA-ES: passt eine Normalverteilung an die besten Punkte an (stark bei Zahlen-Räumen)",
        "asha": "Successive Halving / ASHA: viele Kandidaten kurz anspielen, nur die besten bekommen mehr Schritte",
        "hyperband": "Hyperband: mehrere Successive-Halving-Läufe unterschiedlicher Aggressivität",
        "nsga2": "NSGA-II (mehrere Ziele, z. B. Verlust und Größe): Ergebnis ist eine Pareto-Front",
        "island": "Inselmodell: getrennte Populationen tauschen ihre Besten aus (mehr Vielfalt)",
        "map_elites": "MAP-Elites: Raster über zwei Einstellungen, jede Zelle behält ihren besten Versuch",
    }, tooltip=T(
        "Suchverfahren.", "Zufall ist überraschend stark; TPE und CMA-ES nutzen frühere Versuche gezielt; asha/hyperband "
        "sparen Rechenzeit durch frühes Aussortieren; PBT passt Hyperparameter während des Trainings an; nsga2 "
        "optimiert mehrere Ziele zugleich.",
        "Kleines Budget: random oder asha. Mittleres: tpe/evolution. Lange Läufe: pbt. Verlust gegen Größe: nsga2."))
    space = Param({}, tooltip=T(
        "Suchraum: {pfad: [werte]} oder {pfad: {'min':…, 'max':…, 'log': true, 'type': 'int'}} (leer = automatisch).",
        "Bestimmt, was variiert wird – jede Einstellung des Projekts ist möglich.",
        "z. B. {'training.optimizer.lr': {'min': 1e-4, 'max': 1e-2, 'log': true}, 'model.dropout': [0, 0.1]}."))
    auto_space = Param("standard", choices={
        "basis": "nur Lernrate, Weight Decay, Dropout, Batchgröße (frühere Voreinstellung)",
        "standard": "automatisch aus den Beschreibungen aller Modell- und Trainingseinstellungen der Basis-Stufe",
        "erweitert": "wie standard, zusätzlich Einstellungen der Stufe 'fortgeschritten'",
        "experte": "alles bis zur Experten-Stufe",
        "komponenten": "wie erweitert, zusätzlich Komponenten tauschen (Aktivierung, Normalisierung, Optimierer …)",
    }, tooltip=T(
        "Woraus der Suchraum entsteht, wenn 'space' leer ist.",
        "Jede Einstellung beschreibt Typ, Bereich und Auswahl selbst – daraus wird der Raum abgeleitet "
        "(siehe projekt.search_space()); ungültige Werte fallen vorab heraus.",
        "standard; für Architektur-Suchen erweitert oder komponenten."), on="erweitert")
    space_include = Param([], item_type=str, group="Suchraum", level=Level.ADVANCED,
                          active_if="_.space == {} and _.auto_space != 'basis'", tooltip=T(
        "Automatischer Suchraum: nur diese Bereiche durchsuchen – Pfad-Präfixe oder Muster (leer = model, training).",
        "Gezielt suchen, z. B. nur die Architektur oder nur den Optimierer.",
        "[] · ['model'] · ['training.optimizer', '**.dropout']."))
    space_exclude = Param([], item_type=str, group="Suchraum", level=Level.ADVANCED,
                          active_if="_.space == {} and _.auto_space != 'basis'", tooltip=T(
        "Automatischer Suchraum: diese Bereiche zusätzlich auslassen (Pfad-Präfixe oder Muster).",
        "Einstellungen festhalten, die nicht variiert werden sollen.", "[] · ['**.dropout']."))
    space_max_dims = Param(None, type=int, min=1, nullable=True, group="Suchraum", level=Level.ADVANCED,
                           active_if="_.space == {} and _.auto_space != 'basis'", tooltip=T(
        "Automatischer Suchraum: höchstens so viele Dimensionen (die einfachsten Stufen zuerst; None = alle).",
        "Kleine Budgets verteilen sich sonst auf zu viele Dimensionen.", "None; kleines Budget: 4–8."), on=8)
    space_range_factor = Param(10.0, min=1.01, max=1e6, group="Suchraum", level=Level.EXPERT,
                               active_if="_.space == {} and _.auto_space != 'basis'", tooltip=T(
        "Kommazahlen (Lernrate, Weight Decay …) logarithmisch von Wert/Faktor bis Wert·Faktor durchsuchen.",
        "Größer = mutiger, kleiner = Feinsuche um den aktuellen Wert.", "10 (eine Zehnerpotenz je Richtung); "
        "Feinsuche: 2–3."))
    space_unit_factor = Param(3.0, min=1.01, max=100.0, group="Suchraum", level=Level.EXPERT,
                              active_if="_.space == {} and _.auto_space != 'basis'", tooltip=T(
        "Anteile in [0, 1] (Dropout, Momentum …): 0 bis Faktor·Wert bzw. Abstand zu 1 geteilt/vervielfacht.",
        "Wie weit Wahrscheinlichkeiten und Zerfallsraten variiert werden.", "3."))
    space_int_factor = Param(2.0, min=1.01, max=64.0, group="Suchraum", level=Level.EXPERT,
                             active_if="_.space == {} and _.auto_space != 'basis'", tooltip=T(
        "Ganzzahlen und Breiten (Schichten, Köpfe, Batchgröße): Wert/Faktor, Wert, Wert·Faktor.",
        "Größer = deutlich andere Modellgrößen pro Versuch.", "2 (halb/doppelt)."))
    space_max_choices = Param(12, min=2, max=1000, group="Suchraum", level=Level.EXPERT,
                              active_if="_.space == {} and _.auto_space != 'basis'", tooltip=T(
        "Auswahl-Einstellungen mit mehr erlaubten Werten nicht durchsuchen (bei Komponenten: höchstens so viele "
        "Alternativen).", "Riesige Auswahlen verdünnen die Suche.", "12."))
    inherit_weights = Param(True, tooltip=T(
        "evolution: Nachkommen erben die trainierten Gewichte des besseren Elternteils (auch bei anderer Breite/Tiefe, "
        "tensor.morph) und trainieren von dort weiter.",
        "Mutationen müssen nicht von vorn lernen – jede Generation wird viel billiger bzw. kommt mit denselben "
        "Schritten weiter.", "an; aus für streng vergleichbare Einzelläufe."))
    trials = Param(12, min=1, tooltip=T(
        "Anzahl Versuche (random/grid) bzw. Obergrenze.", "Mehr Versuche = bessere Chancen, mehr Rechenzeit.", "10–100."))
    population = Param(6, min=2, tooltip=T(
        "Populations-/Schwarmgröße (evolution, pso, pbt).", "Vielfalt der Suche.", "4–20."))
    generations = Param(3, min=1, tooltip=T(
        "Generationen bzw. Runden (evolution, pso, pbt).", "Wie oft aus den Ergebnissen gelernt wird.", "3–10."))
    steps_per_trial = Param(60, min=1, tooltip=T(
        "Trainingsschritte pro Versuch (pbt: pro Runde).", "Kurze Versuche sparen Zeit, sind aber verrauschter.",
        "50–500."))
    metric = Param("val_loss", tooltip=T(
        "Zielgröße (aus der Validierung, sonst Trainingsverlust).", "Was optimiert wird.",
        "val_loss, val_accuracy, val_f1, val_rmse (alle Metriken aus training.metrics)."))
    mode = Param("auto", choices={"auto": "aus dem Metriknamen ableiten (Verlust/Fehler: min, Genauigkeit/F1: max)",
                                  "min": "kleiner ist besser", "max": "größer ist besser"}, tooltip=T(
        "Richtung der Verbesserung.", "Falsche Richtung = die Suche optimiert das Schlechteste.", "auto."))
    seed = Param(0, min=0, tooltip=T("Zufalls-Seed der Suche.", "Reproduzierbar.", "0."), level=Level.ADVANCED)
    apply_best = Param(True, tooltip=T(
        "Beste Einstellungen danach ins Projekt übernehmen.", "Direkt weiterarbeiten.", "an."))
    strict_metric = Param(False, group="Zuverlässigkeit", level=Level.ADVANCED, tooltip=T(
        "Fehlt die Zielgröße in einem Versuch, mit Fehler abbrechen (aus = Versuch bekommt einen deutlichen Hinweis; "
        "bei *_loss wird dann der Trainingsverlust genommen).",
        "Sonst würden Versuche still nach einem anderen Maß verglichen als angegeben.", "an, wenn die Metrik sicher existieren soll."))
    trial_timeout_s = Param(None, type=float, min=1.0, nullable=True, group="Zuverlässigkeit", level=Level.ADVANCED, tooltip=T(
        "Zeitlimit je Versuch in Sekunden – das Training endet sauber, der Versuch zählt mit dem bis dahin Gelernten "
        "(None = keins).", "Ein hängender oder sehr langsamer Versuch blockiert nicht die ganze Nacht.",
        "Nächtliche Suchen: 600."), on=600.0)
    journal = Param(None, type=str, nullable=True, group="Zuverlässigkeit", level=Level.ADVANCED, tooltip=T(
        "Pfad einer JSONL-Datei, in die jeder Versuch geschrieben wird – mit gleichem Seed wird nach einem Abbruch "
        "ab dem letzten fertigen Versuch weitergerechnet (None = kein Journal).",
        "Suchläufe über Stunden überstehen Abstürze; alle Ergebnisse sind später auswertbar.", "suche.jsonl."), on="suche.jsonl")
    resume = Param(True, group="Zuverlässigkeit", level=Level.ADVANCED, tooltip=T(
        "Vorhandenes Journal weiterverwenden (aus = altes Journal als .alt beiseitelegen und neu beginnen).",
        "Nichts wird stillschweigend überschrieben.", "an."))
    finalists = Param(0, min=0, group="Statistik", level=Level.ADVANCED, tooltip=T(
        "Die besten Versuche so oft mit anderen Seeds wiederholen (0 = aus); gewählt wird nach dem Mittelwert.",
        "Ein einzelner Lauf ist verrauscht – der „Beste“ ist oft nur der Glücklichste.", "3."), on=3)
    repeats = Param(3, min=1, group="Statistik", level=Level.ADVANCED, tooltip=T(
        "Zusätzliche Seeds je Finalist.", "Mehr Wiederholungen = engeres 95-%-Intervall.", "3–5."))
    eta = Param(3, min=2, group="Verfahren", level=Level.ADVANCED, tooltip=T(
        "asha/hyperband: Reduktionsfaktor – nur der beste 1/eta-Anteil kommt eine Stufe weiter und bekommt eta-mal "
        "so viele Schritte.", "Größer = aggressiveres Aussortieren.", "3."))
    min_steps = Param(None, type=int, min=1, nullable=True, group="Verfahren", level=Level.ADVANCED, tooltip=T(
        "asha/hyperband: kleinstes Budget (Schritte) der ersten Stufe (None = steps_per_trial / eta²).",
        "Wie kurz ein erster Eindruck sein darf.", "None."))
    objectives = Param([], item_type=str, group="Verfahren", level=Level.ADVANCED, tooltip=T(
        "nsga2: Ziele (Metriknamen oder 'parameters', 'seconds', 'macs'); leer = [metric, 'parameters'].",
        "Welche Größen gleichzeitig verbessert werden sollen.", "['val_loss', 'parameters']."))
    islands = Param(3, min=2, group="Verfahren", level=Level.ADVANCED, tooltip=T(
        "island: Zahl der Inseln.", "Mehr Inseln = mehr Vielfalt.", "3–6."))
    migration_interval = Param(2, min=1, group="Verfahren", level=Level.ADVANCED, tooltip=T(
        "island: alle so viele Generationen wandert der Beste zur Nachbarinsel.", "Austausch gegen Vielfalt.", "2–5."))
    descriptors = Param([], item_type=str, group="Verfahren", level=Level.ADVANCED, tooltip=T(
        "map_elites: bis zu zwei Suchraum-Pfade als Achsen des Rasters (leer = die ersten beiden).",
        "Bestimmt, wonach die Vielfalt gemessen wird.", "['training.optimizer.lr']."))
    bins = Param(5, min=2, group="Verfahren", level=Level.ADVANCED, tooltip=T(
        "map_elites: Zellen je Achse.", "Feinheit des Rasters.", "4–8."))


class FederatedConfig(BaseConfig):
    __title__ = "Föderiertes Lernen"
    __tooltip__ = T(
        "Viele Teilnehmer trainieren lokal auf ihren eigenen Daten; nur Gewichte werden zusammengeführt.",
        "Daten verlassen nie das Gerät (Datenschutz) – wie bei Smartphone-Tastaturen (Google Gboard).",
        "Verteilte, sensible Daten: Kliniken, Geräte, Filialen. Hier simuliert durch Aufteilen der Daten.",
    )
    enabled = Param(False, tooltip=T("Föderiert trainieren.", "Simulation mehrerer Teilnehmer.", "Datenschutz."))
    clients = Param(4, min=2, tooltip=T("Anzahl Teilnehmer.", "Mehr = realistischer, langsamer.", "4–100."))
    rounds = Param(5, min=1, tooltip=T("Kommunikationsrunden.", "Wie oft zusammengeführt wird.", "5–100."))
    local_steps = Param(20, min=1, tooltip=T(
        "Lokale Trainingsschritte je Runde und Teilnehmer.", "Mehr = weniger Kommunikation, mehr Abdrift.", "10–100."))
    client_fraction = Param(1.0, min=0.01, max=1.0, tooltip=T(
        "Anteil der Teilnehmer pro Runde.", "Realistisch: nicht alle sind immer online.", "0.1–1."))
    algorithm = Param("fedavg", choices={
        "fedavg": "Federated Averaging (gewichteter Mittelwert)",
        "fedprox": "FedProx: zusätzlicher Strafterm hält lokale Modelle nahe am globalen (robuster bei ungleichen Daten)",
    }, tooltip=T("Verfahren.", "fedprox hilft bei sehr unterschiedlichen Teilnehmern.", "fedavg."))
    prox_mu = Param(0.01, min=0.0, tooltip=T("Stärke des FedProx-Terms.", "Nähe zum globalen Modell.", "0.001–0.1."))
    split = Param("iid", choices={"iid": "zufällig gleich verteilt", "nicht_iid": "ungleich (Dirichlet über Klassen)"},
                  tooltip=T("Wie die Daten auf Teilnehmer verteilt werden.", "nicht_iid ist realistischer und schwerer.",
                            "Test der Robustheit: nicht_iid."))
    dirichlet_alpha = Param(0.5, min=0.01, tooltip=T(
        "Ungleichheit bei nicht_iid (klein = sehr ungleich).", "Steuert die Datenverteilung.", "0.1–1."),
        level=Level.ADVANCED)


class WorkflowConfig(BaseConfig):
    __title__ = "Ablauf (Project.run)"
    __tooltip__ = T(
        "Was Project.run() nacheinander ausführt: Datenprüfung → Suche → Training → Test → Robustheit/Fairness → "
        "Kreuzvalidierung → Kompression → Export → Speichern.",
        "Ein Befehl für den ganzen Weg zur fertigen KI; jede Stufe einzeln schaltbar.",
        "Reproduzierbare Pipelines, Automatisierung (python -m ki_baukasten ablauf …).",
    )
    check_data = Param(True, group="Prüfung", tooltip=T(
        "Vor dem Training die Daten prüfen (Klassen, Lecks, Duplikate, NaN, Skalen …).",
        "Die meisten KI-Probleme sind Datenprobleme – früh erkannt, viel Zeit gespart.", "an."))
    apply_data_fixes = Param(False, group="Prüfung", level=Level.ADVANCED, tooltip=T(
        "Vorschläge der Datenprüfung automatisch übernehmen (z. B. Klassengewichte, stratifiziert, Testmenge).",
        "Weniger Handarbeit.", "an, wenn man den Vorschlägen vertraut."))
    run_test = Param(True, group="Prüfung", tooltip=T(
        "Nach dem Training auf der zurückgehaltenen Testmenge auswerten (wenn training.test_split > 0).",
        "Ehrliche Endbewertung.", "an."))
    compare_baseline = Param(True, group="Prüfung", tooltip=T(
        "Nach dem Training mit einer einfachen Basis vergleichen (häufigste Klasse / Mittelwert).",
        "Zeigt sofort, ob das Modell überhaupt etwas gelernt hat.", "an."))
    robustness_check = Param(False, group="Prüfung", tooltip=T(
        "Nach dem Training Robustheit gegen Rauschen und Angriffe messen.", "Zeigt Anfälligkeiten.",
        "Sicherheitskritische Modelle."))
    fairness_column = Param(None, type=str, nullable=True, group="Prüfung", level=Level.ADVANCED, tooltip=T(
        "Merkmalsspalte für einen Fairness-Bericht nach dem Training (z. B. 'geschlecht'; None = keiner).",
        "Prüft, ob Gruppen gleich behandelt werden.", "Entscheidungen über Menschen."))
    journal = Param(None, type=str, nullable=True, group="Zuverlässigkeit", level=Level.ADVANCED, tooltip=T(
        "Stufen-Journal (JSONL): Nach einem Abbruch rechnet ein erneuter Aufruf nur den Rest – das trainierte Modell wird "
        "aus einem Zwischenstand geladen (gilt nur bei unveränderter Konfiguration).",
        "Lange Abläufe überstehen Abstürze und Zeitlimits, ohne das Training zu wiederholen.", "ablauf.jsonl."), on="ablauf.jsonl")
    resume = Param(True, group="Zuverlässigkeit", level=Level.ADVANCED, tooltip=T(
        "Vorhandenes Journal nutzen (aus = altes Journal als .alt beiseitelegen, alles neu rechnen).",
        "Nichts wird stillschweigend überschrieben.", "an."))
    save_project = Param(False, group="Abschluss", tooltip=T(
        "Am Ende speichern (Konfiguration, Gewichte, Vorverarbeitung, Modellkarte).", "Fertig zum Einsatz.", "an."))
    search = NestedParam(SearchConfig, group="Suche")
    federated = NestedParam(FederatedConfig, group="Training")
    soup_runs = Param(0, min=0, tooltip=T(
        "Model Soup: so viele Läufe vom selben Startpunkt (verschiedene Seeds) trainieren und Gewichte mitteln "
        "(0 = aus).", "Mittelung mehrerer Läufe verbessert oft Genauigkeit und Robustheit ohne Mehrkosten bei der "
        "Nutzung (Wortsman et al. 2022).", "3–8."), group="Training", on=4)
    soup_mode = Param("greedy", choices={
        "uniform": "alle Läufe gleich gewichtet mitteln",
        "greedy": "nur Läufe hinzunehmen, die die Validierung verbessern",
    }, group="Training", level=Level.ADVANCED, tooltip=T("Art der Mittelung.", "greedy ist robuster.", "greedy."))
    assess = Param(False, group="Prüfung", tooltip=T(
        "Am Ende bewerten wie unter 'evaluation' eingestellt (Project.assess: Bootstrap, Kreuzvalidierung …).",
        "Ergebnis mit Streuung und Konfidenzintervall statt einer einzelnen Zahl.", "Vor Entscheidungen."))
    cross_validation = Param(0, min=0, tooltip=T(
        "Zusätzlich k-fache Kreuzvalidierung als Bericht (0 = aus).", "Ehrliche Schätzung der Generalisierung, "
        "zeigt die Streuung.", "Kleine Datensätze: 5."), group="Prüfung", on=5)
    compress_after_training = Param(False, tooltip=T(
        "Nach dem Training komprimieren (compression.steps, sonst Empfehlung für deployment.main_target).",
        "Fertiges Modell direkt verkleinert.", "Einsatz auf Geräten."), group="Abschluss")
    export_format = Param("none", choices=["none", "export", "torchscript", "onnx", "state_dict"], group="Abschluss",
                          tooltip=T("Am Ende exportieren (none = nicht).", "Fertige Datei für den Einsatz.", "export."))
    export_path = Param(None, type=str, nullable=True, group="Abschluss", tooltip=T(
        "Zielpfad ohne Endung (None = output_dir/name/modell).", "Ablage.", "None."))
