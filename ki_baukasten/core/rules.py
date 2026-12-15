"""
ki_baukasten.core.rules
=======================

**Vorab beschriebene Unverträglichkeiten** – mit Code, betroffener Einstellung, Begründung und Abhilfe.

Bisher fielen unpassende Zusammenstellungen erst beim Bauen oder im ersten Trainingsschritt auf (z. B. ``masked_lm``
auf Tabellendaten → PyTorch meldet ``mat1 and mat2 must have the same dtype``). Hier sind solche Kombinationen
**deklariert**: Jede Regel nennt einen festen Code (``KB-2xx`` Zusammenstellung, ``KB-3xx`` Trainingstechniken),
die beteiligten Einstellungen und eine Prüfung, die *nur die Konfiguration* liest – ohne Modell, ohne Daten zu laden.

* ``check_rules(cfg)`` → alle Befunde (``RuleIssue``) einer Konfiguration,
* ``Project.check()`` zeigt sie, ``Project.train()`` bricht bei Fehlern **vor** dem Bauen mit
  ``IncompatibleSettingsError`` ab (Code und Einstellung je Befund),
* ``rules_catalog()`` / ``python -m ki_baukasten regeln`` listen alle Regeln – vorab nachlesbar,
* die automatische Suche (``workflow.space``) lässt Werte weg, die eine Regel verletzen würden.

Eigene Regeln (z. B. aus einer Erweiterung)::

    @rule("KB-901", "Mein Modell braucht Bilder", paths=("model", "data"),
          why="Das Modell rechnet nur auf [N, C, H, W].", fix="Bilddaten wählen")
    def _mein_modell(c):
        if c.get("model").name == "mein_modell" and data_kind(c) not in ("bilder", None):
            return issue("model", f"Daten '{c.data.name}' sind keine Bilder.")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .config import BaseConfig, safe_get

_ICON = {"fehler": "✗", "warnung": "⚠", "hinweis": "ℹ"}


# ---------------------------------------------------------------------------------------------- Datenstrukturen
@dataclass(frozen=True)
class Rule:
    """Eine deklarierte Unverträglichkeit."""

    code: str
    title: str
    paths: tuple[str, ...]          # beteiligte Einstellungen
    why: str                        # Begründung (warum das nicht geht)
    fix: str                        # allgemeine Abhilfe
    severity: str = "fehler"        # fehler = läuft so nicht · warnung = läuft, aber vermutlich nicht wie gewollt
    check: Callable[..., Any] = field(default=lambda c: None, repr=False, compare=False)


@dataclass(frozen=True)
class RuleIssue:
    """Ein Befund: Regel-Code, betroffene Einstellung, konkrete Meldung, Abhilfe und – wo eindeutig – Korrektur."""

    code: str
    severity: str
    path: str
    message: str
    fix: str = ""
    auto_fix: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        tail = f" → {self.fix}" if self.fix else ""
        return f"{_ICON.get(self.severity, '•')} {self.code} [{self.path}] {self.message}{tail}"


@dataclass(frozen=True)
class _Hit:
    path: str
    message: str
    fix: str = ""
    auto_fix: dict[str, Any] = field(default_factory=dict)


def issue(path: str, message: str, fix: str = "", auto_fix: dict[str, Any] | None = None) -> _Hit:
    """Befund innerhalb einer Regel-Prüfung (Code und Schweregrad ergänzt die Regel)."""
    return _Hit(path, message, fix, dict(auto_fix or {}))


RULES: dict[str, Rule] = {}


def rule(code: str, title: str, *, paths: tuple[str, ...], why: str, fix: str, severity: str = "fehler"
         ) -> Callable[[Callable], Callable]:
    """Registriert eine Regel. Die Prüffunktion bekommt einen ``_Ctx`` und liefert ``issue(...)``, eine Liste davon
    oder ``None``."""
    def deco(fn: Callable) -> Callable:
        if code in RULES and RULES[code].check is not fn:
            raise ValueError(f"Regel-Code {code} ist schon vergeben ({RULES[code].title}).")
        RULES[code] = Rule(code, title, tuple(paths), why, fix, severity, fn)
        return fn
    return deco


# ---------------------------------------------------------------------------------------------- Kontext
#: Datenarten der eingebauten Datensätze (``None`` = unbekannt, z. B. CSV mit freien Spalten → keine Annahme).
DATA_KINDS: dict[str, str] = {
    "text": "tokens", "packed_text": "tokens", "memmap_tokens": "tokens", "instructions": "tokens",
    "sequence_classification": "tokens", "text_classification": "tokens", "seq2seq_toy": "tokens",
    "classification": "tabelle", "regression": "tabelle", "anomaly": "tabelle",
    "shapes": "bilder", "image_folder": "bilder", "segmentation": "bilder", "audio": "spektrogramm",
    "time_series": "zeitreihe", "graphs": "graph", "distribution_2d": "punkte", "preferences": "praeferenz",
    "multimodal": "multimodal", "none": "keine",
}
_CONTINUOUS = ("tabelle", "zeitreihe", "punkte", "praeferenz")
_GRIDS = ("bilder", "spektrogramm")
_SEQUENCE_MODELS = ("transformer", "rnn", "ssm", "hybrid")
_NO_EMBEDDING = ("mlp", "cnn", "unet", "gan", "diffusion", "autoencoder", "gnn")
_SINGLE_INPUT = ("mlp", "cnn", "transformer", "rnn", "ssm", "hybrid", "gnn", "unet", "autoencoder")
_RL_MODELS = ("actor_critic", "q_network")
_NO_DATA_PARADIGMS = ("reinforcement", "evolution_strategies")
_PREFERENCE_PARADIGMS = ("preference", "dpo", "orpo", "simpo", "kto")


def data_kind(cfg: BaseConfig) -> str | None:
    """Art der Daten laut Konfiguration: tokens · tabelle · bilder · spektrogramm · zeitreihe · graph · punkte ·
    praeferenz · multimodal · keine – oder ``None`` (unbekannt). Bei Daten aus dem Speicher (``data = 'tensors'``)
    steht die erkannte Art in ``data.kind``."""
    name = safe_get(cfg, "data.name")
    if name == "tensors":
        kind = safe_get(cfg, "data.kind")
        return None if kind in (None, "auto", "custom") else str(kind)
    return DATA_KINDS.get(str(name)) if name is not None else None


@dataclass
class _Ctx:
    cfg: BaseConfig
    has_data: bool = False                       # Daten liegen unabhängig von data.name schon vor (z. B. übergeben)
    data_known: bool = True                      # False: data.* beschreibt nicht die echten Daten → Datenregeln ruhen

    def get(self, path: str, default: Any = None) -> Any:
        return safe_get(self.cfg, path, default)

    def name(self, path: str) -> str | None:
        value = safe_get(self.cfg, path)
        return getattr(value, "name", value) if value is not None else None

    @property
    def model(self) -> str | None:
        return self.name("model")

    @property
    def paradigm(self) -> str | None:
        return self.name("training.paradigm")

    @property
    def kind(self) -> str | None:
        return data_kind(self.cfg) if self.data_known else None

    @property
    def data(self) -> str | None:
        return self.name("data") if self.data_known else None

    def fp16_scaling(self) -> bool:
        mode = self.get("memory.grad_scaler", "auto")
        return mode == "on" or (mode == "auto" and self.get("memory.mixed_precision") == "fp16")


# ---------------------------------------------------------------------------------------------- KB-2xx Zusammenstellung
@rule("KB-201", "Sprachmodell-Paradigma ohne Token-Daten", paths=("training.paradigm", "data"),
      why="causal_lm/masked_lm sagen Token voraus – dafür braucht es Token-IDs (Texte), keine Messwerte oder Bilder.",
      fix="Paradigma 'supervised' (Klassifikation/Regression) wählen oder Textdaten (text, instructions …) nutzen")
def _lm_without_tokens(c: _Ctx):
    if c.paradigm in ("causal_lm", "masked_lm") and c.kind not in (None, "tokens", "keine"):
        return issue("training.paradigm", f"Paradigma '{c.paradigm}' braucht Token-Daten, die Daten '{c.data}' sind "
                     f"{c.kind}.", "training.paradigm = 'supervised'", {"training.paradigm": "supervised"})


@rule("KB-202", "Token-Daten in einem Modell ohne Einbettung", paths=("model", "data"),
      why="Token-IDs sind ganze Zahlen; MLP, CNN & Co. rechnen mit Kommazahlen und haben keine Einbettungsschicht.",
      fix="Transformer, RNN oder SSM mit input_type = 'tokens' wählen")
def _tokens_without_embedding(c: _Ctx):
    if c.kind == "tokens" and c.model in _NO_EMBEDDING:
        return issue("model", f"Modell '{c.model}' kann keine Token-IDs verarbeiten (Daten '{c.data}').",
                     "model = 'transformer' (input_type = 'tokens')")


@rule("KB-203", "Eingabeart des Modells passt nicht zu den Daten", paths=("model.input_type", "data"),
      why="Sequenzmodelle verarbeiten je nach input_type Token-IDs (tokens), Messwert-Folgen (continuous) oder "
          "Bildausschnitte (patches) – die Daten bestimmen, welche Art passt.",
      fix="input_type an die Daten anpassen (Text → tokens, Messwerte → continuous, Bilder → patches)")
def _input_type(c: _Ctx):
    if c.model not in _SEQUENCE_MODELS or c.kind is None:
        return None
    current = c.get("model.input_type")
    if current is None:
        return None
    want = None
    if c.kind == "tokens" and current != "tokens":
        want = "tokens"
    elif c.kind in _CONTINUOUS and current == "tokens":
        want = "continuous"
    elif c.kind in _GRIDS and current != "patches":
        want = "patches" if c.model != "rnn" else None
        if want is None:
            return issue("model", "Ein RNN kann keine Bilder verarbeiten.", "model = 'cnn' oder Transformer mit "
                         "input_type = 'patches'")
    elif c.kind not in _GRIDS and c.kind not in ("keine", "multimodal") and current == "patches":
        want = "tokens" if c.kind == "tokens" else "continuous"
    if want is not None:
        return issue("model.input_type", f"input_type = '{current}' passt nicht zu {c.kind} (Daten '{c.data}').",
                     f"model.input_type = '{want}'", {"model.input_type": want})


@rule("KB-204", "GAN-Paradigma und GAN-Modell nur gemeinsam", paths=("training.paradigm", "model"),
      why="Das GAN-Paradigma trainiert Generator und Diskriminator abwechselnd – das gibt es nur im GAN-Modell; "
          "umgekehrt trainiert kein anderes Paradigma ein GAN-Modell sinnvoll.",
      fix="beides zusammen wählen: model = 'gan' und training.paradigm = 'gan'")
def _gan(c: _Ctx):
    if c.paradigm == "gan" and c.model not in ("gan", None):
        return issue("model", f"Paradigma 'gan' braucht model = 'gan', gewählt ist '{c.model}'.", "model = 'gan'")
    if c.model == "gan" and c.paradigm not in ("gan", None):
        return issue("training.paradigm", f"Das GAN-Modell braucht das Paradigma 'gan', gewählt ist '{c.paradigm}'.",
                     "training.paradigm = 'gan'", {"training.paradigm": "gan"})


@rule("KB-205", "Diffusions-Paradigma und Diffusionsmodell nur gemeinsam", paths=("training.paradigm", "model"),
      why="Das Paradigma 'diffusion' verrauscht Daten über den Rausch-Zeitplan des Diffusionsmodells (q_sample) und "
          "lernt das Entrauschen – das hat nur model = 'diffusion'.",
      fix="beides zusammen wählen: model = 'diffusion' und training.paradigm = 'diffusion'")
def _diffusion(c: _Ctx):
    if c.paradigm == "diffusion" and c.model not in ("diffusion", None):
        return issue("model", f"Paradigma 'diffusion' braucht model = 'diffusion', gewählt ist '{c.model}'.",
                     "model = 'diffusion'")
    if c.model == "diffusion" and c.paradigm not in ("diffusion", None):
        return issue("training.paradigm", f"Das Diffusionsmodell braucht das Paradigma 'diffusion', gewählt ist "
                     f"'{c.paradigm}'.", "training.paradigm = 'diffusion'", {"training.paradigm": "diffusion"})


@rule("KB-206", "Bestärkendes Lernen nur mit RL-Netzen", paths=("training.paradigm", "model"),
      why="Das Paradigma 'reinforcement' fragt das Modell nach Aktionen (act) und Werten – das können actor_critic "
          "und q_network; andere Modelle geben nur Vorhersagen aus.",
      fix="model = 'actor_critic' (PPO/A2C) oder 'q_network' (DQN)")
def _rl(c: _Ctx):
    if c.paradigm == "reinforcement" and c.model not in _RL_MODELS + (None,):
        return issue("model", f"Paradigma 'reinforcement' braucht ein RL-Netz, gewählt ist '{c.model}'.",
                     "model = 'actor_critic'")
    if c.model in _RL_MODELS and c.paradigm not in ("reinforcement", "evolution_strategies", None):
        return issue("training.paradigm", f"'{c.model}' wird mit bestärkendem Lernen trainiert, gewählt ist "
                     f"'{c.paradigm}'.", "training.paradigm = 'reinforcement'", {"training.paradigm": "reinforcement"})


@rule("KB-207", "Graph-Daten brauchen ein Graph-Modell", paths=("model", "data"),
      why="Graphen bestehen aus Knoten, Kanten und Graph-Zuordnung – nur ein GNN verarbeitet diese Struktur; ein GNN "
          "wiederum braucht Graph-Daten.",
      fix="model = 'gnn' für Graph-Daten, für andere Daten ein passendes Modell")
def _graphs(c: _Ctx):
    if c.kind == "graph" and c.model in _SINGLE_INPUT and c.model != "gnn":
        return issue("model", f"Graph-Daten ('{c.data}') brauchen model = 'gnn', gewählt ist '{c.model}'.",
                     "model = 'gnn'")
    if c.model == "gnn" and c.kind not in (None, "graph", "keine"):
        return issue("model", f"Ein GNN braucht Graph-Daten, die Daten '{c.data}' sind {c.kind}.", "data = 'graphs'")


@rule("KB-208", "Segmentierung braucht ein Modell mit Ausgabe je Pixel", paths=("model", "data"),
      why="Bei der Segmentierung bekommt jedes Pixel eine Klasse – das Modell muss eine Karte in Bildgröße ausgeben "
          "(U-Net), keinen einzelnen Vektor je Bild.",
      fix="model = 'unet'")
def _segmentation(c: _Ctx):
    if c.data == "segmentation" and c.model in ("mlp", "transformer", "rnn", "ssm", "hybrid", "gnn", "gan", "diffusion"):
        return issue("model", f"Segmentierung braucht eine Ausgabe je Pixel – '{c.model}' liefert einen Vektor je Bild.",
                     "model = 'unet'")


@rule("KB-209", "Mehrere Modalitäten brauchen ein Fusionsmodell", paths=("model", "data"),
      why="Multimodale Daten liefern mehrere Eingaben (z. B. Bild und Tabelle) – ein Einzelmodell hat nur einen Eingang.",
      fix="model = 'fusion'")
def _multimodal(c: _Ctx):
    if c.kind == "multimodal" and c.model in _SINGLE_INPUT:
        return issue("model", f"Daten mit mehreren Modalitäten brauchen ein Fusionsmodell, gewählt ist '{c.model}'.",
                     "model = 'fusion'")


@rule("KB-210", "Präferenz-Verfahren ohne Präferenzdaten", paths=("training.paradigm", "data"),
      why="DPO, ORPO, SimPO, KTO und Reward-Modelle lernen aus Paaren 'bevorzugt / abgelehnt' – gewöhnliche "
          "Klassifikations-, Bild- oder Messdaten enthalten solche Paare nicht.",
      fix="Präferenzdaten (data = 'preferences' oder Paare mit chosen/rejected) oder ein anderes Paradigma")
def _preferences(c: _Ctx):
    if c.paradigm in _PREFERENCE_PARADIGMS and c.kind in ("tabelle", "bilder", "spektrogramm", "zeitreihe", "graph",
                                                          "punkte"):
        return issue("training.paradigm", f"Paradigma '{c.paradigm}' braucht Präferenzpaare, die Daten '{c.data}' "
                     f"sind {c.kind}.", "training.paradigm = 'supervised'")


@rule("KB-211", "Paradigma braucht Trainingsdaten", paths=("data", "training.paradigm"),
      why="Nur bestärkendes Lernen und Evolutionsstrategien erzeugen ihre Erfahrung selbst; alle anderen Paradigmen "
          "lernen aus Beispielen.",
      fix="einen Datensatz wählen (data.name) oder Daten direkt übergeben (Project.from_tensors / projekt.use_data)")
def _needs_data(c: _Ctx):
    if c.data == "none" and not c.has_data and c.paradigm not in _NO_DATA_PARADIGMS + (None,):
        return issue("data", f"Paradigma '{c.paradigm}' braucht Trainingsdaten, data = 'none'.",
                     "data.name setzen oder projekt.use_data(eingaben, ziele)")


@rule("KB-212", "Distillation ohne Lehrer", paths=("training.paradigm.teacher",), severity="warnung",
      why="Der Schüler lernt die Ausgaben eines Lehrermodells nach – ohne Lehrer gibt es nichts nachzuahmen.",
      fix="args.teacher, teacher_project oder teacher_export setzen – oder Project.distill(lehrer) aufrufen")
def _distill_teacher(c: _Ctx):
    if c.paradigm == "distillation" and not any(c.get(f"training.paradigm.{k}") for k in
                                                ("teacher", "teacher_project", "teacher_export")):
        return issue("training.paradigm.teacher", "Kein Lehrer eingestellt (Project.distill(...) liefert ihn beim "
                     "Aufruf mit).")


# ---------------------------------------------------------------------------------------------- KB-3xx Techniken
@rule("KB-301", "SAM nicht mit fp16-Loss-Scaling", paths=("training.regularization.sam_rho", "memory.mixed_precision"),
      why="SAM rechnet zwei Gradienten je Schritt; das dynamische Loss-Scaling von fp16 kann zwischen beiden die Skala "
          "ändern – die Störung wäre falsch skaliert.",
      fix="bf16 oder volle Genauigkeit nutzen, oder SAM ausschalten (sam_rho = 0)")
def _sam_fp16(c: _Ctx):
    if (c.get("training.regularization.sam_rho") or 0) > 0 and c.fp16_scaling():
        return issue("training.regularization.sam_rho", "SAM ist an und fp16 nutzt Loss-Scaling.",
                     "memory.mixed_precision = 'bf16'", {"memory.mixed_precision": "bf16"})


def _batchnorm_paths(c: _Ctx) -> list[str]:
    out = []
    for path in c.cfg.find("model.**.norm"):
        value = safe_get(c.cfg, path)
        if getattr(value, "name", value) == "batchnorm":
            out.append(path)
    return out


@rule("KB-302", "DP-SGD nicht mit BatchNorm", paths=("training.privacy.enabled", "model.**.norm"),
      why="Differentielle Privatsphäre braucht Gradienten je Beispiel; BatchNorm mischt die Beispiele eines Batches.",
      fix="GroupNorm oder LayerNorm statt BatchNorm (die Technik 'dp_sgd' stellt das automatisch um)")
def _dp_batchnorm(c: _Ctx):
    if c.get("training.privacy.enabled"):
        norms = _batchnorm_paths(c)
        if norms:
            return issue("training.privacy.enabled", f"BatchNorm in {', '.join(norms[:3])}.",
                         "Normalisierung auf 'groupnorm' stellen", dict.fromkeys(norms, "groupnorm"))


@rule("KB-303", "DP-SGD nicht mit fp16-Loss-Scaling", paths=("training.privacy.enabled", "memory.mixed_precision"),
      why="Die Gradienten je Beispiel werden beschnitten und verrauscht – eine dazwischenliegende Skala verfälscht "
          "die Privatsphäre-Garantie.",
      fix="bf16 oder volle Genauigkeit nutzen")
def _dp_fp16(c: _Ctx):
    if c.get("training.privacy.enabled") and c.fp16_scaling():
        return issue("training.privacy.enabled", "DP-SGD ist an und fp16 nutzt Loss-Scaling.",
                     "memory.mixed_precision = 'bf16'", {"memory.mixed_precision": "bf16"})


@rule("KB-304", "FSDP nur mit Paradigmen, die das Modell direkt aufrufen", paths=("training.distributed.strategy",
                                                                                  "training.paradigm"),
      why="FSDP verteilt die Gewichte und sammelt sie nur beim Aufruf model(...) ein; GAN, RL und Evolution greifen "
          "auf Teilmodelle bzw. Parameter direkt zu.",
      fix="strategy = 'ddp' oder ein Paradigma wie supervised/causal_lm")
def _fsdp(c: _Ctx):
    from ..training.distributed import FORWARD_ONLY

    if str(c.get("training.distributed.strategy", "none")).startswith("fsdp") and c.paradigm not in FORWARD_ONLY:
        return issue("training.distributed.strategy", f"FSDP mit Paradigma '{c.paradigm}' geht nicht.",
                     "training.distributed.strategy = 'ddp'", {"training.distributed.strategy": "ddp"})


@rule("KB-305", "Referenz 'adapter_off' braucht LoRA", paths=("training.paradigm.reference", "memory.lora.enabled"),
      why="Die Referenz entsteht durch Abschalten der LoRA-Adapter – ohne LoRA gibt es nichts abzuschalten.",
      fix="memory.lora.enabled = True oder reference = 'auto'")
def _reference(c: _Ctx):
    if c.get("training.paradigm.reference") == "adapter_off" and not c.get("memory.lora.enabled"):
        return issue("training.paradigm.reference", "reference = 'adapter_off', aber LoRA ist aus.",
                     "training.paradigm.reference = 'auto'", {"training.paradigm.reference": "auto"})


# ---------------------------------------------------------------------------------------------- KB-31x Trainingsarten, Regler, Umsetzung
def _controller_names(c: _Ctx) -> list[str]:
    """Namen der aktiven Regler: ``training.autopilot.controllers`` – oder die der Trainingsart ``selbstoptimierend``,
    wenn die Liste leer ist (wie ``training.autopilot.build_controllers``)."""
    names = [getattr(s, "name", s) for s in (c.get("training.autopilot.controllers") or [])]
    if not names and c.name("training.procedure") == "selbstoptimierend":
        names = list(c.get("training.procedure.controllers") or [])
        if c.get("training.procedure.stop_hopeless"):
            names.append("stop_hopeless")
    return [str(n) for n in names]


@rule("KB-310", "Feinabstimmung ohne Quelle", paths=("training.procedure", "training.procedure.source"),
      why="Die Trainingsart 'feinabstimmung' übernimmt die Gewichte eines vorhandenen Modells und trainiert sie "
          "behutsam weiter – ohne Quelle gibt es nichts zu übernehmen.",
      fix="training.procedure.source = Ordner eines gespeicherten Projekts oder Gewichtsdatei")
def _finetune_source(c: _Ctx):
    if c.name("training.procedure") == "feinabstimmung" and not c.get("training.procedure.source"):
        return issue("training.procedure.source", "Trainingsart 'feinabstimmung' ohne Quelle.")


@rule("KB-311", "Lernrate wird bei Stillstand doppelt gesenkt", paths=("training.autopilot.controllers",
                                                                       "training.scheduler"), severity="warnung",
      why="Der Regler 'lr_plateau' und der Scheduler 'plateau' senken beide die Lernrate, sobald die Kennzahl "
          "stagniert – zusammen fällt sie doppelt so schnell und das Training friert früh ein.",
      fix="nur eines von beiden verwenden (Regler entfernen oder einen anderen Scheduler wählen)")
def _double_plateau(c: _Ctx):
    if c.name("training.scheduler") == "plateau" and "lr_plateau" in _controller_names(c):
        return issue("training.autopilot.controllers", "Regler 'lr_plateau' und Scheduler 'plateau' zugleich.",
                     "training.scheduler = 'cosine' oder den Regler 'lr_plateau' entfernen")


@rule("KB-312", "Selbstoptimierende Trainingsart ohne Regler", paths=("training.procedure.controllers",),
      severity="warnung",
      why="Die Trainingsart 'selbstoptimierend' wirkt nur über ihre Regler – ohne Regler läuft ein normales Training.",
      fix="training.procedure.controllers = ['lr_plateau', 'auto_clip', 'nan_backoff', 'regularization_adapt']")
def _self_opt_empty(c: _Ctx):
    if (c.name("training.procedure") == "selbstoptimierend" and not c.get("training.procedure.controllers")
            and not c.get("training.procedure.stop_hopeless") and not c.get("training.autopilot.controllers")):
        return issue("training.procedure.controllers", "Keine Regler ausgewählt.")


@rule("KB-313", "Regler für Verlust-Gewichte braucht mehrere Verluste", paths=("training.autopilot.controllers",
                                                                               "training.losses"), severity="hinweis",
      why="'loss_balance' gleicht die Gewichte mehrerer Verluste aus – bei einem einzigen Verlust gibt es nichts "
          "auszugleichen.",
      fix="weitere Verluste in training.losses eintragen oder den Regler entfernen")
def _loss_balance(c: _Ctx):
    if "loss_balance" in _controller_names(c) and len(c.get("training.losses") or []) < 2:
        return issue("training.autopilot.controllers", "'loss_balance' mit höchstens einem Verlust.")


@rule("KB-314", "MC-Dropout läuft immer direkt", paths=("inference.uncertainty", "execution.backend"),
      severity="hinweis",
      why="MC-Dropout braucht das Modell im Trainingsmodus und viele Durchläufe mit Zufall – eine kompilierte, "
          "exportierte oder quantisierte Form kann das nicht abbilden.",
      fix="für Unsicherheiten execution.backend = 'eager' lassen; die anderen Vorhersagen nutzen die Umsetzung weiter")
def _mc_execution(c: _Ctx):
    if c.get("inference.uncertainty") in ("mc_dropout", "beides") and c.get("execution.backend", "eager") != "eager":
        return issue("execution.backend", f"Unsicherheit per MC-Dropout ignoriert execution.backend = "
                     f"'{c.get('execution.backend')}'.")


# ---------------------------------------------------------------------------------------------- KB-22x Angaben der Bausteine
def _chosen_components(c: _Ctx) -> list[tuple[str, str, str, Any]]:
    """(Pfad, Registry, Name, Registry-Eintrag) jeder gewählten Komponente der Konfiguration (je Prüfung einmal)."""
    cached = getattr(c, "_components", None)
    if cached is not None:
        return cached
    from .registry import registry

    out = []
    for ref in c.cfg.walk():
        param = ref.param
        if getattr(param, "kind", "") != "component" or ref.value is None or ref.name == "name":
            continue
        name = getattr(ref.value, "name", None)
        try:
            entry = registry(param.registry_kind).get(name)
        except Exception:  # noqa: BLE001 - unbekannte Komponente meldet die Registry selbst
            continue
        out.append((ref.path, param.registry_kind, entry.name, entry))
    c._components = out
    return out


def constraints(entry: Any) -> dict[str, Any]:
    """Verträglichkeits-Angaben eines Registry-Eintrags (``arity``, ``conflicts``, ``needs``)."""
    found = dict(getattr(entry, "capabilities", {}) or {})
    found.update({k: v for k, v in (getattr(entry, "extra", {}) or {}).items() if k in ("arity", "conflicts", "needs")})
    return found


@rule("KB-220", "Bausteine vertragen sich nicht", paths=("model.**",),
      why="Ein Baustein ist an der Registry als unverträglich mit einem anderen gekennzeichnet (conflicts=…) – z. B. "
          "rechnet lineare Attention keinen Positions-Bias (ALiBi) ein und würde ihn stillschweigend ignorieren.",
      fix="einen der beiden Bausteine tauschen")
def _component_conflicts(c: _Ctx):
    chosen = _chosen_components(c)
    hits = []
    for path, _kind, name, entry in chosen:
        for other_kind, other_name in constraints(entry).get("conflicts", ()):
            for other_path, kind, oname, _ in chosen:
                if kind == other_kind and oname == other_name:
                    hits.append(issue(path, f"'{name}' ({path}) verträgt sich nicht mit '{oname}' ({other_path}).",
                                      f"{path} oder {other_path} ändern"))
    return hits


@rule("KB-221", "Zusammenführung mit falscher Zahl an Eingängen", paths=("model.nodes.*.merge", "model.nodes.*.inputs"),
      why="Manche Zusammenführungen sind für eine feste Zahl von Eingängen gebaut (z. B. 'gated' für genau 2).",
      fix="Eingänge des Knotens anpassen oder eine andere Zusammenführung (concat, add) wählen")
def _merge_arity(c: _Ctx):
    hits = []
    for path, kind, name, entry in _chosen_components(c):
        if kind != "merge" or not path.endswith(".merge"):
            continue
        arity = constraints(entry).get("arity")
        inputs = c.get(path[: -len(".merge")] + ".inputs")
        if arity is None or not isinstance(inputs, list) or len(inputs) < 2:
            continue                                   # ein Eingang: es wird nichts zusammengeführt
        lo, hi = (arity, arity) if isinstance(arity, int) else (arity[0], arity[1])
        n = len(inputs)
        if (lo is not None and n < lo) or (hi is not None and n > hi):
            want = str(lo) if lo == hi else f"{lo}–{hi}"
            hits.append(issue(path, f"Zusammenführung '{name}' braucht {want} Eingänge, der Knoten hat {n}.",
                              "andere Zusammenführung (concat, add) oder Eingänge anpassen", {path: "concat"}))
    return hits


@rule("KB-222", "Baustein braucht eine andere Datenart", paths=("model.**", "data"),
      why="Der Baustein ist an der Registry auf bestimmte Datenarten beschränkt (needs={'daten': …}).",
      fix="passende Daten oder einen anderen Baustein wählen")
def _component_needs(c: _Ctx):
    if c.kind is None:
        return None
    hits = []
    for path, _kind, name, entry in _chosen_components(c):
        allowed = (constraints(entry).get("needs") or {}).get("daten")
        if allowed and c.kind not in tuple(allowed) + ("keine",):
            hits.append(issue(path, f"'{name}' braucht Daten der Art {', '.join(allowed)}, die Daten sind {c.kind}."))
    return hits


@rule("KB-223", "Lineare Attention ohne Fenster", paths=("model.**.kernel", "model.**.window_size"),
      why="Lineare Attention fasst alle Schlüssel zu einer Summe zusammen – ein Sliding Window lässt sich so nicht "
          "einhalten und würde stillschweigend ignoriert.",
      fix="window_size = None oder einen anderen Kernel (softmax)")
def _linear_window(c: _Ctx):
    hits = []
    for path, kind, name, _entry in _chosen_components(c):
        if kind == "attention_kernel" and name == "linear":
            base = path.rpartition(".")[0]
            if c.get(f"{base}.window_size"):
                hits.append(issue(f"{base}.window_size", f"Fenster {c.get(base + '.window_size')} mit linearer "
                                  "Attention.", f"{base}.window_size = None", {f"{base}.window_size": None}))
    return hits


# ---------------------------------------------------------------------------------------------- Prüfen
def check_rules(cfg: BaseConfig, *, has_data: bool = False, data_known: bool = True,
                severities: tuple[str, ...] = ("fehler", "warnung", "hinweis")) -> list[RuleIssue]:
    """Alle Befunde der deklarierten Regeln für ``cfg`` (Fehler zuerst). ``has_data``: Daten liegen schon vor
    (z. B. direkt übergeben) – dann zählt ``data = 'none'`` nicht als „keine Daten“. ``data_known=False``: die
    Daten-Einstellungen beschreiben nicht die echten Daten, Regeln zur Datenart ruhen."""
    ctx = _Ctx(cfg, has_data, data_known)
    out: list[RuleIssue] = []
    for r in RULES.values():
        if r.severity not in severities:
            continue
        try:
            res = r.check(ctx)
        except Exception:  # noqa: BLE001 - eine Regel, die zu dieser Konfiguration nicht passt, prüft nichts
            continue
        for hit in (res if isinstance(res, list) else [res] if res else []):
            out.append(RuleIssue(r.code, r.severity, hit.path, hit.message, hit.fix or r.fix, hit.auto_fix))
    order = {"fehler": 0, "warnung": 1, "hinweis": 2}
    return sorted(out, key=lambda i: (order.get(i.severity, 3), i.code))


def raise_for_rules(cfg: BaseConfig, *, has_data: bool = False, data_known: bool = True) -> list[RuleIssue]:
    """Wirft ``IncompatibleSettingsError`` bei Fehlern; gibt Warnungen/Hinweise zurück."""
    from .errors import IncompatibleSettingsError

    found = check_rules(cfg, has_data=has_data, data_known=data_known)
    errors = [i for i in found if i.severity == "fehler"]
    if errors:
        raise IncompatibleSettingsError(errors)
    return found


def rules_catalog() -> list[Rule]:
    """Alle deklarierten Regeln (nach Code)."""
    return [RULES[k] for k in sorted(RULES)]


def format_catalog() -> str:
    """Katalog als Text: Code, Titel, Schweregrad, beteiligte Einstellungen, Begründung, Abhilfe."""
    from .errors import ERROR_CODES

    lines = ["Fehlercodes der Grundprüfungen (jede Einstellung prüft sich beim Setzen):"]
    lines += [f"  {code}  {text}" for code, text in ERROR_CODES.items()]
    try:
        from ..training.step_diagnosis import DIAGNOSIS_CODES
    except Exception:  # noqa: BLE001 - ohne PyTorch keine Trainings-Diagnose
        DIAGNOSIS_CODES = {}
    if DIAGNOSIS_CODES:
        lines.append("")
        lines.append("Erkannt im ersten Trainingsschritt (Unbekanntes, das keine Regel vorab beschreibt – CompositionError):")
        lines += [f"  {code}  {text}  (beteiligt: {', '.join(paths)})" for code, (text, paths) in DIAGNOSIS_CODES.items()]
    lines.append("")
    lines.append("Vorab beschriebene Unverträglichkeiten (geprüft vor dem Bauen, projekt.check()):")
    for r in rules_catalog():
        lines.append(f"  {r.code}  {r.title}  [{r.severity}]")
        lines.append(f"          Einstellungen: {', '.join(r.paths)}")
        lines.append(f"          Warum: {r.why}")
        lines.append(f"          Abhilfe: {r.fix}")
    return "\n".join(lines)


def format_issues(issues: list[RuleIssue]) -> str:
    if not issues:
        return "Unverträglichkeiten: keine ✓"
    return "\n".join([f"Unverträglichkeiten: {len(issues)}"] + ["  " + str(i) for i in issues])


__all__ = ["DATA_KINDS", "RULES", "Rule", "RuleIssue", "check_rules", "constraints", "data_kind", "format_catalog", "format_issues",
           "issue", "raise_for_rules", "rule", "rules_catalog"]
