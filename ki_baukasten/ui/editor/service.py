"""
ki_baukasten.ui.editor.service
==============================

**Dienstschicht des KI-Editors** – alles, was die Weboberfläche kann, ohne HTTP (direkt testbar):

* Projekte anlegen/laden/speichern, Vorlagen nach Anwendungsgebiet,
* das **Einstellungs-Schema** (jede Einstellung mit Typ, Bereich, Auswahl, Erklärung, Schalterzustand),
* die **Schicht-Palette** und das **freie Netz** als Graph (prüfen, Formen berechnen, speichern),
* Training als Hintergrund-Auftrag mit Live-Messwerten,
* Hardware, Speicher, Kompatibilität, Ratgeber, Techniken, Daten-Upload, Export, Katalog.

Der Dienst hält ein aktuelles Projekt; Änderungen sind während eines laufenden Auftrags gesperrt.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any

from ...core.config import UNSET, BaseConfig, _is_spec, _to_plain
from ...core.errors import KIBaukastenError
from ...core.registry import registry
from ...core.safeio import atomic_write_bytes, atomic_write_text

UPLOAD_EXT = {".csv", ".tsv", ".txt", ".json", ".jsonl", ".png", ".jpg", ".jpeg", ".wav", ".npy", ".pt", ".md"}
MODEL_EXT = {".safetensors", ".gguf", ".pt", ".pth", ".bin", ".json", ".model", ".txt"}
_SHARD = re.compile(r"[-_.]?(?:0*\d+-of-0*\d+|\d{5})$")
MAX_UPLOAD = 200 * 2 ** 20
_SAFE = re.compile(r"[^A-Za-z0-9._\-äöüÄÖÜß ]")

#: Palette-Kategorien der Schichten (die Registry selbst kennt keine Kategorien).
PALETTE = {
    "Grundlagen": ["linear", "mlp", "activation", "dropout", "normalization", "scale", "identity", "function"],
    "Faltung & Bild": ["conv", "conv_transpose", "depthwise_separable_conv", "pool", "adaptive_pool", "global_pool",
                       "upsample", "pixel_shuffle", "squeeze_excitation"],
    "Folgen & Sprache": ["embedding", "lstm", "gru", "rnn", "self_attention", "transformer_block", "positional_encoding"],
    "Form": ["flatten", "reshape", "permute"],
    "Rauschen": ["gaussian_noise"],
}


class EditorError(KIBaukastenError, ValueError):
    """Fehler mit verständlicher Meldung für die Oberfläche (HTTP 400/409)."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def safe_name(name: str, default: str = "projekt") -> str:
    """Dateiname ohne Pfadanteile und Sonderzeichen."""
    base = Path(str(name)).name.strip().strip(".")
    base = _SAFE.sub("_", base)[:80]
    return base or default


def jsonable(value: Any) -> Any:
    """JSON-sichere Darstellung (NaN/Inf → None, Tensoren/Pfade/Spezifikationen → Klartext)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if _is_spec(value):
        return jsonable(_to_plain(value))
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return jsonable(value.tolist())
    if hasattr(value, "value") and hasattr(value, "name"):          # Enum
        return jsonable(value.value)
    return str(value)


def _as_number(text: Any) -> Any:
    """``"95,8"`` → 95.8 (Dezimalkomma); alles, was keine Zahl ist, bleibt Text."""
    try:
        return float(str(text).replace(",", ".")) if str(text).strip() != "" else text
    except ValueError:
        return text


def tooltip_dict(tip: Any) -> dict[str, str]:
    if tip is None:
        return {}
    return {"was": getattr(tip, "what", ""), "warum": getattr(tip, "why", ""), "wofuer": getattr(tip, "use_for", ""),
            "tipp": getattr(tip, "tip", "") or ""}


# ---------------------------------------------------------------------------------------------- Aufträge
class Job:
    """Hintergrund-Auftrag mit Ereignisliste (für Abfragen mit ``since``)."""

    def __init__(self, kind: str):
        self.id = f"{kind}-{int(time.time() * 1000) % 10_000_000}"
        self.kind = kind
        self.status = "läuft"                     # läuft | fertig | fehler | gestoppt
        self.events: list[dict[str, Any]] = []
        self.started = time.time()
        self.finished: float | None = None
        self.error: str | None = None
        self.result: Any = None
        self._cv = threading.Condition()
        self.stop_requested = False

    def push(self, kind: str, **data: Any) -> None:
        with self._cv:
            self.events.append({"i": len(self.events), "t": round(time.time() - self.started, 3), "art": kind, **data})
            self._cv.notify_all()

    def finish(self, status: str, error: str | None = None) -> None:
        with self._cv:
            self.status, self.error, self.finished = status, error, time.time()
            self.events.append({"i": len(self.events), "t": round(time.time() - self.started, 3), "art": "ende",
                                "status": status, "fehler": error})
            self._cv.notify_all()

    def since(self, index: int, wait: float = 0.0) -> dict[str, Any]:
        with self._cv:
            if wait and len(self.events) <= index and self.status == "läuft":
                self._cv.wait(timeout=wait)
            return {"id": self.id, "art": self.kind, "status": self.status, "fehler": self.error,
                    "ereignisse": jsonable(self.events[index:]), "naechster": len(self.events),
                    "dauer_s": round((self.finished or time.time()) - self.started, 2)}


class EditorService:
    """Siehe Modul-Doku."""

    def __init__(self, workdir: str | Path = "editor_projekte"):
        self.workdir = Path(workdir).resolve()
        for sub in ("projekte", "daten", "modelle", "exporte"):
            (self.workdir / sub).mkdir(parents=True, exist_ok=True)
        self.project: Any = None
        self.project_name: str | None = None
        self.layouts: dict[str, dict[str, Any]] = {}
        self.jobs: dict[str, Job] = {}
        self.lock = threading.RLock()
        self.ready = threading.Event()
        self._busy: Job | None = None

    # ---------------------------------------------------------------- Hilfen
    def _require(self) -> Any:
        if self.project is None:
            raise EditorError("Noch kein Projekt – links eine Vorlage wählen oder ein Projekt öffnen.", 409)
        return self.project

    def _guard(self) -> None:
        if self._busy is not None and self._busy.status == "läuft":
            raise EditorError(f"Auftrag '{self._busy.id}' läuft noch – erst abwarten oder stoppen.", 409)

    # ---------------------------------------------------------------- Allgemein
    def warm_up(self) -> threading.Thread:
        """Lädt die schweren Pakete (PyTorch, alle Bausteine) im Hintergrund, damit die erste Anfrage nicht wartet."""
        def work() -> None:
            try:
                import torch  # noqa: F401

                from ...core.registry import all_registries
                from ...presets import PRESETS  # noqa: F401
                from ...project import Project  # noqa: F401

                all_registries()
            except Exception:  # noqa: BLE001 - Aufwärmen ist nur eine Hilfe
                pass
            finally:
                self.ready.set()

        thread = threading.Thread(target=work, name="editor-warmup", daemon=True)
        thread.start()
        return thread

    def info(self) -> dict[str, Any]:
        from ... import __version__
        from ...core.offline import current_guard, is_offline

        return jsonable({"version": __version__, "arbeitsordner": str(self.workdir), "bereit": self.ready.is_set(),
                         "offline": is_offline(), "netzwerksperre": current_guard(),
                         "projekt": self.state() if self.project is not None else None})

    def presets(self) -> list[dict[str, Any]]:
        from ...presets import DOMAINS, PRESETS

        out = []
        for comp in PRESETS:
            tags = [t for t in comp.tags if t in DOMAINS]
            domain = tags[0] if tags else "forschung"
            out.append({"name": comp.name, "gebiet": domain, "gebiet_text": DOMAINS.get(domain, ""),
                        "titel": comp.name.replace("_", " "), "was": comp.tooltip.what, "warum": comp.tooltip.why,
                        "wofuer": comp.tooltip.use_for, "stufe": comp.level.value})
        return out

    # ---------------------------------------------------------------- Projekte
    def new_project(self, preset: str) -> dict[str, Any]:
        self._guard()
        from ...project import Project

        with self.lock:
            try:
                self.project = Project.from_preset(preset)
            except KIBaukastenError as exc:
                raise EditorError(str(exc)) from exc
            self.project.config.training.verbose = False
            self.project_name = None
            self.layouts.pop("", None)                       # Positionen des vorigen, unbenannten Projekts verwerfen
        return self.state()

    def list_projects(self) -> list[dict[str, Any]]:
        out = []
        for d in sorted((self.workdir / "projekte").iterdir()):
            if (d / "projekt.json").exists():
                out.append({"name": d.name, "geaendert": int(d.stat().st_mtime), "modell": bool((d / "modell.pt").exists())})
        return out

    def save_project(self, name: str | None = None) -> dict[str, Any]:
        project = self._require()
        self._guard()
        name = safe_name(name or self.project_name or project.config.name or "projekt")
        target = self.workdir / "projekte" / name
        project.save(target)
        old = self.project_name or ""
        if name != old and old in self.layouts:              # „Speichern unter“ / erstes Speichern: Positionen mitnehmen
            self.layouts[name] = self.layouts.pop("") if not old else dict(self.layouts[old])
        self.project_name = name
        if name in self.layouts:
            atomic_write_text(target / "editor.json", json.dumps({"layout": self.layouts[name]}, ensure_ascii=False))
        return {"gespeichert": name, **self.state()}

    def load_project(self, name: str) -> dict[str, Any]:
        self._guard()
        from ...project import Project

        target = self.workdir / "projekte" / safe_name(name)
        if not (target / "projekt.json").exists():
            raise EditorError(f"Projekt '{name}' nicht gefunden.", 404)
        with self.lock:
            self.project = Project.load(target)
            self.project.config.training.verbose = False
            self.project_name = target.name
            side = target / "editor.json"
            self.layouts.pop(target.name, None)
            if side.exists():
                try:
                    self.layouts[target.name] = json.loads(side.read_text(encoding="utf-8")).get("layout", {})
                except (OSError, ValueError):
                    pass
        return self.state()

    def state(self) -> dict[str, Any]:
        p = self._require()
        cfg = p.config
        out: dict[str, Any] = {"name": cfg.name, "gespeichert_als": self.project_name, "beschreibung": cfg.description,
                               "modell": cfg.model.name, "daten": cfg.data.name, "paradigma": cfg.training.paradigm.name,
                               "trainiert": bool(p.history), "kann_rueckgaengig": bool(getattr(p, "_undo", None)),
                               "kann_wiederholen": bool(getattr(p, "_redo", None)),
                               "auftrag": self._busy.id if self._busy is not None and self._busy.status == "läuft" else None}
        try:
            cfg.validate()
            out["probleme"] = []
        except KIBaukastenError as exc:
            out["probleme"] = [str(exc)]
        if p.model is not None:
            out["parameter"] = sum(q.numel() for q in p.model.parameters())
        if p.history:
            out["letzte_werte"] = jsonable({k: v for k, v in p.history[-1].items() if isinstance(v, (int, float))})
        return jsonable(out)

    # ---------------------------------------------------------------- Einstellungen (Schema)
    def schema(self, prefix: str = "", level: str = "expert", search: str = "", limit: int = 400) -> dict[str, Any]:
        """Direkte Kinder von ``prefix`` – oder alle Treffer einer ``search`` – mit allen Metadaten."""
        from ...core.switches import switch_table

        p = self._require()
        switches = {s.path: s for s in switch_table(p.config, max_level=level)}
        rows, query = [], search.strip().lower()
        base_depth = prefix.count(".") + 1 if prefix else 0
        for ref in p.config.walk(max_level=level):
            if prefix and not (ref.path == prefix or ref.path.startswith(prefix + ".")):
                continue
            if ref.path == prefix:
                continue
            if query:
                hay = f"{ref.path} {ref.param.tooltip.what} {ref.param.tooltip.why}".lower()
                if not all(w in hay for w in query.split()):
                    continue
            elif ref.path.count(".") + 1 != base_depth + 1:
                continue
            rows.append(self._param_meta(ref, switches.get(ref.path)))
            if len(rows) >= limit:
                break
        return {"prefix": prefix, "eintraege": rows, "abgeschnitten": len(rows) >= limit}

    @staticmethod
    def _param_meta(ref: Any, sw: Any) -> dict[str, Any]:
        param = ref.param
        kind = getattr(param, "kind", "value")
        choices = None
        raw = getattr(param, "_choices", None)
        try:
            raw = raw() if callable(raw) else raw
        except Exception:  # noqa: BLE001
            raw = None
        if isinstance(raw, dict):
            choices = [{"wert": jsonable(k), "hilfe": str(v)} for k, v in raw.items()]
        elif raw:
            choices = [{"wert": jsonable(v), "hilfe": ""} for v in raw]
        types = [t.__name__ for t in getattr(param, "types", ())]
        meta = {"pfad": ref.path, "name": ref.name, "art": kind, "typ": types, "wert": jsonable(ref.value),
                "standard": jsonable(param.make_default()) if hasattr(param, "make_default") else None,
                "auswahl": choices, "min": jsonable(getattr(param, "min", None)), "max": jsonable(getattr(param, "max", None)),
                "leer_erlaubt": bool(getattr(param, "nullable", False)), "stufe": ref.level.value,
                "gruppe": getattr(param, "group", None), "einheit": getattr(param, "unit", None),
                "tooltip": tooltip_dict(param.tooltip), "kinder": kind in ("nested", "component", "component_list", "config_list")
                or isinstance(ref.value, BaseConfig) or _is_spec(ref.value)}
        if kind == "component":
            meta["register"] = getattr(param, "registry_kind", None)
            if _is_spec(ref.value):
                meta["komponente"] = ref.value.name
        if kind == "component_list":
            meta["register"] = getattr(param, "registry_kind", None)
        if sw is not None:
            meta["schalter"] = {"zustand": sw.state, "schaltbar": sw.switchable, "an": jsonable(None if sw.on is UNSET else sw.on),
                                "aus": jsonable(None if sw.off is UNSET else sw.off), "herkunft": sw.origin}
        return meta

    def set_value(self, path: str, value: Any) -> dict[str, Any]:
        p = self._require()
        self._guard()
        try:
            p.set(path, value)
        except KIBaukastenError as exc:
            raise EditorError(str(exc)) from exc
        return {"pfad": path, "wert": jsonable(p.config.get(path)), "zustand": self.state()}

    def switch(self, path: str, state: str, value: Any = None) -> dict[str, Any]:
        p = self._require()
        self._guard()
        try:
            changed = p.switch(path, state, value) if value is not None else p.switch(path, state)
        except KIBaukastenError as exc:
            raise EditorError(str(exc)) from exc
        return {"geaendert": jsonable(changed), "zustand": self.state()}

    def undo(self) -> dict[str, Any]:
        p = self._require()
        self._guard()
        return {"ok": bool(p.undo()), "zustand": self.state()}

    def redo(self) -> dict[str, Any]:
        p = self._require()
        self._guard()
        return {"ok": bool(p.redo()), "zustand": self.state()}

    def config_dict(self, only_changed: bool = False) -> dict[str, Any]:
        return jsonable(self._require().config.to_dict(only_changed=only_changed))

    def search(self, text: str) -> list[dict[str, Any]]:
        p = self._require()
        return [{"pfad": a, "text": b} for a, b in p.search(text, limit=40)]

    # ---------------------------------------------------------------- Komponenten & Palette
    def components(self, kind: str) -> list[dict[str, Any]]:
        try:
            reg = registry(kind)
        except KIBaukastenError as exc:
            raise EditorError(str(exc), 404) from exc
        return [{"name": n, "stufe": reg.get(n).level.value, "alias": list(reg.get(n).aliases), "tags": list(reg.get(n).tags),
                 "tooltip": tooltip_dict(reg.get(n).tooltip), "verfuegbar": reg.get(n).available,
                 "benoetigt": reg.get(n).requires} for n in reg.names()]

    def component_settings(self, kind: str, name: str, values: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Einstellungen einer Komponente (mit optionalen Werten) – für den Inspektor der Knoten."""
        try:
            comp = registry(kind).get(name)
            cfg = comp.config_cls.from_dict(values or {})
        except KIBaukastenError as exc:
            raise EditorError(str(exc)) from exc
        rows = []
        for ref in cfg.walk():
            if ref.depth == 0:
                rows.append(self._param_meta(ref, None))
        return rows

    def palette(self) -> dict[str, Any]:
        layers = {c["name"]: c for c in self.components("layer")}
        groups = []
        used = set()
        for title, names in PALETTE.items():
            items = [layers[n] for n in names if n in layers]
            used.update(n for n in names if n in layers)
            groups.append({"titel": title, "schichten": items})
        rest = [c for n, c in layers.items() if n not in used]
        if rest:
            groups.append({"titel": "Weitere", "schichten": rest})
        return {"gruppen": groups, "zusammenfuehrungen": self.components("merge")}

    # ---------------------------------------------------------------- Graph
    def get_graph(self) -> dict[str, Any]:
        p = self._require()
        model = p.config.model
        if model.name == "graph":
            cfg = model.args.to_dict()
            nodes = []
            for n in cfg.get("nodes", []):
                layer = n.get("layer")
                spec = layer if isinstance(layer, dict) else {"name": layer}
                settings = spec["args"] if isinstance(spec.get("args"), dict) else {k: v for k, v in spec.items() if k != "name"}
                nodes.append({"name": n["name"], "schicht": spec.get("name"), "einstellungen": dict(settings),
                              "eingaenge": n.get("inputs", []),
                              "zusammenfuehren": (n.get("merge") if isinstance(n.get("merge"), str) else
                                                  (n.get("merge") or {}).get("name", "concat")),
                              "wiederholen": n.get("repeat", 1), "teilt": n.get("share_weights_with")})
            return jsonable({"editierbar": True, "modell": "graph", "eingaenge": cfg.get("inputs", []), "knoten": nodes,
                             "ausgaenge": cfg.get("outputs", []), "layout": self.layouts.get(self.project_name or "", {})})
        try:
            tree = json.loads(p.architecture(fmt="json", max_depth=2))["tree"]
        except Exception as exc:  # noqa: BLE001
            raise EditorError(f"Aufbau nicht darstellbar: {exc}", 409) from exc
        return jsonable({"editierbar": False, "modell": model.name, "baum": tree})

    def to_graph_model(self) -> dict[str, Any]:
        """Wechselt zu einem frei editierbaren Netz (Modell 'graph') mit Eingabeform aus den Daten."""
        p = self._require()
        self._guard()
        if p.config.model.name == "graph":
            return self.get_graph()
        self.layouts.pop(self.project_name or "", None)      # neues Netz → neue Anordnung
        info: dict[str, Any] = {}
        try:
            info = p._info()
        except Exception:  # noqa: BLE001 - ohne Datenbeschreibung: Standardform
            pass
        shape = [16]
        if isinstance(info.get("input_dim"), int):
            shape = [info["input_dim"]]
        elif isinstance(info.get("in_channels"), int) and isinstance(info.get("input_size"), (list, tuple)):
            shape = [info["in_channels"], *[int(v) for v in info["input_size"]]]
        out = info["output_dim"] if isinstance(info.get("output_dim"), int) and info["output_dim"] > 0 else 1
        if len(shape) == 3:
            nodes = [{"name": "conv1", "layer": {"name": "conv", "out_channels": 16, "kernel_size": 3}},
                     {"name": "act1", "layer": {"name": "activation", "activation": "relu"}},
                     {"name": "pool", "layer": {"name": "global_pool", "kind": "avg"}},
                     {"name": "flat", "layer": {"name": "flatten"}},
                     {"name": "out", "layer": {"name": "linear", "out_features": out}}]
        else:
            nodes = [{"name": "dense1", "layer": {"name": "linear", "out_features": 64}},
                     {"name": "act1", "layer": {"name": "activation", "activation": "gelu"}},
                     {"name": "out", "layer": {"name": "linear", "out_features": out}}]
        p.set("model", {"name": "graph", "inputs": [{"name": "x", "shape": shape}], "nodes": nodes})
        return self.get_graph()

    @staticmethod
    def _graph_to_model_dict(graph: dict[str, Any]) -> dict[str, Any]:
        nodes = []
        for n in graph.get("knoten", []):
            layer = {"name": n["schicht"], **(n.get("einstellungen") or {})}
            node: dict[str, Any] = {"name": n["name"], "layer": layer, "inputs": list(n.get("eingaenge") or [])}
            if n.get("zusammenfuehren") and len(node["inputs"]) > 1:
                node["merge"] = n["zusammenfuehren"]
            if n.get("wiederholen", 1) != 1:
                node["repeat"] = int(n["wiederholen"])
            if n.get("teilt"):
                node["share_weights_with"] = n["teilt"]
            nodes.append(node)
        return {"inputs": graph.get("eingaenge") or [{"name": "x", "shape": [16]}], "nodes": nodes,
                "outputs": list(graph.get("ausgaenge") or [])}

    def validate_graph(self, graph: dict[str, Any]) -> dict[str, Any]:
        """Prüft ein Graph-Dokument: Struktur, Formen je Knoten (Probelauf) und Parameterzahl; zeigt den ersten Fehler."""
        from ...models import build_model

        model_dict = self._graph_to_model_dict(graph)
        problems: list[dict[str, Any]] = []
        shapes: dict[str, Any] = {}
        total = None
        nodes = model_dict["nodes"]
        names = [i["name"] for i in model_dict["inputs"]]
        seen = set(names)
        for n in nodes:
            if n["name"] in seen:
                problems.append({"knoten": n["name"], "text": "Name doppelt vergeben."})
            for src in n["inputs"]:
                if src not in seen:
                    problems.append({"knoten": n["name"], "text": f"Eingang '{src}' ist unbekannt oder kommt erst später."})
            seen.add(n["name"])
        for out in model_dict["outputs"]:
            if out not in seen:
                problems.append({"knoten": out, "text": "Ausgang existiert nicht."})
        if not problems:
            try:
                model = build_model({"name": "graph", "args": model_dict})
                shapes = {k: list(v) for k, v in model.shapes().items()}
                total = sum(q.numel() for q in model.parameters())
            except Exception as exc:  # noqa: BLE001 - Fehlerstelle durch schrittweises Bauen eingrenzen
                culprit, message = None, str(exc)
                for i in range(1, len(nodes) + 1):
                    try:
                        sub = dict(model_dict, nodes=nodes[:i], outputs=[])
                        part = build_model({"name": "graph", "args": sub})
                        shapes.update({k: list(v) for k, v in part.shapes().items()})
                    except Exception as inner:  # noqa: BLE001
                        culprit, message = nodes[i - 1]["name"], str(inner)
                        break
                problems.append({"knoten": culprit, "text": message})
        return jsonable({"ok": not problems, "probleme": problems, "formen": shapes, "parameter": total})

    def set_graph(self, graph: dict[str, Any], layout: dict[str, Any] | None = None) -> dict[str, Any]:
        p = self._require()
        self._guard()
        result = self.validate_graph(graph)
        if not result["ok"]:
            raise EditorError("Der Graph ist nicht gültig: " + "; ".join(
                f"{x.get('knoten') or ''}: {x['text']}" for x in result["probleme"]))
        p.set("model", {"name": "graph", **self._graph_to_model_dict(graph)})
        if layout is not None:
            self.layouts[self.project_name or ""] = layout
        return {**result, "zustand": self.state()}

    # ---------------------------------------------------------------- Analyse
    def hardware(self) -> dict[str, Any]:
        p = self._require()
        from ...memory.hardware import detect
        from ...memory.manager import resolve_device

        hw = detect(resolve_device(p.config.memory.device), self.workdir)
        return jsonable({"geraet": hw.to_dict(), "bericht": p.hardware_report()})

    def memory(self) -> dict[str, Any]:
        rep = self._require().memory_report()
        return jsonable({"text": str(rep), "parameter": rep.parameters, "trainierbar": rep.trainable,
                         "gesamt_bytes": rep.total_bytes, "budget_bytes": rep.budget_bytes, "passt": rep.fits(),
                         "empfehlungen": rep.recommendations})

    def compat(self, apply: bool = False) -> dict[str, Any]:
        if apply:
            self._guard()
        issues = self._require().compat(apply=apply)
        return jsonable({"probleme": [{"grad": i.severity, "pfad": i.path, "text": i.message, "abhilfe": i.fix,
                                       "automatisch": bool(i.auto_fix)} for i in issues]})

    def advice(self) -> list[dict[str, Any]]:
        out = []
        for a in self._require().advise():
            out.append({"schluessel": a.key, "kategorie": a.category, "prioritaet": a.priority, "titel": a.title,
                        "text": a.reason, "effekt": a.effect, "aenderungen": jsonable(a.changes)})
        return out

    def apply_advice(self, keys: list[str] | None) -> dict[str, Any]:
        self._guard()
        done = self._require().apply_advice(keys)
        return {"angewendet": jsonable([str(d) for d in done]), "zustand": self.state()}

    def techniques(self) -> list[dict[str, Any]]:
        from ...techniques import CATEGORIES

        out = []
        for st in self._require().techniques():
            t = st.technique
            cat = CATEGORIES.get(t.category, (t.category, ""))
            out.append({"schluessel": t.key, "titel": t.title, "kategorie": t.category, "kategorie_titel": cat[0],
                        "kategorie_text": cat[1], "zustand": st.status, "pfade": jsonable(st.paths),
                        "stufe": t.level.value, "genutzt_von": t.used_by, "hinweis": t.hint,
                        "tooltip": tooltip_dict(t.tooltip)})
        return out

    def set_technique(self, key: str, state: str) -> dict[str, Any]:
        self._guard()
        changed = self._require().technique(key, state)
        return {"geaendert": jsonable(changed), "zustand": self.state()}

    def catalog(self) -> list[dict[str, Any]]:
        from ...core.catalog import scan_models

        return [m.to_dict() for m in scan_models(self.workdir / "modelle")]

    # ---------------------------------------------------------------- Daten
    def save_upload(self, filename: str, data: bytes, folder: str = "daten", subfolder: str | None = None) -> dict[str, Any]:
        """Datei ablegen. Modelle landen in einem eigenen Unterordner (zusammengehörige Dateien = ein Modell)."""
        if folder not in ("daten", "modelle"):
            raise EditorError("Unbekannter Zielordner.")
        name = safe_name(filename, "datei")
        ext = Path(name).suffix.lower()
        allowed = UPLOAD_EXT if folder == "daten" else MODEL_EXT
        if ext not in allowed:
            raise EditorError(f"Dateityp '{ext}' ist hier nicht erlaubt (erlaubt: {', '.join(sorted(allowed))}).")
        if len(data) > MAX_UPLOAD:
            raise EditorError("Datei zu groß.", 413)
        base = self.workdir / folder
        if folder == "modelle":
            stem = _SHARD.sub("", Path(name).stem) or Path(name).stem
            base = base / safe_name(subfolder or stem, "modell")
        base.mkdir(parents=True, exist_ok=True)
        target = base / name
        atomic_write_bytes(target, data)
        return {"datei": name, "ordner": folder, "unterordner": base.name if folder == "modelle" else None, "bytes": len(data),
                "pfad": str(target)}

    def list_files(self, folder: str = "daten") -> list[dict[str, Any]]:
        if folder not in ("daten", "modelle", "exporte"):
            raise EditorError("Unbekannter Ordner.")
        base = self.workdir / folder
        return [{"name": f.name, "bytes": f.stat().st_size, "geaendert": int(f.stat().st_mtime), "ordner": f.is_dir()}
                for f in sorted(base.iterdir())]

    @staticmethod
    def _delimiter(head: str, ext: str) -> str:
        if ext == ".tsv":
            return "\t"
        counts = {d: head.count(d) for d in (",", ";", "\t", "|")}
        best = max(counts, key=lambda d: counts[d])
        return best if counts[best] else ","

    def preview_file(self, filename: str, rows: int = 8) -> dict[str, Any]:
        """Kopf einer hochgeladenen Datei: Spalten, erste Zeilen, Zeilenzahl (Tabellen) bzw. Textanfang."""
        import csv

        path = self.workdir / "daten" / safe_name(filename)
        if not path.is_file():
            raise EditorError("Datei nicht gefunden.", 404)
        ext = path.suffix.lower()
        out: dict[str, Any] = {"datei": path.name, "bytes": path.stat().st_size, "art": ext.lstrip(".")}
        if ext in (".csv", ".tsv"):
            with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                head = fh.readline()
                delim = self._delimiter(head, ext)
                fh.seek(0)
                reader = csv.reader(fh, delimiter=delim)
                table = []
                for i, row in enumerate(reader):
                    table.append(row)
                    if i >= rows:
                        break
            columns = [c.strip() for c in (table[0] if table else [])]
            body = table[1:]
            kinds = []
            for j in range(len(columns)):
                vals = [r[j].strip() for r in body if j < len(r) and r[j].strip() != ""]
                numeric = bool(vals)
                for v in vals:
                    try:
                        float(v.replace(",", ".") if delim != "," else v)
                    except ValueError:
                        numeric = False
                        break
                kinds.append("zahl" if numeric else "text")
            total = 0
            with path.open("rb") as raw:
                while chunk := raw.read(1 << 20):
                    total += chunk.count(b"\n")
            out.update({"spalten": columns, "typen": kinds, "zeilen": body, "trennzeichen": delim,
                        "anzahl_zeilen": max(0, total - 1), "vorschlag_ziel": columns[-1] if columns else None})
        elif ext in (".txt", ".md", ".json", ".jsonl"):
            out["text"] = path.read_text(encoding="utf-8", errors="replace")[:1200]
        return out

    def use_data_file(self, filename: str, target: str | None = None, task: str | None = None) -> dict[str, Any]:
        """Eine hochgeladene Datei als Datensatz wählen (CSV → Tabelle, TXT → Text)."""
        p = self._require()
        self._guard()
        path = self.workdir / "daten" / safe_name(filename)
        if not path.is_file():
            raise EditorError("Datei nicht gefunden.", 404)
        ext = path.suffix.lower()
        if ext in (".csv", ".tsv"):
            info = self.preview_file(path.name, rows=3)
            cols = info.get("spalten", [])
            if not target:
                raise EditorError("Bitte die Zielspalte angeben (target). Spalten: " + ", ".join(cols))
            if target not in cols:
                raise EditorError(f"Zielspalte '{target}' gibt es nicht. Spalten: " + ", ".join(cols))
            spec: dict[str, Any] = {"name": "csv", "path": str(path), "target": target, "delimiter": info["trennzeichen"]}
            if task and task != "auto":
                spec["task"] = task
            try:
                p.set("data", spec)
            except KIBaukastenError as exc:
                raise EditorError(str(exc)) from exc
        elif ext in (".txt", ".md"):
            p.set("data", {"name": "text", "path": str(path)})
        else:
            raise EditorError(f"Für '{ext}' gibt es keinen automatischen Datensatz – unter Einstellungen → data wählen.")
        return {"daten": p.config.data.name, "zustand": self.state()}

    def example_input(self) -> dict[str, Any]:
        """Ein Beispiel für die Vorhersage-Seite: Text-Aufforderung oder Rohdaten-Zeile als JSON."""
        p = self._require()
        cfg = p.config
        if cfg.data.name in ("text", "instructions") or cfg.model.name == "transformer" and cfg.data.name == "text":
            return {"art": "text", "beispiel": "Es war einmal"}
        if cfg.data.name == "csv":
            try:
                import csv

                args = cfg.data.to_dict().get("args", {})
                path = Path(str(args["path"]))
                target = args.get("target")
                with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                    head = fh.readline()
                    delim = self._delimiter(head, path.suffix.lower())
                    fh.seek(0)
                    reader = csv.DictReader(fh, delimiter=delim)
                    row = next(reader, None)
                if row:
                    return {"art": "zeilen", "beispiel": [{k: _as_number(v) for k, v in row.items() if k != target}]}
            except (OSError, ValueError, KeyError, KIBaukastenError):
                pass
        try:
            example = p._ensure_model().example_input(1)
            import torch

            if isinstance(example, torch.Tensor):
                return {"art": "tensor", "beispiel": jsonable(example.detach().cpu().tolist())}
        except Exception:  # noqa: BLE001 - Beispiel ist nur eine Hilfe
            pass
        return {"art": "unbekannt", "beispiel": None}

    # ---------------------------------------------------------------- Training
    def start_training(self, epochs: int | None = None) -> dict[str, Any]:
        from ...training.logger import LogBackend

        p = self._require()
        self._guard()
        if epochs:
            p.set("training.epochs", int(epochs))
        job = Job("training")
        self.jobs[job.id] = job
        self._busy = job

        class Live(LogBackend):
            def start(self, run, config):
                job.push("start", name=getattr(run, "name", ""))

            def message(self, kind, text):
                job.push("meldung", art_meldung=kind, text=text)

            def metrics(self, step, values, phase):
                job.push("werte", schritt=step, phase=phase, werte={k: v for k, v in values.items()
                                                                     if isinstance(v, (int, float))})

        if not getattr(p, "_editor_logger", False):
            p.add_logger(Live())
            p._editor_logger = True
        else:
            p._loggers[-1] = Live()

        def run() -> None:
            try:
                p.config.training.verbose = False
                p.train()
                job.result = {"letzte_werte": jsonable({k: v for k, v in p.history[-1].items()
                                                         if isinstance(v, (int, float))}) if p.history else {}}
                job.finish("gestoppt" if job.stop_requested else "fertig")
            except Exception as exc:  # noqa: BLE001
                job.finish("fehler", f"{type(exc).__name__}: {exc}")

        threading.Thread(target=run, name=job.id, daemon=True).start()
        return {"auftrag": job.id}

    def stop_job(self, job_id: str) -> dict[str, Any]:
        job = self.jobs.get(job_id)
        if job is None:
            raise EditorError("Auftrag unbekannt.", 404)
        job.stop_requested = True
        trainer = getattr(self.project, "trainer", None)
        if trainer is not None:
            trainer.should_stop = True
            trainer.stop_reason = "user"
        return {"auftrag": job_id, "stoppt": True}

    def job(self, job_id: str, since: int = 0, wait: float = 0.0) -> dict[str, Any]:
        job = self.jobs.get(job_id)
        if job is None:
            raise EditorError("Auftrag unbekannt.", 404)
        return job.since(since, min(wait, 20.0))

    # ---------------------------------------------------------------- Nutzung & Export
    def predict(self, body: dict[str, Any]) -> dict[str, Any]:
        """Vorhersage: ``prompt`` (Text erzeugen), ``frage`` (Frage beantworten) oder ``daten`` (Rohdaten bzw. Tensor-Liste)."""
        p = self._require()
        try:
            if "prompt" in body:
                return {"text": p.generate(str(body["prompt"]), max_new_tokens=int(body.get("max_new_tokens", 60)),
                                           temperature=float(body.get("temperature", 0.8)))}
            if "frage" in body:
                return {"antwort": p.ask(str(body["frage"]))}
            daten = body["daten"]
            try:
                return jsonable(p.predict_raw(daten))
            except KIBaukastenError as exc:
                if "Tensoren" not in str(exc):
                    raise
                return jsonable(p.predict_raw(self._as_tensor(p, daten)))     # ohne gespeicherte Vorverarbeitung: Zahlen als Tensor
        except KIBaukastenError as exc:
            raise EditorError(str(exc)) from exc
        except (RuntimeError, IndexError, ValueError, TypeError) as exc:
            raise EditorError(f"Die Eingabe passt nicht zum Modell: {exc}") from exc

    @staticmethod
    def _as_tensor(project: Any, daten: Any) -> Any:
        import torch

        tensor = torch.as_tensor(daten)
        try:
            reference = project._ensure_model().example_input(1)
            if isinstance(reference, torch.Tensor):
                tensor = tensor.float() if reference.is_floating_point() else tensor.long()
        except Exception:  # noqa: BLE001 - ohne Beispiel: Zahlen als Gleitkomma
            tensor = tensor.float()
        return tensor

    def export(self, fmt: str = "export") -> dict[str, Any]:
        p = self._require()
        self._guard()
        name = safe_name(self.project_name or p.config.name or "modell")
        path = p.export(self.workdir / "exporte" / f"{name}_{fmt}", fmt)
        return {"datei": str(Path(path).name), "pfad": str(path)}

    def model_card(self) -> dict[str, Any]:
        return {"text": self._require().model_card()}

    def targets(self) -> dict[str, Any]:
        p = self._require()
        return {"text": p.deployment_overview()}


__all__ = ["EditorService", "EditorError", "Job", "safe_name", "jsonable"]
