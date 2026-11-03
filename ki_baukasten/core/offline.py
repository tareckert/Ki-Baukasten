"""
ki_baukasten.core.offline
=========================

**Offline-Betrieb** – nach der Installation läuft der Baukasten ohne Internet, und es verlässt nichts den Rechner.

======================  ======================================================================================
Baustein                Wirkung
======================  ======================================================================================
``runtime.offline``     Modelle, Tokenizer und Daten nur aus lokalen Dateien; Online-Protokollierung
                        (W&B, entfernte MLflow-Server) wird gesperrt bzw. auf lokale Dateien umgestellt;
                        ``HF_HUB_OFFLINE``, ``TRANSFORMERS_OFFLINE`` … werden gesetzt.
``runtime.network_guard``  harte Sperre auf Socket-Ebene: ``lokal`` (nur dieser Rechner) oder ``lan`` (zusätzlich
                        private Netze, z. B. für verteiltes Training). Jede andere Verbindung – auch DNS-Abfragen –
                        wird mit ``OfflineError`` abgelehnt, bevor ein Paket gesendet wird.
``allow_network()``     bewusste, zeitlich begrenzte Ausnahme (z. B. einmaliger Modell-Download).
======================  ======================================================================================

Es gibt keine automatischen Updates, keine Telemetrie und keinen Online-Marktplatz: Netzwerkzugriffe passieren nur,
wenn man sie ausdrücklich erlaubt.
"""

from __future__ import annotations

import contextlib
import ipaddress
import os
import socket
import threading
from pathlib import Path
from typing import Any, Iterator

from .config import BaseConfig, Param
from .errors import KIBaukastenError
from .tooltip import Level, T


class OfflineError(KIBaukastenError, ConnectionError):
    """Ein Netzwerkzugriff wurde im Offline-Modus abgelehnt."""


class RuntimeConfig(BaseConfig):
    __title__ = "Laufzeit & Offline-Betrieb"
    __tooltip__ = T(
        "Wie der Baukasten mit Netzwerk, Dateien und Zwischenspeichern umgeht.",
        "Nach der Installation arbeitet alles lokal; nichts wird nachgeladen oder übertragen.",
        "Immer – besonders für Rechner ohne Internet und für sensible Daten.",
    )
    offline = Param(True, tooltip=T(
        "Offline-Modus: Modelle/Tokenizer nur aus lokalen Dateien, Online-Protokollierung gesperrt, Bibliotheken auf "
        "Offline gestellt (HF_HUB_OFFLINE, TRANSFORMERS_OFFLINE, WANDB_MODE=offline …).",
        "Verhindert versehentliche Downloads und Datenabfluss; alle Funktionen bleiben nutzbar.",
        "an (Standard). Aus nur für bewusste Downloads oder Online-Protokollierung."), off=False, on=True)
    network_guard = Param("aus", choices={
        "aus": "keine Sperre (nur die Offline-Regeln der einzelnen Bausteine)",
        "lan": "harte Sperre: nur dieser Rechner und private Netze (verteiltes Training im LAN bleibt möglich)",
        "lokal": "harte Sperre: nur dieser Rechner (127.0.0.1, ::1)",
    }, level=Level.ADVANCED, tooltip=T(
        "Sperrt Netzwerkverbindungen auf Socket-Ebene – auch für Bibliotheken von Drittanbietern.",
        "Garantiert, dass nichts nach außen geht, selbst wenn eine Bibliothek es versucht.",
        "Sensible Daten, Tests, abgeschottete Rechner."), on="lan")
    cache_dir = Param(None, type=str, nullable=True, level=Level.ADVANCED, tooltip=T(
        "Ordner für Zwischenspeicher (Tokenisierung, Auto-Tuner, Messwerte). None = ~/.cache/ki_baukasten.",
        "Alles Wiederverwendbare liegt an einem auffindbaren Ort.", "Portable Installation: Ordner neben dem Projekt."))
    models_dir = Param("modelle", level=Level.ADVANCED, tooltip=T(
        "Lokaler Modellordner (Modellkatalog): Gewichte, Tokenizer, Konfigurationen.",
        "Eine lokale Bibliothek ohne Konto und ohne Modell-Hub.", "Ein Ordner pro Rechner oder Projekt."))
    events_file = Param(None, type=str, nullable=True, level=Level.ADVANCED, tooltip=T(
        "JSONL-Datei, in die alle Ereignisse des Ereignisbusses (Training, Suche, Ablauf) geschrieben werden.",
        "Ein lückenloses, maschinenlesbares Protokoll dessen, was der Baukasten getan hat – ohne Logger-Einstellungen.",
        "Nachvollziehbarkeit, eigene Auswertungen.", ), on="ereignisse.jsonl")
    trust_remote_code = Param(False, level=Level.EXPERT, tooltip=T(
        "Python-Code aus importierten Modellordnern ausführen lassen (Hugging Face 'trust_remote_code').",
        "Standardmäßig wird nie fremder Code ausgeführt – nur Gewichte werden gelesen.",
        "Nur bei Modellen aus vertrauenswürdiger Quelle."))
    plugins = Param([], item_type=str, level=Level.ADVANCED, tooltip=T(
        "Erweiterungspakete (Entry Point 'ki_baukasten.plugins'), die vor dem Bauen geladen werden – nur diese.",
        "Eigene Bausteine aus installierten Paketen nutzen; eine Freigabeliste statt automatischen Ladens.",
        "Firmen-/Forschungsbausteine als Paket; Übersicht: python -m ki_baukasten plugins.",
        "Python-Module ohne Entry Point lädt nur load_plugins(..., allow_modules=True) – nie eine Projektdatei."))


# ---------------------------------------------------------------------------------------------- Zustand
_LOCK = threading.RLock()
_state: dict[str, Any] = {"offline": False, "guard": "aus", "orig": None, "trust_code": False}

#: Umgebungsvariablen, die Bibliotheken auf Offline stellen (nichts davon überschreibt eine bewusste Nutzerangabe).
OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "WANDB_MODE": "offline",
    "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "ANONYMIZED_TELEMETRY": "False",
}


def is_offline() -> bool:
    return bool(_state["offline"])


def trust_remote_code_allowed() -> bool:
    """Hat das Projekt (``runtime.trust_remote_code``) fremden Modell-Code allgemein erlaubt?"""
    return bool(_state["trust_code"])


def set_offline(enabled: bool = True, *, env: bool = True) -> None:
    """Schaltet den Offline-Modus (und passend die Umgebungsvariablen)."""
    with _LOCK:
        _state["offline"] = bool(enabled)
        if env and enabled:
            for key, value in OFFLINE_ENV.items():
                os.environ.setdefault(key, value)          # eine bewusste Nutzereinstellung gewinnt


def require_network(what: str) -> None:
    """Am Anfang jeder Funktion aufrufen, die ins Netz müsste – im Offline-Modus ein klarer Fehler."""
    if _state["offline"]:
        raise OfflineError(f"{what} braucht Netzwerkzugriff, aber runtime.offline ist an. Lokale Dateien nutzen oder "
                           f"für diesen einen Vorgang `with allow_network():` bzw. runtime.offline = False setzen.")


@contextlib.contextmanager
def allow_network() -> Iterator[None]:
    """Erlaubt Netzwerkzugriffe nur innerhalb des Blocks (Offline-Modus und Socket-Sperre pausieren)."""
    with _LOCK:
        was, guard = _state["offline"], _state["guard"]
        _state["offline"] = False
        _uninstall_guard()
    try:
        yield
    finally:
        with _LOCK:
            _state["offline"] = was
            if guard != "aus":
                _install_guard(guard)


# ---------------------------------------------------------------------------------------------- Adressen
def is_local_host(host: str, lan: bool = False) -> bool:
    """Ist ``host`` dieser Rechner (und bei ``lan`` auch ein privates Netz)? Namen außer ``localhost`` gelten als
    extern – sie zu prüfen hieße, sie aufzulösen, also eine Netzwerkabfrage zu stellen."""
    host = str(host).strip("[]")
    if host in ("localhost", "localhost.localdomain", ""):
        return True
    try:
        ip = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return False
    if ip.is_loopback:
        return True
    return bool(lan and (ip.is_private or ip.is_link_local))


def _check(address: Any, mode: str, what: str) -> None:
    if isinstance(address, (str, bytes)):               # Unix-Socket / Pfad: lokal
        return
    host = address[0] if isinstance(address, tuple) and address else address
    if isinstance(host, bytes):
        host = host.decode(errors="ignore")
    if not is_local_host(str(host), lan=(mode == "lan")):
        raise OfflineError(f"{what} nach '{host}' blockiert: runtime.network_guard = '{mode}' erlaubt nur "
                           f"{'diesen Rechner und private Netze' if mode == 'lan' else 'diesen Rechner'}.")


def _install_guard(mode: str) -> None:
    if _state["orig"] is not None:
        _uninstall_guard()
    orig = (socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo)

    def connect(self: socket.socket, address: Any) -> Any:
        _check(address, mode, "Verbindung")
        return orig[0](self, address)

    def connect_ex(self: socket.socket, address: Any) -> Any:
        _check(address, mode, "Verbindung")
        return orig[1](self, address)

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host is not None and not is_local_host(str(host), lan=(mode == "lan")):
            raise OfflineError(f"Namensauflösung für '{host}' blockiert (runtime.network_guard = '{mode}').")
        return orig[2](host, *args, **kwargs)

    socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo = connect, connect_ex, getaddrinfo
    _state["orig"], _state["guard"] = orig, mode


def _uninstall_guard() -> None:
    orig = _state["orig"]
    if orig is not None:
        socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo = orig
        _state["orig"] = None
    _state["guard"] = "aus"


def set_network_guard(mode: str = "aus") -> None:
    """``aus`` | ``lan`` | ``lokal`` – harte Sperre auf Socket-Ebene (wirkt für den ganzen Prozess)."""
    if mode not in ("aus", "lan", "lokal"):
        raise ValueError(f"Unbekannter Modus '{mode}' (aus | lan | lokal).")
    with _LOCK:
        if mode == "aus":
            _uninstall_guard()
        else:
            _install_guard(mode)


@contextlib.contextmanager
def network_guard(mode: str = "lan") -> Iterator[None]:
    """Sperre nur innerhalb des Blocks (z. B. in Tests: ``with network_guard("lokal"): …``)."""
    with _LOCK:
        previous = _state["guard"]
    set_network_guard(mode)
    try:
        yield
    finally:
        set_network_guard(previous)


def current_guard() -> str:
    return _state["guard"]


_STRENGTH = {"aus": 0, "lan": 1, "lokal": 2}


def apply_runtime(cfg: RuntimeConfig) -> None:
    """Übernimmt ``runtime.*`` für den Prozess (``Project`` ruft das beim Anlegen/Bauen/Trainieren/Bereitstellen auf).

    Die Socket-Sperre kann ein Projekt nur **verschärfen**, nie lockern – ein später angelegtes Projekt mit
    ``network_guard = "aus"`` hebt also keine bestehende Sperre auf (das geht nur ausdrücklich über
    ``set_network_guard("aus")`` oder ``allow_network()``).
    """
    set_offline(cfg.offline)
    _state["trust_code"] = bool(cfg.trust_remote_code)
    if _STRENGTH[cfg.network_guard] > _STRENGTH[current_guard()]:
        set_network_guard(cfg.network_guard)
    if cfg.plugins:
        from .plugins import load_plugins

        load_plugins(cfg.plugins)                  # nur Entry Points (Freigabeliste), siehe core.plugins


def is_remote_uri(uri: str | None) -> bool:
    """Zeigt ``uri`` auf einen entfernten Dienst (http, https, s3, databricks …)? Dateipfade und ``file:``/``sqlite:`` nicht."""
    if not uri:
        return False
    low = str(uri).strip().lower()
    for scheme in ("http://", "https://", "s3://", "gs://", "wasbs://", "abfss://", "databricks", "ftp://", "ssh://"):
        if low.startswith(scheme):
            host = low.split("://", 1)[-1].split("/", 1)[0].split("@")[-1].split(":", 1)[0] if "://" in low else ""
            return not (host and is_local_host(host, lan=False))
    return False


# ---------------------------------------------------------------------------------------------- Zwischenspeicher
def cache_root(cfg: RuntimeConfig | None = None) -> Path:
    """Zentraler Zwischenspeicher (``runtime.cache_dir`` bzw. ``$XDG_CACHE_HOME/ki_baukasten``)."""
    if cfg is not None and cfg.cache_dir:
        root = Path(cfg.cache_dir).expanduser()
    else:
        base = os.environ.get("KI_BAUKASTEN_CACHE") or os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
        root = Path(base).expanduser() / ("" if os.environ.get("KI_BAUKASTEN_CACHE") else "ki_baukasten")
    root.mkdir(parents=True, exist_ok=True)
    return root


def cache_path(kind: str, cfg: RuntimeConfig | None = None) -> Path:
    """Unterordner je Art (``tokenisierung``, ``tuner``, ``messungen`` …)."""
    path = cache_root(cfg) / kind
    path.mkdir(parents=True, exist_ok=True)
    return path
