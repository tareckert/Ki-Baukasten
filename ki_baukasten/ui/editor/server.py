"""
ki_baukasten.ui.editor.server
=============================

**Lokaler Webserver des KI-Editors** (nur Standardbibliothek, keine Internet-Ressourcen).

Sicherheit – der Editor kann Dateien anlegen und Training starten, deshalb:

* hört standardmäßig nur auf ``127.0.0.1``; die ``Host``-Kopfzeile muss zum Server passen (Schutz vor DNS-Rebinding);
* **Zugangs-Token**: zufällig bei jedem Start, kommt einmalig als ``?token=`` in der Adresse, wird dann als
  ``HttpOnly``/``SameSite=Strict``-Cookie gesetzt; alle ``/api``-Aufrufe brauchen es (Cookie oder ``X-Editor-Token``);
* schreibende Aufrufe brauchen zusätzlich ``X-Requested-With: ki-editor`` (kein Fremdformular kann das senden) und eine
  passende ``Origin``;
* Dateinamen werden bereinigt, Uploads haben Typ- und Größenbegrenzung und landen nur im Arbeitsordner;
* strenge Content-Security-Policy: Skripte und Stile nur aus dem Editor selbst.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import logging
import mimetypes
import secrets
import socket
import sys
import threading
import urllib.parse
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from ...core.errors import KIBaukastenError
from .service import MAX_UPLOAD, EditorError, EditorService, jsonable

LOG = logging.getLogger("ki_baukasten.editor")
STATIC = Path(__file__).parent / "static"
MAX_JSON = 32 * 2 ** 20
COOKIE = "ki_editor"

CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
       "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")


#: POST-Pfade, die ohne die Dienst-Sperre laufen (dürfen nie auf eine laufende Änderung warten).
_UNLOCKED_POSTS = frozenset({"training/stopp"})


class Router:
    """Ordnet (Methode, Pfad) einer Funktion ``f(body, query) -> JSON`` zu."""

    def __init__(self, service: EditorService):
        s = service
        self.get: dict[str, Callable[[dict, dict], Any]] = {
            "info": lambda b, q: s.info(),
            "presets": lambda b, q: s.presets(),
            "projekte": lambda b, q: s.list_projects(),
            "projekt": lambda b, q: s.state(),
            "konfiguration": lambda b, q: s.config_dict(q.get("geaendert") == "1"),
            "schema": lambda b, q: s.schema(q.get("prefix", ""), q.get("stufe", "expert"), q.get("suche", "")),
            "suche": lambda b, q: s.search(q.get("text", "")),
            "komponenten": lambda b, q: s.components(q.get("art", "layer")),
            "komponente": lambda b, q: s.component_settings(q.get("art", "layer"), q.get("name", "linear"),
                                                            json.loads(q.get("werte") or "{}")),
            "palette": lambda b, q: s.palette(),
            "graph": lambda b, q: s.get_graph(),
            "hardware": lambda b, q: s.hardware(),
            "speicher": lambda b, q: s.memory(),
            "kompatibilitaet": lambda b, q: s.compat(),
            "ratgeber": lambda b, q: s.advice(),
            "techniken": lambda b, q: s.techniques(),
            "katalog": lambda b, q: s.catalog(),
            "dateien": lambda b, q: s.list_files(q.get("ordner", "daten")),
            "datenvorschau": lambda b, q: s.preview_file(q.get("datei", ""), int(q.get("zeilen", 8) or 8)),
            "beispieleingabe": lambda b, q: s.example_input(),
            "auftrag": lambda b, q: s.job(q.get("id", ""), int(q.get("seit", 0) or 0), float(q.get("warten", 0) or 0)),
            "modellkarte": lambda b, q: s.model_card(),
            "zielsysteme": lambda b, q: s.targets(),
        }
        self.post: dict[str, Callable[[dict, dict], Any]] = {
            "projekt/neu": lambda b, q: s.new_project(str(b.get("vorlage", ""))),
            "projekt/laden": lambda b, q: s.load_project(str(b.get("name", ""))),
            "projekt/speichern": lambda b, q: s.save_project(b.get("name")),
            "setzen": lambda b, q: s.set_value(str(b["pfad"]), b.get("wert")),
            "schalter": lambda b, q: s.switch(str(b["pfad"]), str(b["zustand"]), b.get("wert")),
            "rueckgaengig": lambda b, q: s.undo(),
            "wiederholen": lambda b, q: s.redo(),
            "graph/pruefen": lambda b, q: s.validate_graph(b["graph"]),
            "graph/speichern": lambda b, q: s.set_graph(b["graph"], b.get("layout")),
            "graph/frei": lambda b, q: s.to_graph_model(),
            "kompatibilitaet/anwenden": lambda b, q: s.compat(apply=True),
            "ratgeber/anwenden": lambda b, q: s.apply_advice(b.get("schluessel")),
            "technik": lambda b, q: s.set_technique(str(b["schluessel"]), str(b.get("zustand", "an"))),
            "daten/nutzen": lambda b, q: s.use_data_file(str(b["datei"]), b.get("ziel"), b.get("aufgabe")),
            "training/start": lambda b, q: s.start_training(b.get("epochen")),
            "training/stopp": lambda b, q: s.stop_job(str(b.get("id", ""))),
            "vorhersage": lambda b, q: s.predict(b),
            "export": lambda b, q: s.export(str(b.get("format", "export"))),
        }


def make_handler(service: EditorService, token: str, port_of: Callable[[], int]) -> type:
    router = Router(service)
    token_bytes = token.encode()
    static_files = {f.name for f in STATIC.iterdir() if f.is_file()} if STATIC.exists() else set()

    class Handler(BaseHTTPRequestHandler):
        server_version = "KI-Editor"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            LOG.debug("%s " + fmt, self.address_string(), *args)

        # ---------------------------------------------------------------- Antworten
        def _headers(self, code: int, ctype: str, length: int, extra: dict[str, str] | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(length))
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()

        def _json(self, code: int, payload: Any) -> None:
            data = json.dumps(jsonable(payload), ensure_ascii=False, allow_nan=False).encode()
            self._headers(code, "application/json; charset=utf-8", len(data))
            self.wfile.write(data)

        def _text(self, code: int, text: str, ctype: str = "text/plain; charset=utf-8") -> None:
            data = text.encode()
            self._headers(code, ctype, len(data))
            self.wfile.write(data)

        # ---------------------------------------------------------------- Prüfungen
        def _host_ok(self) -> bool:
            host = (self.headers.get("Host") or "").lower()
            port = port_of()
            return host in (f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}") or (
                getattr(self.server, "allow_any_host", False))

        def _token_ok(self, query: dict[str, str]) -> bool:
            given = self.headers.get("X-Editor-Token") or ""
            if not given:
                for part in (self.headers.get("Cookie") or "").split(";"):
                    name, _, value = part.strip().partition("=")
                    if name == COOKIE:
                        given = value
            return bool(given) and hmac.compare_digest(given.encode(), token_bytes)

        def _origin_ok(self) -> bool:
            origin = self.headers.get("Origin")
            if not origin:
                return True
            host = urllib.parse.urlsplit(origin).netloc.lower()
            return host == (self.headers.get("Host") or "").lower()

        # ---------------------------------------------------------------- GET
        def do_GET(self) -> None:  # noqa: N802 - http.server-Schnittstelle
            parts = urllib.parse.urlsplit(self.path)
            query = {k: v[-1] for k, v in urllib.parse.parse_qs(parts.query).items()}
            path = parts.path.strip("/")
            if not self._host_ok():
                return self._text(403, "Unbekannter Host.")
            if path == "" and "token" in query:                       # erster Aufruf: Token → Cookie, Adresse säubern
                if hmac.compare_digest(query["token"].encode(), token_bytes):
                    self._headers(302, "text/plain", 0, {
                        "Location": "/", "Set-Cookie": f"{COOKIE}={token}; HttpOnly; SameSite=Strict; Path=/"})
                    return None
                return self._text(401, "Token ungültig.")
            if not self._token_ok(query):
                return self._text(401, "Zugriff nur mit Token: die vollständige Adresse (mit ?token=…) aus dem Terminal "
                                       "öffnen.")
            try:
                if path.startswith("api/"):
                    fn = router.get.get(path[4:])
                    if fn is None:
                        return self._json(404, {"fehler": f"Unbekannter Pfad '/{path}'."})
                    return self._json(200, fn({}, query))
                name = "index.html" if path == "" else path.removeprefix("static/")
                if name not in static_files:
                    return self._json(404, {"fehler": "Nicht gefunden."})
                ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
                if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                    ctype += "; charset=utf-8"
                data = (STATIC / name).read_bytes()
                self._headers(200, ctype, len(data))
                self.wfile.write(data)
                return None
            except Exception as exc:  # noqa: BLE001
                return self._failure(exc)

        # ---------------------------------------------------------------- POST
        def do_POST(self) -> None:  # noqa: N802
            parts = urllib.parse.urlsplit(self.path)
            query = {k: v[-1] for k, v in urllib.parse.parse_qs(parts.query).items()}
            path = parts.path.strip("/")
            if not self._host_ok():
                return self._text(403, "Unbekannter Host.")
            if not self._token_ok(query):
                return self._json(401, {"fehler": "Token fehlt oder ist falsch."})
            if self.headers.get("X-Requested-With") != "ki-editor" or not self._origin_ok():
                return self._json(403, {"fehler": "Anfrage nicht erlaubt (Herkunft/Kopfzeile)."})
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._json(400, {"fehler": "Ungültige Content-Length."})
            upload = path == "api/hochladen"
            if length < 0 or length > (MAX_UPLOAD if upload else MAX_JSON):
                self.close_connection = True
                return self._json(413, {"fehler": "Anfrage zu groß."})
            try:
                raw = self.rfile.read(length) if length else b""
                if upload:
                    with service.lock:
                        saved = service.save_upload(query.get("name", "datei"), raw, query.get("ordner", "daten"),
                                                    query.get("unterordner"))
                    return self._json(200, saved)
                body = json.loads(raw or b"{}")
                if not isinstance(body, dict):
                    raise EditorError("Erwartet wird ein JSON-Objekt.")
                name = path.removeprefix("api/") if path.startswith("api/") else ""
                fn = router.post.get(name) if name else None
                if fn is None:
                    return self._json(404, {"fehler": f"Unbekannter Pfad '/{path}'."})
                # Ändernde Anfragen nacheinander ausführen: Der Server bedient Anfragen parallel, ein Browser schickt
                # bei schnellem Tippen mehrere „setzen“ gleichzeitig – ohne Sperre könnten sich Verlauf und Zustand
                # gegenseitig überschreiben. Nur „Training stoppen“ darf nie warten.
                with (contextlib.nullcontext() if name in _UNLOCKED_POSTS else service.lock):
                    result = fn(body, query)
                return self._json(200, result)
            except json.JSONDecodeError as exc:
                return self._json(400, {"fehler": f"Ungültiges JSON: {exc}"})
            except KeyError as exc:
                return self._json(400, {"fehler": f"Feld {exc} fehlt."})
            except Exception as exc:  # noqa: BLE001
                return self._failure(exc)

        def _failure(self, exc: Exception) -> None:
            if isinstance(exc, EditorError):
                return self._json(exc.status, {"fehler": str(exc)})
            if isinstance(exc, (KIBaukastenError, ValueError, TypeError)):
                return self._json(400, {"fehler": str(exc)})
            if isinstance(exc, (BrokenPipeError, ConnectionResetError, socket.timeout)):
                return None
            error_id = uuid.uuid4().hex[:12]
            LOG.exception("Fehler %s bei %s", error_id, self.path)
            return self._json(500, {"fehler": f"Interner Fehler (Kennung {error_id}).", "fehler_id": error_id})

    return Handler


class EditorServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Abgebrochene Verbindungen (Browser-Tab zu, Seite neu geladen) sind normal und keine Meldung wert."""
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, socket.timeout)):
            LOG.debug("Verbindung von %s abgebrochen: %s", client_address, exc)
            return
        LOG.exception("Unerwarteter Fehler bei Anfrage von %s", client_address)


def create_editor(workdir: str | Path = "editor_projekte", host: str = "127.0.0.1", port: int = 0,
                  token: str | None = None, warm_up: bool = True) -> tuple[EditorServer, EditorService, str]:
    """Server + Dienst + Token bauen (ohne zu starten). ``warm_up``: schwere Pakete schon im Hintergrund laden."""
    from ...core.offline import set_offline

    set_offline(True)                                      # der Editor lädt von sich aus nichts nach; Projekte können es ändern
    service = EditorService(workdir)
    if warm_up:
        service.warm_up()
    token = token or secrets.token_urlsafe(24)
    holder: dict[str, EditorServer] = {}
    handler = make_handler(service, token, lambda: holder["s"].server_address[1])
    server = EditorServer((host, port), handler)
    holder["s"] = server
    if host not in ("127.0.0.1", "localhost", "::1"):
        server.allow_any_host = True                       # bewusst geöffnet (--host): Host-Prüfung entfällt
    return server, service, token


def run_editor(workdir: str | Path = "editor_projekte", host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True,
               token: str | None = None) -> None:
    """Startet den Editor und blockiert bis Strg+C."""
    server, service, token = create_editor(workdir, host, port, token)
    url = f"http://{host if host != '0.0.0.0' else '127.0.0.1'}:{server.server_address[1]}/?token={token}"
    print("KI-Editor läuft – diese Adresse im Browser öffnen (enthält das Zugangs-Token):", flush=True)
    print(f"  {url}", flush=True)
    print(f"  Arbeitsordner: {service.workdir}   (beenden mit Strg+C)", flush=True)
    if host not in ("127.0.0.1", "localhost", "::1"):
        print("  ⚠ Der Editor ist im Netzwerk erreichbar – nur in vertrauenswürdigen Netzen und niemals ins Internet stellen.",
              flush=True)
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nEditor beendet.")
    finally:
        server.server_close()


__all__ = ["create_editor", "run_editor", "EditorServer", "make_handler", "Router"]
