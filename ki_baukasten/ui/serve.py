"""
ki_baukasten.ui.serve
=====================

**Bereitstellung per HTTP** – ein kleiner Web-Server aus der Standardbibliothek (``http.server``),
damit Apps, Webseiten und andere Programme die KI nutzen können::

    python -m ki_baukasten bereitstellen ausgaben/meine_ki --port 8000

=================  =====  ======================================================================
Pfad               Art    Inhalt
=================  =====  ======================================================================
/                  GET    kleine Testseite im Browser (mit Feld für den API-Schlüssel)
/info              GET    Name, Aufgabe, erwartete Eingaben (Spalten, Klassen …)
/gesundheit        GET    {"status": "ok"} (für Überwachung/Load-Balancer)
/vorhersage        POST   {"daten": [...]} → Vorhersagen mit Wahrscheinlichkeit/Unsicherheit
/frage             POST   {"frage": "..."} → {"antwort": "..."} (Instruction-Modelle)
/generieren        POST   {"prompt": "...", "max_new_tokens": 50} → {"text": "..."} (Sprachmodelle)
=================  =====  ======================================================================

``daten`` je nach Modell: Tabellenzeilen (dicts mit Spaltennamen), Texte, Bilder/WAV als Base64
(``{"base64": "..."}``) oder fertige Zahlenlisten (Tensoren). Dateipfade werden aus
Sicherheitsgründen über HTTP **nicht** angenommen. Standard: nur lokal erreichbar
(``127.0.0.1`` bzw. ``::1``); im Netzwerk nur mit ``api_key`` (Kopfzeile ``X-API-Key``).

Schutz im Betrieb (``deployment.server``): Zeitlimit je Verbindung, Höchstzahl gleichzeitiger Verbindungen
(darüber 503), Anfragen je Minute und Absender (darüber 429), Wartezeit aufs Modell (darüber 503), gemeinsame
Obergrenzen für Tokens und Beams, Schlüsselvergleich in konstanter Zeit, Fehlermeldungen ohne Interna (mit
Fehler-ID im Protokoll) und ein Zugriffsprotokoll über den Logger ``ki_baukasten.serve``.
"""

from __future__ import annotations

import base64
import collections
import hmac
import itertools
import html
import json
import logging
import math
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import torch

LOG = logging.getLogger("ki_baukasten.serve")

_PAGE = """<!doctype html><html lang="de"><meta charset="utf-8"><title>{name}</title>
<body style="font-family:sans-serif;max-width:48rem;margin:2rem auto;padding:0 1rem">
<h1>{name}</h1><p>{desc}</p><p>Eingabe: <b>{kind}</b>. Beispiel für <code>POST /{route}</code>:</p>
<textarea id="t" rows="8" style="width:100%">{example}</textarea><br>
<label>API-Schlüssel (falls nötig): <input id="k" type="password" autocomplete="off"></label>
<button onclick="go()">Senden</button><pre id="o"></pre>
<script>
async function go(){{const h={{'Content-Type':'application/json'}};const k=document.getElementById('k').value;
if(k)h['X-API-Key']=k;const r=await fetch('/{route}',{{method:'POST',headers:h,
body:document.getElementById('t').value}});document.getElementById('o').textContent=await r.text();}}
</script></body></html>"""

_LOCAL = ("127.0.0.1", "localhost", "::1")


def jsonable(obj: Any) -> Any:
    """Tensoren & Co. in JSON-Werte umwandeln; NaN und ±∞ werden zu ``null`` (striktes JSON)."""
    if isinstance(obj, torch.Tensor):
        return jsonable(obj.detach().cpu().tolist())
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _decode_items(items: list[Any], kind: str) -> list[Any]:
    out = []
    for it in items:
        if isinstance(it, dict) and "base64" in it:
            out.append(base64.b64decode(it["base64"]))
        elif kind in ("bild", "audio") and isinstance(it, str):
            raise ValueError("Bilder/Audio bitte als {\"base64\": \"…\"} senden – Dateipfade sind über HTTP gesperrt.")
        else:
            out.append(it)
    return out


def _oa_error(exc: Exception) -> dict[str, Any]:
    from .openai_api import error_body

    return error_body(str(exc), getattr(exc, "kind", "invalid_request_error"))


class Busy(RuntimeError):
    """Das Modell ist länger als ``queue_timeout_s`` belegt."""


class Service:
    """Die Logik hinter dem Server (ohne HTTP – auch direkt testbar)."""

    def __init__(self, project: Any, max_batch: int = 256):
        from ..data.artifacts import kind_of

        self.project = project
        self.max_batch = max_batch
        self.info = project._info()
        self.kind = kind_of(self.info)
        self.lock = threading.Lock()          # ein Modell, viele Anfragen: nacheinander rechnen
        sc = project.config.deployment.server
        self.limits = {"max_new_tokens": sc.max_new_tokens, "num_beams": sc.max_beams}
        self.queue_timeout = sc.queue_timeout_s

    def _run(self, fn: Any, *args: Any, **kw: Any) -> Any:
        if not self.lock.acquire(timeout=self.queue_timeout):
            raise Busy(f"Modell ist ausgelastet (länger als {self.queue_timeout:g} s belegt) – später erneut versuchen.")
        try:
            return fn(*args, **kw)
        finally:
            self.lock.release()

    def describe(self) -> dict[str, Any]:
        cfg = self.project.config
        prep = self.info.get("preprocessor")
        return jsonable({"name": cfg.name, "beschreibung": cfg.description, "modell": cfg.model.name,
                         "eingabe": self.kind, "aufgabe": self.info.get("task"),
                         "klassen": self.info.get("label_names"),
                         "spalten": prep.input_columns if prep is not None else None,
                         "vorhersage_einstellungen": cfg.inference.to_dict(only_changed=True),
                         "grenzen": self.limits})

    def predict(self, body: dict[str, Any]) -> dict[str, Any]:
        items = body.get("daten", body.get("inputs"))
        if items is None:
            raise ValueError("Feld 'daten' fehlt.")
        if not isinstance(items, list):
            items = [items]
        if len(items) > self.max_batch:
            raise ValueError(f"Zu viele Beispiele ({len(items)} > {self.max_batch}).")
        numeric = bool(items) and all(isinstance(i, list) for i in items) and self.kind not in ("tabelle",)
        if self.kind == "tensor" or numeric:                 # fertige Zahlenlisten
            tokens = self.info.get("vocab_size") is not None and self.kind != "bild"
            x: Any = torch.tensor(items, dtype=torch.long if tokens else torch.float32)
        else:
            x = _decode_items(items, self.kind)
        out = self._run(self.project.predict_raw, x)
        if body.get("kompakt"):
            out.pop("wahrscheinlichkeiten", None)
        return jsonable(out)

    def _generation_options(self, body: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
        """Erlaubte Generierungs-Optionen prüfen und auf die Obergrenzen kappen (gleich für alle Endpunkte)."""
        spec = {"max_new_tokens": (int, 1, self.limits["max_new_tokens"]), "num_beams": (int, 1, self.limits["num_beams"]),
                "temperature": (float, 0.0, 10.0), "top_k": (int, 0, 10_000), "top_p": (float, 0.0, 1.0),
                "no_repeat_ngram_size": (int, 0, 16)}
        opts: dict[str, Any] = {}
        for k in keys:
            if k not in body or body[k] is None:
                continue
            kind, lo, hi = spec[k]
            value = body[k]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or \
                    (kind is int and float(value) != int(value)) or not math.isfinite(float(value)):
                raise ValueError(f"'{k}' muss eine Zahl sein ({kind.__name__}).")
            opts[k] = min(max(kind(value), lo), hi)
        opts["max_new_tokens"] = min(opts.get("max_new_tokens", 50), self.limits["max_new_tokens"])
        return opts

    def ask(self, body: dict[str, Any]) -> dict[str, Any]:
        q = body.get("frage")
        if not isinstance(q, str):
            raise ValueError("Feld 'frage' (Text) fehlt.")
        opts = self._generation_options(body, ("max_new_tokens", "temperature", "num_beams"))
        return {"antwort": self._run(self.project.ask, q, **opts)}

    def generate(self, body: dict[str, Any]) -> dict[str, Any]:
        prompt = body.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError("Feld 'prompt' (Text) fehlt.")
        opts = self._generation_options(body, ("max_new_tokens", "temperature", "top_k", "top_p", "num_beams",
                                               "no_repeat_ngram_size"))
        return {"text": self._run(self.project.generate, prompt, **opts)}

    def example(self) -> tuple[str, str]:
        if self.kind == "anweisung":
            return "frage", json.dumps({"frage": "Was ist 2 plus 3?"}, ensure_ascii=False)
        if self.kind == "sprachmodell":
            return "generieren", json.dumps({"prompt": "Der", "max_new_tokens": 40}, ensure_ascii=False)
        if self.kind == "tabelle":
            cols = self.info["preprocessor"].input_columns
            return "vorhersage", json.dumps({"daten": [dict.fromkeys(cols, "")]}, ensure_ascii=False, indent=1)
        if self.kind == "text":
            return "vorhersage", json.dumps({"daten": ["Ein Beispieltext."]}, ensure_ascii=False)
        return "vorhersage", json.dumps({"daten": [{"base64": "…"}]} if self.kind in ("bild", "audio") else
                                        {"daten": [[0.0]]})


class RateLimiter:
    """Höchstens ``per_minute`` Anfragen je Absender in einem gleitenden 60-s-Fenster."""

    def __init__(self, per_minute: int | None):
        self.per_minute = per_minute
        self.hits: dict[str, collections.deque] = collections.defaultdict(collections.deque)
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.per_minute is None:
            return True
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > 60.0:
                q.popleft()
            if len(q) >= self.per_minute:
                return False
            q.append(now)
            if len(self.hits) > 10_000:                     # Speicher begrenzen: leere Einträge verwerfen
                for k in [k for k, v in self.hits.items() if not v]:
                    del self.hits[k]
            return True


def make_handler(service: Service, api_key: str | None = None, max_body: int = 16 * 2**20,
                 timeout: float = 30.0, limiter: RateLimiter | None = None, access_log: bool = True) -> type:
    routes = {"vorhersage": service.predict, "predict": service.predict, "frage": service.ask,
              "generieren": service.generate, "generate": service.generate}
    limiter = limiter or RateLimiter(None)
    key_bytes = api_key.encode() if api_key is not None else None
    adapters: dict[str, Any] = {}                             # OpenAI-Adapter wird erst bei der ersten /v1-Anfrage gebaut

    def openai() -> Any:
        if "a" not in adapters:
            from .openai_api import OpenAIAdapter

            sc = service.project.config.deployment.server
            adapters["a"] = OpenAIAdapter(service.project, max_queue=sc.max_connections, max_new_tokens=sc.max_new_tokens)
        return adapters["a"]

    class Handler(BaseHTTPRequestHandler):
        server_version = "KI-Baukasten"

        def setup(self) -> None:
            self.timeout = timeout                    # Socket-Zeitlimit für Lesen/Schreiben
            self._t0 = time.monotonic()
            super().setup()

        def log_message(self, fmt: str, *args: Any) -> None:
            if access_log:
                LOG.info("%s %s", self.address_string(), fmt % args)

        def log_request(self, code: Any = "-", size: Any = "-") -> None:
            if access_log:
                LOG.info("%s \"%s\" %s %.0f ms", self.address_string(), self.requestline, code,
                         (time.monotonic() - getattr(self, "_t0", time.monotonic())) * 1000)

        def _send(self, code: int, payload: Any, content_type: str = "application/json") -> None:
            data = payload.encode() if isinstance(payload, str) else json.dumps(
                jsonable(payload), ensure_ascii=False, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            if key_bytes is None:
                return True
            given = self.headers.get("X-API-Key") or ""
            if not given:                                    # OpenAI-Clients senden „Authorization: Bearer <Schlüssel>“
                auth = self.headers.get("Authorization", "")
                given = auth[7:] if auth.lower().startswith("bearer ") else ""
            return hmac.compare_digest(given.encode(), key_bytes)   # konstante Zeit: kein Erraten Zeichen für Zeichen

        def _allowed(self) -> bool:
            if not self._authorized():
                self._send(401, {"fehler": "API-Schlüssel fehlt oder ist falsch (Kopfzeile X-API-Key)."})
                return False
            sender = self.headers.get("X-API-Key") or self.headers.get("Authorization") or self.client_address[0]
            if not limiter.allow(str(sender)):
                self._send(429, {"fehler": "Zu viele Anfragen – bitte kurz warten."})
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802 - http.server-Schnittstelle
            path = self.path.split("?", 1)[0].strip("/")
            if path in ("gesundheit", "health"):
                return self._send(200, {"status": "ok"})
            if path == "":
                route, example = service.example()
                if self._authorized():
                    cfg = service.project.config
                    name, desc = cfg.name, cfg.description or ""
                else:                                         # ohne Schlüssel: keine Projektangaben preisgeben
                    name, desc = "KI-Baukasten-Dienst", "API-Schlüssel unten eingeben."
                return self._send(200, _PAGE.format(name=html.escape(name), desc=html.escape(desc),
                                                    kind=html.escape(service.kind), route=html.escape(route),
                                                    example=html.escape(example)), "text/html")
            if not self._allowed():
                return None
            if path == "info":
                return self._send(200, service.describe())
            if path == "v1/models":
                try:
                    return self._send(200, openai().models())
                except ValueError as exc:
                    return self._send(getattr(exc, "status", 400), _oa_error(exc))
            return self._send(404, {"fehler": f"Unbekannter Pfad '/{html.escape(path)}'."})

        def _read_json(self, max_body: int) -> dict[str, Any]:
            raw = self.headers.get("Content-Length")
            try:
                length = int(raw) if raw is not None else 0
            except ValueError:
                raise ValueError("Ungültige Kopfzeile Content-Length.") from None
            if length < 0:
                raise ValueError("Ungültige Kopfzeile Content-Length.")
            if length > max_body:
                raise OverflowError("Anfrage zu groß.")
            body = json.loads((self.rfile.read(length) if length else b"") or b"{}")
            if not isinstance(body, dict):
                raise ValueError("Erwartet wird ein JSON-Objekt.")
            return body

        def _openai_post(self, chat: bool, max_body: int) -> None:
            """OpenAI-kompatible Endpunkte (Fehler im OpenAI-Format, optional Streaming per Server-Sent-Events)."""
            from .openai_api import error_body

            try:
                body = self._read_json(max_body)
                adapter = openai()
                if not body.get("stream"):
                    return self._send(200, adapter.complete(body, chat))
                events = adapter.stream(body, chat)
                first = next(events, None)                         # Fehler vor dem ersten Byte noch als Status melden
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                try:
                    for line in itertools.chain([first] if first else [], events):
                        self.wfile.write(line.encode())
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, socket.timeout):
                    events.close()
                return None
            except OverflowError as exc:
                return self._send(413, error_body(str(exc)))
            except json.JSONDecodeError as exc:
                return self._send(400, error_body(f"Ungültiges JSON: {exc}"))
            except (ValueError, KeyError, TypeError) as exc:
                return self._send(getattr(exc, "status", 400), _oa_error(exc))
            except (TimeoutError, socket.timeout):
                return self._send(408, error_body("Zeitüberschreitung beim Lesen der Anfrage."))
            except Exception:  # noqa: BLE001 - Server bleibt am Leben; Interna nur ins Protokoll
                error_id = uuid.uuid4().hex[:12]
                LOG.exception("Fehler %s bei %s", error_id, self.path)
                return self._send(500, error_body(f"Interner Fehler (Kennung {error_id}).", "server_error"))

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].strip("/")
            if not self._allowed():
                return None
            if path in ("v1/completions", "v1/chat/completions"):
                return self._openai_post(path.endswith("chat/completions"), max_body)
            if path not in routes:
                return self._send(404, {"fehler": f"Unbekannter Pfad. Erlaubt: {', '.join(routes)}, v1/completions, "
                                                  "v1/chat/completions."})
            raw = self.headers.get("Content-Length")
            try:
                length = int(raw) if raw is not None else 0
            except ValueError:
                return self._send(400, {"fehler": "Ungültige Kopfzeile Content-Length."})
            if length < 0:
                return self._send(400, {"fehler": "Ungültige Kopfzeile Content-Length."})
            if length > max_body:
                return self._send(413, {"fehler": "Anfrage zu groß."})
            try:
                data = self.rfile.read(length) if length else b""
                body = json.loads(data or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("Erwartet wird ein JSON-Objekt.")
                return self._send(200, routes[path](body))
            except Busy as exc:
                return self._send(503, {"fehler": str(exc)})
            except (ValueError, KeyError, TypeError) as exc:
                return self._send(400, {"fehler": str(exc)})
            except (TimeoutError, socket.timeout):
                return self._send(408, {"fehler": "Zeitüberschreitung beim Lesen der Anfrage."})
            except Exception:  # noqa: BLE001 - Server bleibt am Leben; Interna nur ins Protokoll
                error_id = uuid.uuid4().hex[:12]
                LOG.exception("Fehler %s bei %s", error_id, self.path)
                return self._send(500, {"fehler": "Interner Fehler.", "fehler_id": error_id})

    return Handler


class _Server(ThreadingHTTPServer):
    """Thread je Verbindung, aber höchstens ``max_connections`` gleichzeitig (darüber sofort 503)."""

    daemon_threads = True

    def __init__(self, address: tuple, handler: type, max_connections: int):
        if ":" in str(address[0]):
            self.address_family = socket.AF_INET6          # IPv6 (z. B. ::1)
        self._slots = threading.BoundedSemaphore(max_connections)
        super().__init__(address, handler)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._slots.acquire(blocking=False):
            try:
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json; charset=utf-8"
                                b"\r\nContent-Length: 38\r\nConnection: close\r\n\r\n"
                                b'{"fehler": "Dienst ist ausgelastet."}\n')
            except OSError:
                pass
            self.shutdown_request(request)
            return
        super().process_request(request, client_address)

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


def create_server(project: Any, host: str | None = None, port: int | None = None, api_key: str | None = None,
                  max_batch: int | None = None) -> ThreadingHTTPServer:
    """Server erzeugen (Werte ohne Angabe aus ``deployment.server``); ``serve_forever()`` startet ihn."""
    sc = project.config.deployment.server
    host = host or sc.host
    api_key = api_key if api_key is not None else sc.api_key
    if host not in _LOCAL and not api_key:
        raise ValueError("Im Netzwerk erreichbarer Server nur mit API-Schlüssel (deployment.server.api_key).")
    service = Service(project, max_batch or sc.max_batch)
    handler = make_handler(service, api_key, int(sc.max_body_mb * 2**20), sc.timeout_s,
                           RateLimiter(sc.rate_limit_per_minute), sc.access_log)
    return _Server((host, sc.port if port is None else port), handler, sc.max_connections)


def serve(project: Any, **kw: Any) -> None:
    server = create_server(project, **kw)
    host, port = server.server_address[:2]
    shown = f"[{host}]" if ":" in str(host) else host
    print(f"KI '{project.config.name}' bereit: http://{shown}:{port}/  (Beenden: Strg+C)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
