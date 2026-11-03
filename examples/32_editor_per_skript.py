"""
Beispiel 32 – Der KI-Editor im Browser, und wie man ihn per Skript steuert
==========================================================================

Der Editor ist eine lokale Webseite (nur Standardbibliothek, ohne Build-Schritt):

    python -m ki_baukasten editor                # öffnet den Browser; Strg+C beendet
    python -m ki_baukasten editor arbeit --port 8765 --ohne-browser

Dort: Vorlagen-Galerie, Daten hochladen, **Netz per Drag-and-drop zusammenbauen**, jede Einstellung mit Erklärung
und Schalter An/Aus/Eigen, Training mit Live-Kurven, Analyse, Test mit eigenen Eingaben, Export.

Dasselbe, was die Seite tut, geht auch aus einem Skript: die Seite ist nur ein Client der HTTP-Schnittstelle unter
``/api/…``. Dieses Beispiel startet den Editor im Hintergrund (ohne Browser) und führt eine kleine Sitzung aus:
Vorlage wählen → Einstellung ändern → Netz als Graph ansehen → trainieren → vorhersagen.

Ausführen:  python examples/32_editor_per_skript.py            (Sitzung per Skript)
            python examples/32_editor_per_skript.py --browser  (Editor wirklich öffnen)
"""

import http.client
import json
import sys
import tempfile
import threading
import warnings

from ki_baukasten.ui.editor import create_editor, run_editor

warnings.simplefilter("ignore")

if "--browser" in sys.argv:
    run_editor("editor_projekte")                       # blockiert bis Strg+C
    raise SystemExit

arbeitsordner = tempfile.mkdtemp(prefix="ki_editor_")
server, dienst, token = create_editor(arbeitsordner, "127.0.0.1", 0, warm_up=False)     # Port 0 = ein freier
threading.Thread(target=server.serve_forever, daemon=True).start()
port = server.server_address[1]
print(f"Editor läuft auf Port {port} (Arbeitsordner: {arbeitsordner})")


def api(methode: str, pfad: str, koerper: dict | None = None):
    """Eine Anfrage an den Editor. Das Token kommt als Kopfzeile; POST braucht zusätzlich X-Requested-With."""
    kopf = {"Host": f"127.0.0.1:{port}", "X-Editor-Token": token, "Content-Type": "application/json"}
    if methode == "POST":
        kopf["X-Requested-With"] = "ki-editor"
    verbindung = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    verbindung.request(methode, pfad, body=json.dumps(koerper or {}).encode() if methode == "POST" else None, headers=kopf)
    antwort = verbindung.getresponse()
    daten = json.loads(antwort.read())
    verbindung.close()
    if antwort.status >= 400:
        raise RuntimeError(f"{pfad}: {daten.get('fehler', daten)}")
    return daten


# --- 1. Projekt aus einer Vorlage, Einstellung ändern -----------------------------------------------
zustand = api("POST", "/api/projekt/neu", {"vorlage": "tabellen_klassifikation"})
print("Projekt:", zustand["name"], "| Modell:", zustand["modell"])
api("POST", "/api/setzen", {"pfad": "training.optimizer.lr", "wert": 0.02})
api("POST", "/api/setzen", {"pfad": "training.logging.backends", "wert": []})
api("POST", "/api/rueckgaengig")                        # rückgängig … und gleich wiederholen
api("POST", "/api/wiederholen")
einstellung = api("GET", "/api/schema?prefix=training.optimizer&stufe=basic")
print("Einstellungen unter training.optimizer (Basis):", [e["name"] for e in einstellung["eintraege"]][:6])
lr = next(e for e in einstellung["eintraege"] if e["name"] == "lr")
print("  Erklärung zu lr:", lr["tooltip"]["was"])

# --- 2. Das Netz als Graph bearbeiten (so arbeitet die Seite beim Ziehen und Verbinden) ----------------
graph = api("POST", "/api/graph/frei")                  # in ein frei bearbeitbares Netz umwandeln
print("Netz als Graph:", [k["name"] + ":" + k["schicht"] for k in graph["knoten"]])
ausgang = next(k for k in graph["knoten"] if k["name"] == "out")
vorher = ausgang["eingaenge"] or [graph["knoten"][graph["knoten"].index(ausgang) - 1]["name"]]
graph["knoten"].insert(graph["knoten"].index(ausgang), {      # eine Dropout-Schicht vor den Ausgang setzen
    "name": "drop", "schicht": "dropout", "einstellungen": {"p": 0.1}, "eingaenge": vorher, "zusammenfuehren": "concat",
    "wiederholen": 1, "teilt": None})
ausgang["eingaenge"] = ["drop"]
pruefung = api("POST", "/api/graph/pruefen", {"graph": graph})
print(f"Prüfung: ok={pruefung['ok']}, Parameter={pruefung['parameter']}, Formen={pruefung['formen']}")
gespeichert = api("POST", "/api/graph/speichern", {"graph": graph})
print(f"Graph übernommen: Modell im Projekt ist jetzt '{gespeichert['zustand']['modell']}' ({gespeichert['parameter']} Parameter)")

# --- 3. Trainieren – der Auftrag liefert Ereignisse (hier lesen wir sie wie die Seite per Long-Poll) ---
auftrag = api("POST", "/api/training/start", {"epochen": 12})["auftrag"]
gesehen, status = 0, "läuft"
while status == "läuft":
    antwort = api("GET", f"/api/auftrag?id={auftrag}&seit={gesehen}&warten=5")
    for ereignis in antwort["ereignisse"]:
        if ereignis["art"] == "werte" and "loss" in ereignis["werte"] and ereignis["schritt"] % 25 == 0:
            print(f"  Schritt {ereignis['schritt']:>3}: loss {ereignis['werte']['loss']:.4f}")
    gesehen = antwort["naechster"]
    status = antwort["status"]
print("Training:", status)

# --- 4. Vorhersage mit einer Beispieleingabe ---------------------------------------------------------
beispiel = api("GET", "/api/beispieleingabe")["beispiel"]
print("Vorhersage:", api("POST", "/api/vorhersage", {"daten": beispiel})["vorhersage"])

server.shutdown()
server.server_close()
