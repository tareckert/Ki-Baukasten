"""KI-Editor: Dienstschicht und HTTP-Server (Sicherheit, Upload, Einstellungen, Graph, Training, Einsatz)."""

import http.client
import json
import threading
import time
import urllib.parse

import pytest

from ki_baukasten.ui.editor import EditorError, EditorService, create_editor
from ki_baukasten.ui.editor import service as service_mod
from ki_baukasten.ui.editor.service import Job, jsonable, safe_name

TOKEN = "test-token-123"


class Client:
    """Winziger HTTP-Client mit voller Kontrolle über Kopfzeilen (Host, Origin, Cookie …)."""

    def __init__(self, port: int, token: str = TOKEN):
        self.port, self.token = port, token

    def raw(self, method, path, body=None, headers=None, auth=True, csrf=True):
        head = {"Host": f"127.0.0.1:{self.port}"}
        if auth:
            head["X-Editor-Token"] = self.token
        if csrf and method == "POST":
            head["X-Requested-With"] = "ki-editor"
        head.update(headers or {})
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        data = body if isinstance(body, bytes) else (json.dumps(body).encode() if body is not None else None)
        if data is not None and "Content-Type" not in head:
            head["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=head)
        resp = conn.getresponse()
        payload = resp.read()
        out = (resp.status, {k.lower(): v for k, v in resp.getheaders()}, payload)
        conn.close()
        return out

    def json(self, method, path, body=None, expect=200, **kw):
        status, headers, payload = self.raw(method, path, body, **kw)
        data = json.loads(payload) if payload and headers.get("content-type", "").startswith("application/json") else payload
        assert status == expect, f"{method} {path} → {status} {data}"
        return data

    def get(self, path, **kw):
        return self.json("GET", path, **kw)

    def post(self, path, body=None, **kw):
        return self.json("POST", path, {} if body is None else body, **kw)


@pytest.fixture()
def editor(tmp_path):
    server, service, token = create_editor(tmp_path / "work", "127.0.0.1", 0, TOKEN, warm_up=False)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = Client(server.server_address[1], token)
    try:
        yield client, service
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture()
def project(editor):
    client, service = editor
    client.post("/api/projekt/neu", {"vorlage": "tabellen_klassifikation"})
    return client, service


# ================================================================================================ Sicherheit
def test_token_cookie_and_csp(editor):
    client, _ = editor
    status, headers, _ = client.raw("GET", f"/?token={TOKEN}", auth=False)
    assert status == 302 and headers["location"] == "/"
    cookie = headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
    status, headers, body = client.raw("GET", "/", auth=False, headers={"Cookie": cookie.split(";")[0]})
    assert status == 200 and b"KI-Editor" in body
    assert "default-src 'self'" in headers["content-security-policy"] and "script-src 'self'" in headers["content-security-policy"]
    assert headers["x-frame-options"] == "DENY" and headers["x-content-type-options"] == "nosniff"
    assert headers["cache-control"] == "no-store"


def test_no_token_wrong_token_and_foreign_host(editor):
    client, _ = editor
    assert client.raw("GET", "/", auth=False)[0] == 401
    assert client.raw("GET", "/api/info", auth=False)[0] == 401
    assert client.raw("GET", "/api/info", headers={"X-Editor-Token": "falsch"})[0] == 401
    assert client.raw("GET", "/?token=falsch", auth=False)[0] == 401
    status, *_ = client.raw("GET", "/api/info", headers={"Host": "evil.example:80"})          # DNS-Rebinding
    assert status == 403
    assert client.raw("POST", "/api/rueckgaengig", {}, auth=False)[0] == 401


def test_post_needs_csrf_header_and_same_origin(editor):
    client, _ = editor
    assert client.raw("POST", "/api/projekt/neu", {"vorlage": "tabellen_klassifikation"}, csrf=False)[0] == 403
    foreign = client.raw("POST", "/api/projekt/neu", {"vorlage": "tabellen_klassifikation"}, headers={"Origin": "http://evil.example"})
    assert foreign[0] == 403
    own = client.raw("POST", "/api/projekt/neu", {"vorlage": "tabellen_klassifikation"}, headers={"Origin": f"http://127.0.0.1:{client.port}"})
    assert own[0] == 200


def test_static_path_traversal_is_blocked(editor):
    client, _ = editor
    for path in ("/static/../server.py", "/static/%2e%2e/service.py", "/..%2fservice.py", "/static/..%5cservice.py", "/static/nichtda.js"):
        status, _, _ = client.raw("GET", path)
        assert status == 404, path
    assert client.raw("GET", "/static/app.js")[0] == 200
    status, headers, _ = client.raw("GET", "/static/style.css")
    assert status == 200 and headers["content-type"].startswith("text/css")


def test_bad_requests_get_clear_errors(editor):
    client, _ = editor
    assert "fehler" in client.post("/api/setzen", expect=400)                       # Feld 'pfad' fehlt
    status, _, payload = client.raw("POST", "/api/setzen", b"{kaputt")
    assert status == 400 and "JSON" in json.loads(payload)["fehler"]
    assert client.raw("POST", "/api/setzen", b"[1,2]")[0] == 400                    # kein Objekt
    assert client.get("/api/gibtsnicht", expect=404)["fehler"]
    assert client.post("/api/gibtsnicht", expect=404)["fehler"]
    status, _, _ = client.raw("POST", "/api/projekt/neu", {}, headers={"Content-Length": "999999999999"})
    assert status in (400, 413)
    assert "Projekt" in client.get("/api/konfiguration", expect=409)["fehler"]       # ohne Projekt


def test_upload_sanitises_names_types_and_size(editor, monkeypatch):
    client, service = editor
    ok = client.post("/api/hochladen?name=" + urllib.parse.quote("../../evil.csv") + "&ordner=daten", None) if False else None
    assert ok is None
    status, _, payload = client.raw("POST", "/api/hochladen?name=" + urllib.parse.quote("../../evil.csv") + "&ordner=daten", b"a,b\n1,2\n",
                                    headers={"Content-Type": "application/octet-stream"})
    res = json.loads(payload)
    assert status == 200 and res["datei"] == "evil.csv"
    assert (service.workdir / "daten" / "evil.csv").read_bytes() == b"a,b\n1,2\n"
    assert not (service.workdir.parent / "evil.csv").exists()
    for name in ("x.exe", "x.py", "x.sh", ".bashrc"):
        status, _, payload = client.raw("POST", f"/api/hochladen?name={name}&ordner=daten", b"x")
        assert status == 400 and "nicht erlaubt" in json.loads(payload)["fehler"], name
    assert client.raw("POST", "/api/hochladen?name=a.csv&ordner=../etc", b"x")[0] == 400
    monkeypatch.setattr(service_mod, "MAX_UPLOAD", 10)
    import ki_baukasten.ui.editor.server as server_mod

    monkeypatch.setattr(server_mod, "MAX_UPLOAD", 10)
    assert client.raw("POST", "/api/hochladen?name=gross.csv&ordner=daten", b"x" * 100)[0] == 413


def test_model_uploads_form_one_folder_per_model(editor):
    client, service = editor
    for part in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "config.json"):
        res = json.loads(client.raw("POST", f"/api/hochladen?name={part}&ordner=modelle&unterordner=meinmodell", b"{}")[2])
        assert res["unterordner"] == "meinmodell"
    assert sorted(p.name for p in (service.workdir / "modelle" / "meinmodell").iterdir()) == [
        "config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    # ohne Namen: aus dem Dateinamen, Teilnummern fallen weg
    res = json.loads(client.raw("POST", "/api/hochladen?name=llama-00001-of-00004.safetensors&ordner=modelle", b"x")[2])
    assert res["unterordner"] == "llama"
    assert client.raw("POST", "/api/hochladen?name=virus.exe&ordner=modelle", b"x")[0] == 400


def test_safe_name_and_jsonable():
    assert safe_name("../../etc/passwd") == "passwd"
    assert safe_name("a b/c\\d.csv") in ("d.csv", "c_d.csv")
    assert safe_name("...") == "projekt" and safe_name("") == "projekt" and safe_name("x" * 500) == "x" * 80
    assert jsonable({"a": float("nan"), "b": float("inf"), "c": [1, 2.5, (3, 4)]}) == {"a": None, "b": None, "c": [1, 2.5, [3, 4]]}
    json.dumps(jsonable({"k": {1, 2}, "p": __import__("pathlib").Path("/tmp")}), allow_nan=False)


# ================================================================================================ Projekt & Einstellungen
def test_every_get_endpoint_answers(project):
    client, _ = project
    for path in ("/api/info", "/api/presets", "/api/projekte", "/api/projekt", "/api/konfiguration", "/api/schema",
                 "/api/schema?prefix=training&stufe=basic", "/api/suche?text=lernrate", "/api/komponenten?art=layer",
                 "/api/komponente?art=layer&name=linear", "/api/palette", "/api/graph", "/api/hardware", "/api/speicher",
                 "/api/kompatibilitaet", "/api/ratgeber", "/api/techniken", "/api/katalog", "/api/dateien?ordner=daten",
                 "/api/dateien?ordner=exporte", "/api/modellkarte", "/api/zielsysteme", "/api/beispieleingabe"):
        client.get(path)
    assert client.get("/api/komponenten?art=gibtsnicht", expect=404)["fehler"]
    assert client.get("/api/dateien?ordner=etc", expect=400)["fehler"]
    assert client.get("/api/datenvorschau?datei=nichtda.csv", expect=404)["fehler"]


def test_presets_cover_domains_and_start_projects(editor):
    client, _ = editor
    presets = client.get("/api/presets")
    assert len(presets) >= 30 and {p["gebiet"] for p in presets} >= {"sprache", "bild", "tabellen", "zeitreihen"}
    assert all(p["was"] and p["titel"] for p in presets)
    state = client.post("/api/projekt/neu", {"vorlage": presets[0]["name"]})
    assert state["name"] == presets[0]["name"] and state["probleme"] == []
    assert "Meinten" in client.post("/api/projekt/neu", {"vorlage": "tabellen_klasifikation"}, expect=400)["fehler"]


def test_schema_set_switch_undo_redo(project):
    client, _ = project
    top = client.get("/api/schema?prefix=&stufe=experimental")
    paths = {e["pfad"] for e in top["eintraege"]}
    assert {"model", "data", "training", "memory"} <= paths
    entry = next(e for e in client.get("/api/schema?prefix=training&stufe=experimental&suche=batch_size")["eintraege"] if e["pfad"] == "training.batch_size")
    assert entry["typ"] and entry["tooltip"]["was"] and entry["standard"] == 32 and entry["schalter"]["zustand"] in ("an", "aus", "eigen")
    assert client.post("/api/setzen", {"pfad": "training.batch_size", "wert": 48})["wert"] == 48
    assert client.get("/api/projekt")["kann_rueckgaengig"] is True
    err = client.post("/api/setzen", {"pfad": "training.batch_size", "wert": "viel"}, expect=400)["fehler"]
    assert "batch_size" in err
    assert client.post("/api/setzen", {"pfad": "training.gibtsnicht", "wert": 1}, expect=400)["fehler"]
    assert client.post("/api/rueckgaengig")["ok"] is True
    assert client.get("/api/konfiguration")["training"]["batch_size"] == 64                     # Wert der Vorlage
    assert client.get("/api/projekt")["kann_wiederholen"] is True and client.post("/api/wiederholen")["ok"] is True
    # Schalter
    client.post("/api/schalter", {"pfad": "training.max_steps", "zustand": "an"})
    assert client.get("/api/konfiguration")["training"]["max_steps"] is not None
    client.post("/api/schalter", {"pfad": "training.max_steps", "zustand": "aus"})
    assert client.get("/api/konfiguration")["training"]["max_steps"] is None
    # Suche über alle Einstellungen
    assert any("lr" in hit["pfad"] or "learning" in hit["text"].lower() for hit in client.get("/api/suche?text=lernrate"))


def test_component_settings_for_the_inspector(editor):
    client, _ = editor
    rows = client.get("/api/komponente?art=layer&name=dropout&werte=" + urllib.parse.quote(json.dumps({"p": 0.3})))
    p = next(r for r in rows if r["name"] == "p")
    assert p["wert"] == 0.3 and p["standard"] != 0.3 and p["tooltip"]["was"]
    assert client.get("/api/komponente?art=layer&name=gibtsnicht", expect=400)["fehler"]


def test_save_load_and_layout_roundtrip(project):
    client, service = project
    client.post("/api/projekt/neu", {"vorlage": "tabellen_klassifikation"})
    graph = client.post("/api/graph/frei")
    assert graph["editierbar"] and [n["name"] for n in graph["knoten"]] == ["dense1", "act1", "out"]
    layout = {"x": {"x": 4, "y": 8}, "dense1": {"x": 4, "y": 120}}
    doc = {"eingaenge": graph["eingaenge"], "knoten": graph["knoten"], "ausgaenge": []}
    client.post("/api/graph/speichern", {"graph": doc, "layout": layout})
    saved = client.post("/api/projekt/speichern", {"name": "../mein projekt"})
    assert saved["gespeichert"] == "mein projekt"
    assert (service.workdir / "projekte" / "mein projekt" / "projekt.json").exists()
    assert client.get("/api/projekte")[0]["name"] == "mein projekt"
    client.post("/api/projekt/neu", {"vorlage": "tabellen_regression"})
    assert client.get("/api/graph")["editierbar"] is False                                   # frisches Projekt: nichts übrig
    state = client.post("/api/projekt/laden", {"name": "mein projekt"})
    assert state["modell"] == "graph" and client.get("/api/graph")["layout"] == layout
    assert client.post("/api/projekt/laden", {"name": "nichtda"}, expect=404)["fehler"]


# ================================================================================================ Graph
def test_graph_validation_reports_shapes_and_problems(project):
    client, _ = project
    g = client.post("/api/graph/frei")
    ok = client.post("/api/graph/pruefen", {"graph": {"eingaenge": g["eingaenge"], "knoten": g["knoten"], "ausgaenge": []}})
    assert ok["ok"] and ok["formen"]["dense1"] == [64] and ok["formen"]["out"] == [3] and ok["parameter"] > 100
    node = lambda name, layer, ins, **k: {"name": name, "schicht": layer, "einstellungen": k, "eingaenge": ins,   # noqa: E731
                                          "zusammenfuehren": "concat", "wiederholen": 1, "teilt": None}
    inp = g["eingaenge"]
    unknown_src = client.post("/api/graph/pruefen", {"graph": {"eingaenge": inp, "knoten": [node("a", "linear", ["gibtsnicht"], out_features=4)], "ausgaenge": []}})
    assert not unknown_src["ok"] and "unbekannt" in unknown_src["probleme"][0]["text"]
    dup = client.post("/api/graph/pruefen", {"graph": {"eingaenge": inp, "knoten": [node("x", "linear", ["x"], out_features=4)], "ausgaenge": []}})
    assert not dup["ok"] and "doppelt" in dup["probleme"][0]["text"]
    cycle = client.post("/api/graph/pruefen", {"graph": {"eingaenge": inp, "knoten": [node("a", "linear", ["b"], out_features=4), node("b", "linear", ["a"], out_features=4)], "ausgaenge": []}})
    assert not cycle["ok"]
    bad_layer = client.post("/api/graph/pruefen", {"graph": {"eingaenge": inp, "knoten": [node("a", "gibtsnicht", ["x"])], "ausgaenge": []}})
    assert not bad_layer["ok"] and bad_layer["probleme"][0]["knoten"] == "a"
    bad_out = client.post("/api/graph/pruefen", {"graph": {"eingaenge": inp, "knoten": [node("a", "linear", ["x"], out_features=4)], "ausgaenge": ["z"]}})
    assert not bad_out["ok"] and "Ausgang" in bad_out["probleme"][0]["text"]
    refused = client.post("/api/graph/speichern", {"graph": {"eingaenge": inp, "knoten": [node("a", "linear", ["gibtsnicht"], out_features=4)], "ausgaenge": []}}, expect=400)
    assert "nicht gültig" in refused["fehler"]
    assert client.get("/api/graph")["knoten"][0]["name"] == "dense1"                         # unverändert


def test_graph_settings_are_flat_and_skip_connections_survive(project):
    client, _ = project
    g = client.post("/api/graph/frei")
    mk = lambda **k: {"name": k.pop("name"), "schicht": k.pop("schicht"), "eingaenge": k.pop("eingaenge"), "einstellungen": k,   # noqa: E731
                      "zusammenfuehren": "concat", "wiederholen": 1, "teilt": None}
    doc = {"eingaenge": g["eingaenge"], "ausgaenge": [], "knoten": [
        mk(name="dense1", schicht="linear", eingaenge=["x"], out_features=8), mk(name="drop", schicht="dropout", eingaenge=["dense1"], p=0.3),
        mk(name="out", schicht="linear", eingaenge=["drop", "x"], out_features=3)]}
    res = client.post("/api/graph/speichern", {"graph": doc})
    assert res["ok"] and res["formen"]["out"] == [3]
    back = client.get("/api/graph")
    drop = next(n for n in back["knoten"] if n["name"] == "drop")
    assert drop["einstellungen"]["p"] == 0.3 and "args" not in drop["einstellungen"]
    assert next(n for n in back["knoten"] if n["name"] == "out")["eingaenge"] == ["drop", "x"]


def test_free_net_matches_data_for_images(editor):
    client, _ = editor
    client.post("/api/projekt/neu", {"vorlage": "bildklassifikation_cnn"})
    g = client.post("/api/graph/frei")
    assert g["eingaenge"][0]["shape"] == [1, 16, 16] and g["knoten"][-1]["einstellungen"]["out_features"] == 3
    ok = client.post("/api/graph/pruefen", {"graph": {"eingaenge": g["eingaenge"], "knoten": g["knoten"], "ausgaenge": []}})
    assert ok["ok"] and ok["formen"]["out"] == [3]


# ================================================================================================ Daten
def test_csv_preview_and_use_as_dataset(project):
    client, service = project
    rows = ["alter;gehalt;stadt;gekauft"] + [f"{20 + i % 40};{50 + i % 30},5;{['Berlin', 'Köln'][i % 2]};{i % 2}" for i in range(60)]
    client.raw("POST", "/api/hochladen?name=kunden.csv&ordner=daten", ("\n".join(rows) + "\n").encode())
    pv = client.get("/api/datenvorschau?datei=kunden.csv&zeilen=3")
    assert pv["spalten"] == ["alter", "gehalt", "stadt", "gekauft"] and pv["trennzeichen"] == ";" and pv["anzahl_zeilen"] == 60
    assert pv["typen"] == ["zahl", "zahl", "text", "zahl"] and len(pv["zeilen"]) == 3 and pv["vorschlag_ziel"] == "gekauft"
    assert "Zielspalte" in client.post("/api/daten/nutzen", {"datei": "kunden.csv"}, expect=400)["fehler"]
    assert "gibt es nicht" in client.post("/api/daten/nutzen", {"datei": "kunden.csv", "ziel": "xyz"}, expect=400)["fehler"]
    assert client.post("/api/daten/nutzen", {"datei": "nichtda.csv", "ziel": "a"}, expect=404)["fehler"]
    res = client.post("/api/daten/nutzen", {"datei": "kunden.csv", "ziel": "gekauft", "aufgabe": "classification"})
    assert res["daten"] == "csv"
    args = client.get("/api/konfiguration")["data"]["args"]
    assert args["delimiter"] == ";" and args["target"] == "gekauft" and args["task"] == "classification"
    example = client.get("/api/beispieleingabe")
    assert example["art"] == "zeilen" and set(example["beispiel"][0]) == {"alter", "gehalt", "stadt"}
    assert isinstance(example["beispiel"][0]["gehalt"], float)                                 # Dezimalkomma → Zahl
    client.raw("POST", "/api/hochladen?name=bild.png&ordner=daten", b"x")
    assert "keinen automatischen" in client.post("/api/daten/nutzen", {"datei": "bild.png"}, expect=400)["fehler"]
    assert any(f["name"] == "kunden.csv" for f in client.get("/api/dateien?ordner=daten"))


def test_text_file_becomes_a_text_dataset(editor):
    client, _ = editor
    client.post("/api/projekt/neu", {"vorlage": "sprachmodell_mini"})
    client.raw("POST", "/api/hochladen?name=buch.txt&ordner=daten", ("Es war einmal ein kleines Netz. " * 40).encode())
    assert client.get("/api/datenvorschau?datei=buch.txt")["text"].startswith("Es war einmal")
    assert client.post("/api/daten/nutzen", {"datei": "buch.txt"})["daten"] == "text"
    assert client.get("/api/beispieleingabe")["art"] == "text"


# ================================================================================================ Training & Einsatz
def _wait_job(client, job_id, timeout=240):
    since, events, deadline = 0, [], time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/auftrag?id={job_id}&seit={since}&warten=2")
        since = r["naechster"]
        events += r["ereignisse"]
        if r["status"] != "läuft":
            return r, events
    raise AssertionError("Auftrag wird nicht fertig")


def test_training_job_streams_events_and_blocks_changes(project):
    client, service = project
    client.post("/api/setzen", {"pfad": "training.logging.backends", "wert": []})
    job = client.post("/api/training/start", {"epochen": 2})["auftrag"]
    r, events = _wait_job(client, job)
    assert r["status"] == "fertig", r
    kinds = [e["art"] for e in events]
    assert kinds[0] == "start" and "werte" in kinds and kinds[-1] == "ende"
    values = [e for e in events if e["art"] == "werte"]
    assert values and all(isinstance(e["schritt"], int) and e["werte"] for e in values)
    assert any("loss" in e["werte"] for e in values)
    assert [e["i"] for e in events] == list(range(len(events)))                              # lückenlos nummeriert
    assert client.get("/api/projekt")["trainiert"] is True and client.get("/api/projekt")["auftrag"] is None
    assert "Auftrag" in client.get("/api/auftrag?id=gibtsnicht", expect=404)["fehler"]
    # zweiter Lauf: Daten dürfen sich währenddessen nicht ändern
    service._busy = Job("training")
    assert "läuft noch" in client.post("/api/setzen", {"pfad": "training.epochs", "wert": 3}, expect=409)["fehler"]
    assert client.post("/api/projekt/neu", {"vorlage": "tabellen_regression"}, expect=409)["fehler"]
    assert client.post("/api/training/start", {}, expect=409)["fehler"]
    assert client.get("/api/projekt")["auftrag"] == service._busy.id
    service._busy.finish("fertig")
    client.post("/api/setzen", {"pfad": "training.epochs", "wert": 3})


def test_stop_request_ends_the_job_early(project):
    client, _ = project
    client.post("/api/setzen", {"pfad": "training.logging.backends", "wert": []})
    client.post("/api/setzen", {"pfad": "training.epochs", "wert": 400})
    job = client.post("/api/training/start", {})["auftrag"]
    client.get(f"/api/auftrag?id={job}&seit=0&warten=3")
    assert client.post("/api/training/stopp", {"id": job})["stoppt"] is True
    r, _ = _wait_job(client, job, timeout=120)
    assert r["status"] == "gestoppt"
    assert client.post("/api/training/stopp", {"id": "gibtsnicht"}, expect=404)["fehler"]


def test_predict_export_card_and_targets_after_training(project):
    client, service = project
    client.post("/api/setzen", {"pfad": "training.logging.backends", "wert": []})
    _wait_job(client, client.post("/api/training/start", {"epochen": 2})["auftrag"])
    example = client.get("/api/beispieleingabe")
    res = client.post("/api/vorhersage", {"daten": example["beispiel"]})
    assert res["vorhersage"] and 0 <= res["wahrscheinlichkeit"][0] <= 1 and abs(sum(res["wahrscheinlichkeiten"][0]) - 1) < 1e-4
    out = client.post("/api/export", {"format": "state_dict"})
    assert out["datei"].endswith(".pt") or out["datei"] and (service.workdir / "exporte").exists()
    assert any(f["name"] == out["datei"] for f in client.get("/api/dateien?ordner=exporte"))
    assert "Modellkarte" in client.get("/api/modellkarte")["text"]
    assert "Zielsystem" in client.get("/api/zielsysteme")["text"]
    assert client.post("/api/export", {"format": "gibtsnicht"}, expect=400)["fehler"]


def test_language_model_prediction_returns_text(editor):
    client, _ = editor
    client.post("/api/projekt/neu", {"vorlage": "sprachmodell_mini"})
    res = client.post("/api/vorhersage", {"prompt": "Es war", "max_new_tokens": 12, "temperature": 0.7})
    assert isinstance(res["text"], str) and res["text"].startswith("Es war")


# ================================================================================================ Analyse
def test_analysis_endpoints_have_usable_shapes(project):
    client, _ = project
    hw = client.get("/api/hardware")
    assert hw["geraet"]["device"] in ("cpu", "cuda", "mps") and hw["bericht"]
    mem = client.get("/api/speicher")
    assert mem["parameter"] > 0 and mem["gesamt_bytes"] > 0 and isinstance(mem["passt"], bool)
    adv = client.get("/api/ratgeber")
    assert all({"schluessel", "titel", "text", "aenderungen", "prioritaet"} <= set(a) for a in adv)
    if adv:
        res = client.post("/api/ratgeber/anwenden", {"schluessel": [adv[0]["schluessel"]]})
        assert res["angewendet"]
    techs = client.get("/api/techniken")
    assert len(techs) > 50 and {"schluessel", "titel", "kategorie_titel", "zustand", "tooltip"} <= set(techs[0])
    assert {t["zustand"] for t in techs} <= {"an", "aus", "teilweise", "nicht_anwendbar"}
    target = next(t for t in techs if t["zustand"] in ("an", "aus"))
    flipped = "aus" if target["zustand"] == "an" else "an"
    client.post("/api/technik", {"schluessel": target["schluessel"], "zustand": flipped})
    assert next(t for t in client.get("/api/techniken") if t["schluessel"] == target["schluessel"])["zustand"] in (flipped, "teilweise")
    assert "Unbekannte Technik" in client.post("/api/technik", {"schluessel": "gibtsnicht", "zustand": "an"}, expect=400)["fehler"]
    compat = client.get("/api/kompatibilitaet")
    assert isinstance(compat["probleme"], list)
    assert client.post("/api/kompatibilitaet/anwenden")["probleme"] is not None


def test_catalog_lists_uploaded_models(editor):
    client, _ = editor
    import torch

    from ki_baukasten.core.tensorfile import save_safetensors

    path = client.get("/api/info")["arbeitsordner"]
    folder = __import__("pathlib").Path(path) / "modelle" / "winzig"
    folder.mkdir(parents=True)
    save_safetensors({"w": torch.zeros(4, 4), "b": torch.zeros(4)}, folder / "model.safetensors")
    rows = client.get("/api/katalog")
    assert [r["name"] for r in rows] == ["winzig"] and rows[0]["parameters"] == 20 and rows[0]["kind"] == "safetensors"
    assert rows[0]["complete"] is True


# ================================================================================================ Dienst & Hilfen
def test_job_long_poll_wakes_on_new_event():
    job = Job("test")
    got = []
    t = threading.Thread(target=lambda: got.append(job.since(0, wait=5)))
    t.start()
    time.sleep(0.2)
    job.push("werte", schritt=1, werte={"loss": 1.0})
    t.join(3)
    assert got and got[0]["ereignisse"][0]["schritt"] == 1 and got[0]["status"] == "läuft"
    job.finish("fertig")
    after = job.since(1)
    assert after["status"] == "fertig" and after["ereignisse"][-1]["art"] == "ende"


def test_service_requires_a_project_and_warm_up(tmp_path):
    service = EditorService(tmp_path)
    with pytest.raises(EditorError, match="Projekt"):
        service.state()
    assert service.info()["bereit"] is False and service.info()["projekt"] is None
    service.warm_up().join(timeout=240)
    assert service.ready.is_set() and service.info()["bereit"] is True
    assert (tmp_path / "daten").is_dir() and (tmp_path / "modelle").is_dir() and (tmp_path / "exporte").is_dir()


def test_editor_cli_command_is_registered():
    from ki_baukasten.ui.cli import build_parser

    args = build_parser().parse_args(["editor", "arbeit", "--port", "9999", "--ohne-browser"])
    assert args.arbeitsordner == "arbeit" and args.port == 9999 and args.ohne_browser and args.host == "127.0.0.1"


def test_gui_command_without_tkinter_points_to_the_browser_editor(monkeypatch):
    import sys

    from ki_baukasten.ui import cli

    monkeypatch.setitem(sys.modules, "tkinter", None)                       # „Tk nicht installiert“ nachstellen
    monkeypatch.delitem(sys.modules, "ki_baukasten.ui.gui", raising=False)
    with pytest.raises(SystemExit) as info:
        cli.cmd_gui(cli.build_parser().parse_args(["gui"]))
    message = str(info.value)
    assert "Tkinter" in message and "python -m ki_baukasten editor" in message


def test_editor_cli_command_serves_the_token_url(tmp_path):
    """``python -m ki_baukasten editor`` startet wirklich, druckt die Adresse mit Token und antwortet auf /api/info."""
    import os
    import re
    import socket
    import subprocess
    import sys
    from pathlib import Path

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    root = Path(__file__).resolve().parent.parent
    proc = subprocess.Popen([sys.executable, "-m", "ki_baukasten", "editor", str(tmp_path / "arbeit"), "--port", str(port),
                             "--ohne-browser"], cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"})      # sonst wartet readline() auf einen vollen Puffer
    try:
        url, seen, deadline = None, [], time.time() + 90
        while time.time() < deadline and url is None:
            line = proc.stdout.readline()
            if not line:
                break
            seen.append(line)
            match = re.search(r"http://127\.0\.0\.1:%d/\?token=([\w-]+)" % port, line)
            url = match.group(0) if match else None
        assert url, "keine Adresse ausgegeben:\n" + "".join(seen)
        token = url.split("token=")[1]
        client = Client(port, token)
        info = client.get("/api/info")
        assert info["version"] and info["projekt"] is None
        assert client.raw("GET", "/api/info", auth=False)[0] in (401, 403)               # ohne Token kein Zugriff
        assert (tmp_path / "arbeit" / "projekte").is_dir()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        if proc.stdout:
            proc.stdout.close()


def test_parallel_changes_are_serialized(project):
    """Der Browser schickt bei schnellem Tippen mehrere Änderungen gleichzeitig – keine darf verloren gehen."""
    client, service = project
    p = service.project
    before = len(p._undo)
    values = {"training.batch_size": 17, "training.epochs": 3, "training.seed": 5, "training.optimizer.lr": 0.0123,
              "training.optimizer.weight_decay": 0.05, "training.gradient_accumulation_steps": 2}
    errors = []

    def send(path, value):
        try:
            client.post("/api/setzen", {"pfad": path, "wert": value})
        except AssertionError as exc:               # pragma: no cover - nur bei Fehlern
            errors.append(str(exc))

    threads = [threading.Thread(target=send, args=item) for item in values.items()]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    assert {k: p.config.get(k) for k in values} == values
    assert len(p._undo) - before == len(values)                       # genau ein Verlaufseintrag je Änderung


def test_setting_an_unchanged_value_leaves_no_history_entry():
    """Feld verlassen, ohne etwas zu ändern (Browser feuert trotzdem „change“) → Rückgängig bleibt sinnvoll."""
    from ki_baukasten import Project

    p = Project.from_preset("tabellen_klassifikation")
    p.set("training.batch_size", 48)
    steps = len(p._undo)
    p.undo()
    p.redo()
    p.set("training.batch_size", 48)                       # derselbe Wert noch einmal
    assert len(p._undo) == steps and p.get("training.batch_size") == 48
    p.undo()
    assert p.get("training.batch_size") == 64              # ein Schritt zurück = Wert der Vorlage
    p.set("training.batch_size", 64)                       # no-op darf den Wiederholen-Verlauf nicht löschen
    assert p.redo() is True and p.get("training.batch_size") == 48
