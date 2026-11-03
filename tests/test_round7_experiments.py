"""Experiment-Verwaltung (SQLite), Ereignisbus, Ablauf-Wiederaufnahme, Daten-Fingerabdruck, Logger-Status."""

import json
import threading
import warnings

import pytest
import torch

from ki_baukasten import Project
from ki_baukasten.core.events import EventBus, JsonlSink, events
from ki_baukasten.data.fingerprint import data_fingerprint
from ki_baukasten.training.logger import LogBackend, RunLogger
from ki_baukasten.workflow.experiments import SCHEMA_VERSION, ExperimentStore


@pytest.fixture(autouse=True)
def _clean_bus():
    events.clear()
    yield
    events.clear()


def _tab(**over):
    base = {"training.callbacks": [], "training.verbose": False, "deployment.show_after_training": False,
            "training.max_steps": 6, "training.logging.directory": "logs_test_unused"}
    base.update(over)
    return Project.from_preset("tabellen_klassifikation", **base)


# ================================================================================================ ExperimentStore
def test_store_records_runs_metrics_and_results():
    s = ExperimentStore()
    a = s.start_run("lauf_a", {"training": {"lr": 0.1, "epochs": 3}}, tags=["t", "basis"], fingerprint="abc")
    s.log_metrics(a, 1, {"loss": 1.0, "acc": 0.2}, "train")
    s.log_metrics(a, 2, {"loss": 0.5, "acc": 0.6, "bad": float("nan"), "flag": True}, "train")
    s.log_metrics(a, 2, {"loss": 0.7}, "val")
    s.finish_run(a, "fertig", {"val_loss": 0.7})
    rec = s.get(a)
    assert rec.status == "fertig" and rec.tags == ["t", "basis"] and rec.fingerprint == "abc" and rec.final == {"val_loss": 0.7}
    assert rec.seconds is not None and rec.seconds >= 0
    assert s.series(a, "loss", "train") == [(1, 1.0), (2, 0.5)] and s.series(a, "loss", "val") == [(2, 0.7)]
    assert s.metric_keys(a) == ["acc", "loss"]                     # NaN und Wahrheitswerte werden nicht gespeichert
    assert s.last(a)["acc"] == 0.6 and s.get(a[:8]).id == a        # Kurz-ID genügt
    with pytest.raises(KeyError):
        s.get("gibtsnicht")


def test_store_queries_best_and_compare():
    s = ExperimentStore()
    ids = []
    for name, lr, losses, tags in (("l1", 0.1, [1.0, 0.8, 0.6], ["a"]), ("l2", 0.01, [1.0, 0.4, 0.9], ["a", "b"]), ("l3", 0.5, [2.0, 3.0], ["b"])):
        r = s.start_run(name, {"opt": {"lr": lr}, "epochs": 3}, tags=tags)
        for i, v in enumerate(losses):
            s.log_metrics(r, i, {"val_loss": v})
        s.finish_run(r, "fertig" if name != "l3" else "fehler", {"val_loss": losses[-1]})
        ids.append(r)
    assert [r.name for r in s.runs()] == ["l3", "l2", "l1"] and [r.name for r in s.runs(tag="b")] == ["l3", "l2"]
    assert [r.name for r in s.runs(status="fehler")] == ["l3"] and [r.name for r in s.runs(name="l*")] == ["l3", "l2", "l1"]
    assert s.best("val_loss", "min").name == "l2"                  # bester Wert im Verlauf (0.4)
    assert s.best("val_loss", "min", reduce="last").name == "l1"   # letzter Wert: 0.6 (l1) gegen 0.9 (l2)
    assert s.best("val_loss", "max").name == "l3" and s.best("gibtsnicht") is None
    text = s.compare([s.get(i) for i in ids[:2]], ["val_loss"])
    assert "l1" in text and "l2" in text and "opt.lr: 0.1 → 0.01" in text
    assert ExperimentStore.config_diff({"a": {"b": 1}, "c": 2}, {"a": {"b": 1}, "c": 3, "d": 4}) == [("c", 2, 3), ("d", None, 4)]


def test_compare_default_columns_put_validation_first_and_skip_duplicates():
    s = ExperimentStore()
    ids = []
    for name, v in (("a", 0.7), ("b", 0.5)):
        r = s.start_run(name, {"lr": v})
        s.log_metrics(r, 0, {"loss": 1.0, "accuracy": 0.3, "beispiele_pro_s": 100.0, "zzz": 1.0}, phase="train")
        s.log_metrics(r, 0, {"val_loss": v, "val_accuracy": 1 - v}, phase="val")
        s.finish_run(r, "fertig", {"loss": 1.0, "accuracy": 0.3, "val_loss": v, "extra": 5.0})
        ids.append(r)
    text = s.compare([s.get(i) for i in ids])
    head = text.splitlines()[0].split()
    assert head[:4] == ["Lauf", "Status", "val_accuracy", "val_loss"]            # Validierung vor allem anderen
    assert "ergebnis.val_loss" not in head and "ergebnis.loss" not in head      # keine Doppelungen
    assert "ergebnis.extra" in head                                              # nur im Endergebnis vorhanden → bleibt
    assert len(head) <= 2 + 8


def test_store_artifacts_are_verified_by_checksum(tmp_path):
    s = ExperimentStore(tmp_path / "e.db")
    r = s.start_run("x")
    f = tmp_path / "modell.pt"
    f.write_bytes(b"gewichte")
    info = s.add_artifact(r, "modell", f)
    assert info["bytes"] == 8 and len(info["sha256"]) == 64
    assert s.verify_artifacts(r) == {str(f): "ok"}
    f.write_bytes(b"verfaelscht")
    assert s.verify_artifacts(r) == {str(f): "geändert"}
    f.unlink()
    assert s.verify_artifacts(r) == {str(f): "fehlt"}


def test_store_persists_survives_threads_and_cascades(tmp_path):
    path = tmp_path / "sub" / "e.db"
    s = ExperimentStore(path)
    r = s.start_run("x", {"a": 1})
    threads = [threading.Thread(target=lambda i=i: [s.log_metrics(r, k, {f"m{i}": float(k)}) for k in range(20)]) for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(s.metric_keys(r)) == 6 and all(len(s.series(r, f"m{i}")) == 20 for i in range(6))
    s.close()
    again = ExperimentStore(path)
    assert again.get(r).config == {"a": 1} and len(again.metric_keys(r)) == 6
    again.tag(r, "z", "a")
    assert again.get(r).tags == ["a", "z"]
    n = again.export_json(tmp_path / "e.json")
    assert n == 1 and json.loads((tmp_path / "e.json").read_text(encoding="utf-8"))[0]["metriken"]["m0"][0] == [0, 0.0]
    again.delete(r)
    assert again.runs() == [] and again._db.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 0


def test_store_refuses_a_newer_schema(tmp_path):
    path = tmp_path / "e.db"
    s = ExperimentStore(path)
    s._db.execute("UPDATE meta SET value=? WHERE key='schema_version'", (str(SCHEMA_VERSION + 1),))
    s._db.commit()
    s.close()
    with pytest.raises(RuntimeError, match="neueren Version"):
        ExperimentStore(path)


# ================================================================================================ Logger-Ziel „sqlite“
def test_sqlite_backend_logs_training_runs(tmp_path):
    db = tmp_path / "exp.db"
    p = _tab(**{"training.logging.backends": [{"name": "sqlite", "args": {"path": str(db), "tags": ["test"], "note": "Probelauf"}}]})
    p.train()
    s = ExperimentStore(db)
    (rec,) = s.runs()
    assert rec.status == "fertig" and rec.tags == ["test"] and rec.note == "Probelauf"
    assert rec.fingerprint == p.data_fingerprint() and all(not k.startswith("_") for k in rec.config)
    assert rec.config["training"]["max_steps"] == 6 and "loss" in s.metric_keys(rec.id)
    assert rec.final and any(k.startswith("val_") for k in rec.final)
    assert p.experiments(db).runs()[0].id == rec.id


def test_sqlite_backend_marks_failed_and_interrupted_runs(tmp_path, monkeypatch):
    from ki_baukasten.training.trainer import Trainer

    db = tmp_path / "exp.db"
    for exc, status in ((RuntimeError("kaputt"), "fehler"), (KeyboardInterrupt(), "abgebrochen")):
        p = _tab(**{"training.logging.backends": [{"name": "sqlite", "args": {"path": str(db)}}]})

        def boom(self, batch, exc=exc):
            raise exc

        monkeypatch.setattr(Trainer, "_train_step", boom)
        with pytest.raises(type(exc)):
            p.train()
        monkeypatch.undo()
        assert ExperimentStore(db).runs()[0].status == status


# ================================================================================================ Ereignisbus
def test_event_bus_patterns_unsubscribe_and_broken_listeners():
    bus = EventBus()
    seen = {"all": [], "tr": [], "exact": []}
    bus.subscribe("*", lambda e: seen["all"].append(e["thema"]))
    off = bus.subscribe("training.*", lambda e: seen["tr"].append(e["thema"]))
    bus.subscribe("suche.ende", lambda e: seen["exact"].append(e["x"]))
    bus.subscribe("*", lambda e: 1 / 0)                                  # kaputter Hörer
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        bus.publish("training.start")
        bus.publish("training.metriken.detail", schritt=1)
        bus.publish("suche.ende", x=7)
        bus.publish("suche.versuch")
    assert seen["tr"] == ["training.start", "training.metriken.detail"] and seen["exact"] == [7]
    assert len(seen["all"]) == 4 and any("ausgefallen" in str(x.message) for x in w)
    off()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bus.publish("training.start")
    assert len(seen["tr"]) == 2 and len(bus) == 3


def test_jsonl_sink_and_project_events(tmp_path):
    path = tmp_path / "ereignisse.jsonl"
    p = _tab(**{"runtime.events_file": str(path), "training.logging.backends": ["events"]})
    got = []
    p.events.subscribe("training.*", lambda e: got.append(e["thema"]))
    p.train()
    kinds = [json.loads(line)["thema"] for line in path.read_text(encoding="utf-8").splitlines()]
    assert kinds[0] == "training.start" and kinds[-1] == "training.ende" and "training.metriken" in kinds
    assert got[0] == "training.start" and "training.protokoll_ende" in got
    metrics = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if '"training.metriken"' in line]
    assert metrics and all("werte" in m and "schritt" in m for m in metrics)
    n, before = len(events), len(path.read_text(encoding="utf-8").splitlines())
    q = _tab(**{"runtime.events_file": str(path)})                        # anderes Projekt, gleiche Datei: kein zweiter Hörer
    q.train()
    assert len(events) == n and len(path.read_text(encoding="utf-8").splitlines()) - before == 2        # genau start + ende, nicht doppelt
    JsonlSink(tmp_path / "x" / "y.jsonl")({"thema": "a"})
    assert (tmp_path / "x" / "y.jsonl").read_text(encoding="utf-8").count("\n") == 1


def test_search_publishes_trial_events():
    got = []
    p = _tab()
    p.events.subscribe("suche.*", lambda e: got.append(e))
    p.tune("random", space={"training.optimizer.lr": {"min": 1e-3, "max": 1e-2, "log": True}}, trials=2, steps_per_trial=4, apply_best=False)
    assert [e["nr"] for e in got] == [1, 2] and all("training.optimizer.lr" in e["params"] for e in got)


# ================================================================================================ Logger-Status
def test_logger_passes_status_only_to_backends_that_want_it():
    calls = []

    class Old(LogBackend):
        def close(self):
            calls.append(("alt",))

    class New(LogBackend):
        wants_status = True

        def close(self, status="fertig"):
            calls.append(("neu", status))

    logger = RunLogger(extra=[Old(), New()])
    logger.close("fehler")                         # nie gestartet → nichts
    logger.start("lauf", {})
    logger.close("fehler")
    logger.close("fertig")                         # zweites Mal: nichts mehr
    assert calls == [("alt",), ("neu", "fehler")]


# ================================================================================================ Ablauf-Wiederaufnahme
def _run_cfg(path, **over):
    base = {"workflow.journal": str(path), "workflow.check_data": False, "workflow.compare_baseline": False,
            "training.test_split": 0.2, "training.max_steps": 8}
    base.update(over)
    return base


def test_run_resumes_from_the_stage_journal(tmp_path, monkeypatch):
    journal = tmp_path / "ablauf.jsonl"
    first = _tab(**_run_cfg(journal))
    report1 = first.run()
    assert "training" in report1 and "wiederaufgenommen" not in report1 and (tmp_path / "ablauf.jsonl.stand" / "modell.pt").exists()
    lines = [json.loads(x) for x in journal.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["art"] == "lauf" and any(x["art"] == "stufe" and x["name"] == "modell" for x in lines)

    monkeypatch.setattr(Project, "train", lambda *a, **k: (_ for _ in ()).throw(AssertionError("neu trainiert")))
    second = _tab(**_run_cfg(journal))
    report2 = second.run()
    assert report2["wiederaufgenommen"] == ["modell"] and "training" not in report2
    assert report2["test"] == report1["test"]                              # gleiche Testmenge, gleiches Modell
    for (k, a), (_, b) in zip(first.model.state_dict().items(), second.model.state_dict().items()):
        assert torch.equal(a, b), k


def test_run_ignores_a_journal_of_another_configuration(tmp_path, monkeypatch):
    journal = tmp_path / "ablauf.jsonl"
    _tab(**_run_cfg(journal)).run()
    calls = []
    real = Project.train

    def counting(self, *a, **k):
        calls.append(1)
        return real(self, *a, **k)

    monkeypatch.setattr(Project, "train", counting)
    other = _tab(**_run_cfg(journal, **{"training.optimizer.lr": 0.0123}))         # andere Einstellung → neuer Lauf
    report = other.run()
    assert calls and "wiederaufgenommen" not in report
    calls.clear()
    fresh = _tab(**_run_cfg(journal, **{"workflow.resume": False}))                 # ausdrücklich ohne Wiederaufnahme
    fresh.run()
    assert calls and (tmp_path / "ablauf.jsonl.alt").exists()


def test_run_reuses_cross_validation_results(tmp_path, monkeypatch):
    journal = tmp_path / "ablauf.jsonl"
    cfg = _run_cfg(journal, **{"workflow.cross_validation": 2, "training.max_steps": 6})
    first = _tab(**cfg).run()
    monkeypatch.setattr(Project, "cross_validate", lambda *a, **k: (_ for _ in ()).throw(AssertionError("neu gerechnet")))
    second = _tab(**cfg).run()
    assert second["kreuzvalidierung"] == json.loads(json.dumps(first["kreuzvalidierung"], default=str))
    assert set(second["wiederaufgenommen"]) == {"modell", "kreuzvalidierung"}


# ================================================================================================ Daten-Fingerabdruck
def test_fingerprint_is_stable_and_sensitive():
    a = {"x": torch.arange(5000).float().reshape(100, 50), "y": torch.arange(100) % 3}
    f = data_fingerprint(a)
    assert f == data_fingerprint({"y": a["y"].clone(), "x": a["x"].clone()}) and len(f) == 16        # Reihenfolge der Schlüssel egal
    changed = {k: v.clone() for k, v in a.items()}
    changed["x"][37, 11] += 1e-4
    assert data_fingerprint(changed) != f                                                              # kleinste Änderung
    swapped = {k: v.clone() for k, v in a.items()}
    swapped["y"][[0, 1]] = swapped["y"][[1, 0]]
    assert data_fingerprint(swapped) != f                                                              # Vertauschung
    assert data_fingerprint({"x": a["x"].double(), "y": a["y"]}) != f                                  # anderer Datentyp
    assert data_fingerprint({"x": a["x"].reshape(50, 100), "y": a["y"]}) != f                          # andere Form


def test_fingerprint_large_tensors_use_a_sample_plus_exact_checksum(monkeypatch):
    from ki_baukasten.data import fingerprint as F

    monkeypatch.setattr(F, "FULL_LIMIT", 1 << 10)
    x = torch.randn(40000)
    f = F.data_fingerprint(x)
    assert f == F.data_fingerprint(x.clone())
    y = x.clone()
    y[12345] += 1.0
    assert F.data_fingerprint(y) != f


def test_project_fingerprint_changes_with_the_data():
    a, b = _tab(), _tab(**{"data.args.seed": 7})
    assert a.data_fingerprint() == _tab().data_fingerprint() and a.data_fingerprint() != b.data_fingerprint()
