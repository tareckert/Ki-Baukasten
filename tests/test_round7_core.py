"""Runde 7 – Kern: Registry-Sicherheit, torch-freier Kern, Schema-Versionen, Offline-Modus, sicheres Speichern."""

import json
import socket
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from ki_baukasten import BaseConfig, Param, T
from ki_baukasten.core import migrations
from ki_baukasten.core.errors import ConfigError, RegistryError
from ki_baukasten.core.offline import (OfflineError, RuntimeConfig, allow_network, current_guard, is_local_host,
                                       is_offline, is_remote_uri, network_guard, require_network, set_network_guard,
                                       set_offline)
from ki_baukasten.core.registry import Registry
from ki_baukasten.core.safeio import (UnsafeFileError, atomic_save, atomic_write_text, read_manifest, register, safe_load,
                                      sha256_file, valid_entries)

ROOT = Path(__file__).resolve().parent.parent


def _reg() -> Registry:
    return Registry("test", "Test", T("t"))


# ---------------------------------------------------------------------------------------------- Registry
def test_alias_never_hides_a_real_component():
    r = _reg()
    r.register("alpha", lambda a: "A", aliases=("beta",))
    with pytest.raises(RegistryError, match="bereits Alias"):
        r.register("beta", lambda a: "B")                       # Name = fremder Alias → abgelehnt
    r.register("beta", lambda a: "B", override=True)           # ausdrücklich ersetzen: Alias wird zum Namen
    assert r.get("beta").factory(None) == "B" and r.get("alpha").aliases == ("beta",)
    assert r._lookup("beta") == "beta"                          # echte Namen haben Vorrang


def test_alias_conflicts_are_rejected():
    r = _reg()
    r.register("alpha", lambda a: 1, aliases=("a",))
    r.register("gamma", lambda a: 2)
    with pytest.raises(RegistryError, match="verdecken"):
        r.register("delta", lambda a: 3, aliases=("gamma",))     # Alias = vorhandener Name
    with pytest.raises(RegistryError, match="bereits zu 'alpha'"):
        r.register("epsilon", lambda a: 4, aliases=("a",))       # Alias = Alias einer anderen Komponente


def test_override_and_unregister_only_touch_own_aliases():
    r = _reg()
    r.register("alpha", lambda a: 1, aliases=("a1", "a2"))
    r.register("beta", lambda a: 2, aliases=("b1",))
    r.register("alpha", lambda a: 11, aliases=("a3",), override=True)
    assert "a1" not in r and "a2" not in r and "a3" in r        # alte Aliase sind weg
    r.unregister("alpha")
    assert "a3" not in r and "b1" in r and r.get("b1").name == "beta"


def test_isolated_registry_discards_changes():
    r = _reg()
    r.register("alpha", lambda a: 1)
    with r.isolated():
        r.register("beta", lambda a: 2)
        r.unregister("alpha")
        assert "beta" in r and "alpha" not in r
    assert "alpha" in r and "beta" not in r


def test_component_metadata_and_missing_packages():
    r = _reg()
    r.register("x", lambda a: 1, requires=("gibt_es_garantiert_nicht_xyz",), version="3",
               capabilities={"devices": ["cuda"], "dtypes": ["float16"]})
    c = r.get("x")
    assert c.version == "3" and c.missing() == ["gibt_es_garantiert_nicht_xyz"] and not c.available
    assert c.supports("cuda", "float16") and not c.supports("cpu") and not c.supports("cuda", "float32")


def test_autoload_failure_is_not_remembered(monkeypatch):
    """Scheitert ein Modul, bleibt der Zustand 'nicht geladen' – der nächste Versuch läuft erneut."""
    import importlib

    regmod = importlib.import_module("ki_baukasten.core.registry")

    monkeypatch.setattr(regmod, "_autoloaded", False)
    monkeypatch.setattr(regmod, "_BUILTIN_MODULES", ("ki_baukasten.gibt_es_nicht",))
    with pytest.raises(ModuleNotFoundError):
        regmod._autoload()
    assert regmod._autoloaded is False and regmod._loading is False
    with pytest.raises(ModuleNotFoundError):                    # zweiter Versuch: wieder der echte Fehler
        regmod._autoload()


def test_autoload_is_thread_safe():
    code = textwrap.dedent("""
        import threading
        from ki_baukasten.core import registry
        errors = []
        def work():
            try:
                registry("activation").build("gelu")
            except Exception as exc:
                errors.append(repr(exc))
        ts = [threading.Thread(target=work) for _ in range(6)]
        [t.start() for t in ts]; [t.join() for t in ts]
        print("fehler:", errors)
    """)
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert "fehler: []" in r.stdout, r.stdout + r.stderr


def test_autoload_finds_every_builtin_component():
    """Nach dem Autoload sind alle Bausteine da – auch die der Kompression (Registry ``compress_step``,
    Struktur-Operationen), die früher beim Nachschlagen fehlten, solange ``Project`` nicht importiert war."""
    code = textwrap.dedent("""
        import importlib, json, pkgutil
        import ki_baukasten
        from ki_baukasten.core.registry import all_registries
        auto = {k: sorted(r.names()) for k, r in all_registries().items()}
        for m in pkgutil.walk_packages(ki_baukasten.__path__, "ki_baukasten."):
            if m.name.endswith("__main__") or ".gui" in m.name or m.name.endswith((".assistant", ".inspector")):
                continue                                     # Tk-Oberfläche: braucht tkinter
            importlib.import_module(m.name)
        voll = {k: sorted(r.names()) for k, r in all_registries().items()}
        fehlt = {k: sorted(set(voll.get(k, [])) - set(auto.get(k, []))) for k in voll}
        print("FEHLT:", json.dumps({k: v for k, v in fehlt.items() if v}))
        print("COMPRESS:", len(auto.get("compress_step", [])))
    """)
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert "FEHLT: {}" in r.stdout, r.stdout + r.stderr
    assert "COMPRESS: 0" not in r.stdout


def test_pyproject_metadata_builds_with_current_setuptools():
    """Lizenz als SPDX-Ausdruck: setuptools >= 77 lehnt die Tabellenform ``{ text = ... }`` zusammen mit ``license-files``
    ab (``pip install -e .`` bräche dann ab); die Editor-Dateien müssen als Paketdaten mitgeliefert werden."""
    tomllib = pytest.importorskip("tomllib")                              # Python >= 3.11
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    assert isinstance(project["license"], str) and project["license-files"] == ["LICENSE"]
    assert (ROOT / "LICENSE").is_file()
    assert any(r.replace(" ", "").startswith("setuptools>=77") for r in data["build-system"]["requires"])
    patterns = data["tool"]["setuptools"]["package-data"]["ki_baukasten.ui.editor"]
    assert "static/*" in patterns and (ROOT / "ki_baukasten" / "ui" / "editor" / "static" / "index.html").is_file()


# ---------------------------------------------------------------------------------------------- torch-freier Kern
def test_core_works_without_torch():
    code = textwrap.dedent("""
        import sys, importlib.abc
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                if name == "torch" or name.startswith("torch."):
                    raise ModuleNotFoundError("kein torch", name="torch")
        sys.meta_path.insert(0, Block())
        import ki_baukasten
        from ki_baukasten import BaseConfig, Param, T, registry
        from ki_baukasten.core.offline import RuntimeConfig, set_offline
        from ki_baukasten.core.migrations import migrate
        class C(BaseConfig):
            x = Param(3, min=1, max=9, tooltip=T("t"))
        c = C(); c.x = 5
        import tempfile, os
        d = tempfile.mkdtemp(); c.save(os.path.join(d, "c.json"), only_changed=True, meta={"schema": 1})
        assert C.load(os.path.join(d, "c.json")).x == 5
        assert "torch" not in sys.modules, "torch wurde doch geladen"
        print("ok")
    """)
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.stdout.strip() == "ok", r.stdout + r.stderr


def test_lazy_top_level_names():
    code = ("import sys, time; t = time.time(); import ki_baukasten as k; fast = time.time() - t; "
            "assert 'torch' not in sys.modules; P = k.Project; assert 'torch' in sys.modules; "
            "assert k.Trainer and k.build_model and k.get_preset; assert 'Project' in dir(k); print('ok', fast < 1.5)")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.stdout.strip() == "ok True", r.stdout + r.stderr
    with pytest.raises(AttributeError):
        import ki_baukasten
        ki_baukasten.gibt_es_nicht


# ---------------------------------------------------------------------------------------------- Schema-Versionen
def test_project_file_has_meta_and_migrates(tmp_path, monkeypatch):
    from ki_baukasten import Project

    p = Project.from_preset("tabellen_klassifikation")
    p.config.deployment.export.compact_config = True
    p.save(tmp_path)
    data = json.loads((tmp_path / "projekt.json").read_text())
    assert data["_meta"]["schema"] == migrations.SCHEMA_VERSION and "ki_baukasten" in data["_meta"]
    monkeypatch.setattr(migrations, "SCHEMA_VERSION", 2)
    monkeypatch.setitem(migrations.MIGRATIONS, 1, lambda d: ({**d, "name": d["name"] + "_neu"}, ["Schema 1 → 2"]))
    monkeypatch.setattr(migrations, "DEFAULT_PINS", [("99.0.0", "training.seed", 7, "Test")])
    q = Project.from_file(tmp_path / "projekt.json")
    assert q.config.name.endswith("_neu") and q.config.training.seed == 7
    assert any("Schema 1" in n for n in q.notes) and any("training.seed" in n for n in q.notes)


def test_migrate_keeps_input_and_warns_on_newer_files():
    data = {"name": "x", "_meta": {"schema": 99}}
    out, notes = migrations.migrate(data)
    assert data == {"name": "x", "_meta": {"schema": 99}} and any("neueren Version" in n for n in notes) and out


def test_datasetbundle_and_helpers_have_no_cycles():
    from ki_baukasten.analysis._datautil import _tensors
    from ki_baukasten.analysis.datacheck import _tensors as again
    from ki_baukasten.data.datasets import DatasetBundle
    from ki_baukasten.data.types import DatasetBundle as same

    assert _tensors is again and DatasetBundle is same


# ---------------------------------------------------------------------------------------------- Offline
def test_local_hosts_and_remote_uris():
    assert is_local_host("127.0.0.1") and is_local_host("::1") and is_local_host("localhost")
    assert not is_local_host("10.0.0.5") and is_local_host("10.0.0.5", lan=True)
    assert not is_local_host("8.8.8.8", lan=True) and not is_local_host("example.org", lan=True)
    assert is_remote_uri("https://mlflow.example.org") and not is_remote_uri("file:///tmp/x")
    assert not is_remote_uri("./mlruns") and not is_remote_uri("http://127.0.0.1:5000") and not is_remote_uri(None)


def test_network_guard_blocks_external_connections_but_not_local_ones():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    before = current_guard()
    try:
        with network_guard("lokal"):
            c = socket.create_connection(("127.0.0.1", port), timeout=2)        # erlaubt
            c.close()
            with pytest.raises(OfflineError):
                socket.create_connection(("93.184.216.34", 80), timeout=1)        # extern
            with pytest.raises(OfflineError):
                socket.getaddrinfo("example.org", 80)                              # schon die DNS-Abfrage
            with pytest.raises(OfflineError):
                socket.socket().connect(("192.168.1.10", 80))                      # privat: nur im lan-Modus
        assert current_guard() == before
        with allow_network():
            assert not is_offline() and current_guard() == "aus"
        assert current_guard() == before                                            # Sperre kommt zurück
    finally:
        server.close()


def test_offline_flag_and_env(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    set_offline(True)
    assert is_offline()
    import os

    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"
    with pytest.raises(OfflineError, match="Netzwerkzugriff"):
        require_network("Ein Download")
    with allow_network():
        require_network("Ein Download")          # erlaubt
    assert is_offline()


def test_project_cannot_loosen_the_guard():
    from ki_baukasten import Project

    before = current_guard()
    assert before == "lan"                       # conftest
    Project.from_preset("tabellen_klassifikation")           # runtime.network_guard = "aus"
    assert current_guard() == "lan"
    p = Project.from_preset("tabellen_klassifikation")
    p.set("runtime.network_guard", "lokal")
    p.build()
    assert current_guard() == "lokal"
    set_network_guard("lan")


def test_remote_loggers_become_local_in_offline_mode(tmp_path, monkeypatch):
    import types
    import warnings

    from ki_baukasten.training.logger import MLflowBackend, MLflowConfig, WandbBackend, WandbConfig

    calls = {}
    fake_wandb = types.SimpleNamespace(init=lambda **kw: calls.update(wandb=kw) or types.SimpleNamespace(
        log=lambda *a, **k: None, finish=lambda: None))
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    fake_mlflow = types.SimpleNamespace(set_tracking_uri=lambda u: calls.update(uri=u), set_experiment=lambda e: None,
                                        start_run=lambda **k: None, log_params=lambda p: None,
                                        log_metrics=lambda *a, **k: None, end_run=lambda: None)
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    run = types.SimpleNamespace(name="t", directory=tmp_path)
    set_offline(True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        WandbBackend(WandbConfig(mode="online")).start(run, {})
        MLflowBackend(MLflowConfig(tracking_uri="https://mlflow.example.org")).start(run, {})
    assert calls["wandb"]["mode"] == "offline" and calls["uri"].startswith("file:") and str(tmp_path) in calls["uri"]
    assert sum("runtime.offline" in str(w.message) for w in caught) == 2


def test_huggingface_import_needs_a_local_folder(tmp_path):
    pytest.importorskip("transformers")
    from ki_baukasten.models.external import _load_hf

    with pytest.raises(OfflineError):
        _load_hf("org/modell-das-es-nur-im-hub-gibt", "base")


def test_runtime_config_defaults_and_cache(tmp_path):
    from ki_baukasten.core.offline import cache_path

    cfg = RuntimeConfig()
    assert cfg.offline is True and cfg.network_guard == "aus" and cfg.trust_remote_code is False
    cfg.cache_dir = str(tmp_path / "zw")
    assert cache_path("tokenisierung", cfg) == tmp_path / "zw" / "tokenisierung" and (tmp_path / "zw").is_dir()


# ---------------------------------------------------------------------------------------------- sicheres Speichern
def test_atomic_save_keeps_old_file_on_crash(tmp_path):
    import torch

    target = tmp_path / "w.pt"
    sha = atomic_save({"a": torch.ones(3)}, target)
    assert sha == sha256_file(target) and not list(tmp_path.glob(".*tmp*"))
    real = torch.save

    def crash(obj, f, *a, **k):
        f.write(b"halb")
        raise KeyboardInterrupt

    torch.save = crash
    try:
        with pytest.raises(KeyboardInterrupt):
            atomic_save({"b": torch.zeros(2)}, target)
    finally:
        torch.save = real
    assert sha256_file(target) == sha and not list(tmp_path.glob(".*tmp*"))
    assert safe_load(target)["a"].sum() == 3


def test_manifest_detects_damaged_files(tmp_path):
    import torch

    for step in (1, 2, 3):
        f = tmp_path / f"s{step}.pt"
        register(f, atomic_save({"step": step, "t": torch.zeros(4)}, f), step=step, kind="schritt")
    assert [e["step"] for _, e in valid_entries(tmp_path)] == [3, 2, 1]
    with open(tmp_path / "s3.pt", "r+b") as fh:
        fh.seek(40)
        fh.write(b"KAPUTT")
    assert [e["step"] for _, e in valid_entries(tmp_path)] == [2, 1]
    (tmp_path / "s2.pt").unlink()
    assert [e["step"] for _, e in valid_entries(tmp_path)] == [1]
    assert len(read_manifest(tmp_path)["entries"]) == 3


class Gefaehrlich:           # Modulebene, damit pickle die Klasse findet
    pass


def test_safe_load_refuses_pickled_objects(tmp_path):
    import torch

    f = tmp_path / "x.pt"
    torch.save({"obj": Gefaehrlich()}, f)
    with pytest.raises(UnsafeFileError, match="allow_pickle"):
        safe_load(f, what="Testdatei")
    with pytest.warns(UserWarning, match="allow_pickle"):
        assert "obj" in safe_load(f, allow_pickle=True)


def test_atomic_text_and_config_save(tmp_path):
    atomic_write_text(tmp_path / "a.txt", "hallo")
    assert (tmp_path / "a.txt").read_text() == "hallo"

    class C(BaseConfig):
        x = Param(1, tooltip=T("t"))

    C().save(tmp_path / "c.json")
    assert json.loads((tmp_path / "c.json").read_text()) == {"x": 1}
    with pytest.raises(ConfigError):
        c = C()
        c._values["x"] = object()
        c.save(tmp_path / "d.json")
    assert not (tmp_path / "d.json").exists()                  # nie eine halbe Datei
