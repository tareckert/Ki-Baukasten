"""Runde 8 – Erweiterungen (Plugins mit Freigabeliste) und Registry-Namensräume."""

import sys
import textwrap

import pytest
from torch import nn

from ki_baukasten import ConfigError, Project
from ki_baukasten.core import plugins as plugmod
from ki_baukasten.core.registry import register, registry, registry_scope


class _FakeEntryPoint:
    def __init__(self, name, fn):
        self.name, self.value, self._fn = name, f"fake:{name}", fn

    def load(self):
        return self._fn


@pytest.fixture()
def clean_plugins(monkeypatch):
    monkeypatch.setattr(plugmod, "_LOADED", {})
    with registry_scope():
        yield


def test_registry_scope_undoes_everything():
    assert "probe_scope" not in registry("activation")
    with registry_scope():
        register("activation", "probe_scope", lambda a: nn.Identity())
        assert "probe_scope" in registry("activation")
        registry("activation").unregister("relu")
        assert "relu" not in registry("activation")
    assert "probe_scope" not in registry("activation") and "relu" in registry("activation")


def test_entry_point_plugin_is_loaded_only_when_listed(clean_plugins, monkeypatch):
    calls = []

    def registrieren():
        calls.append(1)
        register("activation", "plugin_akt", lambda a: nn.Tanh())

    monkeypatch.setattr(plugmod, "_entry_points", lambda: {"meine_bausteine": _FakeEntryPoint("meine_bausteine", registrieren)})
    assert plugmod.available_plugins() == {"meine_bausteine": "fake:meine_bausteine"}
    assert "plugin_akt" not in registry("activation")                       # installiert ≠ geladen
    (info,) = plugmod.load_plugins(["meine_bausteine"])
    assert info.components == ["activation:plugin_akt"] and info.source == "entry_point"
    plugmod.load_plugins(["meine_bausteine"])                                 # nur einmal
    assert calls == [1]
    assert "geladen" in plugmod.plugin_report()


def test_project_runtime_plugins_loads_entry_points_before_building(clean_plugins, monkeypatch):
    monkeypatch.setattr(plugmod, "_entry_points", lambda: {
        "bausteine": _FakeEntryPoint("bausteine", lambda: register("activation", "plugin_sin", lambda a: _Sin()))})
    p = Project.from_preset("tabellen_klassifikation", **{
        "training.callbacks": [], "training.verbose": False, "deployment.show_after_training": False,
        "training.logging.backends": [], "training.max_steps": 2, "runtime.plugins": ["bausteine"]})
    p.set("model.layer.activation", "plugin_sin")
    p.train()
    assert any(isinstance(m, _Sin) for m in p.model.modules())


class _Sin(nn.Module):
    def forward(self, x):
        return x.sin()


def test_modules_need_explicit_permission_and_unknown_plugins_fail(clean_plugins, monkeypatch, tmp_path):
    monkeypatch.setattr(plugmod, "_entry_points", dict)
    (tmp_path / "eigenes_plugin_r8.py").write_text(textwrap.dedent("""
        from torch import nn
        from ki_baukasten import register
        def registrieren():
            register("activation", "modul_akt", lambda a: nn.ReLU())
    """), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ConfigError, match="nicht installiert"):
        plugmod.load_plugins(["eigenes_plugin_r8"])                           # Projektdateien dürfen das nie
    assert "eigenes_plugin_r8" not in sys.modules
    (info,) = plugmod.load_plugins(["eigenes_plugin_r8"], allow_modules=True)
    assert info.source == "modul" and info.components == ["activation:modul_akt"]
    with pytest.raises(ConfigError, match="nicht gefunden"):
        plugmod.load_plugins(["gibt_es_nicht_xyz"], allow_modules=True)


def test_saved_project_with_plugin_component_loads_after_restart(clean_plugins, monkeypatch, tmp_path):
    """Reihenfolge-Falle: Modell-Einstellungen werden vor 'runtime' gelesen – die Erweiterung muss vorher geladen sein."""
    monkeypatch.setattr(plugmod, "_entry_points", lambda: {
        "bausteine": _FakeEntryPoint("bausteine", lambda: register("activation", "plugin_sin2", lambda a: _Sin()))})
    with registry_scope():
        p = Project.from_preset("tabellen_klassifikation", **{
            "training.callbacks": [], "training.verbose": False, "deployment.show_after_training": False,
            "training.logging.backends": [], "training.max_steps": 2, "runtime.plugins": ["bausteine"],
            "model.layer.activation": "plugin_sin2"})
        p.train()
        target = p.save(tmp_path / "mit_plugin")
    assert "plugin_sin2" not in registry("activation")                        # „neuer Prozess“: Baustein weg
    monkeypatch.setattr(plugmod, "_LOADED", {})
    q = Project.load(target)
    assert "plugin_sin2" in registry("activation") and any(isinstance(m, _Sin) for m in q.model.modules())
