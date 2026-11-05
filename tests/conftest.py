"""Gemeinsame Test-Einstellungen: deterministisch, ruhig, klein – und **ohne Netzwerk**.

Die ganze Testsuite läuft mit der harten Netzwerksperre (``runtime.network_guard = "lan"``): jede Verbindung außer
zum eigenen Rechner oder in private Netze schlägt mit ``OfflineError`` fehl. So ist bewiesen, dass Training, Export,
Dienst und Oberfläche ohne Internet funktionieren.
"""

import pytest
import torch

from ki_baukasten.core.offline import set_network_guard, set_offline


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@pytest.fixture(scope="session", autouse=True)
def _offline_session():
    set_offline(True)
    set_network_guard("lan")
    yield
    set_network_guard("aus")


def quiet(cfg):
    """Schaltet die Konsolenausgabe eines Projekts/Trainings ab."""
    cfg.training.verbose = False
    return cfg
