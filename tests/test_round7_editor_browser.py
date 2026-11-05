"""KI-Editor im echten Browser (Chromium über Playwright/Node): Drag-and-drop, Upload, Training mit Live-Kurve, Handy-Ansicht.

Übersprungen, wenn ``node`` oder das Node-Paket ``playwright`` samt Browser fehlen."""

import os
import random
import shutil
import subprocess
import threading
from pathlib import Path

import pytest
import torch

from ki_baukasten.core.tensorfile import save_safetensors
from ki_baukasten.ui.editor import create_editor

SCRIPT = Path(__file__).parent / "browser" / "editor_e2e.js"
pytestmark = [pytest.mark.browser, pytest.mark.slow]


def _node() -> str:
    node = shutil.which("node")
    if not node:
        pytest.skip("node ist nicht installiert")
    probe = subprocess.run([node, "-e", "require('playwright')"], capture_output=True, text=True)
    if probe.returncode != 0:
        pytest.skip("das Node-Paket 'playwright' fehlt")
    return node


def test_editor_end_to_end_in_chromium(tmp_path):
    node = _node()
    files = tmp_path / "dateien"
    files.mkdir()
    rnd = random.Random(1)
    rows = ["alter;gehalt;stadt;gekauft"]
    for _ in range(300):
        a, g = rnd.randint(18, 70), round(rnd.uniform(20, 120), 1)
        rows.append(f"{a};{str(g).replace('.', ',')};{rnd.choice(['Berlin', 'Köln', 'Wien'])};{int(a * g > 2600)}")
    (files / "kunden.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    save_safetensors({"model.layers.0.weight": torch.randn(8, 8), "model.layers.0.bias": torch.zeros(8)}, files / "mini.safetensors")
    (files / "boese.exe").write_bytes(b"MZ")
    shots = tmp_path / "bilder"
    shots.mkdir()

    server, service, token = create_editor(tmp_path / "arbeit", "127.0.0.1", 0, "browser-token")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        env = dict(os.environ, EDITOR_URL=f"http://127.0.0.1:{server.server_address[1]}/?token={token}", EDITOR_FILES=str(files),
                   EDITOR_SHOTS=str(shots))
        result = subprocess.run([node, str(SCRIPT)], env=env, capture_output=True, text=True, timeout=900)
    finally:
        server.shutdown()
        server.server_close()
    if result.returncode == 77:
        pytest.skip("Chromium ist nicht startbar: " + result.stderr.strip()[:200])
    assert result.returncode == 0, result.stdout[-3000:] + "\n" + result.stderr[-2000:]
    assert "ALLES OK" in result.stdout
    assert (tmp_path / "arbeit" / "projekte" / "e2e_projekt" / "projekt.json").exists()
