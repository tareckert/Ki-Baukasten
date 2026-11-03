"""
ki_baukasten.ui.editor
======================

**KI-Editor** – die Weboberfläche des Baukastens: modernes Design, Drag-and-drop-Netzeditor, jede Einstellung mit
Erklärung und An/Aus/Eigen-Schalter, Live-Training, Hardware-/Speicher-Analyse, Daten-Upload, Export.

    python -m ki_baukasten editor            # öffnet den Browser mit der geschützten Adresse

Läuft vollständig lokal und offline (keine Schriften, Skripte oder Bilder aus dem Netz).
"""

from .server import create_editor, run_editor
from .service import EditorError, EditorService

__all__ = ["EditorService", "EditorError", "create_editor", "run_editor"]
