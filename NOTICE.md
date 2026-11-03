# Hinweise zu Herkunft und Lizenzen

Der KI-Baukasten steht unter der MIT-Lizenz (siehe `LICENSE`).

**Eigene Umsetzung.** Alle Verfahren sind in diesem Repository **selbst implementiert**; es wurde kein Quelltext aus
anderen Projekten übernommen. Die Bausteine beruhen auf veröffentlichten Verfahren und allgemein bekannten Konzepten
(z. B. LoRA, GPTQ, AWQ, HQQ, PagedAttention, Speculative Decoding, TIES/DARE-Merging, CMA-ES, TPE, ASHA) – die
jeweiligen Arbeiten sind in den Tooltips bzw. Quellenangaben der Komponenten genannt.

**Vergleichsprojekte.** Anregungen aus Projekten wie Unsloth (AGPL-3.0), Langflow, Colibri, llama.cpp, vLLM oder
bitsandbytes betreffen ausschließlich **Konzepte**. Unter strengen Copyleft-Lizenzen stehender Quelltext (z. B.
AGPL) wird bewusst **nicht** kopiert; wer Teile aus solchen Projekten übernehmen will, muss zuvor deren Lizenz
rechtlich prüfen.

**Abhängigkeiten.** Pflicht: PyTorch (BSD-3-Clause). Optional und nie automatisch nachinstalliert: PyYAML (MIT),
Gymnasium (MIT), safetensors (Apache-2.0), tokenizers/transformers (Apache-2.0), ONNX/ONNX Runtime (Apache-2.0/MIT).
Die Web-Oberfläche des Editors benötigt **keine** externen Bibliotheken, Schriften oder Dienste – alles liegt im Paket.
