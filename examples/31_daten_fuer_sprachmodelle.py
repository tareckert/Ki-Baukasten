"""
Beispiel 31 – Daten für Sprachmodelle: Byte-BPE, Dubletten, Packing mit Dokument-Masken, Token-Budget, NEFTune
==============================================================================================================

* ``ByteBPETokenizer``: kennt jedes Byte, kodiert also **jeden** Text verlustfrei (Emojis, Umlaute, fremde Schriften)
* ``deduplicate``: exakte und fast gleiche Dokumente erkennen (MinHash + LSH)
* Datensatz ``packed_text``: Dokumente lückenlos zu Folgen fester Länge packen; Aufmerksamkeit und Verlust enden an
  den Dokumentgrenzen (kein Mitlesen des Nachbardokuments)
* ``training.max_tokens_per_batch``: Token-Budget statt fester Batchgröße
* ``training.regularization.neftune_alpha``: NEFTune (Rauschen auf den Einbettungen) für das Feintuning

Ausführen:  python examples/31_daten_fuer_sprachmodelle.py
"""

import warnings

from ki_baukasten import Project
from ki_baukasten.data.dedup import deduplicate
from ki_baukasten.data.tokenizers import ByteBPETokenizer

warnings.simplefilter("ignore")

# --- 1. Byte-BPE: jeder Text geht verlustfrei hin und zurück ---------------------------------------
korpus = ("Der schnelle braune Fuchs springt über den faulen Hund. Die Katze schläft auf dem Sofa. " * 30
          + "Größe: 42 € – naïve café 日本語 😀")
tok = ByteBPETokenizer(korpus, vocab_size=400, special_tokens=["<|ende|>"])
for text in ("Hallo Welt", "ÄÖÜ äöü ß €", "日本語のテキスト", "😀🚀 Emojis", "ganz Neues: 🦄"):
    ids = tok.encode(text)
    print(f"{text!r:<24} → {len(ids):>2} Token, zurück: {tok.decode(ids) == text}")
print(f"Der ganze Korpus: {len(korpus.encode('utf-8'))} Bytes → {len(tok.encode(korpus))} Token\n")

# --- 2. Dubletten erkennen ------------------------------------------------------------------------
basis = "Der schnelle braune Fuchs springt über den faulen Hund und läuft weit durch den dunklen Wald bis zum See"
dokumente = [basis, basis.upper(), basis + " heute", "Ein ganz anderer Text über Rechenmaschinen und ihre Geschichte in Europa",
             basis.replace("schnelle", "flinke"), "Kurz", "Kurz", "Noch ein völlig verschiedenes Dokument über Wetter und Klima"]
behalten, bericht = deduplicate(dokumente, threshold=0.6, shingle=2)
print(bericht)
print(f"behalten: {behalten}\n")

# --- 3. Packen mit Dokument-Masken, Token-Budget, NEFTune → ein kleines Sprachmodell ----------------
dokumente = [f"Dokument {i}: " + "ein kurzer Satz über Zahlen und Dinge. " * (2 + i % 4) for i in range(40)]
text = "\n\n".join(dokumente + dokumente[:6])           # sechs Dokumente stehen doppelt im Korpus
p = Project.from_preset("sprachmodell_mini", **{
    "data": {"name": "packed_text", "args": {"text": text, "seq_len": 48, "tokenizer": "bytebpe", "vocab_size": 300,
                                             "dedup": "exakt"}},
    "training.max_steps": 40, "training.batch_size": 8, "training.validation_split": 0.1,
    "training.regularization.neftune_alpha": 5.0,
    "training.callbacks": [], "training.verbose": False, "training.logging.backends": [],
    "deployment.show_after_training": False})
info = p.data().info
print("Datensatz:", info["packing"])
print("Dubletten:", info["dedup"])
verlauf = [r for r in p.train() if "loss" in r]
print(f"Verlust {verlauf[0]['loss']:.3f} → {verlauf[-1]['loss']:.3f} (mit NEFTune-Rauschen im Training)")

# --- 4. Token-Budget: gleich viele Token je Batch, egal wie lang die Beispiele sind ---------------
q = Project.from_preset("sprachmodell_mini", **{
    "data": {"name": "packed_text", "args": {"text": text, "seq_len": 48, "tokenizer": "bytebpe", "vocab_size": 300}},
    "training.max_steps": 10, "training.max_tokens_per_batch": 600,
    "training.callbacks": [], "training.verbose": False, "training.logging.backends": [],
    "deployment.show_after_training": False})
q.train()
print(f"Token-Budget 600 je Batch: Training lief durch ({q.trainer.global_step} Schritte)")
