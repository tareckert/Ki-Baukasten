"""
ki_baukasten.data.tokenizers
============================

Tokenizer für Textdaten – ohne Zusatzpakete.

=========  ===================================================================================
Art        Eigenschaften
=========  ===================================================================================
zeichen    jedes Zeichen ein Token – winziges Vokabular, lange Folgen, kein "unbekanntes Wort"
wort       Wörter (und Satzzeichen) – kurze Folgen, aber unbekannte Wörter werden ``<unk>``
bpe        Byte-Pair-Encoding wie bei GPT/LLaMA: häufige Zeichenfolgen werden zu einem Token
           zusammengefasst – guter Kompromiss aus Vokabulargröße und Folgenlänge
bytebpe    **Byte-Level-BPE** (GPT-2/LLaMA-3/Qwen-Art): das Alphabet sind die 256 Bytes – *jeder* Text (Emojis, fremde
           Schriften, Binärreste) ist darstellbar, ``<unk>`` kommt nie vor; Spezial-Tokens und Chat-Vorlagen; Import
           vorhandener ``vocab.json`` + ``merges.txt``
=========  ===================================================================================

IDs: 0 = ``<pad>``, 1 = ``<unk>`` (bei zeichen/wort/bpe/bytebpe), danach das gelernte Vokabular.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

PAD, UNK = 0, 1
_SPACE = "▁"   # markiert ein vorangestelltes Leerzeichen (wie SentencePiece)


class _Base:
    kind = "basis"

    def __init__(self) -> None:
        self.itos: list[str] = ["<pad>", "<unk>"]
        self.stoi: dict[str, int] = {}

    def _finish(self) -> None:
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def decode(self, ids: Any) -> str:
        return "".join(self.itos[int(i)] for i in ids if 1 < int(i) < len(self.itos))

    def __len__(self) -> int:
        return self.vocab_size

    def to_dict(self) -> dict[str, Any]:
        """Gelernter Zustand als JSON-fähiges dict (zum Speichern mit dem Modell)."""
        return {"kind": self.kind, "itos": list(self.itos)}

    def _restore(self, d: dict[str, Any]) -> None:
        pass

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.kind}: {self.vocab_size} Tokens>"


class CharTokenizer(_Base):
    """Zeichen-Tokenizer (ID 0 = Padding, 1 = unbekanntes Zeichen)."""

    kind = "zeichen"

    def __init__(self, text: str):
        super().__init__()
        self.chars = sorted(set(text))
        self.itos += self.chars
        self._finish()

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(c, UNK) for c in text]

    def _restore(self, d: dict[str, Any]) -> None:
        self.chars = self.itos[2:]


class WordTokenizer(_Base):
    """Wort-Tokenizer: Wörter und Satzzeichen, häufigste ``vocab_size`` Einträge."""

    kind = "wort"
    _RX = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    def __init__(self, text: str, vocab_size: int = 5000, lowercase: bool = True):
        super().__init__()
        self.lowercase = lowercase
        counts = Counter(self._split(text))
        self.itos += [w for w, _ in counts.most_common(max(0, vocab_size - 2))]
        self._finish()

    def _split(self, text: str) -> list[str]:
        return self._RX.findall(text.lower() if self.lowercase else text)

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(w, UNK) for w in self._split(text)]

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "lowercase": self.lowercase}

    def _restore(self, d: dict[str, Any]) -> None:
        self.lowercase = bool(d.get("lowercase", True))

    def decode(self, ids: Any) -> str:
        words = [self.itos[int(i)] for i in ids if 0 < int(i) < len(self.itos)]   # <unk> bleibt sichtbar
        out = ""
        for w in words:
            out += w if (not out or re.fullmatch(r"[^\w\s]", w)) else " " + w
        return out


class BPETokenizer(_Base):
    """Byte-Pair-Encoding auf Zeichenebene (wie GPT/LLaMA-Tokenizer, vereinfacht).

    Training: alle Wörter in Zeichen zerlegen und wiederholt das häufigste benachbarte Paar zu einem
    neuen Token verschmelzen, bis ``vocab_size`` erreicht ist.
    """

    kind = "bpe"

    def __init__(self, text: str, vocab_size: int = 1000, max_train_chars: int = 2_000_000):
        super().__init__()
        words = Counter(self._pretokenize(text[:max_train_chars]))
        alphabet = sorted({c for w in words for c in w})
        self.itos += alphabet
        splits = {w: list(w) for w in words}
        self.merges: dict[tuple[str, str], int] = {}
        while len(self.itos) < vocab_size:
            pairs: Counter = Counter()
            for w, freq in words.items():
                s = splits[w]
                for a, b in zip(s, s[1:]):
                    pairs[(a, b)] += freq
            if not pairs:
                break
            (a, b), freq = pairs.most_common(1)[0]
            if freq < 2:
                break
            self.merges[(a, b)] = len(self.merges)
            self.itos.append(a + b)
            for w, s in splits.items():
                i, out = 0, []
                while i < len(s):
                    if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                        out.append(a + b)
                        i += 2
                    else:
                        out.append(s[i])
                        i += 1
                splits[w] = out
        self._finish()
        self._cache: dict[str, list[int]] = {}

    @staticmethod
    def _pretokenize(text: str) -> list[str]:
        return [m.replace(" ", _SPACE) for m in re.findall(r" ?[^\s]+|\s+", text)]

    def _encode_word(self, word: str) -> list[int]:
        if word in self._cache:
            return self._cache[word]
        s = list(word)
        while len(s) > 1:
            ranked = [(self.merges.get((a, b), 1 << 30), i) for i, (a, b) in enumerate(zip(s, s[1:]))]
            rank, i = min(ranked)
            if rank == 1 << 30:
                break
            s = s[:i] + [s[i] + s[i + 1]] + s[i + 2:]
        ids = [self.stoi.get(t, UNK) for t in s]
        self._cache[word] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        return [i for w in self._pretokenize(text) for i in self._encode_word(w)]

    def decode(self, ids: Any) -> str:
        return super().decode(ids).replace(_SPACE, " ")

    def to_dict(self) -> dict[str, Any]:
        order = sorted(self.merges, key=self.merges.get)
        return {**super().to_dict(), "merges": [list(m) for m in order]}

    def _restore(self, d: dict[str, Any]) -> None:
        self.merges = {(a, b): i for i, (a, b) in enumerate(d.get("merges", []))}
        self._cache = {}


# ===========================================================================
# Byte-Level-BPE
# ===========================================================================

def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2-Zuordnung: jedes der 256 Bytes → ein sichtbares Unicode-Zeichen (Leerzeichen & Co. werden lesbar)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


# Vorzerlegung wie GPT-2 (ohne \p{L}): Kürzel, Wörter, Zahlen, Satzzeichen, Leerraum – jeweils mit führendem Leerzeichen.
_BYTE_PAT = re.compile(r"'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")

CHAT_TEMPLATES: dict[str, dict[str, str]] = {
    "chatml": {"turn": "<|im_start|>{role}\n{content}<|im_end|>\n", "generation": "<|im_start|>assistant\n",
               "special": "<|im_start|>,<|im_end|>"},
    "einfach": {"turn": "### {role}:\n{content}\n\n", "generation": "### assistant:\n", "special": ""},
}


class ByteBPETokenizer(_Base):
    """Byte-Level-BPE: Basis sind die 256 Bytes, darüber gelernte Verschmelzungen. Jeder Text ist kodierbar und
    ``decode(encode(text)) == text`` gilt **immer** (auch für Emojis, fremde Schriften und kaputtes UTF-8)."""

    kind = "bytebpe"

    def __init__(self, text: str = "", vocab_size: int = 1000, special_tokens: tuple[str, ...] | list[str] = (),
                 max_train_chars: int = 2_000_000):
        super().__init__()
        self._init_bytes()
        self.merges: dict[tuple[str, str], int] = {}
        self.special: list[str] = []
        self._skip: set[int] = {0, 1}
        self._cache: dict[str, list[int]] = {}
        self.itos += [self._b2u[b] for b in range(256)]
        n_special = len(set(special_tokens))
        words = Counter(self._pretokenize(text[:max_train_chars]))
        splits = {w: list(w) for w in words}
        while len(self.itos) < vocab_size - n_special:
            pairs: Counter = Counter()
            for w, freq in words.items():
                sp = splits[w]
                for a, b in zip(sp, sp[1:]):
                    pairs[(a, b)] += freq
            if not pairs:
                break
            (a, b), freq = pairs.most_common(1)[0]
            if freq < 2:
                break
            self.merges[(a, b)] = len(self.merges)
            self.itos.append(a + b)
            for w, sp in splits.items():
                i, out = 0, []
                while i < len(sp):
                    if i + 1 < len(sp) and sp[i] == a and sp[i + 1] == b:
                        out.append(a + b)
                        i += 2
                    else:
                        out.append(sp[i])
                        i += 1
                splits[w] = out
        self._finish()
        if special_tokens:
            self.add_special_tokens(list(special_tokens))

    # ------------------------------------------------------------------ Hilfen
    def _init_bytes(self) -> None:
        self._b2u = _bytes_to_unicode()
        self._u2b = {u: b for b, u in self._b2u.items()}

    def _pretokenize(self, text: str) -> list[str]:
        return ["".join(self._b2u[b] for b in piece.encode("utf-8")) for piece in _BYTE_PAT.findall(text)]

    def _encode_word(self, word: str) -> list[int]:
        hit = self._cache.get(word)
        if hit is not None:
            return hit
        sp = list(word)
        while len(sp) > 1:
            rank, i = min((self.merges.get((a, b), 1 << 30), i) for i, (a, b) in enumerate(zip(sp, sp[1:])))
            if rank == 1 << 30:
                break
            sp = sp[:i] + [sp[i] + sp[i + 1]] + sp[i + 2:]
        ids: list[int] = []
        for t in sp:
            if t in self.stoi:
                ids.append(self.stoi[t])
            else:                                          # (nur bei importierten, unstimmigen Dateien) in Bytes zerlegen
                ids.extend(self.stoi[c] for c in t if c in self.stoi)
        self._cache[word] = ids
        return ids

    # ------------------------------------------------------------------ Spezial-Tokens
    def add_special_tokens(self, tokens: list[str]) -> list[int]:
        """Spezial-Tokens anhängen (werden nie zerlegt). **Das Vokabular wächst** – das Modell braucht eine passende Größe."""
        ids = []
        for tok in tokens:
            if tok not in self.stoi:
                self.itos.append(tok)
                self.stoi[tok] = len(self.itos) - 1
                self.special.append(tok)
            ids.append(self.stoi[tok])
        self._special_rx = re.compile("(" + "|".join(re.escape(t) for t in sorted(self.special, key=len, reverse=True)) + ")") \
            if self.special else None
        return ids

    @property
    def special_ids(self) -> dict[str, int]:
        return {t: self.stoi[t] for t in self.special}

    # ------------------------------------------------------------------ Kodieren / Dekodieren
    def encode(self, text: str) -> list[int]:
        parts = self._special_rx.split(text) if getattr(self, "_special_rx", None) else [text]
        ids: list[int] = []
        for part in parts:
            if not part:
                continue
            if part in self.stoi and part in self.special:
                ids.append(self.stoi[part])
            else:
                for w in self._pretokenize(part):
                    ids.extend(self._encode_word(w))
        return ids

    def decode(self, ids: Any, skip_special: bool = False) -> str:
        out, buf = [], bytearray()
        special = set(self.special)
        for i in ids:
            i = int(i)
            if i in self._skip or not 0 <= i < len(self.itos):
                continue
            tok = self.itos[i]
            if tok in special:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf = bytearray()
                if not skip_special:
                    out.append(tok)
            else:
                buf.extend(self._u2b.get(c, 63) for c in tok)
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)

    # ------------------------------------------------------------------ Chat-Vorlagen
    def apply_chat_template(self, messages: list[dict[str, str]], template: str = "chatml", add_generation_prompt: bool = False,
                            tokenize: bool = False) -> Any:
        """Gespräch (``[{"role": "user", "content": "…"}, …]``) in Text bzw. IDs umwandeln. Vorlagen: ``chatml``, ``einfach``."""
        if template not in CHAT_TEMPLATES:
            raise ValueError(f"Unbekannte Chat-Vorlage '{template}'. Erlaubt: {', '.join(CHAT_TEMPLATES)}.")
        t = CHAT_TEMPLATES[template]
        if t["special"]:
            self.add_special_tokens(t["special"].split(","))
        text = "".join(t["turn"].format(role=m["role"], content=m["content"]) for m in messages)
        if add_generation_prompt:
            text += t["generation"]
        return self.encode(text) if tokenize else text

    # ------------------------------------------------------------------ Import vorhandener Vokabulare
    @classmethod
    def from_files(cls, vocab_json: str, merges_txt: str, special_tokens: list[str] | None = None) -> "ByteBPETokenizer":
        """GPT-2-Format (``vocab.json`` = Token→ID, ``merges.txt`` = ein Paar je Zeile) einlesen. Die IDs der Datei bleiben
        erhalten (auch 0 und 1 sind dann echte Tokens)."""
        import json

        vocab = json.loads(open(vocab_json, encoding="utf-8").read())
        merges = [tuple(line.split()) for line in open(merges_txt, encoding="utf-8").read().splitlines()
                  if line and not line.startswith("#version")]
        tok = cls.__new__(cls)
        _Base.__init__(tok)
        tok._init_bytes()
        size = max(vocab.values()) + 1
        tok.itos = [f"<unused{i}>" for i in range(size)]
        for t, i in vocab.items():
            tok.itos[i] = t
        tok.merges = {(a, b): r for r, (a, b) in enumerate(merges) if len(merges[r]) == 2}
        tok.special, tok._skip, tok._cache = [], set(), {}
        tok._finish()
        if special_tokens:
            tok.add_special_tokens(special_tokens)
        return tok

    # ------------------------------------------------------------------ Speichern
    def to_dict(self) -> dict[str, Any]:
        order = sorted(self.merges, key=self.merges.get)
        return {"kind": self.kind, "itos": list(self.itos), "merges": [list(m) for m in order], "special": list(self.special),
                "skip": sorted(self._skip)}

    def _restore(self, d: dict[str, Any]) -> None:
        self._init_bytes()
        self.merges = {(a, b): i for i, (a, b) in enumerate(d.get("merges", []))}
        self._cache = {}
        self._skip = set(d.get("skip", [0, 1]))
        self.special = []
        specials = list(d.get("special", []))
        if specials:
            self.special = specials
            self._special_rx = re.compile("(" + "|".join(re.escape(t) for t in sorted(specials, key=len, reverse=True)) + ")")


_CLASSES = {"zeichen": CharTokenizer, "wort": WordTokenizer, "bpe": BPETokenizer, "bytebpe": ByteBPETokenizer}


def tokenizer_from_dict(d: dict[str, Any]) -> Any:
    """Gespeicherten Tokenizer (``to_dict``) ohne erneutes Training wiederherstellen."""
    cls = _CLASSES[d["kind"]]
    tok = cls.__new__(cls)
    _Base.__init__(tok)
    tok.itos = list(d["itos"])
    tok._finish()
    tok._restore(d)
    return tok


KINDS = {"zeichen": "jedes Zeichen ein Token", "wort": "Wörter und Satzzeichen",
         "bpe": "Byte-Pair-Encoding (häufige Zeichenfolgen als Token, wie GPT/LLaMA)",
         "bytebpe": "Byte-Level-BPE: jeder Text darstellbar (kein <unk>), Spezial-Tokens, Chat-Vorlagen"}


def make_tokenizer(kind: str, text: str, vocab_size: int = 1000) -> Any:
    """Tokenizer der Art ``zeichen`` | ``wort`` | ``bpe`` auf ``text`` trainieren."""
    if kind == "zeichen":
        return CharTokenizer(text)
    if kind == "wort":
        return WordTokenizer(text, vocab_size)
    if kind == "bpe":
        return BPETokenizer(text, vocab_size)
    if kind == "bytebpe":
        return ByteBPETokenizer(text, vocab_size)
    raise ValueError(f"Unbekannter Tokenizer '{kind}'. Erlaubt: {', '.join(KINDS)}.")
