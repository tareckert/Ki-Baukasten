"""
ki_baukasten.core.tensorfile
============================

**Tensor-Dateiformate ohne Fremdpakete**: ``safetensors`` lesen/schreiben und ``GGUF``-Köpfe lesen.

* **safetensors** – Kopf (JSON) wird streng geprüft (Größen, lückenlose Offsets, Dateilänge), Tensoren werden
  einzeln gelesen. Es wird *nie* Code ausgeführt (anders als bei Pickle). Das Paket ``safetensors`` ist nicht nötig.
* **GGUF** (llama.cpp) – Metadaten und Tensor-Verzeichnis werden gelesen, ohne die Gewichte zu laden. Daraus ergeben
  sich Architektur, Kontextlänge, Quantisierung und die Vollständigkeit der Datei.

Nur der Kopf wird gelesen; mehrere GB große Dateien sind in Millisekunden inspiziert. Das Modul braucht PyTorch nur
zum eigentlichen Laden/Schreiben von Tensoren (lazy importiert).
"""

from __future__ import annotations

import json
import math
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import KIBaukastenError
from .safeio import _atomic


class TensorFileError(KIBaukastenError, ValueError):
    """Eine Tensor-Datei ist beschädigt, unvollständig oder kein gültiges Format."""


# ---------------------------------------------------------------------------------------------- safetensors
#: safetensors-Datentyp → (Bytes je Element, torch-Name)
ST_DTYPES: dict[str, tuple[int, str]] = {
    "F64": (8, "float64"), "F32": (4, "float32"), "F16": (2, "float16"), "BF16": (2, "bfloat16"),
    "I64": (8, "int64"), "I32": (4, "int32"), "I16": (2, "int16"), "I8": (1, "int8"), "U8": (1, "uint8"),
    "BOOL": (1, "bool"), "F8_E4M3": (1, "float8_e4m3fn"), "F8_E5M2": (1, "float8_e5m2"),
    "U64": (8, "uint64"), "U32": (4, "uint32"), "U16": (2, "uint16"),
}
_MAX_HEADER = 100_000_000          # wie die Referenzimplementierung: größere Köpfe sind verdächtig


@dataclass
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    begin: int
    end: int

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.end - self.begin


@dataclass
class SafetensorsHeader:
    tensors: dict[str, TensorInfo]
    metadata: dict[str, str]
    data_start: int
    file_size: int

    @property
    def parameters(self) -> int:
        return sum(t.numel for t in self.tensors.values())

    def dtype_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.tensors.values():
            out[t.dtype] = out.get(t.dtype, 0) + t.numel
        return out


def read_safetensors_header(path: str | Path) -> SafetensorsHeader:
    """Liest und **prüft** den Kopf einer ``.safetensors``-Datei (ohne Tensoren zu laden)."""
    path = Path(path)
    size = path.stat().st_size
    if size < 8:
        raise TensorFileError(f"'{path.name}': zu klein für safetensors ({size} Bytes) – Datei abgeschnitten?")
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if n > _MAX_HEADER:
            raise TensorFileError(f"'{path.name}': Kopf-Länge {n} unplausibel – keine safetensors-Datei.")
        if 8 + n > size:
            raise TensorFileError(f"'{path.name}': Kopf ({n} Bytes) länger als die Datei ({size}) – abgeschnitten.")
        raw = f.read(n)
    if not raw.startswith(b"{"):
        raise TensorFileError(f"'{path.name}': Kopf beginnt nicht mit '{{' – keine safetensors-Datei.")
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TensorFileError(f"'{path.name}': Kopf ist kein gültiges JSON ({exc}).") from exc
    if not isinstance(header, dict):
        raise TensorFileError(f"'{path.name}': Kopf ist kein Objekt.")
    meta_raw = header.pop("__metadata__", {})
    if not isinstance(meta_raw, dict):
        raise TensorFileError(f"'{path.name}': __metadata__ ist kein Objekt.")
    metadata = {str(k): str(v) for k, v in meta_raw.items()}
    data_start = 8 + n
    tensors: dict[str, TensorInfo] = {}
    for name, entry in header.items():
        try:
            dtype, shape, (begin, end) = entry["dtype"], entry["shape"], entry["data_offsets"]
            shape = tuple(int(s) for s in shape)
            begin, end = int(begin), int(end)
        except (KeyError, TypeError, ValueError) as exc:
            raise TensorFileError(f"'{path.name}': Eintrag '{name}' ist unvollständig ({exc!r}).") from exc
        if dtype not in ST_DTYPES:
            raise TensorFileError(f"'{path.name}': Tensor '{name}' hat unbekannten Typ '{dtype}'.")
        if any(s < 0 for s in shape) or begin < 0 or end < begin:
            raise TensorFileError(f"'{path.name}': Tensor '{name}' hat ungültige Form/Offsets.")
        if end - begin != math.prod(shape) * ST_DTYPES[dtype][0]:
            raise TensorFileError(f"'{path.name}': Tensor '{name}': {end - begin} Bytes passen nicht zu Form {shape} "
                                  f"und Typ {dtype}.")
        tensors[name] = TensorInfo(name, dtype, shape, begin, end)
    # Die Datenbereiche müssen den Datenteil lückenlos und ohne Überlappung füllen.
    cursor = 0
    for t in sorted(tensors.values(), key=lambda x: (x.begin, x.end)):
        if t.begin != cursor:
            raise TensorFileError(f"'{path.name}': Datenbereich von '{t.name}' beginnt bei {t.begin}, erwartet {cursor} "
                                  "(Lücke oder Überlappung).")
        cursor = t.end
    if data_start + cursor != size:
        problem = "abgeschnitten" if data_start + cursor > size else "mit überzähligen Bytes"
        raise TensorFileError(f"'{path.name}': Datei {problem} – erwartet {data_start + cursor} Bytes, vorhanden {size}.")
    return SafetensorsHeader(tensors, metadata, data_start, size)


def load_safetensors(path: str | Path, names: list[str] | set[str] | None = None, device: str = "cpu") -> dict[str, Any]:
    """Lädt Tensoren aus einer ``.safetensors``-Datei (optional nur ``names``). Führt nie Code aus."""
    import torch

    path = Path(path)
    header = read_safetensors_header(path)
    wanted = list(header.tensors) if names is None else [n for n in names if n in header.tensors]
    out: dict[str, Any] = {}
    with open(path, "rb") as f:
        for name in wanted:
            info = header.tensors[name]
            torch_dtype = getattr(torch, ST_DTYPES[info.dtype][1], None)
            if torch_dtype is None:
                raise TensorFileError(f"Tensor '{name}': Typ {info.dtype} wird von dieser PyTorch-Version nicht unterstützt.")
            if info.nbytes == 0:
                out[name] = torch.empty(info.shape, dtype=torch_dtype, device=device)
                continue
            f.seek(header.data_start + info.begin)
            buf = bytearray(info.nbytes)
            if f.readinto(buf) != info.nbytes:
                raise TensorFileError(f"'{path.name}': Tensor '{name}' ist abgeschnitten.")
            out[name] = torch.frombuffer(buf, dtype=torch_dtype).reshape(info.shape).to(device)
    return out


def _tensor_bytes(t: Any) -> bytes:
    import ctypes

    t = t.detach().cpu().contiguous()
    if t.numel() == 0:
        return b""
    return ctypes.string_at(t.data_ptr(), t.numel() * t.element_size())     # ohne NumPy, ohne Umweg


def save_safetensors(tensors: dict[str, Any], path: str | Path, metadata: dict[str, str] | None = None) -> str:
    """Schreibt ``tensors`` atomar als ``.safetensors`` (ohne Fremdpaket) → SHA-256 der Datei."""
    import torch

    rev = {getattr(torch, v[1], None): k for k, v in ST_DTYPES.items()}
    items = sorted(tensors.items(), key=lambda kv: (-ST_DTYPES[rev[kv[1].dtype]][0] if kv[1].dtype in rev else 0, kv[0]))
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    cursor = 0
    for name, t in items:
        if t.dtype not in rev:
            raise TensorFileError(f"Tensor '{name}': Typ {t.dtype} ist in safetensors nicht vorgesehen.")
        nbytes = t.numel() * t.element_size()
        header[name] = {"dtype": rev[t.dtype], "shape": list(t.shape), "data_offsets": [cursor, cursor + nbytes]}
        cursor += nbytes
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)                              # Daten beginnen an einer 8-Byte-Grenze

    def write(w: Any) -> None:
        w.write(struct.pack("<Q", len(raw)))
        w.write(raw)
        for _, t in items:
            w.write(_tensor_bytes(t))

    return _atomic(path, write)


# ---------------------------------------------------------------------------------------------- GGUF
#: GGUF/ggml-Tensortyp → (Name, Elemente je Block, Bytes je Block); ``None`` = Größe unbekannt
GGML_TYPES: dict[int, tuple[str, int | None, int | None]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", None, None), 17: ("IQ2_XS", None, None), 18: ("IQ3_XXS", None, None), 19: ("IQ1_S", None, None),
    20: ("IQ4_NL", None, None), 21: ("IQ3_S", None, None), 22: ("IQ2_S", None, None), 23: ("IQ4_XS", None, None),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", None, None), 30: ("BF16", 1, 2), 34: ("TQ1_0", None, None), 35: ("TQ2_0", None, None),
}
_GGUF_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_GGUF_MAX_STR = 1 << 26


@dataclass
class GGUFTensor:
    name: str
    shape: tuple[int, ...]
    type_id: int
    offset: int

    @property
    def type_name(self) -> str:
        return GGML_TYPES.get(self.type_id, (f"typ{self.type_id}", None, None))[0]

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int | None:
        _, block, size = GGML_TYPES.get(self.type_id, ("", None, None))
        if not block or not size:
            return None
        return -(-self.numel // block) * size


@dataclass
class GGUFInfo:
    version: int
    metadata: dict[str, Any]
    tensors: list[GGUFTensor]
    data_start: int
    file_size: int
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def parameters(self) -> int:
        return sum(t.numel for t in self.tensors)

    def type_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.tensors:
            out[t.type_name] = out.get(t.type_name, 0) + t.numel
        return out


class _Reader:
    def __init__(self, f: Any, limit: int):
        self.f, self.limit, self.items = f, limit, 0

    def take(self, n: int) -> bytes:
        data = self.f.read(n)
        if len(data) != n:
            raise TensorFileError("GGUF-Kopf ist abgeschnitten.")
        return data

    def num(self, fmt: str) -> Any:
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        n = self.num("<Q")
        if n > _GGUF_MAX_STR:
            raise TensorFileError(f"GGUF: Zeichenkette mit {n} Bytes unplausibel.")
        return self.take(n).decode("utf-8", errors="replace")

    def value(self, vtype: int, keep_array: int = 64) -> Any:
        self.items += 1
        if self.items > self.limit:
            raise TensorFileError("GGUF-Kopf enthält unplausibel viele Einträge.")
        if vtype in _GGUF_SCALAR:
            return self.num(_GGUF_SCALAR[vtype])
        if vtype == 8:
            return self.string()
        if vtype == 9:
            etype, count = self.num("<I"), self.num("<Q")
            if count > self.limit:
                raise TensorFileError(f"GGUF: Feld mit {count} Elementen unplausibel.")
            if etype in _GGUF_SCALAR:
                width = struct.calcsize(_GGUF_SCALAR[etype])
                if count <= keep_array:
                    return [self.num(_GGUF_SCALAR[etype]) for _ in range(count)]
                self.f.seek(count * width, os.SEEK_CUR)
                return {"__array__": count}
            if etype == 8:
                if count <= keep_array:
                    return [self.string() for _ in range(count)]
                for _ in range(count):                                 # überspringen (z. B. Vokabular)
                    n = self.num("<Q")
                    if n > _GGUF_MAX_STR:
                        raise TensorFileError("GGUF: Zeichenkette unplausibel lang.")
                    self.f.seek(n, os.SEEK_CUR)
                return {"__array__": count}
            raise TensorFileError(f"GGUF: Feld-Elementtyp {etype} nicht unterstützt.")
        raise TensorFileError(f"GGUF: Werttyp {vtype} unbekannt.")


def read_gguf(path: str | Path, max_items: int = 5_000_000) -> GGUFInfo:
    """Liest Metadaten und Tensor-Verzeichnis einer ``.gguf``-Datei (ohne Gewichte)."""
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as f:
        r = _Reader(f, max_items)
        if r.take(4) != b"GGUF":
            raise TensorFileError(f"'{path.name}' ist keine GGUF-Datei (Magic fehlt).")
        version = r.num("<I")
        if version < 2 or version > 3:
            raise TensorFileError(f"'{path.name}': GGUF-Version {version} wird nicht unterstützt (2 oder 3).")
        n_tensors, n_kv = r.num("<Q"), r.num("<Q")
        if n_tensors > 1_000_000 or n_kv > 1_000_000:
            raise TensorFileError(f"'{path.name}': unplausible Anzahl Einträge ({n_tensors} Tensoren, {n_kv} Felder).")
        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key = r.string()
            meta[key] = r.value(r.num("<I"))
        tensors: list[GGUFTensor] = []
        for _ in range(n_tensors):
            name = r.string()
            ndim = r.num("<I")
            if ndim > 8:
                raise TensorFileError(f"GGUF: Tensor '{name}' mit {ndim} Dimensionen unplausibel.")
            dims = tuple(r.num("<Q") for _ in range(ndim))
            type_id, offset = r.num("<I"), r.num("<Q")
            tensors.append(GGUFTensor(name, dims, type_id, offset))
        end_of_infos = f.tell()
    align = int(meta.get("general.alignment", 32) or 32)
    data_start = -(-end_of_infos // align) * align
    info = GGUFInfo(version, meta, tensors, data_start, size)
    # Vollständigkeit: das letzte Tensorende muss in der Datei liegen
    last_end, exact = 0, True
    for t in tensors:
        nb = t.nbytes
        exact &= nb is not None
        last_end = max(last_end, t.offset + (nb or 0))
    if tensors and data_start + last_end > size:
        info.problems.append(f"Datei abgeschnitten – Tensordaten reichen bis {data_start + last_end}, vorhanden {size} Bytes.")
    elif tensors and exact and data_start + last_end < size:
        info.warnings.append(f"{size - data_start - last_end} überzählige Bytes am Dateiende.")
    return info
