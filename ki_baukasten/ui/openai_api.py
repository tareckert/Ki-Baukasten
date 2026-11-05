"""
ki_baukasten.ui.openai_api
==========================

**OpenAI-kompatible Schnittstelle** des Dienstes – bestehende Werkzeuge und Bibliotheken (Chat-Oberflächen, SDKs)
sprechen den Baukasten-Dienst ohne Anpassung an. Nur lokal, ohne Konto, ohne Internet.

==============================  ==============================================================================
Endpunkt                        Inhalt
==============================  ==============================================================================
``GET  /v1/models``             das geladene Modell
``POST /v1/completions``        Textfortsetzung (``prompt``, ``max_tokens``, ``temperature``, ``top_p``, ``stop``,
                                ``seed``, ``presence_penalty``, ``frequency_penalty``, ``logit_bias``, ``stream``)
``POST /v1/chat/completions``   Chat (``messages``); bei Instruction-Modellen mit der Trainings-Vorlage
==============================  ==============================================================================

Mit ``"stream": true`` kommt die Antwort als Server-Sent-Events (``data: {…}``, am Ende ``data: [DONE]``).
Anmeldung wie beim übrigen Dienst: Kopfzeile ``X-API-Key`` **oder** ``Authorization: Bearer <Schlüssel>``.
"""

from __future__ import annotations

import json
import math
import time
import uuid
from typing import Any, Iterator

from ..inference.engine import EngineBusy, GenerationRequest, InferenceEngine
from ..inference.prefix import PrefixCache


class ApiError(ValueError):
    def __init__(self, message: str, status: int = 400, kind: str = "invalid_request_error"):
        super().__init__(message)
        self.status, self.kind = status, kind


def error_body(message: str, kind: str = "invalid_request_error", code: str | None = None) -> dict[str, Any]:
    return {"error": {"message": message, "type": kind, "param": None, "code": code}}


class OpenAIAdapter:
    """Setzt OpenAI-Anfragen auf die :class:`InferenceEngine` des Projekts um."""

    def __init__(self, project: Any, max_queue: int = 16, max_new_tokens: int = 512, prefix_cache_mb: int = 128):
        model = project._ensure_model()
        if not hasattr(model, "generate_stream"):
            raise ApiError("Dieses Modell kann keinen Text erzeugen (kein decoder_only-Sprachmodell).", 400)
        self.project, self.model = project, model
        self.info = project._info()
        self.tok = self.info.get("tokenizer")
        if self.tok is None:
            raise ApiError("Für die OpenAI-Schnittstelle wird ein Tokenizer im Datensatz benötigt (z. B. Datensatz 'text').", 400)
        self.max_new_tokens = max_new_tokens
        cache = PrefixCache(prefix_cache_mb * 2 ** 20) if model.supports_cache() else None
        self.engine = InferenceEngine(model, max_queue=max_queue, prefix_cache=cache)
        self.model_id = project.config.name or "ki-baukasten"

    # ---------------------------------------------------------------- Hilfen
    def models(self) -> dict[str, Any]:
        return {"object": "list", "data": [{"id": self.model_id, "object": "model", "created": int(time.time()),
                                            "owned_by": "ki-baukasten"}]}

    @staticmethod
    def _number(body: dict[str, Any], key: str, kind: type, lo: float, hi: float, default: Any = None) -> Any:
        value = body.get(key, default)
        if value is None:
            return default
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ApiError(f"'{key}' muss eine Zahl sein.")
        return min(max(kind(value), lo), hi)

    def _request(self, body: dict[str, Any], prompt: str) -> tuple[GenerationRequest, list[str]]:
        n = body.get("n", 1)
        if n != 1:
            raise ApiError("Es wird nur n = 1 unterstützt.")
        opts: dict[str, Any] = {}
        opts["max_new_tokens"] = int(self._number(body, "max_tokens", int, 1, self.max_new_tokens, 64))
        temp = self._number(body, "temperature", float, 0.0, 5.0)
        if temp is not None:
            opts["temperature"] = temp
        top_p = self._number(body, "top_p", float, 0.0, 1.0)
        if top_p is not None:
            opts["top_p"] = top_p
        for key, lo, hi in (("presence_penalty", -2.0, 2.0), ("frequency_penalty", -2.0, 2.0)):
            value = self._number(body, key, float, lo, hi)
            if value is not None:
                opts[key] = value
        seed = self._number(body, "seed", int, 0, 2 ** 31 - 1)
        if seed is not None:
            opts["seed"] = seed
        bias = body.get("logit_bias")
        if bias is not None:
            if not isinstance(bias, dict):
                raise ApiError("'logit_bias' muss ein Objekt {Token-ID: Wert} sein.")
            opts["logit_bias"] = {str(int(k)): float(v) for k, v in bias.items()}
        base = self.project.config.generation
        if base.eos_token_id is None and self.info.get("eos_token_id") is not None:
            opts["eos_token_id"] = self.info["eos_token_id"]
        gen = base.replace(**opts)
        stop = body.get("stop")
        stops = [stop] if isinstance(stop, str) else list(stop or [])
        if not all(isinstance(s, str) and s for s in stops) or len(stops) > 4:
            raise ApiError("'stop' muss ein Text oder eine Liste von höchstens vier Texten sein.")
        ids = self.tok.encode(prompt) or [1]
        limit = self.model.config.max_seq_len
        if len(ids) >= limit:
            ids = ids[-(limit - 1):]
        return GenerationRequest(ids, gen, max_seconds=float(self._number(body, "timeout", float, 1.0, 600.0, 120.0))), stops

    def _submit(self, body: dict[str, Any], prompt: str):
        request, stops = self._request(body, prompt)
        try:
            return self.engine.submit(request), stops, len(request.prompt_ids)
        except EngineBusy as exc:
            raise ApiError(str(exc), 503, "server_error") from None

    def _chat_prompt(self, messages: Any) -> str:
        if not isinstance(messages, list) or not messages:
            raise ApiError("'messages' muss eine nicht leere Liste sein.")
        clean = []
        for m in messages:
            if not isinstance(m, dict) or not isinstance(m.get("content"), str) or m.get("role") not in (
                    "system", "user", "assistant", "tool"):
                raise ApiError("Jede Nachricht braucht 'role' (system/user/assistant) und 'content' (Text).")
            clean.append((m["role"], m["content"]))
        template = self.info.get("prompt_template")
        if template is not None:                                   # Instruction-Modell: genau die Trainings-Vorlage
            user = next((c for r, c in reversed(clean) if r == "user"), None)
            if user is None:
                raise ApiError("Mindestens eine 'user'-Nachricht ist nötig.")
            system = "\n".join(c for r, c in clean if r == "system")
            return template.format(prompt=(system + "\n" if system else "") + user)
        lines = [f"{'System' if r == 'system' else 'Nutzer' if r == 'user' else 'Assistent'}: {c}" for r, c in clean]
        return "\n".join(lines) + "\nAssistent:"

    def _cut(self, text: str, stops: list[str]) -> tuple[str, bool]:
        hits = [text.find(s) for s in stops if s in text]
        return (text[:min(hits)], True) if hits else (text, False)

    # ---------------------------------------------------------------- Antworten
    def _finish(self, job: Any, cut: bool) -> str:
        return "stop" if cut or job.finish_reason == "stop" else "length"

    def complete(self, body: dict[str, Any], chat: bool) -> dict[str, Any]:
        prompt = self._chat_prompt(body.get("messages")) if chat else body.get("prompt")
        if not isinstance(prompt, str):
            raise ApiError("'prompt' muss ein Text sein." if not chat else "'messages' fehlt.")
        job, stops, n_prompt = self._submit(body, prompt)
        try:
            tokens = job.result(timeout=float(body.get("timeout", 120)) + 5)
        except TimeoutError:
            job.cancel()
            raise ApiError("Zeitüberschreitung bei der Generierung.", 504, "server_error") from None
        text, cut = self._cut(self.tok.decode(tokens), stops)
        if getattr(self.info, "get", None) and self.info.get("eos_text"):
            text = text.split(self.info["eos_text"], 1)[0]
        text = text.strip() if chat else text
        message = {"role": "assistant", "content": text} if chat else None
        choice = ({"index": 0, "message": message, "finish_reason": self._finish(job, cut)} if chat else
                  {"index": 0, "text": text, "logprobs": None, "finish_reason": self._finish(job, cut)})
        return {"id": ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24],
                "object": "chat.completion" if chat else "text_completion", "created": int(time.time()),
                "model": self.model_id, "choices": [choice],
                "usage": {"prompt_tokens": n_prompt, "completion_tokens": len(tokens), "total_tokens": n_prompt + len(tokens)}}

    def stream(self, body: dict[str, Any], chat: bool) -> Iterator[str]:
        """Server-Sent-Events als fertige Zeilen (``data: …\\n\\n``), am Ende ``data: [DONE]``."""
        prompt = self._chat_prompt(body.get("messages")) if chat else body.get("prompt")
        if not isinstance(prompt, str):
            raise ApiError("'prompt' muss ein Text sein." if not chat else "'messages' fehlt.")
        job, stops, _ = self._submit(body, prompt)
        ident = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        obj = "chat.completion.chunk" if chat else "text_completion"
        tail = max((len(s) for s in stops), default=1) - 1

        def chunk(delta: str | None, finish: str | None, role: bool = False) -> str:
            if chat:
                d: dict[str, Any] = {}
                if role:
                    d["role"] = "assistant"
                if delta:
                    d["content"] = delta
                choice = {"index": 0, "delta": d, "finish_reason": finish}
            else:
                choice = {"index": 0, "text": delta or "", "logprobs": None, "finish_reason": finish}
            payload = {"id": ident, "object": obj, "created": created, "model": self.model_id, "choices": [choice]}
            return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"

        sent, tokens, cut = "", [], False
        try:
            if chat:
                yield chunk(None, None, role=True)
            for tok in job.stream(timeout=130.0):
                tokens.append(tok)
                text = self.tok.decode(tokens)
                eos_text = self.info.get("eos_text")
                if eos_text and eos_text in text:
                    text, cut = text.split(eos_text, 1)[0], True
                text, hit = self._cut(text, stops)
                cut = cut or hit
                safe = text if cut else text[:max(len(sent), len(text) - tail)]    # Stopp-Anfänge zurückhalten
                if len(safe) > len(sent):
                    yield chunk(safe[len(sent):], None)
                    sent = safe
                if cut:
                    job.cancel()
                    break
            final = self.tok.decode(tokens)
            final, hit = self._cut(final, stops)
            if len(final) > len(sent) and not cut:
                yield chunk(final[len(sent):], None)
            yield chunk(None, self._finish(job, cut or hit))
            yield "data: [DONE]\n\n"
        except GeneratorExit:                                      # Client hat die Verbindung geschlossen
            job.cancel()
            raise
        except BaseException:
            job.cancel()
            raise


__all__ = ["OpenAIAdapter", "ApiError", "error_body"]
