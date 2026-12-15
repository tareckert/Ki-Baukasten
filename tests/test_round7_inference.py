"""Runde 7 / E: Sampling-Steuerung, Cache-Rollback, Präfix-Cache, spekulatives Dekodieren, Engine, OpenAI-Schnittstelle."""

import json
import threading
import time
import urllib.error
import urllib.request

import pytest
import torch

import ki_baukasten as kb
from ki_baukasten.components.cache import CacheError
from ki_baukasten.inference import (
    EngineBusy, GenerationRequest, InferenceEngine, PrefixCache, speculative_generate, speculative_stream,
)
from ki_baukasten.inference.bench import benchmark_generation
from ki_baukasten.inference.speculative import SpecStats, lookup_draft
from ki_baukasten.models import build_model
from ki_baukasten.models.transformer import GenerationConfig, _typical_filter, adjust_logits
from ki_baukasten.ui.serve import create_server


def small_lm(layers=2, d=32, vocab=40, seed=0, **extra):
    torch.manual_seed(seed)
    return build_model({"name": "transformer", "args": {"vocab_size": vocab, "d_model": d, "n_layers": layers,
                                                         "max_seq_len": 128, **extra}}).eval()


@pytest.fixture(scope="module")
def lm():
    return small_lm()


@pytest.fixture(scope="module")
def trained():
    """Ein kurz trainiertes Textmodell (mit Tokenizer) für Engine- und HTTP-Tests."""
    p = kb.Project.from_preset("sprachmodell_mini")
    p.update({"training.epochs": 3, "training.verbose": False})
    p.train()
    return p


# ------------------------------------------------------------------------------------------ Sampling-Steuerung
def test_penalties_bias_and_min_new_tokens_shape_the_logits():
    logits = torch.zeros(1, 6)
    ids = torch.tensor([[1, 1, 2]])
    g = GenerationConfig(presence_penalty=0.5, frequency_penalty=0.25)
    out = adjust_logits(logits, ids, g, 0)
    assert out[0, 1] == pytest.approx(-(0.5 + 0.25 * 2)) and out[0, 2] == pytest.approx(-(0.5 + 0.25)) and out[0, 0] == 0
    biased = adjust_logits(logits, ids, GenerationConfig(logit_bias={"3": 5.0, "4": -100.0}), 0)
    assert biased[0, 3] == 5.0 and biased[0, 4] == -100.0
    early = adjust_logits(logits, ids, GenerationConfig(min_new_tokens=3), 1, eos_ids=(5,))
    assert early[0, 5] == float("-inf")
    assert adjust_logits(logits, ids, GenerationConfig(min_new_tokens=3), 3, eos_ids=(5,))[0, 5] == 0
    rep = adjust_logits(torch.tensor([[2.0, -2.0, 1.0]]), torch.tensor([[0, 1]]), GenerationConfig(repetition_penalty=2.0), 0)
    assert rep[0].tolist() == [1.0, -4.0, 1.0]


def test_typical_filter_keeps_probable_mass_and_always_one_token():
    torch.manual_seed(0)
    logits = torch.randn(4, 30)
    kept = _typical_filter(logits, 0.5)
    assert (kept > float("-inf")).sum(-1).min() >= 1
    assert torch.allclose(kept.softmax(-1).sum(-1), torch.ones(4))
    full = _typical_filter(logits, 1.0)
    assert torch.equal(full, logits)
    peaked = torch.tensor([[10.0, 0.0, 0.0, 0.0]])
    assert (_typical_filter(peaked, 0.1) > float("-inf")).sum() >= 1


def test_seed_makes_sampling_reproducible_without_touching_global_random_state(lm):
    prompt = torch.randint(0, 40, (1, 5))
    g = GenerationConfig(max_new_tokens=12, temperature=1.2, seed=123)
    torch.manual_seed(7)
    state = torch.get_rng_state()
    a = lm.generate(prompt, g)
    assert torch.equal(torch.get_rng_state(), state)                       # globaler Zufall unberührt
    b = lm.generate(prompt, g)
    assert torch.equal(a, b)
    other = [lm.generate(prompt, g.replace(seed=s)) for s in range(200, 206)]
    assert any(not torch.equal(a, o) for o in other)


def test_stop_tokens_and_min_new_tokens_in_generation(lm):
    prompt = torch.randint(0, 40, (1, 4))
    base = lm.generate(prompt, GenerationConfig(max_new_tokens=10, temperature=0.0))
    first = int(base[0, 4])
    stopped = lm.generate(prompt, GenerationConfig(max_new_tokens=10, temperature=0.0, stop_token_ids=[first]))
    assert stopped.shape[1] == 5 and int(stopped[0, 4]) == first            # stoppt sofort nach dem Stopp-Token
    longer = lm.generate(prompt, GenerationConfig(max_new_tokens=10, temperature=0.0, eos_token_id=first, min_new_tokens=4))
    assert longer.shape[1] >= 8 and first not in longer[0, 4:8].tolist()


def test_generate_stream_matches_generate_and_cache_matches_no_cache(lm):
    prompt = torch.randint(0, 40, (2, 6))
    g = GenerationConfig(max_new_tokens=9, temperature=0.0)
    full = lm.generate(prompt, g)
    pieces = list(lm.generate_stream(prompt, g))
    assert len(pieces) == 9 and torch.equal(torch.cat([prompt] + pieces, 1), full)
    no_cache = lm.generate(prompt, g.replace(use_cache=False))
    assert torch.equal(full, no_cache)
    chunked = lm.generate(prompt, g.replace(prefill_chunk=2))
    assert torch.equal(full, chunked)
    with pytest.raises(ValueError, match="Beam"):
        list(lm.generate_stream(prompt, g.replace(num_beams=3)))


# ------------------------------------------------------------------------------------------ Cache
def test_cache_clone_drop_last_and_reorder(lm):
    ids = torch.randint(0, 40, (2, 12))
    with torch.no_grad():
        full = lm(ids)
        cache = lm.new_cache()
        lm(ids[:, :9], cache=cache)
        snapshot = cache.clone()
        lm(ids[:, 9:], cache=cache)
        cache.drop_last(3)
        assert cache.seen == 9 and torch.allclose(lm(ids[:, 9:], cache=cache), full[:, 9:], atol=1e-4)
        assert snapshot.seen == 9                                          # Kopie bleibt unabhängig
        swap = lm.new_cache()
        lm(ids[:, :9], cache=swap)
        swap.reorder(torch.tensor([1, 0]), 2)
        assert torch.allclose(lm(ids[[1, 0]][:, 9:], cache=swap), full[[1, 0]][:, 9:], atol=1e-4)


def test_int8_cache_can_be_rolled_back_and_recurrent_cache_cannot():
    from ki_baukasten.components.cache import KVCacheConfig

    m = small_lm()
    ids = torch.randint(0, 40, (1, 10))
    with torch.no_grad():
        cache = m.new_cache(KVCacheConfig(dtype="int8"))
        m(ids[:, :8], cache=cache)
        cache.drop_last(2)
        assert cache.seen == 6 and cache.layers[0]["k:q"].shape[2] == 6
    rec = build_model({"name": "transformer", "args": {"vocab_size": 40, "d_model": 32, "n_layers": 2,
                                                       "layer_overrides": {"0": {"mixer": "retention"}}}}).eval()
    c = rec.new_cache()
    with torch.no_grad():
        rec(ids[:, :5], cache=c)
    assert not c.is_croppable()
    with pytest.raises(CacheError, match="rekurrent"):
        c.drop_last(1)


# ------------------------------------------------------------------------------------------ Präfix-Cache
def test_prefix_cache_reuses_shared_prompt_and_gives_identical_text(lm):
    system = list(range(1, 21))
    prompts = [system + [30, 31, 32], system + [33, 34], system[:12] + [35, 36, 37, 38]]
    cache = PrefixCache(max_bytes=10 * 2 ** 20, min_tokens=4)
    g = GenerationConfig(max_new_tokens=6, temperature=0.0)
    for tokens in prompts:
        ids = torch.tensor([tokens])
        reference = lm.generate(ids, g)
        kv, logits, reused = cache.prefill(lm, tokens)
        got = ids
        for nxt in lm.generate_stream(ids, g, prefilled=(kv, logits)):
            got = torch.cat([got, nxt], 1)
        assert torch.equal(got, reference), tokens
    assert cache.stats.hits == 2 and cache.stats.tokens_reused >= 20 + 12 and cache.stats.reuse_share > 0.3
    assert len(cache) >= 1 and cache.nbytes > 0


def test_prefix_cache_evicts_oldest_and_reuses_only_identical_prefixes_for_recurrent_models():
    m = small_lm()
    cache = PrefixCache(max_bytes=12_000, min_tokens=2)
    for base in (1, 11, 21, 31):
        cache.prefill(m, [(base + i) % 40 for i in range(10)])
    assert cache.stats.evictions >= 1 and cache.nbytes <= 12_000 and len(cache) <= 2
    rec = build_model({"name": "transformer", "args": {"vocab_size": 40, "d_model": 32, "n_layers": 2,
                                                       "layer_overrides": {"*": {"mixer": "retention"}}}}).eval()
    rc = PrefixCache(min_tokens=2)
    rc.prefill(rec, list(range(1, 9)))
    _, _, reused = rc.prefill(rec, list(range(1, 6)) + [30, 31])               # nur Teil-Präfix → kein Rollback möglich
    assert reused == 0


# ------------------------------------------------------------------------------------------ Spekulatives Dekodieren
@pytest.mark.slow
def test_speculative_decoding_is_identical_to_normal_generation_when_greedy(trained):
    target = trained.model.eval()
    draft = small_lm(layers=1, d=32, vocab=target.config.vocab_size, seed=3)
    prompt = trained.data().train["inputs"][:1, :10]
    g = GenerationConfig(max_new_tokens=20, temperature=0.0)
    reference = target.generate(prompt, g)
    for name, d in (("Entwurfsmodell", draft), ("Prompt-Lookup", None), ("Selbst-Entwurf", target)):
        out, stats = speculative_generate(target, prompt, d, k=4, generation=g)
        assert torch.equal(out, reference), name
        assert stats.generated == 20 and stats.rounds <= 20
    _, perfect = speculative_generate(target, prompt, target, k=4, generation=g)
    assert perfect.acceptance_rate == 1.0 and perfect.tokens_per_round > 3.0     # gleicher Entwurf = alles angenommen


@pytest.mark.slow
def test_speculative_sampling_preserves_the_distribution():
    torch.manual_seed(0)
    target = small_lm(vocab=12, seed=1)
    draft = small_lm(layers=1, vocab=12, seed=2)
    prompt = torch.randint(0, 12, (1, 6))
    with torch.no_grad():
        p = target(prompt)[0, -1].float().softmax(-1)
    counts = torch.zeros(12)
    n = 1500
    for s in range(n):
        out, _ = speculative_generate(target, prompt, draft, k=3, generation=GenerationConfig(
            max_new_tokens=1, temperature=1.0, seed=s))
        counts[int(out[0, -1])] += 1
    assert (counts / n - p).abs().max() < 0.05                                  # empirische Verteilung ≈ Zielverteilung


def test_speculative_respects_stops_budget_and_requirements(lm):
    prompt = torch.randint(0, 40, (1, 5))
    ref = lm.generate(prompt, GenerationConfig(max_new_tokens=8, temperature=0.0))
    stop = int(ref[0, 8])
    out, _ = speculative_generate(lm, prompt, None, 4, GenerationConfig(max_new_tokens=8, temperature=0.0, stop_token_ids=[stop]))
    assert int(out[0, -1]) == stop and out.shape[1] <= 13
    pieces = list(speculative_stream(lm, prompt, None, 4, GenerationConfig(max_new_tokens=6, temperature=0.0)))
    assert sum(len(x) for x in pieces) == 6
    with pytest.raises(ValueError, match="Batch 1"):
        speculative_generate(lm, torch.randint(0, 40, (2, 5)))
    rec = build_model({"name": "transformer", "args": {"vocab_size": 40, "d_model": 32, "n_layers": 1,
                                                       "layer_overrides": {"*": {"mixer": "retention"}}}}).eval()
    with pytest.raises(CacheError):
        speculative_generate(rec, prompt, None, 4, GenerationConfig(max_new_tokens=4, temperature=0.0))
    assert lm.supports_rollback() and not rec.supports_rollback()
    assert lookup_draft([5, 6, 7, 8, 5, 6, 7], 3) == [8, 5, 6] and lookup_draft([1, 2, 3], 3) == []
    assert "Durchläufen" in str(SpecStats(rounds=2, proposed=4, accepted=3, generated=5))


# ------------------------------------------------------------------------------------------ Engine
def test_engine_results_equal_direct_generation_and_stream_in_order(trained):
    model = trained.model.eval()
    prompt = trained.data().train["inputs"][0, :8].tolist()
    g = GenerationConfig(max_new_tokens=10, temperature=0.0)
    direct = model.generate(torch.tensor([prompt]), g)[0, 8:].tolist()
    with InferenceEngine(model, prefix_cache=PrefixCache()) as engine:
        job = engine.submit(GenerationRequest(prompt, g))
        assert list(job.stream(timeout=30)) == direct
        assert job.result(timeout=5) == direct and job.status == "fertig" and job.finish_reason == "length"
        assert job.ttft is not None and job.tokens_per_second is not None and job.summary()["tokens"] == 10
        again = engine.submit(GenerationRequest(prompt + [3, 4], g))
        again.result(timeout=30)
        assert again.reused_tokens >= 8                                       # Präfix aus dem ersten Auftrag
        spec = engine.submit(GenerationRequest(prompt, g, speculative="lookup"))
        assert spec.result(timeout=30) == direct and spec.spec is not None
        with pytest.raises(Exception, match="Entwurfsmodell"):
            engine.submit(GenerationRequest(prompt, g, speculative="entwurf")).result(timeout=30)
        assert engine.stats()["fertig"] >= 3 and engine.stats()["praefix_cache"]["treffer"] >= 1


def test_engine_stop_sequences_cancel_time_limit_and_queue_limit(lm):
    prompt = [3, 4, 5]
    g = GenerationConfig(max_new_tokens=30, temperature=0.0)
    full = lm.generate(torch.tensor([prompt]), g)[0, 3:].tolist()
    with InferenceEngine(lm, max_queue=1) as engine:
        stop_seq = tuple(full[4:6])
        job = engine.submit(GenerationRequest(prompt, g, stop_sequences=(stop_seq,)))
        got = job.result(timeout=30)
        first_hit = next(i for i in range(len(full) - 1) if tuple(full[i:i + 2]) == stop_seq)
        assert got == full[:first_hit] and job.finish_reason == "stop"       # Stopp-Folge fehlt im Ergebnis
        timed = engine.submit(GenerationRequest(prompt, g.replace(max_new_tokens=100), max_seconds=0.0))
        timed.result(timeout=30)
        assert timed.finish_reason == "zeit" and len(timed.tokens) <= 2
        # Warteschlange: ein langer Auftrag blockiert, ein zweiter wartet, ein dritter wird abgelehnt
        slow = engine.submit(GenerationRequest(prompt, g.replace(max_new_tokens=100)))
        for _ in range(500):                                                  # warten, bis der Auftrag wirklich läuft
            if slow.status == "läuft":
                break
            time.sleep(0.01)
        waiting = engine.submit(GenerationRequest(prompt, g))
        with pytest.raises(EngineBusy):
            for _ in range(5):
                engine.submit(GenerationRequest(prompt, g))
        slow.cancel()
        waiting.cancel()
        slow.result(timeout=30)
        assert slow.finish_reason == "abgebrochen" and slow.status == "abgebrochen"


def test_engine_reports_errors_without_dying(lm):
    with InferenceEngine(lm) as engine:
        bad = engine.submit(GenerationRequest([], GenerationConfig(max_new_tokens=3)))
        with pytest.raises(RuntimeError):
            bad.result(timeout=30)
        assert bad.status == "fehler" and engine.stats()["fehlgeschlagen"] == 1
        ok = engine.submit(GenerationRequest([1, 2], GenerationConfig(max_new_tokens=2, temperature=0.0)))
        assert len(ok.result(timeout=30)) == 2
    with pytest.raises(TypeError):
        InferenceEngine(torch.nn.Linear(2, 2))


# ------------------------------------------------------------------------------------------ OpenAI-Schnittstelle
@pytest.fixture()
def server(trained):
    srv = create_server(trained, port=0, api_key="geheim")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def call(base, path, body=None, key="geheim", bearer=False, method=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers.update({"Authorization": f"Bearer {key}"} if bearer else {"X-API-Key": key})
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers=headers,
                                 method=method)
    return urllib.request.urlopen(req, timeout=60)


def test_openai_models_completions_and_chat(server):
    models = json.loads(call(server, "/v1/models", bearer=True).read())
    assert models["object"] == "list" and models["data"][0]["object"] == "model"
    out = json.loads(call(server, "/v1/completions", {"prompt": "Der", "max_tokens": 8, "temperature": 0}, bearer=True).read())
    assert out["object"] == "text_completion" and out["choices"][0]["finish_reason"] in ("stop", "length")
    assert out["usage"]["completion_tokens"] <= 8 and out["usage"]["total_tokens"] == out["usage"]["prompt_tokens"] + \
        out["usage"]["completion_tokens"] and isinstance(out["choices"][0]["text"], str)
    again = json.loads(call(server, "/v1/completions", {"prompt": "Der", "max_tokens": 8, "temperature": 0}).read())
    assert again["choices"][0]["text"] == out["choices"][0]["text"]            # deterministisch bei Temperatur 0
    chat = json.loads(call(server, "/v1/chat/completions", {"messages": [{"role": "user", "content": "Hallo"}],
                                                            "max_tokens": 6, "temperature": 0}).read())
    assert chat["object"] == "chat.completion" and chat["choices"][0]["message"]["role"] == "assistant"
    cut = json.loads(call(server, "/v1/completions", {"prompt": "Der", "max_tokens": 30, "temperature": 0,
                                                      "stop": [out["choices"][0]["text"][2:4] or "e"]}).read())
    assert cut["choices"][0]["finish_reason"] == "stop" and len(cut["choices"][0]["text"]) <= len(out["choices"][0]["text"]) + 30
    seeded = [json.loads(call(server, "/v1/completions", {"prompt": "Der", "max_tokens": 10, "temperature": 1.5, "seed": 5}).read())
              ["choices"][0]["text"] for _ in range(2)]
    assert seeded[0] == seeded[1]


def test_openai_streaming_matches_the_full_answer(server):
    body = {"prompt": "Der", "max_tokens": 10, "temperature": 0}
    whole = json.loads(call(server, "/v1/completions", body).read())["choices"][0]["text"]
    lines = call(server, "/v1/completions", {**body, "stream": True}).read().decode().strip().split("\n\n")
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(line[6:]) for line in lines[:-1]]
    assert "".join(c["choices"][0]["text"] for c in chunks) == whole
    assert chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length") and len(chunks) >= 2
    chat = call(server, "/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 5,
                                                 "temperature": 0, "stream": True}).read().decode().strip().split("\n\n")
    first = json.loads(chat[0][6:])
    assert first["object"] == "chat.completion.chunk" and first["choices"][0]["delta"].get("role") == "assistant"


def test_openai_errors_are_in_openai_format(server):
    def failure(path, body=None, **kw):
        with pytest.raises(urllib.error.HTTPError) as err:
            call(server, path, body, **kw)
        return err.value.code, json.loads(err.value.read())

    code, body = failure("/v1/models", key="falsch", bearer=True)
    assert code == 401
    code, body = failure("/v1/chat/completions", {"messages": []})
    assert code == 400 and body["error"]["type"] == "invalid_request_error" and "messages" in body["error"]["message"]
    code, body = failure("/v1/completions", {"prompt": "x", "n": 2})
    assert code == 400 and "n = 1" in body["error"]["message"]
    code, body = failure("/v1/completions", {"prompt": "x", "stop": [1]})
    assert code == 400
    code, body = failure("/v1/completions", {"prompt": 5})
    assert code == 400
    code, _ = failure("/v1/completions", {"prompt": "x", "temperature": "heiß"})
    assert code == 400
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(urllib.request.Request(server + "/v1/completions", data=b"{kaputt", headers={
            "Authorization": "Bearer geheim"}))
    assert err.value.code == 400 and "error" in json.loads(err.value.read())
    capped = json.loads(call(server, "/v1/completions", {"prompt": "Der", "max_tokens": 10 ** 9, "temperature": 0}).read())
    assert capped["usage"]["completion_tokens"] <= 512                          # Obergrenze des Dienstes


# ------------------------------------------------------------------------------------------ Messung
def test_benchmark_compares_variants_and_formats_a_table(trained):
    draft = small_lm(layers=1, vocab=trained.model.config.vocab_size, seed=4)
    report = benchmark_generation(trained.model, prompt_len=12, new_tokens=10, runs=1, draft=draft)
    names = [r.name for r in report.results]
    assert names == ["ohne Cache", "mit Cache", "Prompt-Lookup", "Entwurf"]
    assert all(r.ttft_s > 0 and r.total_tokens_per_s > 0 for r in report.results)
    assert report.results[1].cache_bytes > 0 and report.results[0].cache_bytes == 0
    text = str(report)
    assert "Tokens/s" in text and "Variante" in text and report.to_dict()["ergebnisse"][0]["name"] == "ohne Cache"
    only = benchmark_generation(trained.model, 8, 6, runs=1, variants=("mit Cache",))
    assert [r.name for r in only.results] == ["mit Cache"]
    with pytest.raises(TypeError):
        benchmark_generation(torch.nn.Linear(2, 2))


def test_project_helpers_for_benchmark_and_engine(trained, capsys):
    from ki_baukasten.ui.cli import main as cli

    assert "Variante" in str(trained.benchmark_inference(8, 4, runs=1))
    with trained.engine(prefix_cache_mb=4) as engine:
        job = engine.submit(GenerationRequest([1, 2, 3], GenerationConfig(max_new_tokens=3, temperature=0.0)))
        assert len(job.result(timeout=30)) == 3
    cli(["benchmark", "sprachmodell_mini", "--prompt", "8", "--neu", "4", "--laeufe", "1", "--json"])
    out = capsys.readouterr().out
    assert json.loads(out[out.index("{"):])["ergebnisse"]
    time.sleep(0)


# ------------------------------------------------------------------------------------------ Beam Search (G-01)
def test_beam_search_with_cache_equals_the_uncached_search_and_honours_controls(lm):
    prompt = torch.randint(0, 40, (2, 6))
    g = GenerationConfig(max_new_tokens=8, num_beams=3, temperature=1.0)
    cached = lm.generate(prompt, g)
    plain = lm.generate(prompt, g.replace(use_cache=False))
    assert torch.equal(cached, plain) and cached.shape == (2, 14)
    penalised = g.replace(repetition_penalty=1.5, presence_penalty=0.5, no_repeat_ngram_size=2)
    assert torch.equal(lm.generate(prompt, penalised), lm.generate(prompt, penalised.replace(use_cache=False)))
    # logit_bias wirkt auf die Strahlen: ein stark bevorzugtes Token erscheint sofort
    forced = lm.generate(prompt, g.replace(logit_bias={"7": 100.0}, max_new_tokens=3))
    assert (forced[:, 6:] == 7).all()
    # Ende-Token: Strahlen enden und die Länge wird normiert
    eos = int(cached[0, 6])
    ended = lm.generate(prompt[:1], g.replace(eos_token_id=eos, max_new_tokens=6))
    tail = ended[0, 6:].tolist()
    assert ended.shape[1] <= 12
    if eos in tail:                                          # nach dem ersten Ende-Token folgt nur noch das Ende-Token
        assert set(tail[tail.index(eos):]) == {eos}
    # Mit Attention-Maske (Padding) läuft die Suche ohne Cache und liefert gültige Folgen
    mask = torch.ones_like(prompt)
    mask[0, :2] = 0
    assert lm.generate(prompt, g, attention_mask=mask).shape == (2, 14)


def test_beam_search_uses_the_cache_to_avoid_recomputation(lm):
    prompt = torch.randint(0, 40, (1, 10))
    calls = {"tokens": 0}

    def count(_module, args, kwargs=None):
        calls["tokens"] += args[0].numel()

    handle = lm.register_forward_pre_hook(count)
    try:
        lm.generate(prompt, GenerationConfig(max_new_tokens=6, num_beams=4, temperature=1.0, use_cache=False))
        uncached = calls["tokens"]
        calls["tokens"] = 0
        lm.generate(prompt, GenerationConfig(max_new_tokens=6, num_beams=4, temperature=1.0))
        cached = calls["tokens"]
    finally:
        handle.remove()
    assert cached < uncached / 3                              # Prompt nur einmal, danach ein Token je Strahl
