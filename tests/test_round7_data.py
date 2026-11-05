"""Daten (Runde 7 / F): Byte-BPE, Dubletten, Token-Zwischenspeicher, Packing mit Dokument-Masken, Memory-Map, Datenströme,
Token-Budget, NEFTune, SpecAugment, Gruppen-Aufteilung, Kreuzvalidierung ohne Leck, gebatchtes Curriculum."""

import json
import math

import pytest
import torch
from torch import nn
from torch.utils.data import IterableDataset

from ki_baukasten import Project, Trainer, TrainingConfig
from ki_baukasten.components.attention import document_attention
from ki_baukasten.core import TrainingError
from ki_baukasten.data.dedup import deduplicate, estimated_jaccard, minhash_signatures, near_duplicate_groups
from ki_baukasten.data.lm_data import MemmapWindows, write_token_file
from ki_baukasten.data.packing import pack_documents
from ki_baukasten.data.specaugment import spec_augment
from ki_baukasten.data.token_cache import cache_file, token_cache_key, tokenize_cached
from ki_baukasten.data.tokenizers import ByteBPETokenizer, make_tokenizer, tokenizer_from_dict
from ki_baukasten.models import build_model
from ki_baukasten.training.data_utils import (
    TokenBudgetBatchSampler, batched_difficulties, difficulty_of, make_folds, split_dataset,
)

CORPUS = ("Der schnelle braune Fuchs springt über den faulen Hund. Die Katze schläft auf dem Sofa. " * 40
          + "Größe: 42 € – naïve café 日本語 😀")


# ================================================================================================ Byte-BPE
def test_byte_bpe_encodes_any_text_losslessly():
    tok = ByteBPETokenizer(CORPUS, vocab_size=400)
    for text in ["Hallo Welt", "ÄÖÜ äöü ß €", "日本語のテキスト", "😀🚀 Emojis", "tab\t zeilen\n\numbruch  ", "", " ", "\u0000ÿ",
                 "gemischt: abc 123 !?@# ünï 漢字 🎉"]:
        assert tok.decode(tok.encode(text)) == text, repr(text)
    assert tok.decode(tok.encode(CORPUS)) == CORPUS
    assert 1 not in tok.encode(CORPUS + "🦄 ganz neu")                    # nie <unk>
    assert len(tok.encode(CORPUS)) < len(CORPUS.encode("utf-8")) * 0.6    # gelernte Verschmelzungen verkürzen deutlich


def test_byte_bpe_special_tokens_chat_and_roundtrip():
    tok = ByteBPETokenizer(CORPUS, vocab_size=320, special_tokens=["<|eos|>"])
    ids = tok.encode("Hallo<|eos|>Welt")
    assert ids.count(tok.special_ids["<|eos|>"]) == 1 and tok.decode(ids) == "Hallo<|eos|>Welt"
    assert tok.decode(ids, skip_special=True) == "HalloWelt"
    text = tok.apply_chat_template([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hallo!"}],
                                   add_generation_prompt=True)
    assert text == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHallo!<|im_end|>\n<|im_start|>assistant\n"
    cids = tok.apply_chat_template([{"role": "user", "content": "Hi"}], tokenize=True)
    assert tok.special_ids["<|im_start|>"] == cids[0] and tok.decode(cids).startswith("<|im_start|>user")
    with pytest.raises(ValueError, match="Chat-Vorlage"):
        tok.apply_chat_template([], template="gibtsnicht")
    restored = tokenizer_from_dict(json.loads(json.dumps(tok.to_dict())))        # auch über JSON
    assert restored.encode("Test <|im_end|> ok") == tok.encode("Test <|im_end|> ok") and restored.vocab_size == tok.vocab_size
    assert isinstance(make_tokenizer("bytebpe", CORPUS, 300), ByteBPETokenizer)


def test_byte_bpe_imports_a_gpt2_style_vocabulary(tmp_path):
    from ki_baukasten.data.tokenizers import _bytes_to_unicode

    b2u = _bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}                        # IDs 0…255: einzelne Bytes (0 und 1 sind echte Tokens)
    he = b2u[ord("h")] + b2u[ord("e")]
    hel = he + b2u[ord("l")]
    vocab.update({he: 256, hel: 257, b2u[ord(" ")] + b2u[ord("w")]: 258})
    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (tmp_path / "merges.txt").write_text(f"#version: 0.2\n{b2u[ord('h')]} {b2u[ord('e')]}\n{he} {b2u[ord('l')]}\n"
                                         f"{b2u[ord(' ')]} {b2u[ord('w')]}\n", encoding="utf-8")
    tok = ByteBPETokenizer.from_files(tmp_path / "vocab.json", tmp_path / "merges.txt", special_tokens=["<|ende|>"])
    ids = tok.encode("hello w<|ende|>")
    assert ids[0] == 257 and ids[-1] == tok.special_ids["<|ende|>"] and tok.vocab_size == 260
    assert tok.decode(ids) == "hello w<|ende|>"
    assert tok.decode([0, 1]) == "\x00\x01"                                 # ID 0 und 1 gehen nicht verloren (echte Tokens)
    assert tok.decode(tok.encode("ÄÖ 😀")) == "ÄÖ 😀"


# ================================================================================================ Dubletten
def test_minhash_estimates_the_jaccard_similarity():
    a = " ".join(f"wort{i}" for i in range(60))
    b = " ".join(f"wort{i}" for i in range(10, 70))                 # 50 gemeinsame Wörter von 70 insgesamt
    sa, sb = minhash_signatures([a, b], num_perm=256, shingle=1)
    est = estimated_jaccard(sa, sb)
    assert abs(est - 50 / 70) < 0.1
    assert torch.equal(minhash_signatures([a], 64)[0], minhash_signatures([a], 64)[0])        # deterministisch


def test_deduplicate_finds_exact_and_near_duplicates():
    base = "Der schnelle braune Fuchs springt über den faulen Hund und läuft weit durch den dunklen Wald bis zum See"
    docs = [base, base.upper(), base + " heute", "Ein ganz anderer Text über Rechenmaschinen und ihre Geschichte in Europa",
            base.replace("schnelle", "flinke"), "Kurz", "Kurz", "Noch ein völlig verschiedenes Dokument über Wetter und Klima"]
    kept, report = deduplicate(docs, threshold=0.6, shingle=2)
    assert kept == [0, 3, 5, 7] and report.exact == 2 and report.near >= 2 and report.total == 8 and report.kept == 4
    assert "Deduplizierung" in str(report)
    only_exact, rep2 = deduplicate(docs, threshold=None)
    assert only_exact == [0, 2, 3, 4, 5, 7] and rep2.near == 0
    groups = near_duplicate_groups(docs, 0.6, shingle=2)
    assert any({0, 2, 4} <= set(g) for g in groups)
    assert near_duplicate_groups(["a b c d"], 0.8) == []


# ================================================================================================ Token-Zwischenspeicher
def test_token_cache_hits_misses_and_recovers(tmp_path):
    tok1, ids1, hit1 = tokenize_cached(CORPUS, "bytebpe", 300, cache=True, cache_dir=tmp_path)
    tok2, ids2, hit2 = tokenize_cached(CORPUS, "bytebpe", 300, cache=True, cache_dir=tmp_path)
    assert not hit1 and hit2 and torch.equal(ids1, ids2) and tok2.encode("Fuchs") == tok1.encode("Fuchs")
    _, _, hit3 = tokenize_cached(CORPUS + " neu", "bytebpe", 300, cache=True, cache_dir=tmp_path)
    _, _, hit4 = tokenize_cached(CORPUS, "bytebpe", 301, cache=True, cache_dir=tmp_path)
    _, _, hit5 = tokenize_cached(CORPUS, "bpe", 300, cache=True, cache_dir=tmp_path)
    assert not (hit3 or hit4 or hit5)                                            # anderer Text/Größe/Art → anderer Schlüssel
    assert len({token_cache_key(CORPUS, "a", 1), token_cache_key(CORPUS, "a", 2), token_cache_key(CORPUS + "x", "a", 1)}) == 3
    path = cache_file(token_cache_key(CORPUS, "bytebpe", 300), tmp_path)
    path.write_bytes(b"kaputt")
    _, ids3, hit6 = tokenize_cached(CORPUS, "bytebpe", 300, cache=True, cache_dir=tmp_path)
    assert not hit6 and torch.equal(ids3, ids1)                                  # beschädigter Eintrag wird neu berechnet
    _, _, off = tokenize_cached(CORPUS, "bytebpe", 300, cache=False, cache_dir=tmp_path)
    assert not off


# ================================================================================================ Packing
def _docs(rng_seed=0, n=40, lo=3, hi=30):
    g = torch.Generator().manual_seed(rng_seed)
    return [torch.randint(2, 48, (int(torch.randint(lo, hi, (1,), generator=g)),), generator=g).tolist() for _ in range(n)]


@pytest.mark.parametrize("strategy", ["best_fit", "concat"])
def test_packing_keeps_every_token_and_marks_documents(strategy):
    docs = _docs()
    data, stats = pack_documents(docs, 32, eos_id=99, pad_id=0, strategy=strategy)
    inputs, ids, mask = data["inputs"], data["doc_ids"], data["attention_mask"]
    assert inputs.shape == ids.shape == mask.shape and inputs.shape[1] == 32
    assert stats.documents == 40 and stats.tokens == int(mask.sum()) == sum(len(d) + 1 for d in docs)
    assert (ids[~mask] == -1).all() and (ids[mask] >= 0).all()
    assert sorted(inputs[mask].tolist()) == sorted(t for d in docs for t in d + [99])         # nichts verloren, nichts doppelt
    for row in range(inputs.shape[0]):
        valid = ids[row][mask[row]].tolist()
        assert valid == sorted(valid)                                                           # Dokument-Nummern wachsen je Zeile
    assert "Packing" in str(stats) and 0 < stats.utilization <= 1


def test_best_fit_packs_tighter_than_padding_and_splits_long_documents():
    docs = _docs(1, 60, 4, 20)
    _, stats = pack_documents(docs, 64, eos_id=1, strategy="best_fit")
    padded = len(docs) * 64
    assert stats.rows * 64 < padded * 0.4 and stats.utilization > 0.85                         # 60 Dokumente in wenigen Zeilen
    data, st = pack_documents([list(range(2, 202))], 64, eos_id=1, strategy="best_fit")        # 200 Tokens → Stücke à ≤ 64
    assert data["inputs"].shape[0] == 4 and st.tokens == 201
    with pytest.raises(ValueError, match="strategy"):
        pack_documents(docs, 8, strategy="x")
    with pytest.raises(ValueError, match="row_len"):
        pack_documents(docs, 1)


def test_concat_drop_last_discards_the_partial_row():
    data, _ = pack_documents([[2] * 10, [3] * 10], 8, eos_id=1, strategy="concat", drop_last=True)
    assert data["inputs"].shape[0] == 2 and bool(data["attention_mask"].all())


# ================================================================================================ Dokument-Masken
def _rope_lm(seed=0):
    torch.manual_seed(seed)
    return build_model({"name": "transformer", "args": {"vocab_size": 50, "d_model": 32, "n_layers": 2, "max_seq_len": 64,
                                                         "positional": {"name": "rope"}}}).eval()


def test_attention_stays_inside_the_document():
    model = _rope_lm()
    a, b = torch.randint(2, 50, (1, 9)), torch.randint(2, 50, (1, 7))
    packed = torch.cat([a, b], 1)
    doc = torch.cat([torch.zeros(1, 9), torch.ones(1, 7)], 1).long()
    with torch.no_grad():
        alone = model(b)
        free_full = model(packed)
        free = free_full[:, 9:]
        with document_attention(doc):
            isolated = model(packed)[:, 9:]
            first = model(packed)[:, :9]
        alone_a = model(a)
    assert torch.allclose(isolated, alone, atol=1e-4)                       # Dokument b sieht a nicht → wie allein (RoPE: relativ)
    assert not torch.allclose(free, alone, atol=1e-3)                       # ohne Maske sieht b das Dokument a
    assert torch.allclose(first, alone_a, atol=1e-4)
    with torch.no_grad(), document_attention(doc[:, :5]):                   # falsche Form → wird ignoriert, kein Fehler
        assert torch.allclose(model(packed), free_full, atol=1e-5)


def test_causal_lm_masks_the_loss_at_document_boundaries():
    from ki_baukasten.training.paradigms import CausalLM

    model = _rope_lm()
    tr = Trainer(model, TrainingConfig(paradigm="causal_lm", verbose=False, max_steps=1, validation_split=0.0, callbacks=[]))
    docs = _docs(3, 8, 5, 12)
    data, _ = pack_documents(docs, 24, eos_id=1, strategy="concat")
    batch = {k: v[:2] for k, v in data.items()}
    para: CausalLM = tr.paradigm
    seen = {}
    real = nn.functional.cross_entropy

    def spy(logits, target, **kw):
        seen["target"] = target.clone()
        return real(logits, target, **kw)

    nn.functional.cross_entropy = spy
    try:
        para.compute(tr, batch, False)
    finally:
        nn.functional.cross_entropy = real
    tgt = seen["target"].view(2, -1)
    doc = batch["doc_ids"]
    boundary = doc[:, 1:] != doc[:, :-1]
    assert (tgt[boundary] == -100).all() and (tgt[~boundary & batch["attention_mask"][:, 1:]] != -100).all()


def test_packed_text_dataset_trains_a_language_model():
    docs = "\n\n".join(f"Dokument {i}: " + "ein kurzer Satz über Zahlen und Dinge. " * (2 + i % 4) for i in range(30))
    p = Project.from_preset("sprachmodell_mini", **{
        "data": {"name": "packed_text", "args": {"text": docs, "seq_len": 48, "tokenizer": "bytebpe", "vocab_size": 300, "dedup": "exakt"}},
        "training.callbacks": [], "training.verbose": False, "training.max_steps": 25, "training.validation_split": 0.1,
        "training.batch_size": 8, "training.logging.backends": []})
    bundle = p.data()
    info = bundle.info
    assert info["task"] == "language_modeling" and info["eos_token_id"] < info["vocab_size"]
    assert info["tokenizer"].special_ids["<|eos|>"] == info["eos_token_id"]
    assert "Packing" in info["packing"] and set(bundle.train) == {"inputs", "doc_ids", "attention_mask"}
    assert bundle.train["inputs"].shape[1] == 49 and (bundle.train["doc_ids"][:, 0] == 0).all()
    hist = [r for r in p.train() if "loss" in r]
    assert math.isfinite(hist[-1]["loss"]) and hist[-1]["loss"] < hist[0]["loss"]
    p2 = Project.from_preset("sprachmodell_mini", data={"name": "packed_text", "args": {"text": docs + "\n\n" + docs, "dedup": "exakt", "seq_len": 48}})
    assert "30 exakte" in p2.data().info["dedup"]


# ================================================================================================ Memory-Map & Datenströme
def test_memmap_windows_read_lazily_for_every_dtype(tmp_path):
    ids = torch.randint(0, 60000, (3000,))
    for dtype in ("uint16", "int32", "int64"):
        path = tmp_path / f"t_{dtype}.bin"
        assert write_token_file(ids, path, dtype) == 3000
        ds = MemmapWindows(path, dtype, seq_len=15, stride=8)
        assert len(ds) == (3000 - 16) // 8 + 1 and torch.equal(ds[5]["inputs"], ids[40:56])
        assert torch.equal(ds[len(ds) - 1]["inputs"], ids[(len(ds) - 1) * 8:(len(ds) - 1) * 8 + 16])
        with pytest.raises(IndexError):
            ds[len(ds)]
    with pytest.raises(ValueError, match="uint16"):
        write_token_file(torch.tensor([70000]), tmp_path / "x.bin", "uint16")
    before = (tmp_path / "t_int32.bin").read_bytes()
    MemmapWindows(tmp_path / "t_int32.bin", "int32", 8, 8)[0]
    assert (tmp_path / "t_int32.bin").read_bytes() == before                   # Datei bleibt unverändert


def test_memmap_tokens_dataset_trains_without_loading_the_corpus(tmp_path):
    tok = make_tokenizer("bytebpe", CORPUS, 300)
    ids = torch.tensor(tok.encode(CORPUS * 6))
    path = tmp_path / "korpus.bin"
    write_token_file(ids, path, "uint16")
    p = Project.from_preset("sprachmodell_mini", **{
        "data": {"name": "memmap_tokens", "args": {"path": str(path), "dtype": "uint16", "seq_len": 32, "stride": 16}},
        "training.callbacks": [], "training.verbose": False, "training.max_steps": 12, "training.logging.backends": [],
        "training.batch_size": 8})
    assert p.data().info["vocab_size"] == int(ids.max()) + 1
    assert isinstance(p.data().train, MemmapWindows)
    hist = [r for r in p.train() if "loss" in r]
    assert hist and math.isfinite(hist[-1]["loss"])


class _Stream(IterableDataset):
    """Endloser Datenstrom: Beispiel i = (i, i + 1, …)."""

    def __init__(self):
        self.pos = 0

    def __iter__(self):
        while True:
            self.pos += 1
            yield {"inputs": torch.full((6,), float(self.pos)), "targets": torch.zeros(1)}


def test_iterable_streams_need_steps_per_epoch_and_continue_across_epochs():
    from ki_baukasten.models import build_model as bm

    model = bm({"name": "mlp", "args": {"input_dim": 6, "output_dim": 1, "hidden_dims": [8]}})
    cfg = dict(paradigm="supervised", verbose=False, batch_size=4, validation_split=0.0, callbacks=[], logging={"backends": []})
    with pytest.raises(TrainingError, match="steps_per_epoch"):
        Trainer(model, TrainingConfig(epochs=2, **cfg)).fit(_Stream())
    stream = _Stream()
    tr = Trainer(model, TrainingConfig(epochs=3, steps_per_epoch=5, **cfg))
    tr.fit(stream)
    assert tr.global_step == 15 and tr.epoch == 3
    assert stream.pos == 15 * 4                                                # jedes Beispiel genau einmal – der Strom lief weiter
    tr2 = Trainer(model, TrainingConfig(max_steps=7, **cfg))
    tr2.fit(_Stream())
    assert tr2.global_step == 7


def test_steps_per_epoch_also_shortens_epochs_of_ordinary_data():
    p = Project.from_preset("tabellen_klassifikation", **{"training.callbacks": [], "training.verbose": False,
                                                          "training.epochs": 3, "training.steps_per_epoch": 4,
                                                          "training.logging.backends": []})
    p.train()
    assert p.trainer.global_step == 12


# ================================================================================================ Token-Budget
def test_token_budget_sampler_respects_the_budget_and_groups_lengths():
    g = torch.Generator().manual_seed(0)
    lengths = torch.randint(3, 60, (500,), generator=g).tolist()
    sampler = TokenBudgetBatchSampler(lengths, max_tokens=400, shuffle=True, seed=1, bucket=100)
    batches = list(sampler)
    assert sorted(i for b in batches for i in b) == list(range(500))            # jedes Beispiel genau einmal
    assert all(len(b) * max(lengths[i] for i in b) <= 400 for b in batches)
    waste = sum(len(b) * max(lengths[i] for i in b) - sum(lengths[i] for i in b) for b in batches)
    fixed = [list(range(i, min(i + 8, 500))) for i in range(0, 500, 8)]
    waste_fixed = sum(len(b) * max(lengths[i] for i in b) - sum(lengths[i] for i in b) for b in fixed)
    assert waste < waste_fixed * 0.5                                            # deutlich weniger Auffüllung als feste Batches
    assert list(sampler) != batches                                              # nächste Epoche: andere Reihenfolge
    assert len(sampler) == len(batches)
    with pytest.raises(ValueError, match="kleiner als das längste"):
        TokenBudgetBatchSampler(lengths, max_tokens=10)


def test_trainer_uses_the_token_budget():
    lens = torch.randint(2, 40, (96,))
    x = torch.zeros(96, 40, dtype=torch.long)
    for i, n in enumerate(lens.tolist()):
        x[i, :n] = torch.randint(2, 30, (n,))
    model = build_model({"name": "transformer", "args": {"vocab_size": 30, "d_model": 16, "n_layers": 1, "max_seq_len": 64}})
    sizes = []
    orig = Trainer._train_step

    def spy(self, batch):
        sizes.append(batch["inputs"].shape[0] * int((batch["inputs"] != 0).sum(1).max()))
        return orig(self, batch)

    Trainer._train_step = spy
    try:
        tr = Trainer(model, TrainingConfig(paradigm="causal_lm", verbose=False, epochs=1, max_tokens_per_batch=160,
                                           validation_split=0.0, callbacks=[], logging={"backends": []}))
        tr.fit({"inputs": x})
    finally:
        Trainer._train_step = orig
    assert sizes and max(sizes) <= 160 and len(set(sizes)) > 1 and tr.global_step == len(sizes)


# ================================================================================================ NEFTune & SpecAugment
def test_neftune_noises_embeddings_only_in_training():
    torch.manual_seed(0)
    model = build_model({"name": "transformer", "args": {"vocab_size": 30, "d_model": 16, "n_layers": 1, "max_seq_len": 32}})
    tr = Trainer(model, TrainingConfig(paradigm="causal_lm", verbose=False, regularization={"neftune_alpha": 5.0},
                                       validation_split=0.0, callbacks=[], logging={"backends": []}))
    x = torch.randint(2, 30, (4, 12))
    embed = tr.module.embed
    clean = embed.weight[x]
    tr.model.train()
    noisy = embed(x)
    bound = 5.0 / math.sqrt(12 * 16)
    assert (noisy - clean).abs().max() <= bound + 1e-6 and (noisy - clean).abs().max() > bound * 0.5
    assert not torch.equal(noisy, embed(x))                                          # bei jedem Aufruf anderes Rauschen
    tr.model.eval()
    assert torch.equal(embed(x), clean)                                              # Auswertung/Generierung: kein Rauschen
    plain = Trainer(build_model({"name": "transformer", "args": {"vocab_size": 30, "d_model": 16, "n_layers": 1}}),
                    TrainingConfig(paradigm="causal_lm", verbose=False, validation_split=0.0, callbacks=[], logging={"backends": []}))
    assert plain._neftune is None and tr._neftune is not None


def test_spec_augment_masks_bands_and_leaves_the_input_untouched():
    x = torch.ones(6, 1, 40, 100)
    out = spec_augment(x, 2, 8, 2, 20)
    assert torch.equal(x, torch.ones_like(x)) and out.shape == x.shape
    assert (out == 0).any() and out.max() == 1.0
    per_example = [(out[i, 0] == 0).float().mean().item() for i in range(6)]
    assert len({round(v, 4) for v in per_example}) > 1                               # je Beispiel andere Positionen
    only_time = spec_augment(torch.ones(2, 40, 100), 0, 8, 1, 10, generator=torch.Generator().manual_seed(0))
    cols = (only_time == 0).all(dim=1)                                               # ganze Zeitschritte (über alle Frequenzen) maskiert
    assert cols.any() and int(cols.sum(dim=1).max()) <= 10 and (only_time == 0).sum() == cols.sum() * 40
    with pytest.raises(ValueError):
        spec_augment(torch.ones(4, 4))
    from ki_baukasten.training.config import AugmentationConfig

    tr = Trainer(nn.Linear(3, 3), TrainingConfig(paradigm="supervised", verbose=False, validation_split=0.0, callbacks=[],
                                                 augmentation=AugmentationConfig(spec_freq_masks=2, spec_time_masks=2),
                                                 logging={"backends": []}))
    aug, _ = tr.augment(torch.ones(5, 1, 30, 60), torch.zeros(5, dtype=torch.long))
    assert (aug == 0).any() and aug.shape == (5, 1, 30, 60)


# ================================================================================================ Gruppen, Kreuzvalidierung, Curriculum
def test_group_split_never_separates_a_group():
    groups = torch.arange(40).repeat_interleave(5)                                   # 40 Gruppen à 5 Beispiele
    data = {"inputs": torch.randn(200, 3), "targets": torch.zeros(200, dtype=torch.long), "groups": groups}
    from ki_baukasten.training.data_utils import as_dataset

    train, val = split_dataset(as_dataset(data), 0.25, seed=3, strategy="gruppe")
    tg, vg = set(groups[list(train.indices)].tolist()), set(groups[list(val.indices)].tolist())
    assert tg.isdisjoint(vg) and abs(len(val) - 50) <= 10 and len(train) + len(val) == 200
    with pytest.raises(ValueError, match="groups"):
        split_dataset(as_dataset({"inputs": torch.randn(10, 2), "targets": torch.zeros(10)}), 0.2, 0, "gruppe")


def test_make_folds_strategies():
    n = 60
    labels = torch.tensor([0] * 40 + [1] * 20)
    for strategy in ("zufall", "stratifiziert"):
        folds = make_folds(n, 4, strategy, labels, None, seed=0)
        assert sorted(torch.cat([v for _, v in folds]).tolist()) == list(range(n))          # jeder Index genau einmal validiert
        for tr, va in folds:
            assert set(tr.tolist()).isdisjoint(va.tolist()) and len(tr) + len(va) == n
        if strategy == "stratifiziert":
            assert all(int((labels[v] == 1).sum()) == 5 for _, v in folds)                   # Klassenanteile in jedem Teil gleich
    groups = torch.arange(20).repeat_interleave(3)
    gf = make_folds(60, 5, "gruppe", None, groups, seed=1)
    for tr, va in gf:
        assert set(groups[tr].tolist()).isdisjoint(groups[va].tolist())
    tf = make_folds(60, 4, "zeitlich", None, None)
    for tr, va in tf:
        assert int(tr.max()) < int(va.min())                                                 # nie Zukunft im Training
    assert [len(t) for t, _ in tf] == sorted(len(t) for t, _ in tf)                          # wachsendes Training
    with pytest.raises(ValueError, match="groups"):
        make_folds(10, 2, "gruppe", None, None)
    with pytest.raises(ValueError, match="mindestens"):
        make_folds(10, 5, "gruppe", None, torch.zeros(10, dtype=torch.long))


def test_cross_validation_follows_the_validation_strategy_and_refits_csv(tmp_path):
    rows = ["x1,x2,y"] + [f"{i % 7},{(i * 3) % 11 + 100 * (i >= 30)},{i % 2}" for i in range(60)]
    csv_path = tmp_path / "t.csv"
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    base = {"data": {"name": "csv", "args": {"path": str(csv_path), "target": "y", "task": "classification"}},
            "training.callbacks": [], "training.verbose": False, "training.max_steps": 6, "training.test_split": 0.0,
            "training.logging.backends": [], "model": {"name": "mlp", "args": {"hidden_dims": [8]}}}
    p = Project.from_preset("tabellen_klassifikation", **base)
    res = p.cross_validate(3)
    assert res["aufteilung"] == "zufall" and res["vorverarbeitung_je_teil"] is True and len(res["folds"]) == 3
    time_p = Project.from_preset("tabellen_klassifikation", **base, **{"training.validation_strategy": "zeitlich"})
    assert time_p.cross_validate(3)["aufteilung"] == "zeitlich"
    assert p.cross_validate(2, strategy="stratifiziert")["aufteilung"] == "stratifiziert"
    # Der Vorverarbeitungs-Unterschied: Skalierung eines Folds kommt nur aus dessen Trainingszeilen
    from ki_baukasten.data.files import bundle_from_table

    tab, cfg, rows_idx = p.data().info["_tabelle"]
    left, right = list(range(30)), list(range(30, 60))                                    # rechts: x2 ≈ 100 größer
    fold = bundle_from_table(tab, cfg, left, right)
    whole = bundle_from_table(tab, cfg, list(range(60)), [])
    assert fold.val["inputs"][:, 1].mean() > 5 and abs(float(whole.train["inputs"][:, 1].mean())) < 1e-4     # nur-Training-Statistik ≠ Gesamt-Statistik


def test_batched_difficulties_match_the_loop_and_are_cached():
    from ki_baukasten.training.data_utils import as_dataset

    lens = torch.randint(1, 20, (50,))
    x = torch.zeros(50, 20, dtype=torch.long)
    for i, n in enumerate(lens.tolist()):
        x[i, :n] = 5
    ds = as_dataset({"inputs": x, "targets": torch.zeros(50, dtype=torch.long), "difficulty": torch.rand(50)})
    for strategy in ("length", "key"):
        batched = batched_difficulties(ds, strategy)
        loop = [difficulty_of(ds[i], strategy) for i in range(len(ds))]
        assert batched == pytest.approx(loop)
    sub = torch.utils.data.Subset(ds, [4, 2, 9])
    assert batched_difficulties(sub, "length") == pytest.approx([float(lens[i]) for i in (4, 2, 9)])
    tr = Trainer(nn.Linear(20, 2), TrainingConfig(paradigm="supervised", verbose=False, validation_split=0.0, callbacks=[],
                                                  curriculum={"strategy": "length"}, logging={"backends": []}))
    tr._loaders({"inputs": x.float(), "targets": torch.zeros(50, dtype=torch.long)}, None)
    assert len(tr._difficulty_cache) == 1


# ================================================================================================ Masken & MLA-Cache (G-01)
def _count_mask_builds(model, x, mask):
    from ki_baukasten.components import attention as A

    built = {"n": 0}
    real = A.MaskInfo.combined

    def counting(self):
        if self._cache is None and not self.is_empty:
            built["n"] += 1
        return real(self)

    A.MaskInfo.combined = counting
    try:
        with torch.no_grad():
            out = model(x, attention_mask=mask)
    finally:
        A.MaskInfo.combined = real
    return built["n"], out


def test_attention_masks_are_built_once_per_forward_not_per_layer(monkeypatch):
    import contextlib

    import ki_baukasten.models.transformer as T

    torch.manual_seed(0)
    model = build_model({"name": "transformer", "args": {"vocab_size": 40, "d_model": 32, "n_layers": 4, "max_seq_len": 64}}).eval()
    x = torch.randint(1, 40, (3, 16))
    mask = torch.ones(3, 16, dtype=torch.bool)
    mask[1, 10:] = False
    shared_n, shared_out = _count_mask_builds(model, x, mask)
    monkeypatch.setattr(T, "shared_masks", lambda: contextlib.nullcontext())
    plain_n, plain_out = _count_mask_builds(model, x, mask)
    assert shared_n == 1 and plain_n == 4                                       # 4 Schichten: einmal statt viermal
    assert torch.equal(shared_out, plain_out)                                   # gleiche Ausgabe, bitgenau


def test_shared_masks_do_not_mix_different_padding():
    torch.manual_seed(1)
    model = build_model({"name": "transformer", "args": {"vocab_size": 40, "d_model": 32, "n_layers": 3, "max_seq_len": 64}}).eval()
    x = torch.randint(1, 40, (2, 12))
    m1 = torch.ones(2, 12, dtype=torch.bool)
    m2 = m1.clone()
    m2[:, 8:] = False
    with torch.no_grad():
        a, b = model(x, attention_mask=m1), model(x, attention_mask=m2)
        again = model(x, attention_mask=m1)
    assert torch.allclose(a[:, :8], b[:, :8], atol=1e-5)                          # Auffüllung am Ende ändert die ersten Positionen nicht (kausal)
    assert not torch.allclose(a[:, 9:], b[:, 9:], atol=1e-6)                      # …wohl aber die aufgefüllten Positionen: Maske wirkt
    assert torch.equal(a, again)                                                # kein Zustand bleibt zwischen Aufrufen hängen


def test_expanded_mla_cache_gives_identical_output_with_the_normal_kv_footprint():
    from ki_baukasten.components.attention import AttentionConfig

    assert AttentionConfig().kv_cache_expanded is False                          # Standard: platzsparender Latent-Cache
    att = {"name": "attention", "num_heads": 4, "kv_compression_dim": 8}
    base = {"name": "transformer", "vocab_size": 40, "d_model": 32, "n_layers": 2, "max_seq_len": 64}
    torch.manual_seed(0)
    latent = build_model({**base, "block": {"mixer": att}}).eval()
    expanded = build_model({**base, "block": {"mixer": {**att, "kv_cache_expanded": True}}}).eval()
    expanded.load_state_dict(latent.state_dict())                                # gleiche Gewichte
    x = torch.randint(0, 40, (2, 6))
    assert torch.equal(latent.generate(x, max_new_tokens=10, temperature=0), expanded.generate(x, max_new_tokens=10, temperature=0))
    ids = torch.randint(0, 40, (2, 20))
    with torch.no_grad():
        c1, c2 = latent.new_cache(), expanded.new_cache()
        o1 = torch.cat([latent(ids[:, :12], cache=c1)] + [latent(ids[:, t:t + 1], cache=c1) for t in range(12, 20)], 1)
        o2 = torch.cat([expanded(ids[:, :12], cache=c2)] + [expanded(ids[:, t:t + 1], cache=c2) for t in range(12, 20)], 1)
    assert torch.allclose(o1, o2, atol=1e-5)
    assert c2.nbytes() > c1.nbytes() * 2                                         # Preis: der volle KV-Speicher


def test_shared_masks_keep_exports_dynamic():
    """Regression: mit dem Masken-Teilen verlor ``torch.export`` die dynamische Batchgröße (Guard „size[0] == 1“)."""
    from ki_baukasten.analysis.export import torch_export

    torch.manual_seed(0)
    model = build_model({"name": "transformer", "args": {"vocab_size": 40, "d_model": 32, "n_layers": 2, "max_seq_len": 64}}).eval()
    x = torch.randint(0, 40, (2, 10))
    batch, length = torch.export.Dim("batch", min=1, max=16), torch.export.Dim("length", min=2, max=64)
    program = torch_export(model, (x,), dynamic_shapes={"inputs": {0: batch, 1: length}})
    y = torch.randint(0, 40, (5, 21))
    with torch.no_grad():
        assert torch.allclose(program.module()(y), model(y), atol=1e-5)
