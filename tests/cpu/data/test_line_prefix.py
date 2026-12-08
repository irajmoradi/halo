#!/usr/bin/env python
"""Line-prefix encoding: a document cut at a token-safe line start encodes to an exact prefix of its whole encoding,
the gate refuses tokenizers whose split could join a line to the next, and a bfd bake packs the same rows."""

import functools
import json
import logging
import random

import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from transformers import AddedToken, PreTrainedTokenizerFast

from halo.data.pipeline import line_prefix
from halo.data.pipeline.line_prefix import encode_line_prefixes, supports_line_prefix_encoding
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset

# Mistral's Tekken split and the cl100k split.
_TEKKEN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?"
    r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+"
    r"|\s+(?!\S)|\s+"
)
_CL100K = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+"
    r"|\s+(?!\S)|\s+"
)
# Trailing whitespace tried before newline runs: a line's last blanks split from its newline only when a line follows.
_LOOKAHEAD_FIRST = r"\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s*[\r\n]+|\s+"
# Tekken with a dash, like a slash, carried past a line end: "!\n-" is one piece.
_DASH_CARRIED = _TEKKEN.replace(r"[\r\n/]*", r"[\r\n/-]*")
_WORDS = ("data", "Halo", "packing", "tokens", "über", "naïve", "中文", "x2", "3.14", "don't", "été")
_PUNCT = (".", ",", "!", "?", "/", "//", "--", "'", '"', "(", ")", ":", "—")
_BREAKS = ("\n", "\n\n", " \n", "  \n\n", "\r\n", "\n ", "\n\t", "\n/", ".\n", ".\n/", "?\n\n//", "\n\n\n")


def _document(rng: random.Random) -> str:
    parts = []
    for _ in range(rng.randrange(1, 80)):
        parts.append(rng.choice(_WORDS))
        parts.append(rng.choice((" ", " ", " ", "  ", rng.choice(_PUNCT) + " ", rng.choice(_BREAKS))))
    return "".join(parts)


_DOCUMENTS = [_document(random.Random(seed)) for seed in range(300)]
# SentencePiece's space rewrite, as Gemma's normalizer writes it.
_META_SPACE = normalizers.Replace(" ", "\u2581")


def _byte_level_tokenizer(pattern: str = _TEKKEN, normalizer=None, added=()) -> PreTrainedTokenizerFast:
    tokenizer = Tokenizer(BPE())
    tokenizer.normalizer = normalizer
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    trainer = BpeTrainer(vocab_size=400, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=["</s>"])
    tokenizer.train_from_iterator(_DOCUMENTS, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="</s>")
    fast.add_tokens(list(added))
    return fast


def _sentencepiece_tokenizer(normalizer=_META_SPACE, train_split: str = "\n") -> PreTrainedTokenizerFast:
    """Gemma's form: spaces rewritten to a meta symbol, then a split on the spaces left (none), so a document is one
    BPE word; trained split at ``train_split``, so a newline only ever merges with newlines."""
    tokenizer = Tokenizer(BPE(byte_fallback=True))
    tokenizer.normalizer = normalizer
    tokenizer.pre_tokenizer = pre_tokenizers.Split(train_split, behavior="isolated")
    tokenizer.train_from_iterator(_DOCUMENTS, BpeTrainer(vocab_size=400, special_tokens=["</s>"]))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous")
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="</s>")


def _thinned_byte_level_tokenizer(ignore_merges: bool) -> PreTrainedTokenizerFast:
    """Every other merge dropped, so a word in the vocabulary the merges left no longer reach encodes whole only under
    ``ignore_merges``, as Tekken's does."""
    state = json.loads(_byte_level_tokenizer().backend_tokenizer.to_str())
    state["model"].update(ignore_merges=ignore_merges, merges=state["model"]["merges"][::2])
    return PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(state)), eos_token="</s>")


def test_gate_accepts_gpt_style_splits_and_sentencepiece_bpe():
    assert supports_line_prefix_encoding(_byte_level_tokenizer(_TEKKEN))
    assert supports_line_prefix_encoding(_byte_level_tokenizer(_CL100K))
    assert supports_line_prefix_encoding(_sentencepiece_tokenizer())


@pytest.mark.parametrize(
    "tokenizer",
    [
        pytest.param(lambda: _byte_level_tokenizer(_LOOKAHEAD_FIRST), id="lookahead-before-newlines"),
        pytest.param(lambda: _byte_level_tokenizer(_DASH_CARRIED), id="dash-carried-past-line-end"),
        pytest.param(lambda: _byte_level_tokenizer(r"(?<=\n)\S|\S+|\s+"), id="lookbehind-across-newline"),
        pytest.param(lambda: _byte_level_tokenizer(r"\A\S{1,2}|\S+|\s+"), id="anchored-at-text-start"),
        pytest.param(lambda: _byte_level_tokenizer(normalizer=normalizers.NFC()), id="normalizer"),
        pytest.param(lambda: _byte_level_tokenizer(added=[AddedToken("<x>", lstrip=True)]), id="lstrip-added-token"),
        pytest.param(lambda: _byte_level_tokenizer(added=["a\nb"]), id="added-token-with-newline"),
        pytest.param(lambda: _sentencepiece_tokenizer(train_split="\t"), id="merges-across-a-line-start"),
        pytest.param(
            lambda: _sentencepiece_tokenizer(normalizers.Sequence([normalizers.Prepend("\u2581"), _META_SPACE])),
            id="prepending-normalizer",
        ),
        pytest.param(lambda: _sentencepiece_tokenizer(normalizers.Replace("x", "")), id="deleting-normalizer"),
    ],
)
def test_gate_refuses_splits_that_can_join_lines(tokenizer):
    assert not supports_line_prefix_encoding(tokenizer())


def test_gate_refuses_sentencepiece_bpe_that_ignores_merges():
    """A cut piece that is itself a token encodes whole, though the uncut document runs the merges that split it."""
    vocab = {"a": 0, "c": 1, "\n": 2, "a\n": 3, "aaaa\n": 4}
    tokenizer = Tokenizer(BPE(vocab, [("a", "\n")], ignore_merges=True))
    tokenizer.normalizer = _META_SPACE
    tokenizer.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous")
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer)

    def encode(texts):
        return fast(texts, add_special_tokens=False)["input_ids"]

    assert encode(["aaaa\nc"]) == [[0, 0, 0, 3, 1]]
    assert encode_line_prefixes(encode, ["aaaa\nc"], 1) == [[[4]]]
    assert not supports_line_prefix_encoding(fast)
    fast.backend_tokenizer.model.ignore_merges = False
    assert encode_line_prefixes(encode, ["aaaa\nc"], 1) == [[[0, 0, 0, 3]]]
    assert supports_line_prefix_encoding(fast)


def test_ignore_merges_changes_the_thinned_byte_level_ids():
    """The byte-level gate accepts ``ignore_merges``, whose effect here keeps its prefix test from passing vacuously:
    the cut falls between regex words, each encoded alone, so a word encoded whole changes no id across it."""
    ignoring, merging = _thinned_byte_level_tokenizer(True), _thinned_byte_level_tokenizer(False)
    assert supports_line_prefix_encoding(ignoring)
    assert ignoring(_DOCUMENTS)["input_ids"] != merging(_DOCUMENTS)["input_ids"]


def test_gate_refuses_a_custom_python_pre_tokenizer():
    class _Lines:
        def pre_tokenize(self, pretok):
            pretok.split(lambda i, piece: [piece])

    tokenizer = _byte_level_tokenizer()
    tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.PreTokenizer.custom(_Lines())
    assert not supports_line_prefix_encoding(tokenizer)


def test_gate_refuses_a_tokenizer_without_a_rust_backend():
    class _Words:
        added_tokens_decoder = {}

    assert not supports_line_prefix_encoding(_Words())


@pytest.mark.parametrize(
    "build",
    [
        functools.partial(_byte_level_tokenizer, _TEKKEN),
        functools.partial(_byte_level_tokenizer, _CL100K),
        functools.partial(_thinned_byte_level_tokenizer, True),
        _sentencepiece_tokenizer,
    ],
)
@pytest.mark.parametrize("needed", [1, 7, 60, 150])
def test_prefix_is_exact_and_long_enough(build, needed, monkeypatch):
    tokenizer = build()
    # Small first pieces, so documents take several rounds.
    monkeypatch.setattr(line_prefix, "_FIRST_PIECE_CHARS_PER_TOKEN", 1)
    whole = tokenizer(_DOCUMENTS, add_special_tokens=False)["input_ids"]
    pieces = encode_line_prefixes(
        lambda texts: tokenizer(texts, add_special_tokens=False)["input_ids"], _DOCUMENTS, needed
    )
    prefixes = [sum(text_pieces, []) for text_pieces in pieces]
    for full, prefix in zip(whole, prefixes, strict=True):
        assert prefix == full[: len(prefix)]
        assert len(prefix) >= min(needed, len(full))
    cut = any(len(prefix) < len(full) for full, prefix in zip(whole, prefixes, strict=True))
    assert cut or max(map(len, whole)) <= needed


@pytest.mark.parametrize(("truncate", "read_tokens"), [(True, None), (False, 24)])
def test_processor_rows_keep_the_tokens_read(truncate, read_tokens, monkeypatch):
    tokenizer = _byte_level_tokenizer()
    batch = {"text": [*_DOCUMENTS[:40], "", None]}
    cut = build_text_batch_processor(tokenizer, max_length=24, truncate=truncate, read_tokens=read_tokens)(batch)
    monkeypatch.setattr("halo.data.pipeline.text_rows.supports_line_prefix_encoding", lambda tokenizer: False)
    whole = build_text_batch_processor(tokenizer, max_length=24, truncate=truncate)(batch)
    for cut_ids, whole_ids in zip(cut["input_ids"].to_pylist(), whole["input_ids"].to_pylist(), strict=True):
        assert cut_ids[:24] == whole_ids[:24]
        assert (len(cut_ids) >= 24) == (len(whole_ids) >= 24)
    if truncate:
        assert cut.equals(whole)


def test_processor_says_when_it_encodes_whole_documents(caplog):
    with caplog.at_level(logging.INFO, logger="halo.data.pipeline.text_rows"):
        build_text_batch_processor(_byte_level_tokenizer(_LOOKAHEAD_FIRST), max_length=24)
        assert "encodes whole documents" in caplog.text
        caplog.clear()
        build_text_batch_processor(_byte_level_tokenizer(), max_length=24)
        build_text_batch_processor(_byte_level_tokenizer(_LOOKAHEAD_FIRST), max_length=24, truncate=False)
    assert "encodes whole documents" not in caplog.text


def test_a_tokenizer_overriding_its_call_is_handed_whole_documents():
    seen = []

    class _RecordingTokenizer(PreTrainedTokenizerFast):
        def __call__(self, text, *args, **kwargs):
            seen.append(text)
            return super().__call__(text, *args, **kwargs)

    tokenizer = _RecordingTokenizer(tokenizer_object=_byte_level_tokenizer().backend_tokenizer, eos_token="</s>")
    assert supports_line_prefix_encoding(tokenizer)
    texts = _DOCUMENTS[:40]
    assert max(len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]) > 24
    seen.clear()
    build_text_batch_processor(tokenizer, max_length=24)({"text": texts})
    assert seen == texts


@pytest.mark.parametrize("max_length", [-3, 0])
def test_processor_rows_under_a_cap_below_one_drop_tokens_from_the_end(max_length):
    tokenizer = _byte_level_tokenizer()
    texts = _DOCUMENTS[:40]
    rows = build_text_batch_processor(tokenizer, max_length=max_length)({"text": texts})
    whole = tokenizer(texts, add_special_tokens=False)["input_ids"]
    expected = [[*ids[: max_length - 1], tokenizer.eos_token_id] for ids in whole]
    assert rows["input_ids"].to_pylist() == expected


def _left_truncating(tokenizer):
    tokenizer.backend_tokenizer.enable_truncation(5)


def _left_splitting_special_tokens(tokenizer):
    tokenizer.backend_tokenizer.encode_special_tokens = True


@pytest.mark.parametrize("change", [_left_truncating, _left_splitting_special_tokens])
def test_processor_rows_follow_the_tokenizer_call_whatever_its_backend_holds(change):
    tokenizer = _byte_level_tokenizer()
    texts = [f"{text}</s>{text}" for text in _DOCUMENTS[:20]]
    change(tokenizer)
    expected = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
    change(tokenizer)
    rows = build_text_batch_processor(tokenizer, max_length=4096, truncate=False)({"text": texts})
    assert rows["input_ids"].to_pylist() == [[*ids, tokenizer.eos_token_id] for ids in expected]


def test_bfd_bake_packs_the_same_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = _byte_level_tokenizer()
    dataset = Dataset.from_dict({"text": _DOCUMENTS})
    config = PreprocessingConfig(
        model_name_or_path="fake/model", mode="text", max_length=32, pack_sequences=True, packing_strategy="bfd"
    )
    cut = preprocess_dataset(dataset, tokenizer, config)["train"]
    monkeypatch.setattr("halo.data.pipeline.text_rows.supports_line_prefix_encoding", lambda tokenizer: False)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-whole"))
    whole = preprocess_dataset(dataset, tokenizer, config)["train"]
    assert cut.data.table.equals(whole.data.table)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
