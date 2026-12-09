#!/usr/bin/env python
"""Barrier pieces: a space-mark BPE's text cut where no token joins two characters encodes, piece by piece through a
memo, to the ids the backend gives the whole text; the gate refuses tokenizers whose merges could cross a cut."""

import json
import logging
import random

import numpy as np
import pytest
from tokenizers import Regex, Tokenizer, normalizers, pre_tokenizers
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from transformers import AddedToken, PreTrainedTokenizerFast

from halo.data.pipeline import barrier_pieces
from halo.data.pipeline.barrier_pieces import BarrierTable, resolve_barrier_table
from halo.data.pipeline.text_rows import build_text_batch_processor

_WORDS = ("data", "Halo", "packing", "tokens", "über", "naïve", "中文", "x2", "3.14", "don't", "été", "<b>", "</a>")
_GLUE = (" ", " ", "  ", ". ", ", ", "\n", "\n\n", " \n", "\t", "> </", "--", " ", "\r\n", "!? ")
_SPECIALS = ("<|turn>", "<turn|>", "</s>")
# Edge texts: the space mark written literally, characters only byte fallback reaches, the separator, an added token
# in context, a byte token's spelling, whitespace alone.
_EDGES = (
    "",
    " ",
    "   \n\t ",
    "▁",
    "a▁b ▁▁ c▁",
    "> </a>▁</b>",
    "emoji 🙂🙂 and 𝔘nicode　​",
    "nul\x00 and \x01 separator",
    "turn <|turn>data<turn|> done</s>",
    "byte <0x41> spelled",
    "  naïve ",
)


def _document(rng: random.Random) -> str:
    return "".join(rng.choice(_WORDS) + rng.choice(_GLUE) for _ in range(rng.randrange(1, 60)))


_DOCUMENTS = [_document(random.Random(seed)) for seed in range(300)]


def _space_mark_tokenizer(state_change=lambda state: None, normalizer=None) -> PreTrainedTokenizerFast:
    """Gemma's form: spaces rewritten to the space mark, a split at the spaces left (none), byte fallback with every
    byte token in the vocabulary, a control character no merge touches and special added tokens."""
    tokenizer = Tokenizer(BPE(byte_fallback=True))
    tokenizer.normalizer = normalizer or normalizers.Replace(" ", "▁")
    tokenizer.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous")
    tokenizer.train_from_iterator(_DOCUMENTS, BpeTrainer(vocab_size=600, special_tokens=["</s>"]))
    state = json.loads(tokenizer.to_str())
    vocab = state["model"]["vocab"]
    for token in ("\x01", *(f"<0x{byte:02X}>" for byte in range(256))):
        vocab.setdefault(token, len(vocab))
    state_change(state)
    fast = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(state)), eos_token="</s>")
    fast.add_special_tokens({"additional_special_tokens": [*_SPECIALS[:2], "[ab]"]})
    return fast


def encode_barrier_pieces(backend: Tokenizer, table: BarrierTable, memo: dict, texts: list[str]) -> list:
    """The module's encode, whole texts as int32 arrays from the backend itself."""

    def encode_whole(whole: list[str]) -> list[np.ndarray]:
        return [np.array(encoding.ids, np.int32) for encoding in backend.encode_batch(whole, add_special_tokens=False)]

    return barrier_pieces.encode_barrier_pieces(backend, table, memo, encode_whole, texts)


def _backend_ids(tokenizer: PreTrainedTokenizerFast, texts: list[str]) -> list[list[int]]:
    return [encoding.ids for encoding in tokenizer.backend_tokenizer.encode_batch(texts, add_special_tokens=False)]


def test_pieces_encode_as_the_whole_text_does():
    tokenizer = _space_mark_tokenizer()
    table = resolve_barrier_table(tokenizer)
    texts = [*_DOCUMENTS, *_EDGES]
    memo = {}
    for _ in range(2):  # The second pass reads every piece from the memo.
        encoded = encode_barrier_pieces(tokenizer.backend_tokenizer, table, memo, texts)
        assert all(ids.dtype == np.int32 for ids in encoded)
        assert [ids.tolist() for ids in encoded] == _backend_ids(tokenizer, texts)
    assert len(memo) < sum(map(len, _DOCUMENTS)) / 4


def test_a_cut_anywhere_changes_the_ids():
    """The control the exact encode above is measured against: a cut before every character."""
    tokenizer = _space_mark_tokenizer()
    table = resolve_barrier_table(tokenizer)
    starts_character = np.tile((np.arange(256) < 0x80) | (np.arange(256) >= 0xC0), 256)
    everywhere = BarrierTable(starts_character, table.separator, table.separator_id, table.whole)
    encoded = encode_barrier_pieces(tokenizer.backend_tokenizer, everywhere, {}, _DOCUMENTS)
    assert [ids.tolist() for ids in encoded] != _backend_ids(tokenizer, _DOCUMENTS)


def test_a_full_memo_starts_over(monkeypatch):
    tokenizer = _space_mark_tokenizer()
    table = resolve_barrier_table(tokenizer)
    unbounded, bounded = {}, {}
    for start in range(0, 300, 30):
        texts = _DOCUMENTS[start : start + 30]
        encode_barrier_pieces(tokenizer.backend_tokenizer, table, unbounded, texts)
        monkeypatch.setattr(barrier_pieces, "_MEMO_PIECES", 50)
        encoded = encode_barrier_pieces(tokenizer.backend_tokenizer, table, bounded, texts)
        monkeypatch.undo()
        assert [ids.tolist() for ids in encoded] == _backend_ids(tokenizer, texts)
    assert len(bounded) < len(unbounded)


def test_texts_holding_added_token_text_encode_whole(caplog):
    tokenizer = _space_mark_tokenizer()
    texts = ["a <|turn>b", "plain text", "x\x01y", "</s>", "[ab] x", "[a b] x"]
    with caplog.at_level(logging.INFO, logger="halo.data.pipeline.barrier_pieces"):
        encoded = encode_barrier_pieces(tokenizer.backend_tokenizer, resolve_barrier_table(tokenizer), {}, texts)
    assert [ids.tolist() for ids in encoded] == _backend_ids(tokenizer, texts)
    assert "4 texts holding an added token's or the separator's text encode whole" in caplog.text


def _byte_level_tokenizer() -> PreTrainedTokenizerFast:
    tokenizer = Tokenizer(BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Split(Regex(r"\s+|\S+"), behavior="isolated"), pre_tokenizers.ByteLevel(use_regex=False)]
    )
    tokenizer.train_from_iterator(
        _DOCUMENTS, BpeTrainer(vocab_size=400, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    )
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer)


def _whitespace_added_token() -> PreTrainedTokenizerFast:
    tokenizer = _space_mark_tokenizer()
    tokenizer.add_special_tokens({"additional_special_tokens": ["\n\n"]})
    return tokenizer


def _model_change(**changes):
    return lambda state: state["model"].update(changes)


def _without_byte_token(state):
    del state["model"]["vocab"]["<0x7F>"]


def _with_vocab_token(token: str):
    return lambda state: state["model"]["vocab"].setdefault(token, len(state["model"]["vocab"]))


def _normalized_added_token() -> PreTrainedTokenizerFast:
    tokenizer = _space_mark_tokenizer()
    tokenizer.add_tokens([AddedToken("x y", normalized=True)])
    return tokenizer


def test_gate_accepts_the_space_mark_bpe():
    table = resolve_barrier_table(_space_mark_tokenizer())
    assert table is not None and table.separator == "\x01"
    assert not table.cuts.all() and table.cuts.any()


@pytest.mark.parametrize(
    "tokenizer",
    [
        pytest.param(_byte_level_tokenizer, id="byte-level"),
        pytest.param(lambda: _space_mark_tokenizer(_model_change(ignore_merges=True)), id="ignore-merges"),
        pytest.param(lambda: _space_mark_tokenizer(_model_change(dropout=0.1)), id="dropout"),
        pytest.param(lambda: _space_mark_tokenizer(_model_change(byte_fallback=False)), id="no-byte-fallback"),
        pytest.param(lambda: _space_mark_tokenizer(_without_byte_token), id="byte-token-missing"),
        pytest.param(lambda: _space_mark_tokenizer(_with_vocab_token("<0x41>a")), id="byte-token-joined"),
        pytest.param(lambda: _space_mark_tokenizer(_with_vocab_token("a\x01")), id="separator-joined"),
        pytest.param(
            lambda: _space_mark_tokenizer(
                normalizer=normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
            ),
            id="prepending-normalizer",
        ),
        pytest.param(_normalized_added_token, id="normalized-added-token"),
        pytest.param(_whitespace_added_token, id="whitespace-added-token"),
    ],
)
def test_gate_refuses_tokenizers_that_could_merge_across_a_cut(tokenizer):
    assert resolve_barrier_table(tokenizer()) is None


def test_gate_refuses_a_split_at_anything_but_spaces():
    tokenizer = _space_mark_tokenizer()
    tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.Split("\n", behavior="isolated")
    assert resolve_barrier_table(tokenizer) is None


@pytest.mark.parametrize(("truncate", "read_tokens"), [(True, None), (False, 24), (False, None)])
def test_processor_rows_equal_the_whole_text_encode(truncate, read_tokens, monkeypatch):
    tokenizer = _space_mark_tokenizer()
    process = build_text_batch_processor(tokenizer, max_length=24, truncate=truncate, read_tokens=read_tokens)
    batches = [{"text": [*_DOCUMENTS[:150], "", None]}, {"text": [*_DOCUMENTS[150:], *_EDGES]}]
    rows = [process(batch) for batch in batches]
    monkeypatch.setattr("halo.data.pipeline.text_rows.resolve_barrier_table", lambda tokenizer: None)
    whole = build_text_batch_processor(tokenizer, max_length=24, truncate=truncate, read_tokens=read_tokens)
    for batch, table in zip(batches, rows, strict=True):
        assert table.equals(whole(batch))


def test_processor_says_when_the_gate_refuses(caplog):
    with caplog.at_level(logging.INFO, logger="halo.data.pipeline.text_rows"):
        build_text_batch_processor(_space_mark_tokenizer(), max_length=24)
        assert "resolve_barrier_table refuses it" not in caplog.text
        build_text_batch_processor(_byte_level_tokenizer(), max_length=24)
    assert "resolve_barrier_table refuses it" in caplog.text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
