#!/usr/bin/env python
"""The raw-text batch processor writes each document's ids as the tokenizer's own call on that one document returns
them, whatever the tokenizer's class overrides on the way to its backend, and a raw-text map stores them in the types
a map of one row at a time stores."""

import pytest
from datasets import Dataset, Features, List, Value
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import text_rows
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset

_VOCAB = {"[UNK]": 0, "</s>": 1, "hello": 2, "world": 3, "HELLO": 4, "WORLD": 5, "tab": 6}
_TEXTS = ["hello world", "world\thello tab", "HELLO world", "tab\ttab", "hello", "odd hello</s>world"]


def _word_level(cls: type[PreTrainedTokenizerFast] = PreTrainedTokenizerFast) -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.WordLevel(_VOCAB, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return cls(tokenizer_object=backend, eos_token="</s>", unk_token="[UNK]")


class _StrCall(PreTrainedTokenizerFast):
    """A remote-code style override that takes one ``str`` only."""

    def __call__(self, text=None, **kwargs):
        return super().__call__(text.replace("\t", " tab "), **kwargs)


class _StrEncodePlus(PreTrainedTokenizerFast):
    """Changes a ``str`` input only, as CodeLlama's fill-token split does."""

    def _encode_plus(self, text, *args, **kwargs):
        if isinstance(text, str):
            text = text.upper()
        return super()._encode_plus(text, *args, **kwargs)


class _DropsUnknown(PreTrainedTokenizerFast):
    """Drops id 0 from what the backend returned."""

    def _convert_encoding(self, encoding, **kwargs):
        converted, encodings = super()._convert_encoding(encoding, **kwargs)
        converted["input_ids"] = [[i for i in ids if i != 0] for ids in converted["input_ids"]]
        return converted, encodings


class _SplitsSpecialTokens(PreTrainedTokenizerFast):
    """Splits special tokens in each call, through the input-mode hook."""

    def _switch_to_input_mode(self):
        self.split_special_tokens = True


@pytest.mark.parametrize("cls", [_StrCall, _StrEncodePlus, _DropsUnknown, _SplitsSpecialTokens])
def test_rows_are_the_tokenizer_call_on_each_document(cls):
    tokenizer = _word_level(cls)
    rows = build_text_batch_processor(tokenizer, max_length=64, truncate=False)({"text": _TEXTS})
    expected = [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] + [1] for text in _TEXTS]
    assert rows["input_ids"].to_pylist() == expected
    assert expected != [_word_level()(text)["input_ids"] + [1] for text in _TEXTS]  # the override changes the ids


def test_a_source_column_named_like_an_output_column_keeps_its_type(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    int64_lists = List(Value("int64"))
    dataset = Dataset.from_dict(
        {"text": _TEXTS, "input_ids": [[1, 2]] * len(_TEXTS), "attention_mask": [[1, 1]] * len(_TEXTS)},
        features=Features({"text": Value("string"), "input_ids": int64_lists, "attention_mask": int64_lists}),
    )
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=64, num_proc=1)
    tokenizer = _word_level()
    tokenized = tokenize_dataset(dataset, tokenizer, config)
    assert tokenized.features == Features({"input_ids": int64_lists, "attention_mask": int64_lists})
    assert tokenized["input_ids"] == [tokenizer(text)["input_ids"] + [1] for text in _TEXTS]


@pytest.mark.parametrize("pack_sequences", [False, True])
def test_one_cache_serves_no_rows_of_the_other_eos_setting(tmp_path, monkeypatch, pack_sequences):
    """With the EOS one more max_length token, both settings keep as many text tokens: only the EOS tells them apart."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = _word_level()
    rows = {}
    for append_eos, max_length in ((True, 3), (False, 2)):
        config = PreprocessingConfig(
            model_name_or_path="fake/model",
            mode="text",
            max_length=max_length,
            append_eos=append_eos,
            pack_sequences=pack_sequences,
            num_proc=1,
        )
        rows[append_eos] = tokenize_dataset(Dataset.from_dict({"text": _TEXTS}), tokenizer, config)["input_ids"]
    full = [tokenizer(text)["input_ids"] for text in _TEXTS]
    assert rows[False] == (full if pack_sequences else [ids[:2] for ids in full])
    assert rows[True] == [ids + [1] for ids in rows[False]]


def test_a_numpy_formatted_input_tokenizes_as_a_python_one(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    dataset = Dataset.from_dict({"text": [*_TEXTS, ""]})
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=64, num_proc=1)
    numpy_rows = tokenize_dataset(dataset.with_format("numpy"), _word_level(), config)
    assert numpy_rows.with_format(None)[:] == tokenize_dataset(dataset, _word_level(), config)[:]


def test_ids_past_int32_come_back_as_python_lists():
    """Python ints, which datasets stores as int64 where a batch holds an id past int32, as it did for a row map."""
    tokenizer = _word_level()
    # Swapped in after construction, which copies the backend through a serialization as long as the largest id.
    tokenizer.backend_tokenizer.model = models.WordLevel({**_VOCAB, "world": 2**31}, unk_token="[UNK]")
    rows = build_text_batch_processor(tokenizer, max_length=64)({"text": _TEXTS[:3]})
    assert rows == {
        "input_ids": [[2, 2**31, 1], [2**31, 2, 6, 1], [4, 2**31, 1]],
        "attention_mask": [[1] * 3, [1] * 4, [1] * 3],
    }


class _RecordingBackend:
    """A fast tokenizer's backend that records the text lengths of each ``encode_batch`` call."""

    def __init__(self, backend: Tokenizer):
        self.backend, self.calls = backend, []

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def encode_batch(self, texts, **kwargs):
        self.calls.append([len(text) for text in texts])
        return self.backend.encode_batch(texts, **kwargs)


def test_a_batch_encodes_in_runs_of_bounded_characters_a_long_document_alone(monkeypatch):
    """A run's Encodings are all held until their ids are read, so a batch of long documents encodes run by run."""
    monkeypatch.setattr(text_rows, "_RUN_CHARS", 40)
    monkeypatch.setattr(text_rows, "_ALONE_CHARS", 20)
    tokenizer = _word_level()
    texts = ["hello world"] * 4 + ["hello hello hello hello h"] + ["world"] * 3
    expected = [tokenizer(text)["input_ids"] + [1] for text in texts]
    recorder = tokenizer._tokenizer = _RecordingBackend(tokenizer._tokenizer)
    rows = build_text_batch_processor(tokenizer, max_length=64, truncate=False)({"text": texts})
    assert recorder.calls == [[11, 11, 11], [11], [25], [5, 5, 5]]
    assert rows["input_ids"].to_pylist() == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
