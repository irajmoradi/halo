#!/usr/bin/env python
"""Rejection sentinels keep Arrow types stable across map workers: an all-None or all-``[]`` row infers ``null`` or
``list<null>``, which raises ``TypeError`` against real ``list<int64>`` shards. :func:`build_rejection_row` and
:func:`blank_conversation` carry real types; the VLM map pins its schema via ``features=``."""

import pyarrow as pa
import pytest
from datasets import Dataset, Features, Json, List

from halo.configs.grpo_online import OnlineGRPOScriptArguments
from halo.data.pipeline.coordinated_map import coordinated_filter_valid_rows, coordinated_map_and_filter
from halo.data.pipeline.rejected_rows import (
    blank_conversation,
    build_rejection_row,
    is_valid_example,
    valid_example_mask,
)
from halo.data.pipeline.text_rows import build_chat_row_processor, build_text_batch_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset, tokenize_vlm_dataset
from halo.data.turn_markers import resolve_eos_token_ids
from scripts.training.grpo.online import build_rlvr_row_fn
from tests.common.vlm_fakes import FakeVLMProcessorBase


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


class _WordTokenizer:
    """Deterministic whitespace tokenizer with the surface the LLM/text processors need."""

    name_or_path = "org/word-tokenizer"
    vocab_size = 32000
    bos_token = None
    bos_token_id = None
    eos_token_id = 7
    chat_template = "{{ messages }}"

    def __len__(self):
        return self.vocab_size

    def __call__(self, text, add_special_tokens=True, truncation=False, padding=False, max_length=None, **kwargs):
        if isinstance(text, list):  # a batch, as an HF tokenizer takes one
            rows = [self(item, add_special_tokens, truncation, padding, max_length) for item in text]
            return {key: [row[key] for row in rows] for key in ("input_ids", "attention_mask")}
        ids = [2 + (i % 97) for i, _ in enumerate(text.split())]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def apply_chat_template(self, conversation, tokenize=False, add_generation_prompt=False, **kwargs):
        def text(content):
            return content if isinstance(content, str) else " ".join(part["text"] for part in content)

        return " ".join(text(m["content"]) for m in conversation)

    def decode(self, ids, **kwargs):
        return " ".join("w" for _ in ids)


# The crash shape: worker 0's first writer batch is entirely rejected while real rows land in a later batch of the same
# worker (an all-rejected shard alone is null-promoted at concatenation).
_WRITER_BATCH = 1000  # datasets' default writer_batch_size
_HALF = _WRITER_BATCH + 100
_NUM_REJECTED = _WRITER_BATCH + 50  # worker 0: batch 1 all-rejected, batch 2 mixes rejected + real
_NUM_VALID = 2 * _HALF - _NUM_REJECTED


def _chat_dataset(num_over_length: int, num_valid: int, over_words: int, valid_words: int) -> Dataset:
    """First ``num_over_length`` rows render to ``over_words`` tokens, the rest to ``valid_words``."""
    rows = [{"messages": [{"role": "user", "content": " ".join(["w"] * over_words)}]} for _ in range(num_over_length)]
    rows += [{"messages": [{"role": "user", "content": " ".join(["w"] * valid_words)}]} for _ in range(num_valid)]
    return Dataset.from_list(rows)


def test_sentinel_is_one_element_typed_row():
    """Never None and never []; attention_mask is exactly [0], the drop marker."""
    sentinel = build_rejection_row(_WordTokenizer(), truncation=True, padding=False, max_length=8)
    assert set(sentinel) == {"input_ids", "attention_mask"}
    assert sentinel["attention_mask"] == [0]
    assert sentinel["input_ids"] == [2]  # first token of the tokenized sample text
    for values in sentinel.values():
        assert isinstance(values, list) and len(values) == 1
        assert all(isinstance(v, int) for v in values)


def test_sentinel_batch_infers_real_arrow_types():
    sentinel = build_rejection_row(_WordTokenizer())
    ds = Dataset.from_list([dict(sentinel) for _ in range(4)])
    for column in ("input_ids", "attention_mask"):
        arrow_type = ds.data.schema.field(column).type
        assert pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type), (
            f"{column} inferred as {arrow_type}, not a list type"
        )
        assert not pa.types.is_null(arrow_type.value_type), (
            f"{column} element type inferred as null — the sentinel is not type-stable"
        )


def test_is_valid_example_predicate():
    """Keeps real rows, padded included, and drops the typed all-zero-mask row and the None row."""
    assert is_valid_example({"input_ids": [1, 2], "attention_mask": [1, 1]})
    assert is_valid_example({"input_ids": [1, 2, 0], "attention_mask": [1, 1, 0]})  # padded real row
    assert not is_valid_example(build_rejection_row(_WordTokenizer()))
    assert not is_valid_example({"input_ids": None, "attention_mask": None})
    # Non-sequence filter fields (prompt-style maps) are judged by content alone.
    assert is_valid_example({"prompt": "hello", "answer": "42"}, filter_field="prompt")
    assert not is_valid_example({"prompt": None, "answer": None}, filter_field="prompt")


# Every shape the row predicate tells apart: real, padded, typed sentinel, empty and null ids, null and all-zero masks,
# a null inside a mask.
_MASK_ROWS = [
    {"input_ids": [1, 2], "attention_mask": [1, 1]},
    {"input_ids": [1, 2, 0], "attention_mask": [1, 1, 0]},
    {"input_ids": [0], "attention_mask": [0]},
    {"input_ids": [], "attention_mask": []},
    {"input_ids": None, "attention_mask": None},
    {"input_ids": [5], "attention_mask": None},
    {"input_ids": [5, 6], "attention_mask": [0, 0]},
    {"input_ids": [5, 6], "attention_mask": [None, 1]},
    {"input_ids": [5, 6], "attention_mask": [None, 0]},
    {"input_ids": [], "attention_mask": [1]},
    {"input_ids": [9] * 7, "attention_mask": [0] * 6 + [1]},
]


@pytest.mark.parametrize("list_type", [pa.list_, pa.large_list])
def test_valid_example_mask_matches_the_row_predicate_on_every_slice(list_type):
    """The Arrow predicate agrees with :func:`is_valid_example` on every batch a map can cut, a slice of a longer
    column included: the mask reads only the slice's own offsets."""
    rows = _MASK_ROWS * 3
    table = pa.table(
        {
            "input_ids": pa.array([row["input_ids"] for row in rows], list_type(pa.int32())),
            "attention_mask": pa.array([row["attention_mask"] for row in rows], list_type(pa.int8())),
        }
    )
    expected = [is_valid_example(row) for row in rows]
    for start in range(len(rows)):
        for length in (1, 4, len(rows) - start):
            assert valid_example_mask(table.slice(start, length)).tolist() == expected[start : start + length]
    assert valid_example_mask(table.drop_columns(["attention_mask"])).tolist() == [
        is_valid_example({"input_ids": row["input_ids"]}) for row in rows
    ]


@pytest.mark.parametrize("list_type", [pa.list_, pa.large_list])
def test_valid_example_mask_reads_a_batch_gathered_row_by_row(list_type):
    """A batch read through an indices mapping arrives as one chunk per row, in any order: the mask judges each row
    where it lies, without first concatenating the chunks."""
    rows = list(reversed(_MASK_ROWS * 2))
    table = pa.table(
        {
            "input_ids": pa.array([row["input_ids"] for row in rows], list_type(pa.int32())),
            "attention_mask": pa.array([row["attention_mask"] for row in rows], list_type(pa.int8())),
        }
    )
    gathered = pa.Table.from_batches([table.slice(index, 1).to_batches()[0] for index in range(len(rows))])

    assert gathered.column("attention_mask").num_chunks == len(rows)
    assert valid_example_mask(gathered).tolist() == [is_valid_example(row) for row in rows]


def test_filter_valid_rows_judges_a_split_through_its_indices_mapping():
    """A split read through an indices mapping keeps its valid rows in its own order and format."""
    rows = _MASK_ROWS * 3
    dataset = Dataset.from_dict(
        {
            "input_ids": [row["input_ids"] for row in rows],
            "attention_mask": [row["attention_mask"] for row in rows],
            "position": list(range(len(rows))),
        }
    )
    order = [(7 * index) % len(dataset) for index in range(len(dataset))]
    shuffled = dataset.select(order).with_format("numpy", columns=["position"], output_all_columns=True)

    filtered = coordinated_filter_valid_rows(shuffled)

    assert list(filtered["position"]) == [position for position in order if is_valid_example(rows[position])]
    assert filtered.format == shuffled.format


def test_filter_valid_rows_keeps_a_split_with_nothing_to_drop():
    dataset = Dataset.from_dict({"input_ids": [[1], [2, 3]], "attention_mask": [[1], [1, 1]]})
    assert coordinated_filter_valid_rows(dataset) is dataset


def test_filter_valid_rows_judges_other_columns_row_by_row():
    """A filter field that is not a list of integers keeps the row predicate's content rules."""
    dataset = Dataset.from_dict({"prompt": ["hello", "   ", None, "x"]})
    assert coordinated_filter_valid_rows(dataset, filter_field="prompt")["prompt"] == ["hello", "x"]


def test_filter_valid_rows_judges_json_typed_conversations_decoded():
    """A ``Json`` leaf stores its value as JSON text: a blank conversation's ``""`` content is content-bearing text
    until decoded, so such a field is judged on the values a row reads."""
    prompts = [[{"role": "user", "content": "hi"}], blank_conversation()]
    dataset = Dataset.from_dict({"prompt": prompts}, features=Features({"prompt": List(Json())}))

    assert coordinated_filter_valid_rows(dataset, filter_field="prompt")["prompt"] == prompts[:1]


def test_filter_valid_rows_passes_an_empty_split_without_columns():
    """A map over no rows returns a split without its output columns; it stays empty rather than raising."""
    empty = Dataset.from_dict({"text": []}).remove_columns("text")
    assert len(coordinated_filter_valid_rows(empty)) == 0


def test_is_valid_example_blank_string_and_conversation_sentinels():
    """String and conversation columns reject via type-stable blank sentinels, which the predicate must drop."""
    assert not is_valid_example({"prompt": ""}, filter_field="prompt")
    assert not is_valid_example({"prompt": "  \n\t"}, filter_field="prompt")
    assert not is_valid_example({"prompt": []}, filter_field="prompt")
    # Blank conversation (the environmental_grpo sentinel): every message content blank.
    assert not is_valid_example({"prompt": [{"role": "user", "content": ""}]}, filter_field="prompt")
    assert not is_valid_example(
        {"prompt": [{"role": "system", "content": " "}, {"role": "user", "content": ""}]}, filter_field="prompt"
    )
    # Image-only content is content-bearing: content-part dicts are not messages.
    assert is_valid_example({"prompt": [{"role": "user", "content": "hi"}]}, filter_field="prompt")
    assert is_valid_example(
        {"prompt": [{"role": "user", "content": [{"type": "image", "image": "img0"}]}]}, filter_field="prompt"
    )
    assert is_valid_example(
        {"prompt": [{"role": "system", "content": ""}, {"role": "user", "content": "hi"}]}, filter_field="prompt"
    )


def test_blank_conversation_keeps_the_content_shape_and_is_dropped():
    """A string beside the real rows' part lists cannot share one Arrow column, so blanked text parts stay parts. A
    non-text part cannot be blanked into something the filter drops, so it is refused."""
    parts = [{"role": "user", "content": [{"type": "text", "text": "q"}, {"type": "text", "text": "r"}]}]
    blank = blank_conversation(parts)
    assert blank == [{"role": "user", "content": [{"type": "text", "text": ""}, {"type": "text", "text": ""}]}]
    assert not is_valid_example({"prompt": blank}, filter_field="prompt")
    assert is_valid_example({"prompt": parts}, filter_field="prompt")
    assert blank_conversation([{"role": "user", "content": "q", "name": "asker"}]) == [
        {"role": "user", "content": "", "name": "asker"}
    ]
    assert blank_conversation() == [{"role": "user", "content": ""}]
    # A turn without content stays so: "" does not fit a content column typed as a list of parts.
    assert blank_conversation([{"role": "assistant", "content": None}]) == [{"role": "assistant", "content": None}]
    with pytest.raises(ValueError, match="Only text content can be blanked"):
        blank_conversation([{"role": "user", "content": [{"type": "image", "image": "img0"}]}])


def test_blank_conversation_empties_every_part_a_template_writes_as_text():
    """A ``thinking`` part and a part with no type are text to a template, so a row holding one is dropped through its
    blank copy like any other. A ``thinking`` part's chunks are blanked in place."""
    think = {"type": "thinking", "text": None, "thinking": "Two and two."}
    answer = {"type": "text", "text": "4", "thinking": None}
    chunks = {"type": "thinking", "thinking": [{"type": "text", "text": "Two and two."}]}
    parts = [{"role": "assistant", "content": [think, answer, {"text": "bare"}, chunks]}]

    blank = blank_conversation(parts)

    assert blank == [
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "text": None, "thinking": ""},
                {"type": "text", "text": "", "thinking": None},
                {"text": ""},
                {"type": "thinking", "thinking": [{"type": "text", "text": ""}]},
            ],
        }
    ]
    assert not is_valid_example({"prompt": blank}, filter_field="prompt")
    for part in (think, answer, {"text": "bare"}, chunks):
        assert is_valid_example({"prompt": [{"role": "assistant", "content": [part]}]}, filter_field="prompt"), part


@pytest.mark.parametrize("part", [{"type": "text"}, {"type": "thinking"}], ids=["text", "thinking"])
def test_a_typed_part_with_no_text_field_is_blank_as_it_stands(part):
    """A ``Json`` column keeps a missing key missing, so such a part reaches the blank copy without its field."""
    turn = [{"role": "user", "content": [part]}]

    assert blank_conversation(turn) == turn
    assert not is_valid_example({"prompt": turn}, filter_field="prompt")


@pytest.mark.parametrize(
    ("part", "named"),
    [
        # Arrow gives every part of a column the union of the keys, so an image part holds a null ``text``.
        ({"type": "image", "image": "img0", "text": None, "thinking": None}, "image"),
        ({"type": "thinking", "thinking": [{"type": "image", "image": "img0"}]}, "thinking"),
        ({"type": "text", "text": 4}, "text"),
        ({"name": "lookup"}, None),
        ("bare string", "str"),
    ],
    ids=["padded-image", "image-in-thinking", "number-as-text", "no-text-field", "no-dict"],
)
def test_a_part_that_is_not_text_counts_as_content_and_is_not_blanked(part, named):
    """The refusal names the refused part of the content alone, by its own type."""
    turn = [{"role": "user", "content": [{"type": "text", "text": ""}, part]}]

    assert is_valid_example({"prompt": turn}, filter_field="prompt")
    refusal = rf"Only text content can be blanked, and parts of type \[{named!r}\] hold.*max_prompt_length"
    with pytest.raises(ValueError, match=refusal):
        blank_conversation(turn)


def test_map_and_filter_survives_all_rejected_writer_batch():
    """The first worker's first writer batch is entirely over-length; an all-None sentinel raises when the worker
    later writes real rows."""
    tokenizer = _WordTokenizer()
    processor = build_chat_row_processor(
        tokenizer, max_length=8, conversation_field="messages", eos_token_ids=resolve_eos_token_ids(tokenizer)
    )
    dataset = _chat_dataset(num_over_length=_NUM_REJECTED, num_valid=_NUM_VALID, over_words=32, valid_words=4)

    result = coordinated_map_and_filter(
        dataset,
        processor,
        remove_columns=["messages"],
        desc="regression tokenize",
        num_proc=2,
    )

    assert len(result) == _NUM_VALID
    for row in result.select(range(0, len(result), 100)):
        assert len(row["input_ids"]) == 4
        assert any(row["attention_mask"])


def test_tokenize_dataset_text_mode_survives_all_rejected_writer_batch():
    """The same writer-batch shape through the preprocessing text path, where build_text_batch_processor rejects empty
    documents."""
    dataset = Dataset.from_dict({"text": [""] * _NUM_REJECTED + ["a few real words here"] * _NUM_VALID})
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=2)

    tokenized = tokenize_dataset(dataset, _WordTokenizer(), config)

    assert len(tokenized) == _NUM_VALID
    for row in tokenized.select(range(0, len(tokenized), 100)):
        assert row["input_ids"] and all(row["attention_mask"])


@pytest.mark.parametrize(("truncate", "append_eos"), [(False, True), (True, True), (True, False)])
def test_text_batch_processor_rows_do_not_depend_on_the_batch(truncate, append_eos):
    """Each document's row is the same whatever batch it is tokenized in: rejection rows stay at their own index, the
    cap keeps the EOS slot, and an over-length document is cut only when truncating."""
    texts = ["one two three", "", None, " ".join(["w"] * 20), "solo", "   ", "a b"]
    process = build_text_batch_processor(_WordTokenizer(), max_length=8, append_eos=append_eos, truncate=truncate)

    whole = process({"text": texts, "id": list(range(len(texts)))}).to_pydict()
    alone = [process({"text": [text]}).to_pydict() for text in texts]

    assert whole == {key: [row[key][0] for row in alone] for key in ("input_ids", "attention_mask")}
    eos = [_WordTokenizer.eos_token_id] if append_eos else []
    assert whole["input_ids"][0] == [2, 3, 4, *eos]
    assert whole["input_ids"][1] == whole["input_ids"][2] == [0]
    assert whole["attention_mask"][1] == whole["attention_mask"][2] == [0]
    assert len(whole["input_ids"][3]) == (8 if truncate else 20 + len(eos))
    if append_eos:
        assert whole["input_ids"][3][-1] == eos[0]
    assert whole["attention_mask"][5] == [1] * len(whole["input_ids"][5])  # whitespace is text, as per row


def test_text_batch_processor_without_the_text_column_rejects_every_row():
    """A wrong ``text_field`` yields rejection rows, which tokenize_dataset then refuses loudly."""
    process = build_text_batch_processor(_WordTokenizer(), max_length=8, text_field="body")
    assert process({"text": ["a b", "c"]}).to_pydict() == {"input_ids": [[0], [0]], "attention_mask": [[0], [0]]}


def _reference_text_rows(tokenizer, texts, max_length, append_eos, truncate):
    """The rows one document at a time, in plain Python: what the batch processor must write."""
    eos = [tokenizer.eos_token_id] if append_eos and tokenizer.eos_token_id is not None else []
    cap = (max_length - len(eos)) if truncate else None
    rows = {"input_ids": [], "attention_mask": []}
    for text in texts:
        if not (isinstance(text, str) and text):
            ids, mask = [0], [0]
        else:
            ids = tokenizer([text], add_special_tokens=False, truncation=False)["input_ids"][0]
            ids = [*(ids[:cap] if cap is not None else ids), *eos]
            mask = [1] * len(ids)
        rows["input_ids"].append(ids)
        rows["attention_mask"].append(mask)
    return rows


@pytest.mark.parametrize("max_length", [1, 2, 5, 64])
@pytest.mark.parametrize(("truncate", "append_eos"), [(False, True), (True, True), (True, False), (False, False)])
def test_text_batch_processor_matches_the_rows_one_document_at_a_time(max_length, truncate, append_eos):
    texts = ["", "a", "one two three four five six", None, "   ", " ".join(f"w{i}" for i in range(40)), "x y"] * 3
    process = build_text_batch_processor(
        _WordTokenizer(), max_length=max_length, append_eos=append_eos, truncate=truncate
    )
    expected = _reference_text_rows(_WordTokenizer(), texts, max_length, append_eos, truncate)
    assert process({"text": texts}).to_pydict() == expected


def test_text_batch_processor_refuses_a_max_length_with_no_room():
    with pytest.raises(ValueError, match="at least 1"):
        build_text_batch_processor(_WordTokenizer(), max_length=0)


def test_text_batch_processor_writes_the_types_datasets_stores_for_token_lists():
    """The table carries the int32 ids and int8 mask datasets narrows these columns to from Python lists, so a map
    stores what it stored before; an all-rejected batch has the same schema."""
    process = build_text_batch_processor(_WordTokenizer(), max_length=8)
    expected = Dataset.from_dict({"input_ids": [[1, 2]], "attention_mask": [[1, 1]]}).data.schema
    assert process({"text": ["a b", ""]}).schema == expected
    assert process({"text": ["", None]}).schema == expected


def test_tokenize_dataset_all_rejected_still_fails_loud():
    """A split whose every row is rejected raises and does not train on nothing."""
    dataset = Dataset.from_dict({"text": ["", "", ""]})
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=1)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(dataset, _WordTokenizer(), config)


def test_map_and_filter_survives_all_rejected_string_writer_batch():
    """A string prompt column: None rows infer a null column and crash the cast, and the filter must drop the blank
    rows."""

    def process_prompt_row(row):
        if len(row["text"].split()) > 8:
            return {"prompt": "", "answer": ""}  # the scripts' rejection sentinel
        return {"prompt": row["text"], "answer": "42"}

    dataset = Dataset.from_dict({"text": [" ".join(["w"] * 32)] * _NUM_REJECTED + ["short prompt"] * _NUM_VALID})

    result = coordinated_map_and_filter(
        dataset,
        process_prompt_row,
        filter_field="prompt",
        remove_columns=["text"],
        desc="regression string sentinel",
        num_proc=2,
    )

    assert len(result) == _NUM_VALID
    assert pa.types.is_string(result.data.schema.field("prompt").type)
    for row in result.select(range(0, len(result), 100)):
        assert row["prompt"] == "short prompt"


def test_map_and_filter_survives_all_rejected_conversation_writer_batch():
    """A message-list column: the sentinel keeps every key of the rejected messages, so later real batches cast
    cleanly."""

    def process_conversation_row(row):
        messages = [{"role": "user", "content": row["text"], "name": "asker"}]
        if len(row["text"].split()) > 8:
            return {"prompt": blank_conversation(messages), "answer": row["answer"]}
        return {"prompt": messages, "answer": row["answer"]}

    dataset = Dataset.from_dict(
        {
            "text": [" ".join(["w"] * 32)] * _NUM_REJECTED + ["short prompt"] * _NUM_VALID,
            "answer": ["a"] * (2 * _HALF),
        }
    )

    result = coordinated_map_and_filter(
        dataset,
        process_conversation_row,
        filter_field="prompt",
        remove_columns=["text"],
        desc="regression conversation sentinel",
        num_proc=2,
    )

    assert len(result) == _NUM_VALID
    prompt_type = result.data.schema.field("prompt").type
    assert pa.types.is_list(prompt_type) or pa.types.is_large_list(prompt_type)
    assert pa.types.is_struct(prompt_type.value_type), (
        f"prompt element type inferred as {prompt_type.value_type} — the sentinel is not type-stable"
    )
    for row in result.select(range(0, len(result), 100)):
        assert row["prompt"] == [{"role": "user", "content": "short prompt", "name": "asker"}]
        assert row["answer"] == "a"


def _text_content(text: str) -> str:
    return text


def _parts_content(text: str) -> list[dict[str, str]]:
    return [{"type": "text", "text": text}]


@pytest.mark.parametrize("content", [_text_content, _parts_content], ids=["string-content", "text-parts-content"])
def test_rlvr_rows_survive_an_all_rejected_writer_batch(content):
    """An over-budget row's empty conversation infers ``list<null>`` and the real structs after it fail the cast.
    The blanked conversation keeps the struct, text parts staying parts, and the blank prompt drops the row."""
    args = OnlineGRPOScriptArguments(dataset="org/rlvr", prompt_field="messages", max_prompt_length=8)
    long_turn = [{"role": "user", "content": content(" ".join(["w"] * 32))}]
    short_turn = [{"role": "user", "content": content("short prompt")}]
    dataset = Dataset.from_dict(
        {
            "messages": [long_turn] * _NUM_REJECTED + [short_turn] * _NUM_VALID,
            "answer": [str(i) for i in range(2 * _HALF)],
        }
    )

    result = coordinated_map_and_filter(
        dataset,
        build_rlvr_row_fn(args, _WordTokenizer()),
        filter_field="prompt",
        remove_columns=["messages"],
        desc="regression rlvr sentinel",
        num_proc=2,
    )

    assert len(result) == _NUM_VALID
    conversation_type = result.data.schema.field("conversation").type
    assert pa.types.is_struct(conversation_type.value_type), (
        f"conversation element type inferred as {conversation_type.value_type} — the sentinel is not type-stable"
    )
    for offset in range(0, len(result), 100):
        row = result[offset]
        assert row["prompt"] == "short prompt"
        assert row["conversation"] == short_turn
        assert row["answer"] == str(_NUM_REJECTED + offset)


def test_tokenize_vlm_dataset_survives_all_rejected_writer_batch():
    """Without the pinned output features the writer infers null columns and crashes casting the later real batch,
    like the text path."""
    empty_row = {"conversation": []}
    good_row = {
        "conversation": [
            {"role": "user", "content": "hi there"},
            {"role": "assistant", "content": "ok"},
        ]
    }
    dataset = Dataset.from_list([empty_row] * _NUM_REJECTED + [good_row] * _NUM_VALID)
    config = PreprocessingConfig(
        model_name_or_path="fake/vlm",
        max_length=64,
        conversation_field="conversation",
        is_vlm=True,
        num_proc=2,
    )

    tokenized = tokenize_vlm_dataset(
        dataset, FakeVLMProcessorBase(), config, split_name="train", eos_token_ids=frozenset()
    )

    assert len(tokenized) == _NUM_VALID
    for row in tokenized.select(range(0, len(tokenized), 100)):
        assert len(row["input_ids"]) > 0
        assert row["pixel_values"] is None  # text-only rows keep nullable vision columns
    # The pinned schema decides the Arrow types; batch inference would call pixel_values null here.
    assert not pa.types.is_null(tokenized.data.schema.field("pixel_values").type)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
