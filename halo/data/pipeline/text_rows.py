"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
import logging
from array import array
from collections.abc import Callable, Sized
from typing import Any

import numpy as np
import pyarrow as pa
from tokenizers import Encoding, Tokenizer
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.barrier_pieces import encode_barrier_pieces, resolve_barrier_table
from halo.data.pipeline.line_prefix import encode_line_prefixes, supports_line_prefix_encoding
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.models.introspection.context_window import is_bounded_length

logger = logging.getLogger(__name__)

# What a fast tokenizer's call runs around its backend's ``encode_batch``: an override of any of them may change ids.
_FAST_CALL_PATH = (
    *("__call__", "_get_padding_truncation_strategies", "_switch_to_input_mode", "_encode_plus"),
    *("set_truncation_and_padding", "_convert_encoding"),
)
# Characters per ``encode_batch`` call, bounding its Encodings (tens of bytes a token); a typical batch fits in one.
_RUN_CHARS = 1 << 23
# A text longer than this encodes alone, faster than among others.
_ALONE_CHARS = 1 << 20

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def _encode_in_runs(backend: Tokenizer, texts: list[str]) -> list[Encoding | array]:
    """Each text's Encoding from ``encode_batch`` over runs of texts of at most :data:`_RUN_CHARS` characters, a text
    past :data:`_ALONE_CHARS` alone; a run another follows keeps only its ids, as u32 arrays, before that one encodes."""
    encoded: list[Encoding | array] = []
    run, chars = [], 0
    for text in texts:
        if run and (max(len(run[0]), len(text)) > _ALONE_CHARS or chars + len(text) > _RUN_CHARS):
            encodings = backend.encode_batch(run, add_special_tokens=False)
            encoded.extend(array("I", encoding.ids) for encoding in encodings)
            run, chars = [], 0
        run.append(text)
        chars += len(text)
    return encoded + backend.encode_batch(run, add_special_tokens=False)


def _uses_stock_fast_call(tokenizer: PreTrainedTokenizer) -> bool:
    """Whether the tokenizer's own class, not one a proxy reports, overrides none of :data:`_FAST_CALL_PATH`."""
    cls = type(tokenizer)
    return all(getattr(cls, name, None) is getattr(PreTrainedTokenizerFast, name, None) for name in _FAST_CALL_PATH)


def _batch_encoder(tokenizer: PreTrainedTokenizer) -> Callable[[list[str]], list[Sized]]:
    """Encodes texts to Encodings, arrays or lists of ids, no special tokens or truncation, for a stock fast tokenizer
    and backend by :func:`encode_barrier_pieces` where :func:`resolve_barrier_table` allows, its memo living as long
    as the encoder, else :func:`_encode_in_runs`; any other tokenizer one call per text, as an override may take only
    a ``str``."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if (
        _uses_stock_fast_call(tokenizer)
        and (backend.truncation, backend.padding) == (None, None)
        and backend.encode_special_tokens == tokenizer.split_special_tokens
    ):
        table = resolve_barrier_table(tokenizer)
        if table is not None:
            return functools.partial(
                encode_barrier_pieces, backend, table, {}, functools.partial(_encode_in_runs, backend)
            )
        logger.info("The tokenizer encodes whole texts: resolve_barrier_table refuses it.")
        return functools.partial(_encode_in_runs, backend)
    return lambda texts: [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    read_tokens: int | None = None,
) -> Callable[[dict[str, list]], pa.Table | dict[str, list]]:
    """Batched map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the
    typed rejection row for empty text. ``truncate=False`` leaves the overflow to the packing strategy; ``read_tokens``,
    for a consumer that reads only each row's first tokens, lets a longer document stop at a line start past them.
    Returns an Arrow table of int32 ids and int8 masks that replaces the batch, or Python lists ``datasets`` types as a
    row map's for a batch holding an id past int32 or a source column named like an output one, which types it."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
    cap = (max_length - 1 if add_eos else max_length) if truncate else None
    needed = cap if cap is not None else read_tokens
    # A negative cap cuts from the end, as a list slice does, so it needs every token.
    reads_prefix = needed is not None and needed >= 0
    by_lines = reads_prefix and _uses_stock_fast_call(tokenizer) and supports_line_prefix_encoding(tokenizer)
    if reads_prefix and not by_lines:
        logger.info("The tokenizer encodes whole documents: an override or supports_line_prefix_encoding refuses it.")
    eos = [eos_id] if add_eos else []
    encode = _batch_encoder(tokenizer)

    def build_table(
        row_count: int, pieces_by_row: dict[int, list], id_code: str, cap: int | None, eos: list[int]
    ) -> pa.Table:
        """Rows of ``id_code`` ids and int8 masks; ``cap`` and ``eos`` are arguments so the cache key sees them."""
        rejection = build_rejection_row()
        # Each row's ids go straight into one buffer: the batch never holds a Python int per token at once.
        values, offsets = array(id_code), array("i", [0])
        for i in range(row_count):
            start = len(values)
            for piece in pieces_by_row.get(i, ()):
                if isinstance(piece, np.ndarray):
                    values.frombytes(piece.astype(id_code).tobytes())
                else:
                    values.fromlist(piece.ids if isinstance(piece, Encoding) else list(piece))
            if cap is not None:
                del values[start + cap if cap >= 0 else max(start, len(values) + cap) :]
            values.fromlist(eos if i in pieces_by_row else rejection["input_ids"])
            offsets.append(len(values))
        ids = pa.ListArray.from_arrays(np.frombuffer(offsets, np.int32), np.frombuffer(values, id_code))
        mask = np.ones(len(values), dtype=np.int8)
        rejected = np.setdiff1d(np.arange(row_count), list(pieces_by_row))
        mask[ids.offsets.to_numpy()[rejected]] = rejection["attention_mask"][0]
        return pa.table({"input_ids": ids, "attention_mask": pa.ListArray.from_arrays(ids.offsets, pa.array(mask))})

    def process_batch(batch: dict[str, list]) -> pa.Table | dict[str, list]:
        texts = batch.get(text_field)
        texts = [None] * len(next(iter(batch.values()))) if texts is None else list(texts)
        kept = [i for i, text in enumerate(texts) if isinstance(text, str) and text]
        documents = [texts[i] for i in kept]
        pieces = encode_line_prefixes(encode, documents, needed) if by_lines else [[ids] for ids in encode(documents)]
        pieces_by_row = dict(zip(kept, pieces, strict=True))
        try:
            table = build_table(len(texts), pieces_by_row, "i", cap, eos)
        except OverflowError:  # An id past int32: int64 ids, as Python lists ``datasets`` types per batch.
            return build_table(len(texts), pieces_by_row, "q", cap, eos).to_pydict()
        return table.to_pydict() if not {"input_ids", "attention_mask"}.isdisjoint(batch) else table

    return process_batch
