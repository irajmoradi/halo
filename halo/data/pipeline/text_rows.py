"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
import itertools
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
from transformers import PreTrainedTokenizer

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
from halo.data.pipeline.line_prefix import encode_line_prefixes, supports_line_prefix_encoding
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.models.introspection.context_window import is_bounded_length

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


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    read_tokens: int | None = None,
) -> Callable[[dict[str, list]], pa.Table]:
    """Batched map for raw-text (pretraining) documents, one tokenizer call per batch: a trailing EOS per document so
    packing keeps boundaries, the typed rejection row for empty text. ``truncate=False`` when packing leaves the
    overflow to the strategy (``bfd_split`` keeps it, ``bfd`` drops it). Returns an Arrow table of int32 ids and an
    int8 mask, the types ``datasets`` stores these columns as; a returned table replaces the batch rather than
    merging into it, so a map over it removes every input column. ``read_tokens``, for a consumer that reads only each
    row's first tokens (``bfd`` packing), lets a longer document stop at a line start past them, where the tokenizer
    supports it: the ids read stay the same."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
    cap = (max_length - 1 if add_eos else max_length) if truncate else None
    if cap is not None and cap < 0:
        raise ValueError(f"max_length={max_length} leaves no room for a token; it must be at least 1.")
    needed = cap if cap is not None else read_tokens
    by_lines = needed is not None and supports_line_prefix_encoding(tokenizer)

    def process_batch(batch: dict[str, list]) -> pa.Table:
        texts = batch.get(text_field)
        if texts is None:
            texts = [None] * len(next(iter(batch.values())))
        kept = [i for i, text in enumerate(texts) if isinstance(text, str) and text]
        kept_texts = [texts[i] for i in kept]
        if not kept:
            encoded = []
        elif by_lines:
            encoded = encode_line_prefixes(tokenizer, kept_texts, needed)
        else:
            encoded = tokenizer(kept_texts, add_special_tokens=False, truncation=False)["input_ids"]
        encoded_counts = np.fromiter(map(len, encoded), dtype=np.int64, count=len(encoded))
        token_counts = encoded_counts if cap is None else np.minimum(encoded_counts, cap)
        rejection = build_rejection_row()
        is_kept = np.zeros(len(texts), dtype=bool)
        is_kept[kept] = True
        lengths = np.full(len(texts), len(rejection["input_ids"]), dtype=np.int64)
        lengths[is_kept] = token_counts + add_eos
        offsets = np.zeros(len(texts) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        if offsets[-1] > np.iinfo(np.int32).max:
            raise ValueError(
                f"A batch of {len(texts)} documents holds {offsets[-1]} tokens, past a list array's limit."
            )
        tokens = np.fromiter(itertools.chain.from_iterable(encoded), dtype=np.int32, count=int(encoded_counts.sum()))
        if cap is not None and len(tokens) > token_counts.sum():
            starts = np.repeat(np.cumsum(encoded_counts) - encoded_counts, encoded_counts)
            tokens = tokens[np.arange(len(tokens)) - starts < np.repeat(token_counts, encoded_counts)]
        ids = np.zeros(offsets[-1], dtype=np.int32)
        mask = np.ones(offsets[-1], dtype=np.int8)
        row_starts = offsets[:-1]
        token_slots = np.arange(len(tokens)) - np.repeat(np.cumsum(token_counts) - token_counts, token_counts)
        ids[np.repeat(row_starts[is_kept], token_counts) + token_slots] = tokens
        if add_eos:
            ids[offsets[1:][is_kept] - 1] = eos_id
        rejected_starts = row_starts[~is_kept]
        for slot, (token, flag) in enumerate(zip(rejection["input_ids"], rejection["attention_mask"], strict=True)):
            ids[rejected_starts + slot] = token
            mask[rejected_starts + slot] = flag
        list_offsets = pa.array(offsets.astype(np.int32))
        return pa.table(
            {
                "input_ids": pa.ListArray.from_arrays(list_offsets, pa.array(ids)),
                "attention_mask": pa.ListArray.from_arrays(list_offsets, pa.array(mask)),
            }
        )

    return process_batch
