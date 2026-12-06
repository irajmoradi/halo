"""Encoding a document's leading lines only, as far as a consumer that keeps its first tokens reads."""

import json

from transformers import PreTrainedTokenizer

# The first piece's length in characters per token wanted: low, so a piece rarely carries tokens no one reads.
_FIRST_PIECE_CHARS_PER_TOKEN = 4
# A later piece's margin over the characters the document has spent per token so far.
_PIECE_MARGIN = 1.1
# Line ends and line openers the pre-tokenizer must split between, each pair checked once per tokenizer.
_LINE_ENDS = ("w", "w ", "w  ", "W.", "w\t", "w\r", "w\n", " ", "1", "\u4e2d", "!?")
_LINE_OPENERS = ("A", "a", "1", ".", "'", "<", "_", "\\", "\u00e9", "\u4e2d", "\u0301", "\U0001f642")


def _is_line_split_pre_tokenizer(state: dict) -> bool:
    """A regex split then byte mapping, or byte mapping with its own regex, neither adding a prefix space."""
    if state["type"] == "ByteLevel":
        return state["use_regex"] and not state["add_prefix_space"]
    if state["type"] != "Sequence" or len(state["pretokenizers"]) != 2:
        return False
    split, byte_level = state["pretokenizers"]
    return (
        split["type"] == "Split"
        and "Regex" in split["pattern"]
        and split["behavior"] == "Isolated"
        and not split["invert"]
        and byte_level["type"] == "ByteLevel"
        and not byte_level["use_regex"]
        and not byte_level["add_prefix_space"]
    )


def _splits_at_line_starts(pre_tokenizer) -> bool:
    """Whether every line end and opener pair splits at the line start, the pieces before it as the line end's own."""
    for end in _LINE_ENDS:
        head = end + "\n"
        alone = [piece for piece, _ in pre_tokenizer.pre_tokenize_str(head)]
        for opener in _LINE_OPENERS:
            joined = pre_tokenizer.pre_tokenize_str(head + opener + " x")
            before = [piece for piece, (_, stop) in joined if stop <= len(head)]
            if before != alone or not any(begin == len(head) for _, (begin, _) in joined):
                return False
    return True


def supports_line_prefix_encoding(tokenizer: PreTrainedTokenizer) -> bool:
    """Whether a line start that follows a newline and opens neither whitespace nor ``/`` always begins a new token:
    true of the GPT-style byte-level BPE splits (o200k, cl100k, Tekken), whose regexes end a match at a newline run
    and never open a word with one, and checked on the pre-tokenizer itself. A normalizer, BPE dropout, or an added
    token that strips leading whitespace or holds a newline could join the two sides, so any of them rules it out."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or backend.normalizer is not None or backend.pre_tokenizer is None:
        return False
    if getattr(backend.model, "dropout", None) is not None:
        return False
    if any(token.lstrip or "\n" in token.content for token in tokenizer.added_tokens_decoder.values()):
        return False
    pre_tokenizer = backend.pre_tokenizer
    return _is_line_split_pre_tokenizer(json.loads(pre_tokenizer.__getstate__())) and _splits_at_line_starts(
        pre_tokenizer
    )


def _line_start_at_or_after(text: str, position: int) -> int:
    """The first token-safe line start at or after ``position``, else ``len(text)``."""
    newline = text.find("\n", max(position, 1) - 1)
    while newline != -1 and newline + 1 < len(text):
        follower = text[newline + 1]
        if not follower.isspace() and follower != "/":
            return newline + 1
        newline = text.find("\n", newline + 1)
    return len(text)


def encode_line_prefixes(tokenizer: PreTrainedTokenizer, texts: list[str], needed_tokens: int) -> list[list[int]]:
    """Each text's ids as far as its first token-safe line start past ``needed_tokens`` tokens, or all of them: the
    first ``needed_tokens`` ids equal the whole text's. Pieces end at line starts, so their ids concatenate to the
    prefix's. Requires :func:`supports_line_prefix_encoding`."""
    ids: list[list[int]] = [[] for _ in texts]
    ends = [0] * len(texts)
    pending = list(range(len(texts)))
    first = True
    while pending:
        pieces = []
        for i in pending:
            text, start = texts[i], ends[i]
            missing = needed_tokens - len(ids[i])
            per_token = _FIRST_PIECE_CHARS_PER_TOKEN if first else _PIECE_MARGIN * start / len(ids[i])
            ends[i] = _line_start_at_or_after(text, start + int(missing * per_token) + 1)
            pieces.append(text[start : ends[i]])
        for i, piece_ids in zip(
            pending, tokenizer(pieces, add_special_tokens=False, truncation=False)["input_ids"], strict=True
        ):
            ids[i].extend(piece_ids)
        pending = [i for i in pending if len(ids[i]) < needed_tokens and ends[i] < len(texts[i])]
        first = False
    return ids
