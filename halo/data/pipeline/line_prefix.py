"""Encoding a document's leading lines only, as far as a consumer that keeps its first tokens reads."""

import json
import re
from collections.abc import Callable, Sized

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import PreTokenizer
from transformers import PreTrainedTokenizer

# The first piece's length in characters per token wanted: low, so a piece rarely carries tokens no one reads.
_FIRST_PIECE_CHARS_PER_TOKEN = 4
# A later piece's margin over the characters the document has spent per token so far.
_PIECE_MARGIN = 1.1
# Line ends and line openers the pre-tokenizer must split between, each pair checked once per tokenizer.
_LINE_ENDS = (
    *("w", "w ", "w  ", "W.", "w-", "w)", 'w"', "w'", "w\t", "w\r", "w\n"),
    *(" ", " \t", "1", "1.", "\u4e2d", "!?"),
)
# Every ASCII punctuation mark but ``/``, which a cut never precedes, and a member of each letter, mark and number class.
_LINE_OPENERS = (
    *"!\"#$%&'()*+,-.:;<=>?@[\\]^_`{|}~",
    *("A", "a", "\u01c5", "\u02b0", "\u4e2d", "\u00e9", "\u0301", "1", "\u00b2", "\u216b", "\U0001f642"),
)
# Regex syntax that reads text before where a match starts (lookbehind, \A, \G, \K): a piece cut at a line start has
# none, where the whole text has the line end.
_READS_BEHIND = re.compile(r"\(\?<[=!]|\\[AGK]")


def _is_line_split_pre_tokenizer(state: dict) -> bool:
    """A regex split then byte mapping, or byte mapping with its own regex, neither adding a prefix space, the regex
    reading nothing before a match."""
    if state["type"] == "ByteLevel":
        return state["use_regex"] and not state["add_prefix_space"]
    if state["type"] != "Sequence" or len(state["pretokenizers"]) != 2:
        return False
    split, byte_level = state["pretokenizers"]
    return (
        split["type"] == "Split"
        and "Regex" in split["pattern"]
        and not _READS_BEHIND.search(split["pattern"]["Regex"])
        and split["behavior"] == "Isolated"
        and not split["invert"]
        and byte_level["type"] == "ByteLevel"
        and not byte_level["use_regex"]
        and not byte_level["add_prefix_space"]
    )


def _is_split_at_every_line_start(pre_tokenizer: PreTokenizer) -> bool:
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


def _is_newline_free_replace(state: dict) -> bool:
    """Replace steps, sequences of them included, each rewriting a non-empty literal to a non-empty one, neither
    holding a newline: none joins a line end to the next line or moves a newline onto it."""
    if state["type"] == "Sequence":
        return all(map(_is_newline_free_replace, state["normalizers"]))
    if state["type"] != "Replace":
        return False
    return all(literal and "\n" not in literal for literal in (state["pattern"].get("String"), state["content"]))


def _is_newline_free_split(state: dict) -> bool:
    """Split steps, sequences of them included, each at a non-empty literal holding no newline."""
    if state["type"] == "Sequence":
        return all(map(_is_newline_free_split, state["pretokenizers"]))
    literal = state["pattern"].get("String") if state["type"] == "Split" else None
    return bool(literal) and "\n" not in literal


def _is_bpe_merging_nothing_onto_a_newline(backend: Tokenizer) -> bool:
    """A BPE model that merges every word, whose vocabulary holds the newline and no token with a newline followed by
    anything but a newline: every merge forms a vocabulary token, so none joins a line end to the next line's first
    character. ``ignore_merges`` would emit a cut piece that is itself a token whole, where the document merges."""
    model = backend.model
    if not isinstance(model, BPE) or model.continuing_subword_prefix or model.end_of_word_suffix:
        return False
    vocab = backend.get_vocab()
    return not model.ignore_merges and "\n" in vocab and not any("\n" in token.rstrip("\n") for token in vocab)


def supports_line_prefix_encoding(tokenizer: PreTrainedTokenizer) -> bool:
    """Whether a line start that follows a newline and opens neither whitespace nor ``/`` always begins a new token.
    True of the GPT-style byte-level BPE splits (o200k, cl100k, Tekken), whose regexes end a match at a newline run
    and never open a word with one; the pre-tokenizer must split every line end and opener of a fixed grid there.
    True too of a SentencePiece-style BPE (Gemma) that rewrites and splits only at newline-free literals and merges
    nothing onto a newline, so the line either side of the start encodes apart. Any other normalizer, BPE dropout, or
    an added token that strips leading whitespace or holds a newline could join the two sides, so each rules it out."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or getattr(backend.model, "dropout", None) is not None:
        return False
    if any(token.lstrip or "\n" in token.content for token in tokenizer.added_tokens_decoder.values()):
        return False
    parts = (backend.normalizer, backend.pre_tokenizer)
    try:
        normalizer, pre_tokenizer = (None if part is None else json.loads(part.__getstate__()) for part in parts)
    except Exception:  # A custom Python normalizer or pre-tokenizer has no serialized form.
        return False
    if normalizer is None and pre_tokenizer is not None and _is_line_split_pre_tokenizer(pre_tokenizer):
        return _is_split_at_every_line_start(backend.pre_tokenizer)
    return (
        (normalizer is None or _is_newline_free_replace(normalizer))
        and (pre_tokenizer is None or _is_newline_free_split(pre_tokenizer))
        and _is_bpe_merging_nothing_onto_a_newline(backend)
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


def encode_line_prefixes(
    encode: Callable[[list[str]], list[Sized]], texts: list[str], needed_tokens: int
) -> list[list]:
    """Each text's pieces as ``encode`` returns them, one sized by its token count per text of a batch, as far as the
    text's first token-safe line start past ``needed_tokens`` tokens, or all of it. Pieces end at line starts, so their
    ids concatenate to the prefix's, whose first ``needed_tokens`` equal the whole text's. Requires
    :func:`supports_line_prefix_encoding`."""
    pieces: list[list] = [[] for _ in texts]
    counts = [0] * len(texts)
    ends = [0] * len(texts)
    pending = list(range(len(texts)))
    while pending:
        batch = []
        for i in pending:
            text, start = texts[i], ends[i]
            missing = needed_tokens - counts[i]
            per_token = _PIECE_MARGIN * start / counts[i] if start else _FIRST_PIECE_CHARS_PER_TOKEN
            ends[i] = _line_start_at_or_after(text, start + int(missing * per_token) + 1)
            batch.append(text[start : ends[i]])
        for i, piece in zip(pending, encode(batch), strict=True):
            pieces[i].append(piece)
            counts[i] += len(piece)
        pending = [i for i in pending if counts[i] < needed_tokens and ends[i] < len(texts[i])]
    return pieces
