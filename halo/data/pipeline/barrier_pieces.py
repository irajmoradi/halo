"""Encoding text under a space-mark BPE (Gemma) as pieces cut where no merge can join two characters, each distinct
piece encoded once per worker: no token spans a cut, so the pieces' ids concatenate to the whole text's."""

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from tokenizers import Tokenizer
from tokenizers.models import BPE
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)

_SPACE_MARK = "▁"
_BYTE_TOKENS = frozenset(f"<0x{byte:02X}>" for byte in range(256))
# Distinct pieces a worker remembers before it starts over, bounding the memo on a large corpus.
_MEMO_PIECES = 1 << 20
# Characters of new pieces per backend call; longer runs encoded slower.
_RUN_CHARS = 1 << 16


@dataclass(frozen=True)
class BarrierTable:
    """``cuts[a << 8 | b]``: a cut may fall between UTF-8 bytes ``a`` and ``b``. ``separator``, a character no merge
    joins to anything, encodes alone to ``separator_id`` between new pieces encoded in one run. ``whole`` matches the
    text of an added token, which only a whole-text encode extracts as the backend does, or of the separator."""

    cuts: np.ndarray
    separator: str
    separator_id: int
    whole: str


def _is_space_mark_bpe(tokenizer: PreTrainedTokenizer, backend: Tokenizer) -> bool:
    """A BPE merging every word, without dropout, whose every character reaches a vocabulary token or bytes, after a
    normalizer writing the space mark for each space and no split but at the spaces it removed."""
    model = backend.model
    if not isinstance(model, BPE) or model.dropout is not None or model.ignore_merges or not model.byte_fallback:
        return False
    if model.continuing_subword_prefix or model.end_of_word_suffix:
        return False
    # An added token holding whitespace would send most texts whole, where cutting only costs time.
    if any(
        token.normalized or any(char.isspace() or char == _SPACE_MARK for char in token.content)
        for token in tokenizer.added_tokens_decoder.values()
    ):
        return False
    try:
        normalizer, pre_tokenizer = (
            None if part is None else json.loads(part.__getstate__())
            for part in (backend.normalizer, backend.pre_tokenizer)
        )
    except Exception:  # A custom Python normalizer or pre-tokenizer has no serialized form.
        return False
    space_split = {"type": "Split", "pattern": {"String": " "}, "invert": False}
    return normalizer == {"type": "Replace", "pattern": {"String": " "}, "content": _SPACE_MARK} and (
        pre_tokenizer is None or pre_tokenizer.items() >= space_split.items()
    )


def _build_cuts(codes: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """:attr:`BarrierTable.cuts` from the character pairs inside the tokens ``codes`` spell in a row, ``lengths``
    characters each: a superset of the pairs any merge joins, since a merge's result is a token. A space reads as the
    space mark; a cut falls between two ASCII characters no token holds side by side, and between ASCII and non-ASCII
    ones (a literal space mark among them) when no token holds that ASCII character beside any non-ASCII one on that
    side, never inside a character or between two non-ASCII."""
    inside = np.ones(max(len(codes) - 1, 0), bool)
    inside[np.cumsum(lengths)[:-1] - 1] = False
    ascii_class = np.where(codes < 0x80, codes, np.where(codes == ord(_SPACE_MARK), 0x20, -1))
    left, right = ascii_class[:-1][inside], ascii_class[1:][inside]
    left_wide, right_wide = (codes[:-1] >= 0x80)[inside], (codes[1:] >= 0x80)[inside]
    joined = np.zeros((256, 256), bool)
    joined[left[(left >= 0) & (right >= 0)], right[(left >= 0) & (right >= 0)]] = True
    joined_after_wide, joined_before_wide = np.zeros(256, bool), np.zeros(256, bool)
    joined_after_wide[right[left_wide & (right >= 0)]] = True
    joined_before_wide[left[right_wide & (left >= 0)]] = True
    byte = np.arange(256)
    is_ascii, leads_wide = byte < 0x80, byte >= 0xC0
    cuts = (
        (is_ascii[:, None] & is_ascii[None, :] & ~joined)
        | (~is_ascii[:, None] & (is_ascii & ~joined_after_wide)[None, :])
        | ((is_ascii & ~joined_before_wide)[:, None] & leads_wide[None, :])
    )
    return cuts.reshape(-1)


def resolve_barrier_table(tokenizer: PreTrainedTokenizer) -> BarrierTable | None:
    """The cut table of a space-mark BPE whose byte tokens are all present and join nothing, with int32 ids and an
    ASCII control character no token holds beside another; None for any other tokenizer, which could merge across a
    cut."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not _is_space_mark_bpe(tokenizer, backend):
        return None
    vocab = backend.get_vocab()
    if max(vocab.values()) >= 1 << 31 or not vocab.keys() >= _BYTE_TOKENS:
        return None
    byte_token = re.compile(r"<0x[0-9A-F]{2}>")
    if any(byte_token.search(token) for token in vocab if "<0x" in token and token not in _BYTE_TOKENS):
        return None
    lengths = np.fromiter(map(len, vocab), np.int64, len(vocab))
    codes = np.frombuffer("".join(vocab).encode("utf-32-le"), np.uint32).astype(np.int64)
    in_longer = np.bincount(codes[np.repeat(lengths > 1, lengths) & (codes < 0x20)], minlength=0x20) > 0
    separator = next((chr(code) for code in range(1, 0x20) if chr(code) in vocab and not in_longer[code]), None)
    if separator is None:
        return None
    added = [token.content for token in tokenizer.added_tokens_decoder.values() if token.content]
    # Code point escapes, which Arrow's RE2 reads for any character.
    whole = "|".join("".join(f"\\x{{{ord(char):x}}}" for char in text) for text in (*added, separator))
    return BarrierTable(_build_cuts(codes, lengths), separator, vocab[separator], whole)


def _piece_starts(table: BarrierTable, data: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Byte offsets of each piece's start in ``data``, the UTF-8 texts that start at ``offsets``, and its end."""
    cut = np.zeros(len(data) + 1, bool)
    cut[1:-1] = table.cuts[(data[:-1].astype(np.uint16) << 8) | data[1:]]
    cut[offsets] = True
    return np.flatnonzero(cut)


def _remember_pieces(backend: Tokenizer, table: BarrierTable, memo: dict[str, bytes], pieces: list[str]) -> None:
    """Each piece's int32 ids into ``memo`` as bytes, from runs of pieces each followed by the separator."""
    lengths = np.fromiter(map(len, pieces), np.int64, len(pieces)) + 1
    run_of_piece = (np.cumsum(lengths) - lengths) // _RUN_CHARS
    bounds = [0, *(np.flatnonzero(np.diff(run_of_piece)) + 1).tolist(), len(pieces)]
    runs = [table.separator.join(pieces[a:b]) + table.separator for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
    encodings = backend.encode_batch(runs, add_special_tokens=False)
    ids = np.concatenate([np.array(encoding.ids, np.int32) for encoding in encodings])
    ends = np.flatnonzero(ids == table.separator_id)
    if len(ends) != len(pieces):
        raise RuntimeError(f"{len(ends)} separators in the ids of {len(pieces)} pieces: a piece holds the separator")
    raw = ids.tobytes()
    for piece, start, end in zip(pieces, np.concatenate(([0], ends[:-1] + 1)).tolist(), ends.tolist(), strict=True):
        memo[piece] = raw[4 * start : 4 * end]


def _encode_pieces(backend: Tokenizer, table: BarrierTable, memo: dict[str, bytes], column: pa.Array) -> list:
    """Each text's int32 ids from its pieces' ids, a piece ``memo`` lacks encoded once and remembered."""
    offsets = np.frombuffer(column.buffers()[1], np.int64)[: len(column) + 1]
    if not offsets[-1]:
        return [np.zeros(0, np.int32) for _ in range(len(column))]
    data = np.frombuffer(column.buffers()[2], np.uint8)[: offsets[-1]]
    starts = _piece_starts(table, data, offsets)
    pieces = pa.LargeStringArray.from_buffers(len(starts) - 1, pa.py_buffer(starts), column.buffers()[2])
    encoded = pieces.dictionary_encode()
    distinct = encoded.dictionary.to_pylist()
    missing = [piece for piece in distinct if piece not in memo]
    if len(memo) + len(missing) > _MEMO_PIECES:
        memo.clear()
        missing = distinct
    if missing:
        _remember_pieces(backend, table, memo, missing)
    known = [memo[piece] for piece in distinct]
    pool = np.frombuffer(b"".join(known), np.int32)
    lengths = np.fromiter(map(len, known), np.int64, len(known)) // 4
    indices = encoded.indices.to_numpy()
    piece_lengths = lengths[indices]
    ends = np.cumsum(piece_lengths)
    shifts = (np.cumsum(lengths) - lengths)[indices] - ends + piece_lengths
    ids = pool[np.arange(ends[-1]) + np.repeat(shifts, piece_lengths)]
    bounds = np.concatenate(([0], ends))[np.searchsorted(starts, offsets)]
    return np.split(ids, bounds[1:-1])


def encode_barrier_pieces(
    backend: Tokenizer,
    table: BarrierTable,
    memo: dict[str, bytes],
    encode_whole: Callable[[list[str]], list],
    texts: list[str],
) -> list:
    """Each text's ids as ``backend.encode_batch`` without special tokens gives them: a text :attr:`whole
    <BarrierTable.whole>` matches through ``encode_whole``, any other as int32 from its pieces through ``memo``.
    Requires ``table`` resolved for the backend's tokenizer (:func:`resolve_barrier_table`)."""
    column = pa.array(texts, pa.large_string())
    whole = np.flatnonzero(pc.match_substring_regex(column, table.whole).to_numpy(zero_copy_only=False))
    if not whole.size:
        return _encode_pieces(backend, table, memo, column)
    logger.info("%d texts holding an added token's or the separator's text encode whole.", whole.size)
    cut = np.setdiff1d(np.arange(len(texts)), whole)
    cut_column = pa.array([texts[i] for i in cut], pa.large_string())
    ids = dict(zip(cut.tolist(), _encode_pieces(backend, table, memo, cut_column), strict=True))
    ids.update(zip(whole.tolist(), encode_whole([texts[i] for i in whole]), strict=True))
    return [ids[i] for i in range(len(texts))]
