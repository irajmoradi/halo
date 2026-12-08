"""Best-fit-decreasing packing of token-list rows, row for row TRL's batched ``pack_dataset`` with ``_pack_bfd``.

TRL finds each row's bin with a segment tree walked in Python, which only answers "the smallest free space that holds
this length": a sorted list and :func:`bisect.bisect_left` answer it here from the row lengths alone, and each kept
token is copied once, from its own chunk into a group of packed rows."""

import bisect
from collections import defaultdict, deque
from collections.abc import Iterator
from typing import Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

# Packed tokens per yielded table, at whole TRL batches: bounds the memory a pack holds and keeps each table's list
# offsets far from int32's limit.
PACK_GROUP_TOKENS = 1 << 26
# Fragments per yielded table, at whole TRL batches: a group holds Python objects per fragment, so a split pack at a
# short ``seq_length`` reaches this bound long before the token budget.
PACK_GROUP_FRAGMENTS = 1 << 18


def _best_fit_bins(lengths: np.ndarray, ids: np.ndarray, seq_length: int) -> tuple[list[list[int]], list[int]]:
    """The rows of each bin and its total, filling bins in the order TRL's segment tree does: each length, longest
    first, goes to the oldest bin among those with the least free space that holds it, or to a new bin."""
    free = [seq_length]  # distinct free spaces, ascending; a new bin's seq_length is always there
    bins_with_space: defaultdict[int, deque[int]] = defaultdict(deque)
    rows: list[list[int]] = []
    totals: list[int] = []
    for length, row in zip(lengths.tolist(), ids.tolist(), strict=True):
        slot = bisect.bisect_left(free, length)
        space = free[slot]
        if space < seq_length:
            waiting = bins_with_space[space]
            target = waiting.popleft()
            if not waiting:
                del free[slot]
        else:
            target = len(rows)
            rows.append([])
            totals.append(0)
        rows[target].append(row)
        totals[target] += length
        space -= length
        waiting = bins_with_space[space]
        waiting.append(target)
        if space > 0 and len(waiting) == 1:
            bisect.insort(free, space)
    return rows, totals


def _fragments(
    lengths: np.ndarray, seq_length: int, overflow: Literal["truncate", "split"]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per kept fragment, in row order: its row, its first token within the row and its length. A truncated row keeps
    its first ``seq_length`` tokens, a split row is cut every ``seq_length`` tokens, an empty row keeps nothing."""
    if overflow == "truncate":
        rows = np.flatnonzero(lengths > 0)
        return rows, np.zeros(len(rows), dtype=np.int64), np.minimum(lengths[rows], seq_length)
    counts = -(-lengths // seq_length)
    rows = np.repeat(np.arange(len(lengths)), counts)
    starts = (np.arange(len(rows)) - np.repeat(np.cumsum(counts) - counts, counts)) * seq_length
    return rows, starts, np.minimum(lengths[rows] - starts, seq_length)


def _row_values(column: pa.ChunkedArray) -> tuple[list[pa.Array], np.ndarray, np.ndarray]:
    """Each non-empty chunk's child values, and per row of ``column`` its chunk there and the position of its first
    value in that chunk's values."""
    values, chunk_of_row, first_value = [], [], []
    for chunk in column.chunks:
        if not len(chunk):
            continue
        chunk_of_row.append(np.full(len(chunk), len(values)))
        first_value.append(chunk.offsets.to_numpy()[:-1].astype(np.int64))
        values.append(chunk.values)
    return values, np.concatenate(chunk_of_row), np.concatenate(first_value)


def _require_packable(columns: list[pa.ChunkedArray]) -> np.ndarray:
    """The rows' lengths, a null row empty, once every column holds lists of one kind and of the same lengths."""
    if not columns:
        raise ValueError("Packing needs at least one column.")
    if not all(pa.types.is_list(column.type) or pa.types.is_large_list(column.type) for column in columns):
        raise TypeError("Packing requires all columns to be lists of lists.")
    if len({pa.types.is_large_list(column.type) for column in columns}) > 1:
        raise ValueError("All columns must have values of the same length.")
    lengths = [pc.fill_null(pc.list_value_length(column), 0).to_numpy().astype(np.int64) for column in columns]
    if any(not np.array_equal(other, lengths[0]) for other in lengths[1:]):
        raise ValueError("All columns must have values of the same length.")
    return lengths[0]


def iter_packed_bfd(
    table: pa.Table,
    seq_length: int,
    batch_rows: int,
    positions: np.ndarray | None = None,
    on_seq_length_overflow: Literal["truncate", "split"] = "truncate",
    group_tokens: int = PACK_GROUP_TOKENS,
    group_fragments: int = PACK_GROUP_FRAGMENTS,
) -> Iterator[pa.Table]:
    """TRL's ``_pack_bfd`` of each ``batch_rows`` run of rows in turn, the rows being ``table``'s at ``positions``
    (all of them, in order, without): tables whose rows, concatenated, are the batches' packed rows in order, each
    table whole batches holding about ``group_tokens`` tokens or ``group_fragments`` fragments. Raises TypeError for a
    column of non-lists and ValueError for no column, columns of unequal lengths or an unknown
    ``on_seq_length_overflow``."""
    if on_seq_length_overflow not in ("truncate", "split"):
        raise ValueError(f"Invalid `on_seq_length_overflow`: {on_seq_length_overflow}. Use 'truncate' or 'split'.")
    columns = table.columns
    table_lengths = _require_packable(columns)
    rows = np.arange(len(table)) if positions is None else np.asarray(positions, dtype=np.int64)
    sources = [_row_values(column) for column in columns]
    large = pa.types.is_large_list(columns[0].type)
    list_type = pa.LargeListArray if large else pa.ListArray
    offset_type = np.int64 if large else np.int32

    def packed_group(
        fragments: list[tuple[np.ndarray, np.ndarray, np.ndarray]], totals: list[int], sizes: list[int]
    ) -> pa.Table:
        source_rows, starts, lengths = (np.concatenate(part) for part in zip(*fragments, strict=True))
        offsets = pa.array(np.cumsum([0, *totals]).astype(offset_type))
        packed = []
        for values, chunk_of_row, first_value in sources:
            pieces = [
                values[chunk].slice(first, length)
                for chunk, first, length in zip(
                    chunk_of_row[source_rows].tolist(),
                    (first_value[source_rows] + starts).tolist(),
                    lengths.tolist(),
                    strict=True,
                )
            ]
            packed.append(list_type.from_arrays(offsets, pa.concat_arrays(pieces)))
        seq_lengths = pa.ListArray.from_arrays(
            pa.array(np.cumsum([0, *sizes]).astype(np.int32)), pa.array(lengths.astype(offset_type))
        )
        return pa.Table.from_arrays([*packed, seq_lengths], names=[*table.column_names, "seq_lengths"])

    # Each batch's fragments, in bin order, as (source row, first token, length) arrays: a group holds only its own.
    fragments: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    totals: list[int] = []
    sizes: list[int] = []
    held = held_fragments = 0
    for begin in range(0, len(rows), batch_rows):
        batch = rows[begin : begin + batch_rows]
        fragment_rows, fragment_starts, fragment_lengths = _fragments(
            table_lengths[batch], seq_length, on_seq_length_overflow
        )
        # TRL's stable sort, longest first: equal lengths keep their order in the batch.
        by_length = np.argsort(-fragment_lengths, kind="stable")
        bins, bin_totals = _best_fit_bins(fragment_lengths[by_length], by_length, seq_length)
        order = np.fromiter((member for members in bins for member in members), np.int64, len(fragment_rows))
        fragments.append((batch[fragment_rows[order]], fragment_starts[order], fragment_lengths[order]))
        totals.extend(bin_totals)
        sizes.extend(map(len, bins))
        held += sum(bin_totals)
        held_fragments += len(order)
        if held >= group_tokens or held_fragments >= group_fragments:
            yield packed_group(fragments, totals, sizes)
            fragments, totals, sizes, held, held_fragments = [], [], [], 0, 0
    if totals:
        yield packed_group(fragments, totals, sizes)
