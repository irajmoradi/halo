"""Best-fit-decreasing packing of token-list rows, row for row TRL's batched ``pack_dataset`` with ``_pack_bfd``.

TRL packs each batch's rows apart: it gathers them, finds each one's bin with a segment tree walked in Python and
gathers them again in bin order. The tree only ever answers "the smallest free space that holds this length", over a
set of distinct spaces, so here a sorted list and :func:`bisect.bisect_left` answer it, from the row lengths alone,
and each kept token is copied once, from its own chunk into a group of packed rows.
"""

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
    if not values:
        return values, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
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
) -> Iterator[pa.Table]:
    """TRL's ``_pack_bfd`` of each ``batch_rows`` run of rows in turn, the rows being ``table``'s at ``positions``
    (all of them, in order, without): tables whose rows, concatenated, are the batches' packed rows in order, each
    table whole batches holding about ``group_tokens`` tokens. Raises TypeError for a column of non-lists and
    ValueError for no column, columns of unequal lengths or an unknown ``on_seq_length_overflow``."""
    if on_seq_length_overflow not in ("truncate", "split"):
        raise ValueError(f"Invalid `on_seq_length_overflow`: {on_seq_length_overflow}. Use 'truncate' or 'split'.")
    columns = table.columns
    table_lengths = _require_packable(columns)
    rows = np.arange(len(table)) if positions is None else np.asarray(positions, dtype=np.int64)
    fragment_rows, fragment_starts, fragment_lengths = _fragments(
        table_lengths[rows], seq_length, on_seq_length_overflow
    )
    sources = [_row_values(column) for column in columns]
    length_type = pa.int64() if pa.types.is_large_list(columns[0].type) else pa.int32()

    def packed_group(order: list[int], totals: list[int], sizes: list[int]) -> pa.Table:
        picked = np.asarray(order, dtype=np.int64)
        source_rows = rows[fragment_rows[picked]]
        lengths = fragment_lengths[picked]
        packed = []
        for column, (values, chunk_of_row, first_value) in zip(columns, sources, strict=True):
            pieces = [
                values[chunk].slice(first, length)
                for chunk, first, length in zip(
                    chunk_of_row[source_rows].tolist(),
                    (first_value[source_rows] + fragment_starts[picked]).tolist(),
                    lengths.tolist(),
                    strict=True,
                )
            ]
            offset_type = np.int64 if pa.types.is_large_list(column.type) else np.int32
            offsets = pa.array(np.cumsum([0, *totals]).astype(offset_type))
            list_type = pa.LargeListArray if pa.types.is_large_list(column.type) else pa.ListArray
            packed.append(list_type.from_arrays(offsets, pa.concat_arrays(pieces)))
        seq_lengths = pa.ListArray.from_arrays(
            pa.array(np.cumsum([0, *sizes]).astype(np.int32)), pa.array(lengths, type=length_type)
        )
        return pa.Table.from_arrays([*packed, seq_lengths], names=[*table.column_names, "seq_lengths"])

    order: list[int] = []
    totals: list[int] = []
    sizes: list[int] = []
    held = 0
    batch_edges = np.searchsorted(fragment_rows, np.arange(0, len(rows) + batch_rows, batch_rows))
    for begin, end in zip(batch_edges[:-1], batch_edges[1:], strict=True):
        if begin == end:
            continue
        # TRL's stable sort, longest first: equal lengths keep their order in the batch.
        by_length = np.argsort(-fragment_lengths[begin:end], kind="stable")
        bins, bin_totals = _best_fit_bins(fragment_lengths[begin:end][by_length], by_length, seq_length)
        order.extend(begin + member for members in bins for member in members)
        totals.extend(bin_totals)
        sizes.extend(map(len, bins))
        held += sum(bin_totals)
        if held >= group_tokens:
            yield packed_group(order, totals, sizes)
            order, totals, sizes, held = [], [], [], 0
    if totals:
        yield packed_group(order, totals, sizes)
