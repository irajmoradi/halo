"""Best-fit-decreasing packing of token-list rows, row for row TRL's batched ``pack_dataset`` with ``_pack_bfd``.

TRL packs each batch's rows apart: it gathers them, finds each one's bin with a segment tree walked in Python and
gathers them again in bin order. The tree only ever answers "the smallest free space that holds this length", over a
set of distinct spaces, so here a sorted list and :func:`bisect.bisect_left` answer it, from the row lengths alone,
and every token is gathered once. The bins, their order, the rows in each and the ``seq_lengths`` are TRL's.
"""

import bisect
from collections import defaultdict, deque
from typing import Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc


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


def _fragments(lengths: np.ndarray, seq_length: int, overflow: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per kept fragment, in row order: its row, its index among the row's pieces and its length. A truncated row is
    two pieces, its first ``seq_length`` tokens kept; a split row is its ``seq_length`` pieces, the last the
    remainder; an empty row keeps none."""
    if overflow == "truncate":
        rows = np.flatnonzero(lengths > 0)
        return rows, np.zeros(len(rows), dtype=np.int64), np.minimum(lengths[rows], seq_length)
    if overflow == "split":
        counts = -(-lengths // seq_length)
        rows = np.repeat(np.arange(len(lengths)), counts)
        piece = np.arange(len(rows)) - np.repeat(np.cumsum(counts) - counts, counts)
        return rows, piece, np.minimum(lengths[rows] - piece * seq_length, seq_length)
    raise ValueError(f"Invalid `on_seq_length_overflow`: {overflow}. Use 'truncate' or 'split'.")


def _piece_counts(lengths: np.ndarray, seq_length: int, overflow: str) -> np.ndarray:
    """Pieces per row of the column cut at its kept fragments' edges: one for a row that fits (an empty one too)."""
    if overflow == "truncate":
        return np.where(lengths > seq_length, 2, 1)
    return np.maximum(-(-lengths // seq_length), 1)


def _pieces(column: pa.ChunkedArray, lengths: np.ndarray, counts: np.ndarray, seq_length: int) -> pa.ChunkedArray:
    """``column``, a list per row, as a list per piece: each row cut every ``seq_length`` tokens into ``counts`` pieces,
    the last the remainder. Shares the column's values, so a gather of pieces copies each kept token once."""
    chunks, start = [], 0
    for chunk in column.chunks:
        rows = slice(start, start + len(chunk))
        start += len(chunk)
        row_counts = counts[rows]
        offsets = chunk.offsets.to_numpy()
        piece = np.arange(row_counts.sum()) - np.repeat(np.cumsum(row_counts) - row_counts, row_counts)
        row_starts = np.repeat(offsets[:-1], row_counts)
        cuts = row_starts + np.minimum(piece * seq_length, np.repeat(lengths[rows], row_counts))
        piece_offsets = np.append(cuts, offsets[-1]).astype(offsets.dtype)
        chunks.append(type(chunk).from_arrays(pa.array(piece_offsets), chunk.values))
    return pa.chunked_array(chunks, type=column.type)


def pack_bfd_batches(
    table: pa.Table,
    seq_length: int,
    batch_rows: int,
    positions: np.ndarray | None = None,
    on_seq_length_overflow: Literal["truncate", "split"] = "truncate",
) -> pa.Table:
    """:func:`pack_bfd` of each ``batch_rows`` run of rows in turn, concatenated, as TRL's batched ``pack_dataset``
    packs, the rows being ``table``'s at ``positions`` (all of them, in order, without). Bins are found from the row
    lengths alone and every packed column is gathered once from ``table``'s own chunks."""
    if not table.num_columns:
        raise ValueError("Packing needs at least one column.")
    columns = table.columns
    for column in columns:
        if not (pa.types.is_list(column.type) or pa.types.is_large_list(column.type)):
            raise TypeError("Packing requires all columns to be lists of lists.")
    table_lengths = pc.fill_null(pc.list_value_length(columns[0]), 0).to_numpy().astype(np.int64)
    for column in columns[1:]:
        if not np.array_equal(pc.fill_null(pc.list_value_length(column), 0).to_numpy(), table_lengths):
            raise ValueError("All columns must have values of the same length.")
    rows = np.arange(len(table)) if positions is None else np.asarray(positions, dtype=np.int64)
    fragment_rows, fragment_pieces, fragment_lengths = _fragments(
        table_lengths[rows], seq_length, on_seq_length_overflow
    )

    order, bin_totals, bin_sizes = [], [], []
    batch_edges = np.searchsorted(fragment_rows, np.arange(0, len(rows) + batch_rows, batch_rows))
    for begin, end in zip(batch_edges[:-1], batch_edges[1:], strict=True):
        if begin == end:
            continue
        # TRL's stable sort, longest first: equal lengths keep their order in the batch.
        by_length = np.argsort(-fragment_lengths[begin:end], kind="stable")
        bins, totals = _best_fit_bins(fragment_lengths[begin:end][by_length], by_length, seq_length)
        order.extend(begin + member for members in bins for member in members)
        bin_totals.extend(totals)
        bin_sizes.extend(map(len, bins))
    order = np.asarray(order, dtype=np.int64)

    counts = _piece_counts(table_lengths, seq_length, on_seq_length_overflow)
    first_piece = np.cumsum(counts) - counts
    taken = pa.array(first_piece[rows[fragment_rows[order]]] + fragment_pieces[order])
    packed = []
    for column in columns:
        values = pc.list_flatten(_pieces(column, table_lengths, counts, seq_length).take(taken))
        offsets = np.cumsum([0, *bin_totals]).astype(np.int64 if pa.types.is_large_list(column.type) else np.int32)
        packed.append(type(column.chunks[0]).from_arrays(pa.array(offsets), values.combine_chunks()))
    length_type = pc.list_value_length(columns[0].chunks[0][:0]).type
    seq_lengths = pa.ListArray.from_arrays(
        pa.array(np.cumsum([0, *bin_sizes]).astype(np.int32)), pa.array(fragment_lengths[order], type=length_type)
    )
    return pa.Table.from_arrays([*packed, seq_lengths], names=[*table.column_names, "seq_lengths"])
