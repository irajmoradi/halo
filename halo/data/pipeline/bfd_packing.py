"""Best-fit-decreasing packing of token-list rows, row for row TRL's batched ``pack_dataset`` with ``_pack_bfd``: bins
are found from the row lengths alone by bisecting a sorted list of free spaces, not TRL's segment tree walked in
Python, and each kept token is copied once, from its own chunk into a group of packed rows."""

import bisect
from collections import defaultdict, deque
from collections.abc import Iterator
from typing import Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

# Packed tokens per yielded table: bounds a pack's memory and keeps each table's list offsets far from int32's limit.
PACK_GROUP_TOKENS = 1 << 26
# Fragments per yielded table, each held as Python objects: a split pack at a short ``seq_length`` reaches it first.
PACK_GROUP_FRAGMENTS = 1 << 18


def _best_fit_bins(lengths: np.ndarray, ids: np.ndarray, seq_length: int) -> tuple[list[list[int]], list[int]]:
    """The rows of each bin and its total, filling bins in the order TRL's segment tree does: each length, longest
    first, goes to the oldest bin among those with the least free space that holds it, or to a new bin."""
    free = [seq_length]  # distinct free spaces, ascending; a new bin's seq_length is always there
    bins_with_space: defaultdict[int, deque[int]] = defaultdict(deque)
    rows, totals = [], []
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
    """Each non-empty chunk's child values, and per row its chunk there and its first value's position in them."""
    chunks = [chunk for chunk in column.chunks if len(chunk)]
    chunk_of_row = np.concatenate([np.full(len(chunk), index) for index, chunk in enumerate(chunks)])
    first_value = np.concatenate([chunk.offsets.to_numpy()[:-1].astype(np.int64) for chunk in chunks])
    return [chunk.values for chunk in chunks], chunk_of_row, first_value


def _require_packable(columns: list[pa.ChunkedArray]) -> np.ndarray:
    """The rows' lengths, a null row empty, once every column holds lists of one kind and of the same lengths."""
    if not columns:
        raise ValueError("Packing needs at least one column.")
    if not all(pa.types.is_list(column.type) or pa.types.is_large_list(column.type) for column in columns):
        raise TypeError("Packing requires all columns to be lists of lists.")
    lengths = [pc.fill_null(pc.list_value_length(column), 0).to_numpy().astype(np.int64) for column in columns]
    mixed = len({pa.types.is_large_list(column.type) for column in columns}) > 1
    if mixed or any(not np.array_equal(other, lengths[0]) for other in lengths[1:]):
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
    """TRL's ``_pack_bfd`` of each ``batch_rows`` run of ``table``'s rows at ``positions`` (all, without), as tables of
    whole batches of about ``group_tokens`` tokens or ``group_fragments`` fragments. Raises TypeError for a non-list
    column, ValueError for no column, columns of unequal lengths or an unknown ``on_seq_length_overflow``, and for a
    ``seq_length`` below 1 TRL's types: IndexError when splitting, else AssertionError."""
    if on_seq_length_overflow not in ("truncate", "split"):
        raise ValueError(f"Invalid `on_seq_length_overflow`: {on_seq_length_overflow}. Use 'truncate' or 'split'.")
    columns = table.columns
    table_lengths = _require_packable(columns)
    if seq_length < 1:
        error = IndexError if on_seq_length_overflow == "split" else AssertionError
        raise error(f"Packing needs a seq_length of at least 1, got {seq_length}.")
    rows = np.arange(len(table)) if positions is None else np.asarray(positions, dtype=np.int64)
    sources = [_row_values(column) for column in columns]
    large = pa.types.is_large_list(columns[0].type)
    list_type, offset_type = (pa.LargeListArray, np.int64) if large else (pa.ListArray, np.int32)

    def packed_group(fragments: list[tuple], totals: list[int], sizes: list[int]) -> pa.Table:
        source_rows, starts, lengths = (np.concatenate(part) for part in zip(*fragments, strict=True))
        offsets = pa.array(np.cumsum([0, *totals]).astype(offset_type))
        counts = lengths.tolist()
        packed = []
        for values, chunk_of_row, first_value in sources:
            firsts = (first_value[source_rows] + starts).tolist()
            spans = zip(chunk_of_row[source_rows].tolist(), firsts, counts, strict=True)
            pieces = [values[chunk].slice(first, length) for chunk, first, length in spans]
            packed.append(list_type.from_arrays(offsets, pa.concat_arrays(pieces)))
        seq_lengths = pa.ListArray.from_arrays(np.cumsum([0, *sizes]).astype(np.int32), lengths.astype(offset_type))
        return pa.Table.from_arrays([*packed, seq_lengths], names=[*table.column_names, "seq_lengths"])

    # Each batch's fragments, in bin order, as (source row, first token, length) arrays: a group holds only its own.
    fragments, totals, sizes, held, held_fragments = [], [], [], 0, 0
    for begin in range(0, len(rows), batch_rows):
        batch = rows[begin : begin + batch_rows]
        kept_rows, kept_starts, kept_lengths = _fragments(table_lengths[batch], seq_length, on_seq_length_overflow)
        # TRL's stable sort, longest first: equal lengths keep their order in the batch.
        by_length = np.argsort(-kept_lengths, kind="stable")
        bins, bin_totals = _best_fit_bins(kept_lengths[by_length], by_length, seq_length)
        order = np.fromiter((member for members in bins for member in members), np.int64, len(kept_rows))
        fragments.append((batch[kept_rows[order]], kept_starts[order], kept_lengths[order]))
        totals.extend(bin_totals)
        sizes.extend(map(len, bins))
        held += sum(bin_totals)
        held_fragments += len(order)
        if held >= group_tokens or held_fragments >= group_fragments:
            yield packed_group(fragments, totals, sizes)
            fragments, totals, sizes, held, held_fragments = [], [], [], 0, 0
    if totals:
        yield packed_group(fragments, totals, sizes)
