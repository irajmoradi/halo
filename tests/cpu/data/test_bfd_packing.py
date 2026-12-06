"""halo's best-fit-decreasing pack against TRL's batched one, which it must reproduce row for row."""

import numpy as np
import pyarrow as pa
import pytest
from trl.data_utils import _pack_bfd

from halo.data.pipeline.bfd_packing import pack_bfd_batches


def _documents(
    seed: int, rows: int, max_tokens: int, lengths: list[int] | None = None, large: bool = False
) -> pa.Table:
    rng = np.random.default_rng(seed)
    counts = rng.choice(lengths, rows) if lengths else rng.integers(0, max_tokens, rows)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    ids = rng.integers(1, 50_000, offsets[-1], dtype=np.int32)
    list_type = pa.LargeListArray if large else pa.ListArray
    offset_type = np.int64 if large else np.int32
    return pa.table(
        {
            "input_ids": list_type.from_arrays(offsets.astype(offset_type), pa.array(ids)),
            "labels": list_type.from_arrays(offsets.astype(offset_type), pa.array(-ids)),
        }
    )


def _batch_by_batch(table: pa.Table, positions, seq_length: int, batch_rows: int, overflow: str) -> pa.Table:
    """TRL's batched pack: ``_pack_bfd`` on each ``batch_rows`` run of the rows at ``positions``, concatenated."""
    rows = table.take(pa.array(positions))
    return pa.concat_tables(
        [
            _pack_bfd(rows.slice(start, batch_rows), seq_length, on_seq_length_overflow=overflow)
            for start in range(0, len(rows), batch_rows)
        ]
    )


@pytest.mark.parametrize("overflow", ["truncate", "split"])
@pytest.mark.parametrize(
    ("seed", "rows", "max_tokens", "seq_length", "batch_rows", "lengths", "large"),
    [
        (0, 2500, 3000, 4096, 1000, None, False),
        (1, 2300, 9000, 4096, 1000, None, False),  # overlong rows, a partial last batch
        (2, 700, 40, 37, 64, None, False),
        (3, 900, 0, 16, 100, [0, 0, 1, 4, 4, 8, 16, 16, 20, 33], False),  # ties, empty rows and batches, exact fits
        (4, 600, 2000, 1024, 128, None, True),
    ],
)
def test_pack_bfd_batches_matches_trl_batch_by_batch(
    overflow, seed, rows, max_tokens, seq_length, batch_rows, lengths, large
):
    documents = _documents(seed, rows, max_tokens, lengths, large)
    # Several chunks, each a slice of a longer array, as a split read through files and an indices mapping is.
    chunked = pa.concat_tables([documents.slice(start, 333) for start in range(0, rows, 333)])
    positions = np.random.default_rng(seed).permutation(rows)[: rows - 17]
    expected = _batch_by_batch(documents, positions, seq_length, batch_rows, overflow)
    packed = pack_bfd_batches(chunked, seq_length, batch_rows, positions, on_seq_length_overflow=overflow)
    assert packed.schema == expected.schema
    assert packed.equals(expected.combine_chunks())


def test_pack_bfd_batches_without_positions_packs_every_row_in_order():
    documents = _documents(6, 1200, 5000)
    expected = _batch_by_batch(documents, np.arange(1200), 4096, 1000, "truncate")
    assert pack_bfd_batches(documents, 4096, 1000).equals(expected.combine_chunks())


def test_pack_bfd_batches_refuses_columns_of_other_lengths():
    documents = _documents(0, 10, 8)
    uneven = documents.set_column(1, "labels", pa.array([[1]] * 10))
    with pytest.raises(ValueError, match="same length"):
        pack_bfd_batches(uneven, 8, 4)


def test_pack_bfd_batches_refuses_an_unknown_overflow():
    with pytest.raises(ValueError, match="on_seq_length_overflow"):
        pack_bfd_batches(_documents(0, 4, 8), 8, 4, on_seq_length_overflow="wrap")
