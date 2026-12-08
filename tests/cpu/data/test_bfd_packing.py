"""halo's best-fit-decreasing pack against TRL's batched one, which it must reproduce row for row."""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from trl.data_utils import _pack_bfd

from halo.data.pipeline.bfd_packing import iter_packed_bfd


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


def _packed(table, seq_length, batch_rows, positions=None, overflow="truncate", group_tokens=1 << 26) -> pa.Table:
    groups = list(
        iter_packed_bfd(
            table, seq_length, batch_rows, positions, on_seq_length_overflow=overflow, group_tokens=group_tokens
        )
    )
    return pa.concat_tables(groups).combine_chunks()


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
def test_iter_packed_bfd_matches_trl_batch_by_batch(
    overflow, seed, rows, max_tokens, seq_length, batch_rows, lengths, large
):
    documents = _documents(seed, rows, max_tokens, lengths, large)
    # Several chunks, each a slice of a longer array, as a split read through files and an indices mapping is.
    chunked = pa.concat_tables([documents.slice(start, 333) for start in range(0, rows, 333)])
    positions = np.random.default_rng(seed).permutation(rows)[: rows - 17]
    expected = _batch_by_batch(documents, positions, seq_length, batch_rows, overflow)
    packed = _packed(chunked, seq_length, batch_rows, positions, overflow)
    assert packed.schema == expected.schema
    assert packed.equals(expected.combine_chunks())


def test_iter_packed_bfd_without_positions_packs_every_row_in_order():
    documents = _documents(6, 1200, 5000)
    expected = _batch_by_batch(documents, np.arange(1200), 4096, 1000, "truncate")
    assert _packed(documents, 4096, 1000).equals(expected.combine_chunks())


def test_iter_packed_bfd_refuses_columns_of_other_lengths():
    documents = _documents(0, 10, 8)
    uneven = documents.set_column(1, "labels", pa.array([[1]] * 10))
    with pytest.raises(ValueError, match="same length"):
        _packed(uneven, 8, 4)


def test_iter_packed_bfd_refuses_an_unknown_overflow_and_a_seq_length_below_one_as_trl_does():
    documents = _documents(0, 4, 8)
    with pytest.raises(ValueError, match="on_seq_length_overflow"):
        _packed(documents, 8, 4, overflow="wrap")
    for overflow, error in (("truncate", AssertionError), ("split", IndexError)):
        with pytest.raises(error):
            _batch_by_batch(documents, np.arange(4), 0, 4, overflow)
        with pytest.raises(error, match="seq_length of at least 1, got 0"):
            _packed(documents, 0, 4, overflow=overflow)


def test_iter_packed_bfd_yields_whole_batches_under_its_token_budget():
    """Groups end at batch edges once they hold the budget, so each table's offsets stay small and the rows match."""
    documents = _documents(7, 3000, 3000)
    expected = _batch_by_batch(documents, np.arange(3000), 4096, 500, "split")
    groups = list(iter_packed_bfd(documents, 4096, 500, on_seq_length_overflow="split", group_tokens=1_000_000))
    assert len(groups) > 2
    assert all(pc.sum(pc.list_value_length(group["input_ids"])).as_py() < 1_000_000 + 500 * 3000 for group in groups)
    assert pa.concat_tables(groups).combine_chunks().equals(expected.combine_chunks())


def test_iter_packed_bfd_yields_whole_batches_under_its_fragment_budget():
    """A split pack at a short seq_length cuts many fragments per token, so groups end at batch edges once they hold
    the fragment budget, and the rows match one group's."""
    documents = _documents(9, 2000, 200)
    groups = list(iter_packed_bfd(documents, 2, 100, on_seq_length_overflow="split", group_fragments=10_000))
    whole = list(iter_packed_bfd(documents, 2, 100, on_seq_length_overflow="split", group_fragments=1 << 40))
    assert len(whole) == 1
    assert len(groups) > 2
    assert all(len(pc.list_flatten(group["seq_lengths"])) < 10_000 + 100 * 100 for group in groups)
    assert pa.concat_tables(groups).combine_chunks().equals(whole[0].combine_chunks())


def test_iter_packed_bfd_reads_columns_chunked_apart_with_empty_chunks():
    documents = _documents(8, 900, 700)
    ids, labels = documents["input_ids"], documents["labels"]
    table = pa.table(
        {
            "input_ids": pa.chunked_array([ids[:0].combine_chunks(), *ids[:400].chunks, *ids[400:].chunks]),
            "labels": pa.chunked_array([*labels[:123].chunks, labels[:0].combine_chunks(), *labels[123:].chunks]),
        }
    )
    expected = _batch_by_batch(documents, np.arange(900), 512, 100, "truncate")
    assert _packed(table, 512, 100).equals(expected.combine_chunks())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
