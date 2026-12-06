#!/usr/bin/env python
"""A multi-worker coordinated map asked to deal its rows (``deal_rows=True``) hands them to the workers in turn, so
each samples the whole split, and gives the output back in the input's order: the rows a single-process map writes."""

import pytest
from datasets import Dataset

from halo.data.pipeline.coordinated_map import _dealing_order, _dealt_positions, coordinated_map


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _batch_span(batch):
    return {"span": [max(batch["value"]) - min(batch["value"])] * len(batch["value"])}


@pytest.mark.parametrize(("num_rows", "num_proc"), [(103, 4), (40, 8), (5, 4)])
def test_a_dealt_map_keeps_the_input_order(num_rows, num_proc):
    dataset = Dataset.from_dict({"value": list(range(num_rows))})

    serial = coordinated_map(dataset, lambda row: {"doubled": row["value"] * 2}, desc="serial", num_proc=1)
    dealt = coordinated_map(
        dataset, lambda row: {"doubled": row["value"] * 2}, desc="dealt", num_proc=num_proc, deal_rows=True
    )

    assert dealt["doubled"] == serial["doubled"] == [value * 2 for value in range(num_rows)]
    assert dealt["value"] == list(range(num_rows))


@pytest.mark.parametrize("deal_rows", [True, False])
def test_only_a_dealt_map_spreads_each_worker_over_the_split(deal_rows):
    """Each worker of a dealt map reads rows from the whole split; a map not asked to deal keeps datasets' contiguous
    shards, a quarter of the split each."""
    dataset = Dataset.from_dict({"value": list(range(4096))})

    mapped = coordinated_map(
        dataset, _batch_span, desc="spans", num_proc=4, batched=True, batch_size=4096, deal_rows=deal_rows
    )

    spans = set(mapped["span"])
    assert (min(spans) >= 3072) if deal_rows else (max(spans) < 1024)


@pytest.mark.parametrize(("num_rows", "stride"), [(0, 4), (3, 4), (10, 4), (4096, 1024), (5000, 1024)])
def test_the_dealt_positions_invert_the_deal(num_rows, stride):
    order = _dealing_order(num_rows, stride)
    assert sorted(order.tolist()) == list(range(num_rows))
    assert order[_dealt_positions(num_rows, stride)].tolist() == list(range(num_rows))


def test_a_dealt_map_that_changes_the_row_count_raises():
    dataset = Dataset.from_dict({"value": list(range(16))})
    with pytest.raises(ValueError, match="one row per input row"):
        coordinated_map(
            dataset,
            lambda batch: {"value": batch["value"] * 2},
            desc="doubling",
            num_proc=4,
            batched=True,
            deal_rows=True,
        )


def test_a_dealt_map_refuses_row_indices():
    dataset = Dataset.from_dict({"value": list(range(16))})
    with pytest.raises(ValueError, match="with_indices"):
        coordinated_map(
            dataset, lambda row, index: {"index": index}, desc="indexed", num_proc=4, with_indices=True, deal_rows=True
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
