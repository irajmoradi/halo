#!/usr/bin/env python
"""A multi-worker coordinated map asked to deal its rows (``deal_rows=True``) hands them to the workers in turn, so
each samples the whole split, and gives the output back in the input's order: the rows a single-process map writes."""

import contextlib
import os
import pickle
import signal
import time

import multiprocess
import numpy as np
import pytest
from datasets import Dataset

from halo.data.pipeline.coordinated_map import _dealing_order, _dealt_positions, _read_through, coordinated_map


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _batch_span(batch):
    return {"span": [max(batch["value"]) - min(batch["value"])] * len(batch["value"])}


@pytest.mark.parametrize(("num_rows", "num_proc"), [(3000, 4), (1500, 8), (5, 4)])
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


def test_a_dealt_map_keeps_an_unformatted_split_unformatted():
    dataset = Dataset.from_dict({"value": list(range(3000))})
    dealt = coordinated_map(
        dataset, lambda row: {"doubled": row["value"] * 2}, desc="plain", num_proc=4, deal_rows=True
    )
    assert dealt._format_columns is None and dealt.format["type"] is None


@pytest.mark.parametrize(("num_rows", "stride"), [(0, 4), (3, 4), (10, 4), (4096, 1024), (5000, 1024)])
def test_the_dealt_positions_invert_the_deal(num_rows, stride):
    order = _dealing_order(num_rows, stride)
    assert sorted(order.tolist()) == list(range(num_rows))
    assert order[_dealt_positions(num_rows, stride)].tolist() == list(range(num_rows))


def test_a_forked_dealt_map_writes_its_shards_without_datasets_worker_pool(monkeypatch):
    """Under the fork start method each shard maps in a process of the fork tree; datasets only loads the shards."""

    def no_pool(*args, **kwargs):
        raise AssertionError("datasets started its worker pool")

    monkeypatch.setattr(multiprocess, "Pool", no_pool)
    dataset = Dataset.from_dict({"value": list(range(3000))})

    dealt = coordinated_map(
        dataset, lambda row: {"doubled": row["value"] * 2}, desc="forked", num_proc=4, deal_rows=True
    )

    assert dealt["doubled"] == [value * 2 for value in range(3000)]


def _double(row):
    return {"doubled": row["value"] * 2}


def _refuse(*args, **kwargs):
    raise AssertionError("the map forked or started datasets' worker pool")


def _fail_or_stall(batch):
    if 0 in batch["value"]:
        raise KeyError("row 0 refused" + "!" * 200_000)  # more than a pipe holds
    time.sleep(60)
    return batch


def _killed_at_row_zero(row):
    if row["value"] == 0:
        os.kill(os.getpid(), signal.SIGKILL)
    return row


def _hung_up(row):
    os.kill(os.getpid(), signal.SIGHUP)
    return {"group": os.getpgid(0)}


def test_a_forked_dealt_map_loads_the_shards_another_worker_count_cached(monkeypatch):
    dataset = Dataset.from_dict({"value": list(range(3000))})
    coordinated_map(dataset, _double, desc="cached", num_proc=4, deal_rows=True)
    monkeypatch.setattr(os, "fork", _refuse)

    dealt = coordinated_map(dataset, _double, desc="cached", num_proc=2, deal_rows=True)

    assert dealt["doubled"] == [value * 2 for value in range(3000)]


def test_a_forked_dealt_map_raises_a_failed_shards_error_without_waiting_for_the_others():
    dataset = Dataset.from_dict({"value": list(range(3000))})
    start = time.monotonic()
    with pytest.raises(KeyError, match="row 0 refused"):
        coordinated_map(dataset, _fail_or_stall, desc="failing", num_proc=4, batched=True, deal_rows=True)
    assert time.monotonic() - start < 30


def test_a_forked_dealt_map_raises_a_killed_shard_without_mapping_it_again(monkeypatch):
    monkeypatch.setattr(multiprocess, "Pool", _refuse)
    dataset = Dataset.from_dict({"value": list(range(3000))})
    with pytest.raises(RuntimeError, match="killed by SIGKILL"):
        coordinated_map(dataset, _killed_at_row_zero, desc="killed", num_proc=4, deal_rows=True)


def test_a_forked_dealt_maps_processes_share_the_callers_group_and_the_signals_it_ignores():
    """As datasets' pool workers do: a kill of the caller's group reaches them, a hangup it ignores does not."""
    held = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        dataset = Dataset.from_dict({"value": list(range(3000))})
        mapped = coordinated_map(dataset, _hung_up, desc="hung up", num_proc=4, deal_rows=True)
    finally:
        signal.signal(signal.SIGHUP, held)
    assert set(mapped["group"]) == {os.getpgid(0)}


def _reap_children(signum, frame):
    """A supervisor's SIGCHLD handler: reaps whichever children have exited."""
    with contextlib.suppress(ChildProcessError):
        while os.waitpid(-1, os.WNOHANG)[0]:
            pass


@pytest.mark.parametrize("handler", [signal.SIG_IGN, _reap_children], ids=["ignored", "reaped-by-a-handler"])
def test_a_dealt_map_maps_whatever_sigchld_does(handler):
    held = signal.signal(signal.SIGCHLD, handler)
    try:
        dataset = Dataset.from_dict({"value": list(range(3000))})
        mapped = coordinated_map(dataset, _double, desc="sigchld", num_proc=4, deal_rows=True)
    finally:
        signal.signal(signal.SIGCHLD, held)
    assert mapped["doubled"] == [value * 2 for value in range(3000)]


def test_a_forked_dealt_map_leaves_tokenizers_parallelism_as_it_was(monkeypatch):
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "true")
    dataset = Dataset.from_dict({"value": list(range(3000))})
    coordinated_map(dataset, _double, desc="env", num_proc=4, deal_rows=True)
    assert os.environ["TOKENIZERS_PARALLELISM"] == "true"


def test_a_dealt_map_that_changes_the_row_count_raises():
    dataset = Dataset.from_dict({"value": list(range(3000))})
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


def test_a_workers_shard_of_a_read_through_pickles_only_its_own_index():
    """datasets pickles each worker's contiguous shard into its task: the index it carries stays the shard's size."""
    dataset = Dataset.from_dict({"value": list(range(1_000_000))})
    view = _read_through(dataset, np.arange(len(dataset))[::-1].copy(), "reversed")

    shard = view.shard(num_shards=100, index=7, contiguous=True)

    assert shard["value"][:2] == [929_999, 929_998]
    assert len(pickle.dumps(shard._indices)) < 2 * 8 * (1 << 16) + 8 * len(shard)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
