#!/usr/bin/env python
"""A multi-worker coordinated map under the fork start method hands its workers the callable by cache key, never by
pickle: a captured tokenizer would otherwise be pickled once, piped to every worker and rebuilt there."""

import multiprocess
import pytest
from datasets import Dataset

from halo.data.pipeline.coordinated_map import _require_forked_callable, coordinated_map


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


class _Unpicklable:
    """State a map captures that refuses pickling, as a stand-in for an expensive one."""

    offset = 10

    def __reduce__(self):
        raise AssertionError("the map pickled its callable for a forked worker")


@pytest.mark.skipif(multiprocess.get_start_method() != "fork", reason="the fork start method only")
def test_forked_workers_read_the_callable_from_memory():
    state = _Unpicklable()
    dataset = Dataset.from_dict({"value": list(range(40))})

    mapped = coordinated_map(dataset, lambda row: {"shifted": row["value"] + state.offset}, desc="fork", num_proc=4)

    assert mapped["shifted"] == [value + 10 for value in range(40)]


def test_a_worker_without_the_callable_fails_loud():
    with pytest.raises(RuntimeError, match="forked before the map built it"):
        _require_forked_callable("no-such-cache-key")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
