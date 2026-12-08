"""Rank-coordinated dataset map, filter, whole-dataset transform and pack: the load rank runs each operation to a
deterministic cache file and the others load it back. Set ``HF_DATASETS_CACHE`` to a directory all ranks share."""

import contextlib
import copy
import dataclasses
import functools
import glob
import inspect
import logging
import os
import shutil
import signal
import threading
import traceback
import types
import uuid
import weakref
from collections.abc import Callable
from typing import Any, NoReturn

import datasets
import multiprocess
import multiprocess.connection
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict, LargeList, List, load_from_disk
from datasets import Image as ImageFeature
from datasets import fingerprint as hf_fingerprint
from datasets.arrow_writer import ArrowWriter
from datasets.table import InMemoryTable
from multiprocess.reduction import ForkingPickler
from trl.data_utils import _pack_wrapped

from halo.checkpoint.atomic import staged_file
from halo.data.pipeline.bfd_packing import iter_packed_bfd
from halo.data.pipeline.map_cache_key import (
    map_cache_file_name,
    packed_cache_file_name,
    stamp_cache_key,
    transform_cache_name,
)
from halo.data.pipeline.map_column_types import (
    build_pinned_map_fn,
    build_typed_map_fn,
    has_json_columns,
    has_json_leaves,
    merge_retyped_columns,
)
from halo.data.pipeline.rejected_rows import (
    dataset_total_size,
    is_judged_in_arrow,
    is_valid_example,
    report_rejected_rows,
    valid_example_mask,
)
from halo.data.sources.dataset_cache import publish_cached_download
from halo.env import env_int, env_pinned
from halo.hardware import available_cpu_count
from halo.runtime.collectives import broadcast_from_rank0
from halo.runtime.consensus import store_join_recorded_failure
from halo.runtime.filesystem import fs_aware_makedirs, is_fs_load_rank
from halo.runtime.ranks import get_global_rank, get_local_world_size, is_local_main_process

logger = logging.getLogger(__name__)

# Where :func:`scratch_dataset_maps` redirects coordinated operations, for its block.
_scratch_cache_dir: str | None = None
# The live multi-worker map callables by cache key: a worker forked from this process finds its callable here.
_forked_callables: weakref.WeakValueDictionary = weakref.WeakValueDictionary()

# The rows TRL's ``pack_dataset`` packs as one unit: its batched map leaves ``batch_size`` at the datasets default.
_PACK_BATCH_ROWS = inspect.signature(Dataset.map).parameters["batch_size"].default
# How datasets' multi-worker map names each shard's cache file after its own.
_SHARD_SUFFIX = inspect.signature(Dataset.map).parameters["suffix_template"].default
# The stride a dealt map deals its rows by: at most this many workers each get whole residue classes. Fixed, so no
# host's worker count enters the cache key.
_DEAL_STRIDE = 1024
# Rows per chunk of an index table :func:`_read_through` builds.
_INDEX_CHUNK_ROWS = 1 << 16


def _pack_wrapped_with_document_lengths(examples: pa.Table, seq_length: int) -> pa.Table:
    """TRL's wrapped pack plus the ``seq_lengths`` its chunks lack: each row's pieces of the source documents, cut at
    document ends and at the chunk edge, summing to the row length."""
    packed = _pack_wrapped(examples, seq_length)
    document_ends = np.cumsum(pc.list_value_length(examples["input_ids"]).to_numpy(zero_copy_only=False))
    total = int(document_ends[-1]) if len(document_ends) else 0
    chunk_starts = np.arange(0, total, seq_length)
    # Unique drops the empty documents' repeated ends.
    cuts = np.unique(np.concatenate(([0], document_ends, chunk_starts, [total])))
    pieces = np.diff(cuts).astype(np.int32)
    row_of_piece = cuts[:-1] // seq_length
    offsets = np.concatenate(([0], np.cumsum(np.bincount(row_of_piece, minlength=len(chunk_starts))))).astype(np.int32)
    lengths = pa.ListArray.from_arrays(offsets, pa.array(pieces, type=pa.int32()))
    return packed.append_column("seq_lengths", lengths)


# The strategies TRL's per-batch packer packs on the map's workers.
_TRL_PACKERS = {"wrapped": _pack_wrapped_with_document_lengths}
# The best-fit-decreasing strategies packed in-process by :func:`iter_packed_bfd`, by their overflow handling.
BFD_OVERFLOW_BY_STRATEGY = {"bfd": "truncate", "bfd_split": "split"}


def dataset_num_proc_override() -> int | None:
    """``None`` while unset; below 1 raises."""
    name = "HALO_DATASET_NUM_PROC"
    override = env_int(name, None)
    if override is not None and override < 1:
        raise ValueError(
            f"{name}={override} is invalid: the num_proc override must be >= 1 "
            f"(use 1 to disable dataset-map multiprocessing)."
        )
    return override


def _resolve_dataset_num_proc() -> int:
    """Three quarters of the CPUs this process may use, at most 64. The load rank runs a coordinated operation while
    its node's other ranks wait and read its cache files back; those ranks compute only on a per-rank key (a
    pre-sharded load), sharing the count then."""
    override = dataset_num_proc_override()
    if override is not None:
        return override
    # max(1, ...): datasets reads 0 as "no multiprocessing" on some paths and rejects it on others.
    return max(1, min(available_cpu_count() * 3 // 4, 64))


DATASET_NUM_PROC = _resolve_dataset_num_proc()


def resolve_map_num_proc(configured: int | None) -> int:
    """Unset means the toolkit default, not 1 worker."""
    return configured or DATASET_NUM_PROC


def _maps_in_workers(num_proc: int | None) -> bool:
    """At 1 or below ``datasets`` gets ``None`` and maps in process."""
    return num_proc is not None and num_proc > 1


def datasets_cache_dir() -> str:
    return os.environ.get("HF_DATASETS_CACHE") or str(datasets.config.HF_DATASETS_CACHE)


def ensure_cache_dir() -> str:
    """COLLECTIVE: :func:`datasets_cache_dir` (inside :func:`scratch_dataset_maps`, its staging dir), so a read-only or
    full volume raises on every rank."""
    cache_dir = _scratch_cache_dir or datasets_cache_dir()
    fs_aware_makedirs(cache_dir, writer_rank=is_local_main_process)
    return cache_dir


def reject_self_capturing_fn(func: Callable, num_proc: int | None, operation: str) -> None:
    """Refuse a bound method as a multi-worker map callable: at ``num_proc > 1`` dill pickles its whole ``self``
    graph to every worker, the model and under EP the unpicklable process groups included."""
    if not _maps_in_workers(num_proc):
        return
    target = func.func if isinstance(func, functools.partial) else func
    if inspect.ismethod(target):
        owner = type(getattr(target, "__self__", None)).__name__
        raise TypeError(
            f"{operation} got the bound method {owner}.{target.__name__} with num_proc={num_proc}. "
            f"Every worker would pickle its `self` — including the model and, under EP, the DeepEP/"
            f"NCCL process groups. Use a module-level function and pass its state via fn_kwargs."
        )


def _load_map_callable(payload: bytes, cache_key: str) -> Callable:
    """The bare callable a :class:`_PickledOnceCallable` pickled; ``cache_key`` only enters the fingerprint."""
    return ForkingPickler.loads(payload)


def _require_forked_callable(cache_key: str) -> Callable:
    """The bare callable of the :class:`_PickledOnceCallable` this forked worker inherited under ``cache_key``."""
    wrapper = _forked_callables.get(cache_key)
    if wrapper is None:
        raise RuntimeError(
            f"A map worker holds no callable for {cache_key}: its pool was forked before the map built it. "
            f"Start the pool inside the map, as datasets does, or use a start method other than fork."
        )
    return wrapper._fn


def _forks_workers() -> bool:
    """Whether ``multiprocess`` starts workers by fork, read without pinning its default context."""
    return (multiprocess.get_start_method(allow_none=True) or multiprocess.get_all_start_methods()[0]) == "fork"


def supports_forked_children() -> bool:
    """Whether this process may fork children and wait for them itself: ``multiprocess`` starts workers by fork and
    SIGCHLD has its default action, as ignored the kernel reaps a child before its parent's wait can, and caught a
    handler that reaps may take it first."""
    return _forks_workers() and signal.getsignal(signal.SIGCHLD) == signal.SIG_DFL


def resolve_picklable_error(error: BaseException) -> BaseException:
    """``error`` when ``ForkingPickler`` rebuilds it, else a ``RuntimeError`` naming its type and message, so a
    process reporting its failure to its parent never has it hidden behind the parent's unpickling error."""
    try:
        ForkingPickler.loads(ForkingPickler.dumps(error))
    except Exception:
        return RuntimeError(f"{type(error).__name__}: {error}")
    return error


class _PickledOnceCallable:
    """A multi-worker map callable that pickles itself once: ``datasets`` pickles the callable into each task serially,
    about a second each for a captured tokenizer. Under the fork start method a worker, forked inside the map after
    this registers, reads it from memory by ``cache_key`` instead. ``cache_key`` rides along so the fingerprint
    ``datasets`` takes, which holds no helper's source, changes with the cache name."""

    def __init__(self, fn: Callable, fn_kwargs: dict | None, cache_key: str):
        self._fn = functools.partial(fn, **fn_kwargs) if fn_kwargs else fn
        self._cache_key = cache_key
        self._payload: bytes | None = None
        _forked_callables[cache_key] = self

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)

    def __reduce__(self):
        if _forks_workers():
            return _require_forked_callable, (self._cache_key,)
        if self._payload is None:
            # The pickler the pool's task queue uses, so a worker rebuilds what a per-task pickle would carry.
            self._payload = bytes(ForkingPickler.dumps(self._fn))
        return _load_map_callable, (self._payload, self._cache_key)


def _remove_columns_by_split(
    dataset: DatasetDict, remove_columns: str | list[str] | None
) -> dict[str, list[str]] | None:
    """Each split's own list where a split lacks a column another split holds, a source's schemas not matching; None
    where the one list fits every split. A column no split holds stays listed, for ``datasets`` to refuse the typo."""
    if not remove_columns:
        return None
    listed = [remove_columns] if isinstance(remove_columns, str) else remove_columns
    held = set().union(*(split.column_names for split in dataset.values()))
    by_split = {
        name: [column for column in listed if column in split.column_names or column not in held]
        for name, split in dataset.items()
    }
    return None if all(len(columns) == len(listed) for columns in by_split.values()) else by_split


def _split_map_work(
    dataset: DatasetDict,
    fns: dict[str, Callable],
    remove_columns: dict[str, str | list[str] | None],
    desc: str | None,
    op_kwargs: dict,
) -> Callable[..., DatasetDict]:
    """``DatasetDict.map`` per split, each with its own function and columns to remove, as
    :func:`coordinated_dataset_operation` work. Not ``Dataset.map``, whose ``on_mixed_types`` default turns a mixed-type
    column into JSON where ``DatasetDict.map`` raises."""
    map_kwargs = {key: value for key, value in op_kwargs.items() if key != "remove_columns"}
    return lambda cache_file_names, **kwargs: DatasetDict(
        {
            name: DatasetDict({name: split}).map(
                fns[name],
                remove_columns=remove_columns[name],
                cache_file_names={name: cache_file_names[name]},
                desc=desc,
                **map_kwargs,
                **kwargs,
            )[name]
            for name, split in dataset.items()
        }
    )


def _operation_work(
    operation: str, dataset: Dataset | DatasetDict, fn: Callable, desc: str | None, op_kwargs: dict
) -> Callable[..., Dataset | DatasetDict]:
    """``datasets``' own map or filter of ``fn`` as :func:`coordinated_dataset_operation` work. A ``DatasetDict`` whose
    splits differ in the columns ``remove_columns`` lists maps per split."""
    if operation == "map" and isinstance(dataset, DatasetDict):
        by_split = _remove_columns_by_split(dataset, op_kwargs.get("remove_columns"))
        if by_split is not None:
            return _split_map_work(dataset, dict.fromkeys(dataset, fn), by_split, desc, op_kwargs)
    run_operation = getattr(dataset, operation)
    return lambda **kwargs: run_operation(fn, desc=desc, **op_kwargs, **kwargs)


def _typed_map_work(
    dataset: Dataset | DatasetDict, fn: Callable, desc: str | None, op_kwargs: dict, operation_name: str
) -> Callable[..., Dataset | DatasetDict]:
    """The map as :func:`coordinated_dataset_operation` work over a dataset with a ``Json``-bearing column: each split
    maps ``fn`` typed by its own such columns (:func:`build_typed_map_fn`), then :func:`merge_retyped_columns`."""
    remove_columns = op_kwargs.get("remove_columns")
    typed = functools.partial(
        build_typed_map_fn,
        fn,
        batched=op_kwargs.get("batched", False),
        writer_batch_size=op_kwargs.get("writer_batch_size"),
        operation=operation_name,
    )
    if isinstance(dataset, Dataset):
        run = _operation_work("map", dataset, typed(dataset.features, remove_columns), desc, op_kwargs)
    else:
        by_split = _remove_columns_by_split(dataset, remove_columns) or dict.fromkeys(dataset, remove_columns)
        fns = {name: typed(split.features, by_split[name]) for name, split in dataset.items()}
        run = _split_map_work(dataset, fns, by_split, desc, op_kwargs)
    return lambda **kwargs: merge_retyped_columns(run(**kwargs), operation_name)


def _undecoded_image_feature(feature: Any) -> Any:
    """``feature`` with each ``Image`` in it read as stored; one with a ``mode`` stays decoded, as its decode converts."""
    if isinstance(feature, ImageFeature):
        return ImageFeature(decode=False) if feature.decode and feature.mode is None else feature
    if isinstance(feature, dict):
        return type(feature)({name: _undecoded_image_feature(field) for name, field in feature.items()})
    if isinstance(feature, List | LargeList):
        return dataclasses.replace(feature, feature=_undecoded_image_feature(feature.feature))
    return feature


def _with_undecoded_images(dataset: Dataset | DatasetDict) -> Dataset | DatasetDict:
    """``dataset`` handing a map each ``Image`` value as stored, ``{"bytes", "path"}``, its Arrow data shared."""
    if isinstance(dataset, DatasetDict):
        return DatasetDict({name: _with_undecoded_images(split) for name, split in dataset.items()})
    # How Dataset.cast_column switches a decode flag; its cast of a list of images would rewrite the whole dataset.
    view = copy.deepcopy(dataset)
    view.info.features = _undecoded_image_feature(dataset.features)
    return view


def _read_through(dataset: Dataset, positions: np.ndarray, transform: str) -> Dataset:
    """``dataset.select(positions)``, its index table built in Arrow and composed with any indices mapping
    ``dataset`` has: datasets' select walks the positions as Python ints, gigabytes at a hundred million rows. The
    table is chunked so a worker's contiguous shard of it pickles only its own chunks, not the whole index."""
    if dataset.list_indexes():
        raise ValueError(f"Cannot read {transform} through a dataset with attached indexes {dataset.list_indexes()}.")
    indices = positions.astype(np.uint64)
    if dataset._indices is not None:
        indices = dataset._indices.column(0).to_numpy()[positions]
    # An Arrow slice pickles its parent's whole buffer, so each chunk wraps its own numpy range instead.
    chunks = [
        pa.array(indices[start : start + _INDEX_CHUNK_ROWS]) for start in range(0, len(indices), _INDEX_CHUNK_ROWS)
    ]
    selected = Dataset(
        dataset.data,
        info=dataset.info.copy(),
        split=dataset.split,
        indices_table=InMemoryTable(pa.table({"indices": pa.chunked_array(chunks, type=pa.uint64())})),
        fingerprint=hf_fingerprint.Hasher.hash([dataset._fingerprint, transform]),
    )
    selected.set_format(
        dataset._format_type,
        columns=dataset._format_columns,
        output_all_columns=dataset._output_all_columns,
        **dataset._format_kwargs,
    )
    return selected


def _dealing_order(num_rows: int, stride: int) -> np.ndarray:
    """The rows reordered for a multi-worker map: every ``stride``-th row from each start, start by start. datasets
    gives each worker a contiguous shard of this order, a run of about ``stride / workers`` residue classes that each
    span the split, so no stretch of long documents sets the map's wall time."""
    return np.concatenate([np.arange(start, num_rows, stride) for start in range(stride)])


def _dealt_positions(num_rows: int, stride: int) -> np.ndarray:
    """Where each row sits in :func:`_dealing_order`: its inverse permutation, in closed form."""
    rows = np.arange(num_rows)
    starts = np.cumsum([0, *((num_rows - start + stride - 1) // stride for start in range(stride - 1))])
    return starts[rows % stride] + rows // stride


def _process_end(status: int) -> str:
    """How a reaped process ended, from its wait status."""
    code = os.waitstatus_to_exitcode(status)
    if code >= 0:
        return f"exited with code {code}"
    killer = " (most often by the out-of-memory killer)" if code == -signal.SIGKILL else ""
    return f"was killed by {signal.Signals(-code).name}{killer}"


def _exit_at_end_of_file(fd: int) -> None:
    os.read(fd, 1)  # nothing is written to it: returns once every write end is closed
    os._exit(1)


def _run_fork_tree(
    dataset: Dataset, fn: Callable, op_kwargs: dict, num_proc: int, cache_file_name: str, pipes: list[tuple[int, int]]
) -> NoReturn:
    """The root of :func:`_shards_mapped_in_fork_tree`'s tree; never returns. A process's failure, its own or a
    child's death by a signal, is printed and pickled to its rank's pipe; every process exits once the caller closes
    its end of the last pipe."""
    code, rank, count, children = 1, 0, num_proc, []
    try:
        os.close(pipes[-1][1])
        while count > 1:
            child = os.fork()
            if child == 0:
                rank, count, children = rank + count - count // 2, count // 2, []
            else:
                children.append(child)
                count -= count // 2
        for _, write in pipes[:rank] + pipes[rank + 1 : -1]:
            os.close(write)
        threading.Thread(target=_exit_at_end_of_file, args=(pipes[-1][0],), daemon=True).start()
        datasets.disable_progress_bars()
        suffix = op_kwargs.get("suffix_template", _SHARD_SUFFIX).format(rank=rank, num_proc=num_proc)
        prefix, extension = os.path.splitext(cache_file_name)
        shard = dataset.shard(num_shards=num_proc, index=rank, contiguous=True)
        shard.map(fn, **op_kwargs, cache_file_name=prefix + suffix + extension)
        code = 0
        for child in children:
            status = os.waitpid(child, 0)[1]
            if os.WIFSIGNALED(status):
                raise RuntimeError(f"A process mapping a shard into {cache_file_name} {_process_end(status)}.")
            code = code or os.waitstatus_to_exitcode(status)
    except BaseException as error:
        code = 1
        traceback.print_exc()
        report = ForkingPickler.dumps(resolve_picklable_error(error))
        with open(pipes[rank][1], "wb", closefd=False) as pipe:
            pipe.write(report)
    finally:
        os._exit(code)


@contextlib.contextmanager
def _shards_mapped_in_fork_tree(
    dataset: Dataset, fn: Callable, op_kwargs: dict, num_proc: int | None, cache_file_name: str
):
    """Maps each contiguous shard datasets' multi-worker map would, in a forked process of its own, into the cache
    file that map then loads, and enters once all are reaped. datasets forks its workers one by one, most of a second
    each on a slow fork; here each process forks half its shards to a child before mapping its own, so the forks run
    log2-deep. Raises a failed shard's error once the tree is stopped. Forks nothing where
    :func:`supports_forked_children` does not hold, for an in-process or ``with_rank`` map, or while a shard set of
    any worker count is cached, which datasets' map loads."""
    # datasets' pool copes with an ignored or caught SIGCHLD, which the fork tree's own waits cannot.
    if not (supports_forked_children() and _maps_in_workers(num_proc) and not op_kwargs.get("with_rank")):
        yield
        return
    num_proc = min(num_proc, len(dataset))
    prefix, extension = os.path.splitext(cache_file_name)
    # datasets' map sets this for its workers and restores it only around its own pool.
    with env_pinned("TOKENIZERS_PARALLELISM", "false"):
        if glob.glob(f"{glob.escape(prefix)}*{extension}"):
            yield
            return
        pipes, held, root = [], [], None
        try:
            for _ in range(num_proc + 1):  # a report pipe per shard, so none interleave, then the tree's lifeline
                pipes.append(os.pipe())
                held.extend(pipes[-1])
            root = os.fork()
            if root == 0:
                _run_fork_tree(dataset, fn, op_kwargs, num_proc, cache_file_name, pipes)
            for _, write in pipes[:-1]:
                os.close(write)
                held.remove(write)
            pending = [read for read, _ in pipes[:-1]]
            while pending:
                ready = multiprocess.connection.wait(pending)[0]
                pending.remove(ready)
                if report := b"".join(iter(functools.partial(os.read, ready, 1 << 16), b"")):
                    raise ForkingPickler.loads(report)
            status, root = os.waitpid(root, 0)[1], None
        finally:
            for fd in held:  # closing the lifeline stops what is left of the tree
                os.close(fd)
            if root:
                with contextlib.suppress(ChildProcessError):
                    os.waitpid(root, 0)
        if status:
            raise RuntimeError(f"The process mapping shards into {cache_file_name} {_process_end(status)}.")
        yield


def _dealt_map_work(
    dataset: Dataset, fn: Callable, desc: str | None, op_kwargs: dict, operation_name: str
) -> Callable[..., Dataset]:
    """datasets' map of ``fn`` over ``dataset``'s rows dealt by :data:`_DEAL_STRIDE`, as
    :func:`coordinated_dataset_operation` work: its output reads back in the input's order through an indices mapping.
    Raises when the map does not write one row per input row, as no order could be given back."""

    def run(**kwargs) -> Dataset:
        dealt = _read_through(dataset, _dealing_order(len(dataset), _DEAL_STRIDE), f"dealt by {_DEAL_STRIDE}")
        with _shards_mapped_in_fork_tree(dealt, fn, op_kwargs, kwargs["num_proc"], kwargs["cache_file_name"]):
            mapped = dealt.map(fn, desc=desc, **op_kwargs, **kwargs)
        if len(mapped) != len(dataset):
            raise ValueError(
                f"{operation_name} deals its rows (deal_rows=True) and wrote {len(mapped)} rows for {len(dataset)}: "
                f"a dealt map writes one row per input row. Map without deal_rows."
            )
        return _read_through(mapped, _dealt_positions(len(dataset), _DEAL_STRIDE), "dealt back")

    return run


def _cached_map_or_filter(
    operation: str,
    dataset: Dataset | DatasetDict,
    fn: Callable,
    desc: str | None,
    num_proc: int,
    op_kwargs: dict,
    cache_key_extras: dict | None = None,
    decode_images: bool = True,
    deal_rows: bool = False,
) -> Dataset | DatasetDict:
    """Shared body of the map and filter seams, so they cannot drift on which kwargs they refuse, which callables they
    reject or what enters the cache name."""
    operation_name = f"{operation} operation ({desc})" if desc else f"{operation} operation"
    if not decode_images and op_kwargs.get("features") is None:
        raise ValueError(
            f"{operation_name} reads images undecoded (decode_images=False) without features=: its output would type "
            f"each image column it passes on as the undecoded input does, and every later reader would get "
            f"{{'bytes', 'path'}} dicts. Pass features= with every output column's type."
        )
    # Execution knobs coordinated_dataset_operation sets itself: the on-disk cache is the cross-rank transport.
    owned = sorted(set(op_kwargs) & {"keep_in_memory", "load_from_cache_file"})
    if owned:
        raise TypeError(
            f"{operation_name} does not accept {owned}: coordinated dataset operations own these "
            f"execution knobs, so the value would be ignored. Drop them; the worker count is the "
            f"op's own num_proc parameter."
        )
    reject_self_capturing_fn(fn, num_proc, operation_name)
    if deal_rows and op_kwargs.get("with_indices"):
        raise ValueError(
            f"{operation_name} deals its rows (deal_rows=True) and reads their indices (with_indices=True): a dealt "
            f"row's index is its place in the deal. Drop one of the two."
        )
    # A map given ``features`` types every column by them.
    pinned = op_kwargs.get("features") if operation == "map" else None
    json_typed = operation == "map" and pinned is None and has_json_columns(dataset)
    json_pinned = pinned is not None and has_json_leaves(pinned)
    # The cache holds a dealt map's rows in dealt order, so the deal keys it.
    dealt = (
        deal_rows
        and isinstance(dataset, Dataset)
        and len(dataset) > _DEAL_STRIDE
        and not json_typed
        and _maps_in_workers(num_proc)
    )
    if dealt:
        cache_key_extras = {**(cache_key_extras or {}), "dealt_by": _DEAL_STRIDE}
    cache_file_name = map_cache_file_name(
        operation,
        fn,
        dataset,
        desc,
        op_kwargs,
        cache_key_extras=cache_key_extras,
        json_typed=json_typed or json_pinned,
        decode_images=decode_images,
    )
    # Wrapped after the naming, which reads the bare callable's source and closure. A coroutine function stays bare:
    # datasets' map and filter pick their async path off the callable they are handed.
    if _maps_in_workers(num_proc) and not inspect.iscoroutinefunction(fn):
        fn = _PickledOnceCallable(fn, op_kwargs.pop("fn_kwargs", None), cache_file_name)

    source = dataset if decode_images else _with_undecoded_images(dataset)
    if json_pinned:
        fn = build_pinned_map_fn(fn, pinned, batched=op_kwargs.get("batched", False))
    if json_typed:
        work = _typed_map_work(source, fn, desc, op_kwargs, operation_name)
    elif dealt:
        work = _dealt_map_work(source, fn, desc, op_kwargs, operation_name)
    else:
        work = _operation_work(operation, source, fn, desc, op_kwargs)

    return coordinated_dataset_operation(
        work,
        dataset=dataset,
        operation_name=operation_name,
        num_proc=num_proc,
        cache_file_name=cache_file_name,
    )


def coordinated_map(
    dataset: Dataset | DatasetDict,
    map_fn: Callable,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    cache_key_extras: dict | None = None,
    decode_images: bool = True,
    deal_rows: bool = False,
    **map_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: a deterministically-cached ``dataset.map``; ``cache_key_extras`` keys the output-affecting tunables
    the function's source and closure do not show. ``decode_images=False`` hands ``map_fn`` each ``Image`` value as
    stored, ``{"bytes", "path"}``, so an image it passes on keeps its encoded bytes; it needs ``features`` pinned.
    ``deal_rows=True``, for a map that writes one row per input row whatever rows share its batch, and reads no row
    index, deals a multi-worker map's rows to the workers in turn, so each samples the whole split; the output reads
    back through an indices mapping. A ``DatasetDict`` or a Json-typed input is mapped undealt."""
    return _cached_map_or_filter(
        "map", dataset, map_fn, desc, num_proc, map_kwargs, cache_key_extras, decode_images, deal_rows
    )


def coordinated_filter(
    dataset: Dataset | DatasetDict,
    filter_fn: Callable,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    **filter_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: a deterministically-cached ``dataset.filter``."""
    return _cached_map_or_filter("filter", dataset, filter_fn, desc, num_proc, filter_kwargs)


def _keep_valid_rows(dataset: Dataset, filter_field: str) -> Dataset:
    """The rows :func:`valid_example_mask` keeps, judged in one pass over ``dataset``'s own table and read through its
    indices mapping, so no batch is gathered into the split's order; ``dataset`` itself when it keeps every row."""
    keep = valid_example_mask(dataset.data.table, filter_field)
    if dataset._indices is not None:
        keep = keep[dataset._indices.column(0).to_numpy()]
    return dataset if keep.all() else _read_through(dataset, np.flatnonzero(keep), f"valid {filter_field} rows")


def coordinated_filter_valid_rows(
    dataset: Dataset | DatasetDict,
    filter_field: str = "input_ids",
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
) -> Dataset | DatasetDict:
    """COLLECTIVE: :func:`coordinated_filter` dropping the rejection rows (:func:`is_valid_example`), keeping the
    input's format. A split of integer-list ids is judged in Arrow in-process (:func:`_keep_valid_rows`): no id
    becomes a Python object, and the verdicts cost milliseconds per hundred thousand rows, far less than starting a
    worker pool. Any other split is judged row by row on ``num_proc`` workers, from its decoded values."""
    if isinstance(dataset, DatasetDict):
        return DatasetDict(
            {
                name: coordinated_filter_valid_rows(split, filter_field, desc, num_proc)
                for name, split in dataset.items()
            }
        )
    if not is_judged_in_arrow(dataset.data.schema, filter_field):
        return coordinated_filter(
            dataset, functools.partial(is_valid_example, filter_field=filter_field), desc=desc, num_proc=num_proc
        )
    # Every rank judges for itself, in memory; run_load_rank_first fills no cache here, it only makes the joins
    # coordinated_filter makes, so ranks whose splits take either branch stay in step.
    ensure_cache_dir()
    operation_name = f"filter operation ({desc})" if desc else "filter operation"
    kept = run_load_rank_first(functools.partial(_keep_valid_rows, dataset, filter_field), operation_name)
    if kept is not dataset:
        stamp_cache_key(
            kept, map_cache_file_name("filter", valid_example_mask, dataset, desc, {"field": filter_field})
        )
    return kept


def _run_or_record(work: Callable[[], Any], label: str) -> tuple[Any, BaseException | None]:
    """``(result, failure)``, any ``BaseException`` recorded: a rank-local raise would strand the peers in the join
    that follows, which raises it on every rank."""
    logger.info(f"{label}...")
    try:
        result = work()
    except BaseException as e:
        return None, e
    logger.info(f"{label} completed")
    return result, None


def _reject_operation_failure(failure: BaseException | None, operation_name: str) -> None:
    """COLLECTIVE (store join): the failing rank re-raises its own exception, whose type callers rely on, the peers a
    ``RuntimeError`` with the cause. The store carries the join, since peers wait out the writer's whole map."""
    store_join_recorded_failure("dataset_op", failure, f"Dataset operation {operation_name!r}")


def run_load_rank_first(work: Callable[[], Any], operation_name: str) -> Any:
    """COLLECTIVE (two store joins): run ``work`` on the load rank first, then every other rank, for work whose first
    run fills a cache. A failure in either phase raises on every rank. Never call it inside a main-first block, which
    would hold the peers outside both joins."""
    global_rank = get_global_rank()
    is_main = is_fs_load_rank()
    result, failure = None, None
    if is_main:
        result, failure = _run_or_record(work, f"[{operation_name}] Main (rank {global_rank})")
    _reject_operation_failure(failure, operation_name)
    if not is_main:
        result, failure = _run_or_record(work, f"[{operation_name}] Rank {global_rank} from the main rank's output")
    _reject_operation_failure(failure, operation_name)
    return result


def coordinated_dataset_operation(
    operation_fn: Callable,
    dataset: Dataset | DatasetDict,
    operation_name: str,
    num_proc: int | None,
    cache_file_name: str,
) -> Dataset | DatasetDict:
    """COLLECTIVE: run a dataset op under :func:`run_load_rank_first` into ``cache_file_name``, which other ranks load.
    In a main-first block ``ensure_cache_dir``'s barrier would run on the main rank alone, skewing the store joins."""
    cache_dir = ensure_cache_dir()

    # A follower computes only on a per-rank key, when all the node's followers map at once, so each takes its share.
    if _maps_in_workers(num_proc) and not is_fs_load_rank():
        num_proc = max(1, num_proc // get_local_world_size())
    # None, not 1: HF still spawns a subprocess at num_proc=1.
    effective_num_proc = num_proc if _maps_in_workers(num_proc) else None
    operation_kwargs = {"num_proc": effective_num_proc, "load_from_cache_file": True}

    if isinstance(dataset, DatasetDict):
        split_cache_names = {split: cache_file_name.replace(".arrow", f"_{split}.arrow") for split in dataset}
        operation_kwargs["cache_file_names"] = {
            split: os.path.join(cache_dir, name) for split, name in split_cache_names.items()
        }
    else:
        operation_kwargs["cache_file_name"] = os.path.join(cache_dir, cache_file_name)

    result = run_load_rank_first(functools.partial(operation_fn, **operation_kwargs), operation_name)

    # HF's _fingerprint/cache_files diverge between writer and loader ranks, so stamp a rank-stable key.
    if isinstance(dataset, DatasetDict):
        for split, split_ds in result.items():
            stamp_cache_key(split_ds, split_cache_names[split])
    else:
        stamp_cache_key(result, cache_file_name)

    return result


@contextlib.contextmanager
def scratch_dataset_maps(staging_dir: str):
    """Every map inside the block writes under ``staging_dir``, removed on exit, including maps that would otherwise
    sit in the process-lifetime ``$TMPDIR/hf_datasets-*`` (``datasets`` has no setting, so its module-level holder is
    swapped). For work no later run re-reads, done by one process: other ranks would key elsewhere."""
    global _scratch_cache_dir
    caching = datasets.is_caching_enabled()
    held_temp_dir, held_cache_dir = hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES, _scratch_cache_dir
    os.makedirs(staging_dir)
    hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES = types.SimpleNamespace(name=staging_dir)
    _scratch_cache_dir = staging_dir
    datasets.disable_caching()
    try:
        yield
    finally:
        if caching:
            datasets.enable_caching()
        hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES = held_temp_dir
        _scratch_cache_dir = held_cache_dir
        try:
            shutil.rmtree(staging_dir)
        except OSError as exc:  # never in place of the block's own error
            logger.warning(f"Could not remove the dataset-preparation staging directory {staging_dir}: {exc}")


def coordinated_dataset_transform(
    dataset: Dataset,
    transform: Callable[[], Dataset],
    operation_name: str,
    cache_key_extras: dict,
) -> Dataset:
    """COLLECTIVE: run a transform that cannot take a cache file (TRL's ``_prepare_dataset``, whose maps key random
    fingerprints) once per filesystem scope, publishing it for other ranks and later runs. ``transform`` runs on the
    load rank alone, so it issues no collective."""
    run_token = broadcast_from_rank0(uuid.uuid4().hex)
    target = os.path.join(
        ensure_cache_dir(), transform_cache_name(operation_name, dataset, cache_key_extras, run_token)
    )

    def prepare_into(tmp_path: str) -> None:
        # Named like the publish's own temp dirs, so its stale-publish reaper collects one a crash left.
        with scratch_dataset_maps(f"{target}.tmp-{uuid.uuid4().hex}"):
            transform().save_to_disk(tmp_path)

    def publish_and_load() -> Dataset:
        publish_cached_download(
            target,
            f"{target}.lock",
            operation_name,
            prepare_into,
            live_fingerprint=None,
            fresh_fingerprint=lambda: None,
        )
        return load_from_disk(target)

    result = run_load_rank_first(publish_and_load, operation_name)
    stamp_cache_key(result, os.path.basename(target))
    return result


def coordinated_map_and_filter(
    dataset: Dataset | DatasetDict,
    process_fn: Callable,
    filter_field: str = "input_ids",
    num_proc: int = DATASET_NUM_PROC,
    remove_columns: list[str] | None = None,
    desc: str | None = None,
    cache_key_extras: dict | None = None,
    **map_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: :func:`coordinated_map`, given ``map_kwargs`` too, then a filter dropping the rejection rows."""
    original_size = dataset_total_size(dataset)

    processed = coordinated_map(
        dataset,
        process_fn,
        desc=desc,
        num_proc=num_proc,
        remove_columns=remove_columns,
        cache_key_extras=cache_key_extras,
        **map_kwargs,
    )

    filtered = coordinated_filter_valid_rows(
        processed, filter_field, desc=f"filtering rejected {filter_field}", num_proc=num_proc
    )

    report_rejected_rows(original_size, dataset_total_size(filtered), f"processing (checked via {filter_field})")
    return filtered


def _pack_batches(batch_starts: pa.Table, rows: Dataset, seq_length: int, strategy: str) -> pa.Table:
    """Packed rows of each ``_PACK_BATCH_ROWS``-row batch from a ``batch_start``, packed alone as in TRL's map."""
    packer = _TRL_PACKERS[strategy]
    starts = batch_starts.column("batch_start").to_pylist()
    return pa.concat_tables([packer(rows[start : start + _PACK_BATCH_ROWS], seq_length) for start in starts])


def _pack_bfd_in_process(documents: Dataset, seq_length: int, overflow: str, cache_file_name: str) -> Dataset:
    """TRL's batched best-fit-decreasing pack of ``documents`` into ``cache_file_name`` (reused when it exists), packed
    in-process by :func:`iter_packed_bfd`: binning reads only row lengths, so a worker pool would cost more to start
    than the pack. The file is written beside its name and moved in whole."""
    if not os.path.exists(cache_file_name):
        positions = None if documents._indices is None else documents._indices.column(0).to_numpy()
        groups = iter_packed_bfd(
            documents.data.table, seq_length, _PACK_BATCH_ROWS, positions, on_seq_length_overflow=overflow
        )
        with (
            staged_file(*os.path.split(cache_file_name), durable=False) as staged,
            ArrowWriter(path=str(staged)) as writer,
        ):
            for group in groups:
                writer.write_table(group)
            writer.finalize()
    return Dataset.from_file(cache_file_name)


def coordinated_pack(
    dataset: Dataset,
    seq_length: int,
    strategy: str = "bfd",
    split: str = "train",
    num_proc: int = DATASET_NUM_PROC,
) -> Dataset:
    """COLLECTIVE: TRL's ``pack_dataset`` into a deterministic cache file the other ranks reuse, its rows TRL's
    single-process pack's. A best-fit-decreasing strategy packs in-process (:func:`_pack_bfd_in_process`); ``wrapped``
    packs whole batches on ``num_proc`` workers. The packed rows carry no ``attention_mask``: the packing collator
    builds its own and drops it."""
    strategies = sorted({*_TRL_PACKERS, *BFD_OVERFLOW_BY_STRATEGY})
    if strategy not in strategies:
        raise ValueError(f"Invalid packing strategy {strategy!r}: TRL packs with one of {strategies}.")
    operation_name = f"packing the {split} split"
    documents = dataset.remove_columns("attention_mask") if "attention_mask" in dataset.column_names else dataset
    # Wrapped rows once packed without ``seq_lengths``: a distinct name never serves those.
    cache_strategy = "wrapped_documents" if strategy == "wrapped" else strategy
    cache_file_name = packed_cache_file_name(documents, cache_strategy, seq_length, split)
    # Workers split the map's input contiguously at any boundary, so its rows are the batches, never the documents.
    batch_starts = Dataset.from_dict({"batch_start": list(range(0, len(dataset), _PACK_BATCH_ROWS))})
    num_proc = max(1, min(num_proc, len(batch_starts)))  # no idle worker, and no datasets warning about one
    pack = functools.partial(
        _pack_batches, rows=documents.with_format("arrow"), seq_length=seq_length, strategy=strategy
    )
    if _maps_in_workers(num_proc):
        pack = _PickledOnceCallable(pack, None, cache_file_name)

    def pack_rows(**operation_kwargs) -> Dataset:
        if not len(dataset):  # inside the work, so a rank's empty shard raises on every rank
            raise ValueError(f"Cannot pack the {split} split: it has no rows.")
        if strategy in BFD_OVERFLOW_BY_STRATEGY:
            overflow = BFD_OVERFLOW_BY_STRATEGY[strategy]
            return _pack_bfd_in_process(documents, seq_length, overflow, operation_kwargs["cache_file_name"])
        return batch_starts.with_format("arrow").map(
            pack, batched=True, batch_size=1, remove_columns=["batch_start"], desc=operation_name, **operation_kwargs
        )

    packed = coordinated_dataset_operation(
        pack_rows, dataset=dataset, operation_name=operation_name, num_proc=num_proc, cache_file_name=cache_file_name
    )
    # TRL's own restore: the input's format, its format columns joined by the ones the packer added.
    source_format = documents.format
    added = [name for name in packed.column_names if name not in documents.column_names]
    return packed.with_format(
        source_format["type"],
        columns=source_format["columns"] + added,
        output_all_columns=source_format["output_all_columns"],
        **source_format["format_kwargs"],
    )
