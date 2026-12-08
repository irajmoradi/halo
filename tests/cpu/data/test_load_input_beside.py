"""``load_input_beside`` hands back the split set an in-process load returns and raises when its loading process
fails or dies."""

import logging
import os
import signal
import sys
import types

import multiprocess
import pytest
from datasets import Dataset

from halo.data.preprocessed import prepare_dataset_tool


class _KeywordBuiltError(Exception):
    """Pickles as its message alone and so cannot be rebuilt, as ``httpx.HTTPStatusError`` cannot."""

    def __init__(self, message: str, *, status: int):
        super().__init__(message)
        self.status = status


def test_the_input_loaded_beside_is_the_one_loaded_in_process(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    source = tmp_path / "raw.parquet"
    Dataset.from_dict({"text": ["a", "bb", "ccc"]}).to_parquet(source)
    args = types.SimpleNamespace(input=str(source), test_size=None)

    other, beside = prepare_dataset_tool.load_input_beside(args, lambda: "tokenizer")
    in_process = prepare_dataset_tool.load_input_dataset(args)

    assert other == "tokenizer"
    assert beside["train"]._fingerprint == in_process["train"]._fingerprint
    assert beside["train"].cache_files == in_process["train"].cache_files
    assert beside["train"]["text"] == ["a", "bb", "ccc"]


def test_a_failed_or_dead_loading_process_raises(monkeypatch):
    args = types.SimpleNamespace(input="in", test_size=None)

    def _refuse(_args):
        raise FileNotFoundError("no such input")

    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _refuse)
    with pytest.raises(FileNotFoundError, match="no such input"):
        prepare_dataset_tool.load_input_beside(args, lambda: None)

    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", lambda _args: os._exit(3))
    with pytest.raises(RuntimeError, match="exited with code 3"):
        prepare_dataset_tool.load_input_beside(args, lambda: None)


def test_a_failed_loading_process_prints_the_cause_its_report_drops(monkeypatch, capfd):
    def _refuse(_args):
        try:
            raise OSError("corrupt data page")
        except OSError as error:
            raise ValueError("generating the train split failed") from error

    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _refuse)
    with pytest.raises(ValueError, match="generating the train split failed"):
        prepare_dataset_tool.load_input_beside(types.SimpleNamespace(input="in", test_size=None), lambda: None)
    assert "OSError: corrupt data page" in capfd.readouterr().err


def test_a_failure_that_cannot_be_rebuilt_arrives_as_its_type_and_message(monkeypatch):
    def _refuse(_args):
        raise _KeywordBuiltError("503 Service Unavailable", status=503)

    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _refuse)
    with pytest.raises(RuntimeError, match="^_KeywordBuiltError: 503 Service Unavailable$"):
        prepare_dataset_tool.load_input_beside(types.SimpleNamespace(input="in", test_size=None), lambda: None)


def test_an_eof_error_of_the_other_load_is_raised_as_it_is(monkeypatch):
    def _truncated():
        raise EOFError("tokenizer file ended early")

    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", lambda _args: "dataset")
    with pytest.raises(EOFError, match="tokenizer file ended early"):
        prepare_dataset_tool.load_input_beside(types.SimpleNamespace(input="in", test_size=None), _truncated)


def test_the_records_the_loading_process_logs_are_logged_here_once(monkeypatch, caplog, capfd):
    """caplog sees what the forked load logs, and a stream handler both processes hold writes it once."""

    def _logging_load(_args):
        prepare_dataset_tool.logger.info("Loading dataset from %s", "in")
        return "dataset"

    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _logging_load)
    stream = logging.StreamHandler(sys.stderr)
    logging.root.addHandler(stream)
    try:
        with caplog.at_level(logging.INFO):
            loaded = prepare_dataset_tool.load_input_beside(types.SimpleNamespace(input="in"), lambda: None)
    finally:
        logging.root.removeHandler(stream)
    assert loaded == (None, "dataset")
    logged = [record.getMessage() for record in caplog.records if record.name == prepare_dataset_tool.__name__]
    assert logged == ["Loading dataset from in"]
    assert capfd.readouterr().err.count("Loading dataset from in") == 1


@pytest.mark.parametrize("library", ["datasets", "transformers"])
def test_a_record_of_a_library_logger_with_its_own_handler_is_written_once(library, monkeypatch, capfd):
    """``datasets`` and ``transformers`` log through a stderr handler of their own, which ``transformers`` does not
    propagate past: the loading process writes neither, and the replay here writes each through it once."""
    (handler,) = logging.getLogger(library).handlers
    monkeypatch.setattr(handler, "stream", sys.stderr)

    def _logging_load(_args):
        logging.getLogger(f"{library}.load").warning("a library record")
        return "dataset"

    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _logging_load)
    prepare_dataset_tool.load_input_beside(types.SimpleNamespace(input="in"), lambda: None)
    assert capfd.readouterr().err.count("a library record") == 1


@pytest.fixture
def _ignored_sigchld():
    held = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    yield
    signal.signal(signal.SIGCHLD, held)


@pytest.fixture
def _caught_sigchld():
    held = signal.signal(signal.SIGCHLD, lambda signum, frame: None)
    yield
    signal.signal(signal.SIGCHLD, held)


@pytest.fixture
def _spawn_start_method(monkeypatch):
    monkeypatch.setattr(multiprocess, "get_start_method", lambda allow_none=False: "spawn")


@pytest.mark.parametrize("unforkable", ["_spawn_start_method", "_ignored_sigchld", "_caught_sigchld"])
def test_the_input_loads_in_process_where_the_fork_tree_would_not_fork(unforkable, request, monkeypatch):
    request.getfixturevalue(unforkable)
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", lambda _args: os.getpid())
    args = types.SimpleNamespace(input="in", test_size=None)
    assert prepare_dataset_tool.load_input_beside(args, lambda: None) == (None, os.getpid())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
