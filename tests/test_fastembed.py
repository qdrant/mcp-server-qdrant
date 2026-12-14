"""Unit tests for FastEmbedProvider lazy initialization and concurrency."""

import asyncio
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest

from mcp_server_qdrant.embeddings.fastembed import FastEmbedProvider

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _make_fake_text_embedding(
    init_calls: list[str],
    *,
    on_init: Any = None,
    loop_thread_id: int | None = None,
    catalog: list[dict[str, Any]] | None = None,
) -> type[Any]:
    supported = (
        catalog if catalog is not None else [{"model": DEFAULT_MODEL, "dim": 384}]
    )

    class _FakeTextEmbedding:
        def __init__(self, model_name: str, **_: Any):
            init_calls.append(model_name)
            if on_init is not None:
                on_init(len(init_calls), model_name)
            self.model_name = model_name

        @classmethod
        def list_supported_models(cls) -> list[dict[str, Any]]:
            return supported

        def passage_embed(self, documents: list[str]) -> Iterator[Any]:
            for _ in documents:
                if loop_thread_id is not None:
                    assert threading.get_ident() != loop_thread_id
                yield np.zeros(384)

        def query_embed(self, query: list[str]) -> Iterator[Any]:
            for _ in query:
                if loop_thread_id is not None:
                    assert threading.get_ident() != loop_thread_id
                yield np.ones(384)

    return _FakeTextEmbedding


def test_real_fastembed_metadata_lookup_without_instantiating_model(
    monkeypatch: pytest.MonkeyPatch,
):
    """Offline model validation and size lookup work against real fastembed."""
    from fastembed import TextEmbedding

    def _forbid_init(self: Any, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("TextEmbedding.__init__ must not run on provider init")

    monkeypatch.setattr(TextEmbedding, "__init__", _forbid_init)

    with pytest.raises(ValueError):
        FastEmbedProvider("invalid/nonexistent-model")

    provider = FastEmbedProvider(DEFAULT_MODEL)
    assert provider.get_vector_name() == "fast-all-minilm-l6-v2"
    assert provider.get_vector_size() == 384


@pytest.mark.parametrize("bad_dim", [None, True, "384", 384.0])
def test_rejects_model_without_integer_dimension(
    monkeypatch: pytest.MonkeyPatch, bad_dim: Any
):
    init_calls: list[str] = []
    monkeypatch.setattr(
        "mcp_server_qdrant.embeddings.fastembed.TextEmbedding",
        _make_fake_text_embedding(
            init_calls, catalog=[{"model": DEFAULT_MODEL, "dim": bad_dim}]
        ),
    )

    with pytest.raises(ValueError, match="no integer embedding dimension"):
        FastEmbedProvider(DEFAULT_MODEL)
    assert init_calls == []


def test_model_name_is_readonly_and_setter_rejects_mismatched_model(
    monkeypatch: pytest.MonkeyPatch,
):
    init_calls: list[str] = []
    other_model = "BAAI/bge-small-en-v1.5"
    fake_cls = _make_fake_text_embedding(
        init_calls,
        catalog=[
            {"model": DEFAULT_MODEL, "dim": 384},
            {"model": other_model, "dim": 384},
        ],
    )
    monkeypatch.setattr(
        "mcp_server_qdrant.embeddings.fastembed.TextEmbedding", fake_cls
    )

    provider = FastEmbedProvider(DEFAULT_MODEL)
    with pytest.raises(AttributeError):
        provider.model_name = other_model  # type: ignore[misc]

    mismatched = fake_cls(other_model)
    with pytest.raises(ValueError, match="does not match"):
        provider.embedding_model = mismatched
    assert provider._embedding_model is None


def test_setter_and_transient_init_failure_recovery(
    monkeypatch: pytest.MonkeyPatch,
):
    init_calls: list[str] = []

    def _fail_first(call_num: int, _: str) -> None:
        if call_num == 1:
            raise RuntimeError("transient download failure")

    fake_cls = _make_fake_text_embedding(init_calls, on_init=_fail_first)
    monkeypatch.setattr(
        "mcp_server_qdrant.embeddings.fastembed.TextEmbedding", fake_cls
    )

    provider = FastEmbedProvider(DEFAULT_MODEL)
    assert init_calls == []

    # First attempt fails; failure must not be cached.
    with pytest.raises(RuntimeError, match="transient download failure"):
        _ = provider.embedding_model

    # Second attempt succeeds and caches the instance.
    first_ok = provider.embedding_model
    second_ok = provider.embedding_model
    assert first_ok is second_ok
    assert len(init_calls) == 2

    # Setter remains backward-compatible and updates the cached instance.
    custom = fake_cls(DEFAULT_MODEL)
    provider.embedding_model = custom
    assert provider.embedding_model is custom
    assert len(init_calls) == 3

    # Resetting to None allows subsequent lazy re-initialization.
    provider.embedding_model = None
    reinitialized = provider.embedding_model
    assert reinitialized is not custom
    assert len(init_calls) == 4


def test_concurrent_first_access_constructs_single_model(
    monkeypatch: pytest.MonkeyPatch,
):
    """Multiple threads colliding on first access construct exactly one model."""
    init_calls: list[str] = []
    init_started = threading.Event()
    allow_finish = threading.Event()

    def _blocking_init(_: int, __: str) -> None:
        init_started.set()
        if not allow_finish.wait(timeout=10.0):
            raise TimeoutError("Timed out waiting to release model init")

    monkeypatch.setattr(
        "mcp_server_qdrant.embeddings.fastembed.TextEmbedding",
        _make_fake_text_embedding(init_calls, on_init=_blocking_init),
    )

    provider = FastEmbedProvider(DEFAULT_MODEL)
    num_workers = 4
    all_attempted = threading.Event()
    counter_lock = threading.Lock()
    attempts = 0
    real_lock = threading.Lock()

    class _ObservedLock:
        def __enter__(self) -> None:
            nonlocal attempts
            with counter_lock:
                attempts += 1
                if attempts == num_workers:
                    all_attempted.set()
            real_lock.acquire()

        def __exit__(self, *args: object) -> None:
            real_lock.release()

    monkeypatch.setattr(provider, "_model_lock", _ObservedLock())
    barrier = threading.Barrier(num_workers, timeout=5.0)

    def _worker() -> Any:
        barrier.wait()
        return provider.embedding_model

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futures = [pool.submit(_worker) for _ in range(num_workers)]
        try:
            assert init_started.wait(timeout=5.0), "First worker did not enter init"
            assert all_attempted.wait(timeout=5.0), (
                "Other workers did not contend on _model_lock"
            )
        finally:
            allow_finish.set()
        results = [f.result(timeout=5.0) for f in futures]

    assert len(init_calls) == 1
    assert all(model is results[0] for model in results)


@pytest.mark.parametrize("method_name", ["embed_query", "embed_documents"])
async def test_embed_methods_do_not_block_event_loop_during_first_load(
    monkeypatch: pytest.MonkeyPatch,
    method_name: str,
):
    """Model init and embedding iterator consumption both run off the event loop."""
    init_calls: list[str] = []
    init_started = threading.Event()
    allow_finish = threading.Event()
    loop_thread_id = threading.get_ident()

    def _blocking_init(_: int, __: str) -> None:
        assert threading.get_ident() != loop_thread_id
        init_started.set()
        if not allow_finish.wait(timeout=10.0):
            raise TimeoutError("Timed out waiting to release model init")

    monkeypatch.setattr(
        "mcp_server_qdrant.embeddings.fastembed.TextEmbedding",
        _make_fake_text_embedding(
            init_calls, on_init=_blocking_init, loop_thread_id=loop_thread_id
        ),
    )

    provider = FastEmbedProvider(DEFAULT_MODEL)

    async def _invoke() -> list[float]:
        if method_name == "embed_query":
            return await provider.embed_query("hello")
        docs = await provider.embed_documents(["hello"])
        return docs[0]

    embed_task = asyncio.create_task(_invoke())

    try:
        # Wait asynchronously until the worker thread enters TextEmbedding.__init__.
        for _ in range(100):
            if init_started.is_set():
                break
            await asyncio.sleep(0.01)
        assert init_started.is_set(), (
            f"{method_name} did not start model initialization"
        )

        # An unrelated async task on the same loop must make progress while init blocks.
        async def _ping() -> str:
            await asyncio.sleep(0.01)
            return "pong"

        assert await asyncio.wait_for(_ping(), timeout=1.0) == "pong"
        assert not embed_task.done()
    finally:
        allow_finish.set()

    vec = await asyncio.wait_for(embed_task, timeout=5.0)
    assert len(vec) == 384
    assert len(init_calls) == 1
