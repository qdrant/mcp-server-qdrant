"""The image tools, tested through a real MCP client with a fake CLIP model."""

import base64
import os
import threading
import uuid
from io import BytesIO
from pathlib import Path

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from PIL import Image, ImageStat
from qdrant_client import models

from mcp_server_qdrant import images
from mcp_server_qdrant.embeddings import fastembed
from mcp_server_qdrant.embeddings.base import EmbeddingProvider
from mcp_server_qdrant.mcp_server import QdrantMCPServer
from mcp_server_qdrant.settings import (
    FilterableField,
    ImageSettings,
    QdrantSettings,
    ToolSettings,
)

COLORS = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255)}
NOT_ALLOWED = "The path is not inside an allowed image folder."


class FakeText(EmbeddingProvider):
    async def embed_documents(self, documents):
        return [[1.0, 0.0] for _ in documents]

    async def embed_query(self, query):
        return [1.0, 0.0]

    def get_vector_name(self):
        return "fake-text"

    def get_vector_size(self):
        return 2


class FakeClip(EmbeddingProvider):
    """Places images by their average color, and queries by the color they name."""

    async def embed_documents(self, documents):
        return [ImageStat.Stat(Image.open(d).convert("RGB")).mean for d in documents]

    async def embed_query(self, query):
        return [float(c) for name in COLORS if name in query for c in COLORS[name]]

    def get_vector_name(self):
        return "fake-clip"

    def get_vector_size(self):
        return 3


def picture(color="red", format="PNG", size=(8, 8), **options) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, COLORS[color]).save(buffer, format, **options)
    return buffer.getvalue()


@pytest.fixture
def source(tmp_path) -> Path:
    folder = tmp_path / "source"
    folder.mkdir()
    for color in COLORS:
        (folder / f"{color}.png").write_bytes(picture(color))
    return folder


@pytest.fixture
def make_server(tmp_path, source):
    def make(image_settings=None, **qdrant_settings) -> QdrantMCPServer:
        if "QDRANT_LOCAL_PATH" not in qdrant_settings:
            qdrant_settings["QDRANT_URL"] = ":memory:"
        settings = {
            "QDRANT_IMAGE_FOLDER": str(tmp_path / "kept"),
            "QDRANT_IMAGE_SOURCE_FOLDERS": str(source),
            **(image_settings or {}),
        }
        return QdrantMCPServer(
            tool_settings=ToolSettings(),
            qdrant_settings=QdrantSettings(**qdrant_settings),
            embedding_provider=FakeText(),
            image_settings=ImageSettings(**settings),
            image_embedding_provider=FakeClip(),
        )

    return make


async def store(client, path, **arguments):
    return await client.call_tool(
        "qdrant-store-image", {"path": str(path), **arguments}
    )


async def find(client, query, **arguments) -> tuple[str, list[bytes]]:
    result = await client.call_tool("qdrant-find-image", {"query": query, **arguments})
    # Structured content would send every image twice.
    assert result.structured_content is None
    text = " ".join(block.text for block in result.content if block.type == "text")
    found = [b64(block) for block in result.content if block.type == "image"]
    return text, found


def b64(block) -> bytes:
    return base64.b64decode(block.data)


async def add_point(server, metadata, collection="memory-images"):
    """Write a point the way another program with access to Qdrant could."""
    await server.qdrant_connector._client.upsert(
        collection,
        points=[
            models.PointStruct(
                id=uuid.uuid4().hex,
                vector={"fake-clip": [255.0, 0.0, 0.0]},
                payload={"document": "planted.png", "metadata": metadata},
            )
        ],
    )


async def test_off_by_default(make_server):
    server = make_server({"QDRANT_IMAGE_FOLDER": ""}, COLLECTION_NAME="memory")
    async with Client(server) as client:
        names = {tool.name for tool in await client.list_tools()}
    assert names == {"qdrant-find", "qdrant-store"}


async def test_find_returns_the_stored_image(make_server, source):
    server = make_server(COLLECTION_NAME="memory")
    async with Client(server) as client:
        text, found = await find(client, "something red")
        assert (text, found) == ("No images found.", [])

        for color in COLORS:
            await store(client, source / f"{color}.png", metadata={"color": color})
        # The source can go away: the server keeps its own copy.
        (source / "green.png").unlink()

        text, found = await find(client, "something green")
    assert found[0] == picture("green")
    assert '"color": "green"' in text and '"image_path": "' in text
    assert len(found) == 3


@pytest.mark.parametrize(
    "format, mime_type",
    [
        ("PNG", "image/png"),
        ("JPEG", "image/jpeg"),
        ("MPO", "image/jpeg"),
        ("WEBP", "image/webp"),
        ("GIF", "image/gif"),
    ],
)
async def test_type_comes_from_the_content(make_server, source, format, mime_type):
    options = {}
    if format == "MPO":
        options = {"save_all": True, "append_images": [Image.new("RGB", (8, 8))]}
    data = picture(format=format, **options)
    (source / "image.txt").write_bytes(data)
    async with Client(make_server(COLLECTION_NAME="memory")) as client:
        await store(client, source / "image.txt")
        result = await client.call_tool("qdrant-find-image", {"query": "red"})
    block = result.content[-1]
    assert (block.mime_type, b64(block)) == (mime_type, data)


async def test_paths_outside_the_source_folders_are_rejected(
    make_server, source, tmp_path
):
    outside = tmp_path / "source-private"  # Shares a prefix with the allowed folder.
    outside.mkdir()
    (outside / "secret.png").write_bytes(picture())
    (source / "link.png").symlink_to(outside / "secret.png")
    (source / "dangling.png").symlink_to(outside / "missing.png")
    (source / "folder").symlink_to(outside)
    async with Client(make_server(COLLECTION_NAME="memory")) as client:
        for path in [
            outside / "secret.png",
            outside / "missing.png",
            source / ".." / "source-private" / "secret.png",
            source / "link.png",
            source / "dangling.png",
            source / "folder" / "secret.png",
            source / "folder" / "missing.png",
            f"{source}/red.png\0",
            "",
        ]:
            with pytest.raises(ToolError) as error:
                await store(client, path)
            # One message for all, so it does not tell which files exist.
            assert str(error.value).endswith(f": {NOT_ALLOWED}"), path


async def test_files_that_are_not_usable_images_are_rejected(
    make_server, source, tmp_path, monkeypatch
):
    monkeypatch.setattr(images, "MAX_PIXELS", 100)
    (source / "text.png").write_text("not an image")
    (source / "cut.png").write_bytes(picture()[:-30])
    (source / "bitmap.png").write_bytes(picture(format="BMP"))
    (source / "large.png").write_bytes(picture() + b"\0" * 1000)
    (source / "pixels.png").write_bytes(picture(size=(11, 10)))
    (source / "narrow.png").write_bytes(picture(size=(100, 1)))
    monkeypatch.setattr(images, "MAX_ASPECT_RATIO", 99)
    if hasattr(os, "mkfifo"):
        os.mkfifo(source / "pipe.png")  # Opening it would block forever.
    server = make_server({"QDRANT_IMAGE_MAX_SIZE_MB": 0.001}, COLLECTION_NAME="memory")
    async with Client(server) as client:
        for name, message in [
            ("text.png", "not a readable PNG, JPEG, WebP or GIF"),
            ("cut.png", "not a readable PNG, JPEG, WebP or GIF"),
            ("bitmap.png", "not a readable PNG, JPEG, WebP or GIF"),
            ("large.png", "larger than 0.001 MB"),
            ("pixels.png", "more than 100 pixels"),
            ("narrow.png", "too narrow"),
            ("pipe.png", "no image file"),
            ("missing.png", "no image file"),
            (".", "no image file"),
        ]:
            with pytest.raises(ToolError, match=message):
                await store(client, source / name)
    assert not (tmp_path / "kept").exists()


async def test_locations_from_the_database_are_not_trusted(
    make_server, source, tmp_path
):
    server = make_server(
        {"QDRANT_IMAGE_SEARCH_LIMIT": 10, "QDRANT_IMAGE_MAX_SIZE_MB": 0.01},
        COLLECTION_NAME="memory",
    )
    async with Client(server) as client:
        await store(client, source / "red.png")
        kept = tmp_path / "kept"
        (kept / "notes.txt").write_text("private notes")
        (kept / "link.png").symlink_to(source / "red.png")
        for location in [
            str(source / "red.png"),
            "../source/red.png",
            "link.png",
            "notes.txt",
            "gone.png",
            ["red.png"],
        ]:
            await add_point(server, {"image_path": location})
        await add_point(server, None)

        text, found = await find(client, "red")
    assert found == [picture()]
    assert text.count("Image not returned: ") == 7
    assert text.count(NOT_ALLOWED) == 3
    assert "private notes" not in text


async def test_number_and_total_size_of_images_are_limited(make_server, source):
    size = len(picture())
    server = make_server(
        {
            "QDRANT_IMAGE_SEARCH_LIMIT": 2,
            "QDRANT_IMAGE_MAX_SIZE_MB": (size * 1.5) / 1e6,
        },
        COLLECTION_NAME="memory",
    )
    async with Client(server) as client:
        for color in COLORS:
            await store(client, source / f"{color}.png")
        text, found = await find(client, "blue")
    assert found == [picture("blue")]
    assert text.count("<entry>") == 2
    assert text.count("Image not returned: The images from one search") == 1


async def test_failed_store_leaves_no_file(make_server, source, tmp_path):
    server = make_server(QDRANT_ALLOW_ARBITRARY_FILTER=True)
    async with Client(server) as client:
        await client.call_tool(
            "qdrant-store", {"information": "hello", "collection_name": "text"}
        )
        with pytest.raises(ToolError, match="Images need a collection of their own"):
            await store(client, source / "red.png", collection_name="text")
        with pytest.raises(ToolError, match="'image_path' is reserved"):
            await store(
                client,
                source / "red.png",
                collection_name="images",
                metadata={"image_path": "x"},
            )
    assert list((tmp_path / "kept").iterdir()) == []


async def test_settings_shape_the_tools(make_server, source):
    fields = [
        FilterableField(
            name="project", description="Project", field_type="keyword", condition="=="
        )
    ]
    server = make_server(COLLECTION_NAME="memory", filterable_fields=fields)
    async with Client(server) as client:
        tools = {t.name: t.input_schema for t in await client.list_tools()}
        assert set(tools["qdrant-find-image"]["properties"]) == {"query", "project"}
        assert set(tools["qdrant-store-image"]["properties"]) == {"path", "metadata"}

        await store(client, source / "red.png", metadata={"project": "a"})
        await store(client, source / "blue.png", metadata='{"project": "b"}')
        _, found = await find(client, "red", project="b")
        assert found == [picture("blue")]

    async with Client(make_server()) as client:
        tools = {t.name: t.input_schema for t in await client.list_tools()}
        assert "collection_name" in tools["qdrant-find-image"]["required"]
        assert "collection_name" in tools["qdrant-store-image"]["required"]


async def test_read_only_mode_has_no_store_tool(make_server):
    server = make_server({"QDRANT_IMAGE_SOURCE_FOLDERS": ""}, QDRANT_READ_ONLY=True)
    async with Client(server) as client:
        names = {tool.name for tool in await client.list_tools()}
    assert names == {"qdrant-find", "qdrant-find-image"}


def test_settings_that_cannot_work_are_rejected(make_server):
    with pytest.raises(ValueError, match="QDRANT_IMAGE_SOURCE_FOLDERS must list"):
        make_server({"QDRANT_IMAGE_SOURCE_FOLDERS": f" {os.pathsep}"})
    with pytest.raises(ValueError, match="must differ from COLLECTION_NAME"):
        make_server({"QDRANT_IMAGE_COLLECTION_NAME": "one"}, COLLECTION_NAME="one")


async def test_local_mode_shares_one_client(make_server, source, tmp_path):
    server = make_server(
        COLLECTION_NAME="memory", QDRANT_LOCAL_PATH=str(tmp_path / "db")
    )
    async with Client(server) as client:
        await client.call_tool("qdrant-store", {"information": "hello"})
        await store(client, source / "red.png")
        _, found = await find(client, "red")
    assert found == [picture()]
    assert await server.qdrant_connector.get_collection_names() == [
        "memory",
        "memory-images",
    ]


async def test_clip_models_load_on_first_use_outside_the_event_loop(monkeypatch):
    loaded = []

    class FakeModel:
        def __init__(self, name):
            loaded.append((name, threading.current_thread()))

        def embed(self, documents):
            return [Vector([1.0]) for _ in documents]

        def query_embed(self, query):
            return [Vector([2.0])]

    class Vector(list):
        def tolist(self):
            return list(self)

    monkeypatch.setattr(fastembed, "ImageEmbedding", FakeModel)
    monkeypatch.setattr(fastembed, "TextEmbedding", FakeModel)

    provider = fastembed.FastEmbedImageProvider()
    assert provider.get_vector_size() == 512
    assert loaded == []

    for _ in range(2):
        assert await provider.embed_documents(["a.png", "b.png"]) == [[1.0], [1.0]]
        assert await provider.embed_query("a cat") == [2.0]
    assert [name for name, _ in loaded] == [provider.IMAGE_MODEL, provider.TEXT_MODEL]
    assert all(thread is not threading.main_thread() for _, thread in loaded)
