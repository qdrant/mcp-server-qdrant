import asyncio
import uuid
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image
from qdrant_client import models

from mcp_server_qdrant.qdrant import Entry, Metadata, QdrantConnector

# The formats Pillow may try, and the MIME type of each format it reports. MPO is
# the JPEG variant that many phones write.
FORMATS = ("PNG", "JPEG", "WEBP", "GIF")
MIME_TYPES = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "MPO": "image/jpeg",
    "WEBP": "image/webp",
    "GIF": "image/gif",
}

# A small file can decode to a huge image, so the decoded size has its own limit.
MAX_PIXELS = 64_000_000
# CLIP enlarges the short side to 224 pixels, so a long, thin image would become huge.
MAX_ASPECT_RATIO = 100

# The metadata field that holds the image's location, relative to the image folder.
IMAGE_PATH_KEY = "image_path"


class ImageError(ValueError):
    """
    The image can't be stored or returned. The message is safe to show to the model.
    """


@dataclass
class FoundImage:
    """
    A search result: the entry, and either the image or the reason it is left out.
    """

    entry: Entry
    data: bytes = b""
    mime_type: str = ""
    problem: str | None = None


def read_image(path: str | Path, folders: list[Path], max_bytes: int) -> FoundImage:
    """
    Read an image file, if it is inside one of the folders and really is an image.
    The path is untrusted: it comes from a language model or from the database.
    """
    try:
        # Follows symlinks and "..", so the check below sees the real location.
        resolved = Path(path).resolve()
        allowed = any(resolved.is_relative_to(folder.resolve()) for folder in folders)
    except (OSError, RuntimeError, ValueError):
        allowed = False
    if not allowed:
        # The same message whether or not the file exists.
        raise ImageError("The path is not inside an allowed image folder.")

    try:
        # Opening anything but a regular file, such as a named pipe, could block.
        if not resolved.is_file():
            raise ImageError("There is no image file at this path.")
        with resolved.open("rb") as file:
            data = file.read(max_bytes + 1)
    except OSError as error:
        raise ImageError("The image file could not be read.") from error
    if len(data) > max_bytes:
        raise ImageError(f"The image file is larger than {max_bytes / 1e6:g} MB.")

    try:
        with Image.open(BytesIO(data), formats=FORMATS) as image:
            if image.width * image.height > MAX_PIXELS:
                raise Image.DecompressionBombError
            if max(image.size) > MAX_ASPECT_RATIO * min(image.size):
                raise ImageError("The image is too narrow.")
            image.load()
            mime_type = MIME_TYPES[image.format or ""]
    except ImageError:
        raise
    except Image.DecompressionBombError as error:
        # Pillow raises this itself for the largest images.
        raise ImageError(f"The image has more than {MAX_PIXELS} pixels.") from error
    except Exception as error:
        # Pillow raises many different errors for damaged files.
        raise ImageError(
            "The file is not a readable PNG, JPEG, WebP or GIF image."
        ) from error
    return FoundImage(Entry(content=resolved.name), data, mime_type)


class ImageMemory:
    """
    Keeps images in a local folder and finds them by describing them in words.
    :param connector: The connector for the image collection. Its embedding provider
                      embeds image files as documents and text as queries.
    :param folder: The folder to keep the images in. Only images in it are ever returned.
    :param source_folders: The folders that images may be stored from.
    :param max_bytes: The largest image to store, and the most image data to return
                      from one search.
    """

    def __init__(
        self,
        connector: QdrantConnector,
        folder: Path,
        source_folders: list[Path],
        max_bytes: int,
    ):
        self._connector = connector
        self._folder = folder
        self._source_folders = source_folders
        self._max_bytes = max_bytes

    async def store(
        self,
        path: str,
        metadata: Metadata | None = None,
        *,
        collection_name: str | None = None,
    ) -> Entry:
        """
        Copy an image to the image folder and store its embedding in Qdrant.
        :return: The stored entry, with the image's location in its metadata.
        """
        metadata = metadata or {}
        if IMAGE_PATH_KEY in metadata:
            raise ImageError(f"The metadata field '{IMAGE_PATH_KEY}' is reserved.")
        image = await asyncio.to_thread(
            read_image, path, self._source_folders, self._max_bytes
        )

        # A new name for every image, so nothing in the folder is ever overwritten.
        location = f"{uuid.uuid4().hex}.{image.mime_type.removeprefix('image/')}"
        copy = self._folder / location
        entry = Entry(
            content=image.entry.content,
            metadata={**metadata, IMAGE_PATH_KEY: location},
        )
        try:
            await asyncio.to_thread(self._save, copy, image.data)
            await self._connector.store(
                entry, collection_name=collection_name, to_embed=str(copy)
            )
        except BaseException:
            copy.unlink(missing_ok=True)
            raise
        return entry

    @staticmethod
    def _save(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    async def find(
        self,
        query: str,
        *,
        collection_name: str | None = None,
        limit: int = 3,
        query_filter: models.Filter | None = None,
    ) -> tuple[list[FoundImage], int]:
        """
        Find the images that best match a description.
        :return: The images found, best match first, and the number of matching points
                 that were skipped because this server did not store them.
        """
        entries = await self._connector.search(
            query,
            collection_name=collection_name,
            limit=limit,
            query_filter=query_filter,
        )
        found = await asyncio.to_thread(self._load, entries)
        return found, entries.skipped

    def _load(self, entries: list[Entry]) -> list[FoundImage]:
        found = []
        remaining = self._max_bytes
        for entry in entries:
            # Others may write to the collection, so the location is untrusted too.
            location = (entry.metadata or {}).get(IMAGE_PATH_KEY)
            try:
                if not isinstance(location, str):
                    raise ImageError(f"The metadata has no '{IMAGE_PATH_KEY}'.")
                image = read_image(
                    self._folder / location, [self._folder], self._max_bytes
                )
                if len(image.data) > remaining:
                    raise ImageError(
                        "The images from one search are limited to "
                        f"{self._max_bytes / 1e6:g} MB in total."
                    )
            except ImageError as error:
                found.append(FoundImage(entry, problem=str(error)))
                continue
            remaining -= len(image.data)
            found.append(FoundImage(entry, image.data, image.mime_type))
        return found
