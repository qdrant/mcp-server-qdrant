import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings

from mcp_server_qdrant.embeddings.types import EmbeddingProviderType

DEFAULT_TOOL_STORE_DESCRIPTION = (
    "Keep the memory for later use, when you are asked to remember something."
)
DEFAULT_TOOL_FIND_DESCRIPTION = (
    "Look up memories in Qdrant. Use this tool when you need to: \n"
    " - Find memories by their content \n"
    " - Access memories for further analysis \n"
    " - Get some personal information about the user"
)

STORE_IMAGE_DESCRIPTION = (
    "Keep an image file for later use, when you are asked to remember an image. "
    "The file must be inside one of the folders the user has allowed."
)
FIND_IMAGE_DESCRIPTION = (
    "Look up stored images by describing what they show. Returns the images themselves "
    "with their metadata, best match first. The best match may still be a poor one, so "
    "check that the images fit the description."
)

METADATA_PATH = "metadata"


class ToolSettings(BaseSettings):
    """
    Configuration for all the tools.
    """

    tool_store_description: str = Field(
        default=DEFAULT_TOOL_STORE_DESCRIPTION,
        validation_alias="TOOL_STORE_DESCRIPTION",
    )
    tool_find_description: str = Field(
        default=DEFAULT_TOOL_FIND_DESCRIPTION,
        validation_alias="TOOL_FIND_DESCRIPTION",
    )


class EmbeddingProviderSettings(BaseSettings):
    """
    Configuration for the embedding provider.
    """

    provider_type: EmbeddingProviderType = Field(
        default=EmbeddingProviderType.FASTEMBED,
        validation_alias="EMBEDDING_PROVIDER",
    )
    model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        validation_alias="EMBEDDING_MODEL",
    )


# The conditions that `make_filter` can turn into a Qdrant filter, for each field type.
SUPPORTED_CONDITIONS: dict[str, tuple[str, ...]] = {
    "keyword": ("==", "!=", "any", "except"),
    "integer": ("==", "!=", ">", ">=", "<", "<=", "any", "except"),
    "float": (">", ">=", "<", "<="),
    "boolean": ("==", "!="),
}


class FilterableField(BaseModel):
    name: str = Field(description="The name of the field payload field to filter on")
    description: str = Field(
        description="A description for the field used in the tool description"
    )
    field_type: Literal["keyword", "integer", "float", "boolean"] = Field(
        description="The type of the field"
    )
    condition: Literal["==", "!=", ">", ">=", "<", "<=", "any", "except"] | None = (
        Field(
            default=None,
            description=(
                "The condition to use for the filter. If not provided, the field will be indexed, but no "
                "filter argument will be exposed to MCP tool."
            ),
        )
    )
    required: bool = Field(
        default=False,
        description="Whether the field is required for the filter.",
    )

    @model_validator(mode="after")
    def check_condition_supported(self) -> "FilterableField":
        """
        Reject a condition the field type does not support when the settings
        load, instead of exposing a filter that fails every time it is used.
        """
        supported = SUPPORTED_CONDITIONS[self.field_type]
        if self.condition is not None and self.condition not in supported:
            raise ValueError(
                f"Condition '{self.condition}' is not supported for {self.field_type} "
                f"field '{self.name}'. Supported conditions: {', '.join(supported)}."
            )
        return self


class QdrantSettings(BaseSettings):
    """
    Configuration for the Qdrant connector.
    """

    location: str | None = Field(default=None, validation_alias="QDRANT_URL")
    api_key: str | None = Field(default=None, validation_alias="QDRANT_API_KEY")
    collection_name: str | None = Field(
        default=None, validation_alias="COLLECTION_NAME"
    )
    local_path: str | None = Field(default=None, validation_alias="QDRANT_LOCAL_PATH")
    search_limit: int = Field(default=10, validation_alias="QDRANT_SEARCH_LIMIT")
    read_only: bool = Field(default=False, validation_alias="QDRANT_READ_ONLY")

    filterable_fields: list[FilterableField] | None = Field(default=None)

    allow_arbitrary_filter: bool = Field(
        default=False, validation_alias="QDRANT_ALLOW_ARBITRARY_FILTER"
    )

    def filterable_fields_dict(self) -> dict[str, FilterableField]:
        if self.filterable_fields is None:
            return {}
        return {field.name: field for field in self.filterable_fields}

    def filterable_fields_dict_with_conditions(self) -> dict[str, FilterableField]:
        if self.filterable_fields is None:
            return {}
        return {
            field.name: field
            for field in self.filterable_fields
            if field.condition is not None
        }

    @model_validator(mode="after")
    def check_local_path_conflict(self) -> "QdrantSettings":
        if self.local_path:
            if self.location is not None or self.api_key is not None:
                raise ValueError(
                    "If 'local_path' is set, 'location' and 'api_key' must be None."
                )
        return self


class ImageSettings(BaseSettings):
    """
    Configuration for the image tools, which are off unless `folder` is set.
    """

    folder: str | None = Field(default=None, validation_alias="QDRANT_IMAGE_FOLDER")
    source_folders: str = Field(
        default="", validation_alias="QDRANT_IMAGE_SOURCE_FOLDERS"
    )
    collection_name: str | None = Field(
        default=None, validation_alias="QDRANT_IMAGE_COLLECTION_NAME"
    )
    max_size_mb: float = Field(
        default=10, gt=0, validation_alias="QDRANT_IMAGE_MAX_SIZE_MB"
    )
    search_limit: int = Field(
        default=3, gt=0, validation_alias="QDRANT_IMAGE_SEARCH_LIMIT"
    )

    def source_folder_paths(self) -> list[Path]:
        """
        The folders in `source_folders`, which is written like PATH: separated by
        ":", or ";" on Windows. Empty parts are dropped: as a path, "" would mean the
        current directory.
        """
        parts = self.source_folders.split(os.pathsep)
        return [Path(part.strip()).expanduser() for part in parts if part.strip()]
