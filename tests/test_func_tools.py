from mcp_server_qdrant.common.func_tools import make_partial_function


def find(query, collection_name, query_filter=None):
    return {
        "query": query,
        "collection_name": collection_name,
        "query_filter": query_filter,
    }


def test_signature_hides_fixed_parameters():
    wrapped = make_partial_function(
        find, {"collection_name": "docs", "query_filter": None}
    )

    assert list(wrapped.__signature__.parameters) == ["query"]


def test_keyword_argument_cannot_override_a_fixed_value():
    """Fixed values are pinned, not defaults: passing one must not change it."""
    wrapped = make_partial_function(
        find, {"collection_name": "docs", "query_filter": None}
    )

    result = wrapped(
        query="hello",
        collection_name="other",
        query_filter={"must": [{"key": "metadata.lang", "match": {"value": "en"}}]},
    )

    assert result == {
        "query": "hello",
        "collection_name": "docs",
        "query_filter": None,
    }


def test_positional_arguments_still_fill_the_remaining_parameters():
    wrapped = make_partial_function(find, {"query_filter": None})

    assert wrapped("hello", "docs") == {
        "query": "hello",
        "collection_name": "docs",
        "query_filter": None,
    }
