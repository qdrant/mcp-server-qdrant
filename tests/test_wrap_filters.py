from mcp_server_qdrant.common.wrap_filters import wrap_filters
from mcp_server_qdrant.settings import FilterableField


def test_positional_arguments_follow_the_wrapped_signature():
    def find(query, collection_name, query_filter=None):
        return query, collection_name, query_filter

    color = FilterableField(
        name="color", description="Color", field_type="keyword", condition="=="
    )
    wrapped = wrap_filters(find, {"color": color})
    expected = wrapped(query="paper", collection_name="docs", color="red")

    assert wrapped("paper", "docs", "red") == expected
    assert wrapped("paper", collection_name="docs", color="red") == expected
