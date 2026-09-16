from src.viz.callbacks.entities import render_duplicates_table


def test_render_duplicates_table_without_data():
    rows, columns = render_duplicates_table(None)
    assert rows == []
    assert [c["id"] for c in columns] == [
        "name", "canonical_name", "cluster_id", "cluster_size", "transaction_count",
    ]


def test_render_duplicates_table_with_data():
    rows, _ = render_duplicates_table(
        [
            {
                "name": "Smith John", "canonical_name": "John Smith", "cluster_id": 0,
                "cluster_size": 2, "transaction_count": 1,
            },
        ]
    )
    assert rows[0]["canonical_name"] == "John Smith"
