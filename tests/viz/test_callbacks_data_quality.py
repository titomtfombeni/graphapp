from src.viz.callbacks.data_quality import render_data_quality_table


def test_render_data_quality_table_without_data():
    rows, columns = render_data_quality_table(None)
    assert rows == []
    assert [c["id"] for c in columns] == [
        "check_name", "description", "affected_rows", "total_rows",
        "affected_fraction", "examples",
    ]


def test_render_data_quality_table_with_data():
    rows, _ = render_data_quality_table(
        [
            {
                "check_name": "duplicate_rows", "description": "Exact duplicate rows",
                "affected_rows": 151, "total_rows": 16940, "affected_fraction": 0.0089,
                "examples": "0, 1",
            },
        ]
    )
    assert rows[0]["check_name"] == "duplicate_rows"
    assert rows[0]["affected_rows"] == 151
