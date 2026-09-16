from src.viz.callbacks.corridors import render_corridor_sankey


def test_render_corridor_sankey_without_data_shows_placeholder():
    figure = render_corridor_sankey(None, value_field="total")
    assert figure.layout.annotations[0].text == 'Click "Load corridors"'


def test_render_corridor_sankey_with_data():
    rows = [
        {"source_region": "GB", "target_region": "TR", "count": 2, "total": 150.0},
        {"source_region": "AZ", "target_region": "GB", "count": 1, "total": 20.0},
    ]
    figure = render_corridor_sankey(rows, value_field="total")
    assert sorted(figure.data[0].link.value) == [20.0, 150.0]


def test_render_corridor_sankey_respects_value_field_choice():
    rows = [
        {"source_region": "GB", "target_region": "TR", "count": 5, "total": 10.0},
    ]
    by_count = render_corridor_sankey(rows, value_field="count")
    assert list(by_count.data[0].link.value) == [5]
