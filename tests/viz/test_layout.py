from src.viz.layout import build_layout


def test_build_layout_returns_a_component():
    layout = build_layout()
    assert layout is not None
    assert hasattr(layout, "children")
