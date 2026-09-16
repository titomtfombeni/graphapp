def test_dash_app_builds_without_error():
    """Importing the app wires the layout and registers every callback -
    this fails loudly on duplicate output IDs or missing component IDs."""
    from src.viz.app import app

    assert app.layout is not None
    assert len(app.callback_map) == 10
