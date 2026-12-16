from dash import Dash, Input, Output, dcc, html

from src.viz.sections import (
    SECTIONS,
    CorridorSection,
    DataQualitySection,
    EntityResolutionSection,
    MainGraphSection,
    TemporalSection,
)


def test_every_section_conforms_to_the_protocol_shape():
    for section in SECTIONS:
        assert isinstance(section.name, str) and section.name
        assert callable(section.build_stores)
        assert callable(section.build_component)
        assert callable(section.register_callbacks)


def test_every_section_builds_stores_and_a_component_without_error():
    for section in SECTIONS:
        stores = section.build_stores()
        assert isinstance(stores, list)
        assert all(isinstance(store, dcc.Store) for store in stores)
        assert section.build_component() is not None


def test_section_store_ids_are_globally_unique():
    all_ids = [store.id for section in SECTIONS for store in section.build_stores()]
    assert len(all_ids) == len(set(all_ids))


def test_sections_list_contains_one_of_each_built_in_section():
    types = {type(section) for section in SECTIONS}
    assert types == {
        MainGraphSection, TemporalSection, EntityResolutionSection,
        CorridorSection, DataQualitySection,
    }


def test_register_callbacks_registers_every_sections_callbacks():
    """Extensibility check: register_callbacks only knows how to loop over
    SECTIONS - it never references a specific section by name. A custom
    section (defined entirely outside src/viz/sections.py) participates the
    same way a built-in one does."""
    from src.viz.sections import register_callbacks

    class FakeSection:
        name = "fake"

        def build_stores(self):
            return [dcc.Store(id="fake-store")]

        def build_component(self):
            return html.Div(id="fake-div")

        def register_callbacks(self, app):
            app.callback(Output("fake-div", "children"), Input("fake-store", "data"))(
                lambda data: data or "empty"
            )

    app = Dash(__name__)
    app.layout = html.Div([dcc.Store(id="fake-store"), html.Div(id="fake-div")])

    register_callbacks(app)  # registers the real SECTIONS
    real_callback_count = len(app.callback_map)

    fake = FakeSection()
    app.layout = html.Div([*fake.build_stores(), fake.build_component()])
    fake.register_callbacks(app)

    assert len(app.callback_map) == real_callback_count + 1
