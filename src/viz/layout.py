import dash_bootstrap_components as dbc
from dash import html

from src.viz.kri_section import AML_KRI_SECTION
from src.viz.sections import SECTIONS
from src.viz.tprm.sections import TPRM_SECTIONS


def build_layout() -> dbc.Container:
    aml_stores = [
        *AML_KRI_SECTION.build_stores(),
        *(store for section in SECTIONS for store in section.build_stores()),
    ]
    aml_rows = [
        AML_KRI_SECTION.build_component(),
        *(section.build_component() for section in SECTIONS),
    ]

    tprm_stores = [store for section in TPRM_SECTIONS for store in section.build_stores()]
    tprm_rows = [section.build_component() for section in TPRM_SECTIONS]

    tabs = dbc.Tabs(
        [
            dbc.Tab(
                html.Div(aml_rows, className="pt-3"),
                label="AML Transaction Network",
                tab_id="aml",
            ),
            dbc.Tab(
                html.Div(tprm_rows, className="pt-3"),
                label="Third-Party Risk (TPRM)",
                tab_id="tprm",
            ),
        ],
        active_tab="tprm",
        id="domain-tabs",
    )

    return dbc.Container(
        [*aml_stores, *tprm_stores, html.H2("Graph Analytics", className="my-3"), tabs],
        fluid=True,
        className="pb-4",
    )
