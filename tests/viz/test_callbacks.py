from src.viz.callbacks import (
    render_centrality_table,
    render_network_figure,
    render_pass_through_table,
    render_risk_table,
    render_summary,
    render_timeline_figure,
)


def _store_data() -> dict:
    return {
        "nodes": ["A", "B", "C"],
        "edges": [["A", "B"], ["B", "C"]],
        "positions": {"A": [0.0, 0.0], "B": [1.0, 0.0], "C": [2.0, 0.0]},
        "degrees": {"A": 1, "B": 2, "C": 1},
        "communities": {"A": 0, "B": 0, "C": 1},
        "risk": {"A": 0.1, "B": 0.9, "C": 0.2},
        "risk_table": [
            {
                "account": "B", "risk_score": 0.9, "betweenness_score": 1.0,
                "pagerank_score": 1.0, "pass_through_score": 0.8, "fan_out_score": 0.5,
                "lifespan_burst_score": 0.7,
            },
            {
                "account": "C", "risk_score": 0.2, "betweenness_score": 0.2,
                "pagerank_score": 0.2, "pass_through_score": 0.0, "fan_out_score": 0.1,
                "lifespan_burst_score": 0.1,
            },
        ],
        "centrality": [
            {
                "NodeNames": "A", "Degree_Centrality_Nbrs": 1, "Degree_Centrality": 0.5,
                "Betweenness_Centrality": 0.0, "Closeness_Centrality": 0.5,
                "Load_Centrality": 0.0, "PageRank": 0.3,
            },
            {
                "NodeNames": "B", "Degree_Centrality_Nbrs": 2, "Degree_Centrality": 1.0,
                "Betweenness_Centrality": 1.0, "Closeness_Centrality": 1.0,
                "Load_Centrality": 1.0, "PageRank": 0.4,
            },
        ],
    }


def test_render_network_figure_without_data_shows_placeholder():
    figure = render_network_figure(None, threshold=1, colour_type="viridis", colour_by="degree")
    assert figure.layout.annotations[0].text == 'Click "Load graph" to begin'


def test_render_network_figure_filters_by_threshold():
    figure = render_network_figure(
        _store_data(), threshold=2, colour_type="viridis", colour_by="degree"
    )
    node_trace = figure.data[1]
    assert list(node_trace.x) == [1.0]  # only B (degree 2) survives threshold=2


def test_render_network_figure_colour_by_community_vs_degree():
    data = _store_data()

    by_degree = render_network_figure(data, threshold=1, colour_type="viridis", colour_by="degree")
    by_community = render_network_figure(
        data, threshold=1, colour_type="viridis", colour_by="community"
    )

    # A and C both have degree 1 (same colour by degree) but different communities.
    degree_colours = by_degree.data[1].marker.color
    community_colours = by_community.data[1].marker.color
    assert degree_colours[0] == degree_colours[2]  # A, C same colour by degree
    assert community_colours[0] != community_colours[2]  # A, C differ by community


def test_render_network_figure_colour_by_risk():
    data = _store_data()
    figure = render_network_figure(data, threshold=1, colour_type="viridis", colour_by="risk")
    colours = figure.data[1].marker.color
    # B has the highest risk score (0.9) so should get the "hottest" colour,
    # distinct from A (0.1) and C (0.2).
    assert colours[1] != colours[0]
    assert colours[1] != colours[2]


def test_render_risk_table_without_data():
    rows, columns = render_risk_table(None)
    assert rows == []
    assert [c["id"] for c in columns] == [
        "account", "risk_score", "betweenness_score", "pagerank_score",
        "pass_through_score", "fan_out_score", "lifespan_burst_score",
    ]


def test_render_risk_table_with_data():
    rows, _ = render_risk_table(_store_data())
    assert rows[0]["account"] == "B"
    assert rows[0]["risk_score"] == 0.9


def test_render_centrality_table_basic_vs_extended():
    data = _store_data()

    basic_rows, basic_cols = render_centrality_table(data, extended=False)
    assert [c["id"] for c in basic_cols] == ["NodeNames", "Degree_Centrality_Nbrs"]
    assert "PageRank" not in basic_rows[0]

    extended_rows, extended_cols = render_centrality_table(data, extended=True)
    assert "PageRank" in extended_rows[0]
    assert len(extended_cols) == 7


def test_render_centrality_table_without_data():
    assert render_centrality_table(None, extended=True) == ([], [])


def test_render_summary():
    assert render_summary(_store_data()) == "3 nodes, 2 edges, 2 communities."
    assert render_summary(None) == "No graph loaded yet."


def test_render_timeline_figure_without_data_shows_placeholder():
    figure = render_timeline_figure(None)
    assert figure.layout.annotations[0].text == 'Click "Load timeline"'


def test_render_timeline_figure_with_data():
    snapshots = [{"window": "2023-01", "node_count": 2, "edge_count": 1, "density": 1.0}]
    figure = render_timeline_figure(snapshots)
    assert len(figure.data) == 2


def test_render_pass_through_table_without_data():
    rows, columns = render_pass_through_table(None)
    assert rows == []
    assert [c["id"] for c in columns] == [
        "window", "account", "inflow", "outflow", "pass_through_ratio",
    ]


def test_render_pass_through_table_with_data():
    rows, columns = render_pass_through_table(
        [{"window": "2023-01", "account": "B", "inflow": 100.0, "outflow": 100.0,
          "pass_through_ratio": 1.0, "is_pass_through": True}]
    )
    assert rows[0]["account"] == "B"
    assert "is_pass_through" not in rows[0]
