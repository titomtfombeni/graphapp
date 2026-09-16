"""Colour/size/layout choices for rendering a graph - no analysis logic."""

from typing import Dict, Optional, Set, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from src.graphs.centrality import node_degree_table

_LOW_DEGREE_COLOUR = "#5D69B1"
_HIGH_DEGREE_COLOUR = "#DE425B"

_COLORMAPS = {
    "tab20b": "tab20b",
    "viridis": "viridis",
    "YlGn": "YlGn",
    "summer": "summer",
    "Greens": "Greens_r",
    "tab20": "tab20",
    "set1": "Set1",
    "dark": "Dark2",
    "accent": "Accent",
    "brg": "brg",
}


def get_cmap(colour_type: str = "tab20b"):
    # plt.colormaps[name] is the modern (matplotlib >=3.5), properly-typed
    # way to look up a colormap by name - plt.cm.<name> attribute access is
    # deprecated and untyped (mypy can't see those dynamically-added attrs).
    return plt.colormaps[_COLORMAPS.get(colour_type, "tab20b")]


def available_colourmaps() -> list:
    return list(_COLORMAPS.keys())


def colour_scale_by_value(values: Dict[str, float], colour_type: str = "viridis") -> Dict[str, str]:
    """Map each key's value to a hex colour via ``colour_type``, scaled to [min, max]."""
    if not values:
        return {}
    cmap = get_cmap(colour_type)
    lo, hi = min(values.values()), max(values.values())
    span = hi - lo if hi != lo else 1
    return {key: mcolors.to_hex(cmap((value - lo) / span)) for key, value in values.items()}


def nodes_above_threshold(degrees: Dict[str, int], threshold: int) -> Set[str]:
    """Nodes whose degree is at/above ``threshold`` - the same rule ``flag_by_degree`` uses."""
    return {node for node, degree in degrees.items() if degree >= threshold}


def edge_colours(graph: nx.Graph, default_colour: str = "#4D4D4D") -> list:
    return [default_colour] * len(graph.edges)


def edge_weights(graph: nx.Graph, default_weight: float = 0.5) -> list:
    return [default_weight] * len(graph.edges)


def graph_layout(graph: nx.Graph, layout: str = "spring", seed: int = 10374196) -> dict:
    layouts = {
        "spring": lambda: nx.spring_layout(graph, seed=seed),
        "kamada": lambda: nx.kamada_kawai_layout(graph),
        "random": lambda: nx.random_layout(graph, seed=seed),
        "spectral": lambda: nx.spectral_layout(graph),
    }
    return layouts.get(layout, layouts["random"])()


def flag_by_degree(
    graph: nx.Graph,
    degree_threshold: int = 1,
    apply_filter: bool = False,
    colour_type: Optional[str] = None,
) -> Tuple[nx.Graph, Optional[object], pd.DataFrame]:
    """Flag nodes at/above ``degree_threshold``, colour and size them for display.

    Returns the (possibly filtered) graph, the colormap used (or None), and a
    DataFrame with per-node degree, size, colour and the threshold flag.
    """
    degree_table = node_degree_table(graph)
    node_sizes = degree_table["degrees"] ** 0.5

    if colour_type is not None:
        high_colour, low_colour = _LOW_DEGREE_COLOUR, _HIGH_DEGREE_COLOUR
        colormap = get_cmap(colour_type)
    else:
        high_colour, low_colour = _HIGH_DEGREE_COLOUR, _LOW_DEGREE_COLOUR
        colormap = None

    above_threshold = degree_table["degrees"] >= degree_threshold
    node_colours = [high_colour if flag else low_colour for flag in above_threshold]

    flags = pd.DataFrame(
        {
            "nodes": degree_table["nodes"],
            "degrees": degree_table["degrees"],
            "nodesizes": node_sizes,
            "nodecolours": node_colours,
            "positionflags": above_threshold,
        }
    )

    if apply_filter:
        flags = flags[flags["positionflags"]]
        graph = graph.subgraph(flags["nodes"])

    return graph, colormap, flags
