import geopandas as gpd
import networkx as nx
from shapely.geometry import box

from optimization.data.edge_weights import (
    BOUNDARY_WEIGHT_ATTR,
    MANUAL_EDGE_ATTR,
    SHARED_BOUNDARY_ATTR,
    assign_boundary_weights,
    drop_corner_contacts,
    shared_boundary_lengths,
)


def test_boundary_weights_measure_shared_edges_and_weight_manual_bridges():
    graph = nx.Graph()
    graph.add_nodes_from((node, {"area_id": 1000 + node}) for node in range(4))
    graph.add_edges_from([(0, 1), (1, 2), (0, 3)])
    geometry = gpd.GeoDataFrame(
        {
            "Block": [1000, 1001, 1002, 1003],
            "geometry": [
                box(0, 0, 10, 10),
                box(10, 0, 20, 10),
                box(20, 10, 30, 20),
                box(100, 100, 110, 110),
            ],
        },
        crs="EPSG:32610",
    )

    assign_boundary_weights(
        graph,
        geometry,
        "Block",
        source_edges={(0, 1), (1, 2)},
        manual_area_edges=[(1000, 1003)],
    )

    assert graph.edges[0, 1][SHARED_BOUNDARY_ATTR] == 10
    assert graph.edges[0, 1][BOUNDARY_WEIGHT_ATTR] == 10
    assert graph.edges[0, 1][MANUAL_EDGE_ATTR] is False
    assert graph.edges[1, 2][SHARED_BOUNDARY_ATTR] == 0
    assert graph.edges[1, 2][BOUNDARY_WEIGHT_ATTR] == 1
    assert graph.edges[0, 3][SHARED_BOUNDARY_ATTR] == 0
    assert graph.edges[0, 3][BOUNDARY_WEIGHT_ATTR] == 10
    assert graph.edges[0, 3][MANUAL_EDGE_ATTR] is True
    assert graph.graph["manual_edge_weight_m"] == 10


def _grid_2x2():
    # 0 1
    # 2 3   -- 0/3 and 1/2 meet only at the centre point.
    graph = nx.Graph()
    graph.add_nodes_from((node, {"area_id": 2000 + node}) for node in range(4))
    graph.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3), (0, 3), (1, 2)])
    geometry = gpd.GeoDataFrame(
        {
            "Block": [2000, 2001, 2002, 2003],
            "geometry": [
                box(0, 10, 10, 20),
                box(10, 10, 20, 20),
                box(0, 0, 10, 10),
                box(10, 0, 20, 10),
            ],
        },
        crs="EPSG:32610",
    )
    return graph, geometry


def test_corner_contacts_are_not_adjacent():
    graph, geometry = _grid_2x2()

    assert drop_corner_contacts(graph, geometry, "Block") == 2

    assert sorted(graph.edges()) == [(0, 1), (0, 2), (1, 3), (2, 3)]
    assert graph.graph["corner_contacts_dropped"] == 2


def test_corner_contacts_within_a_buffer_tolerance_are_still_corners():
    graph, geometry = _grid_2x2()
    geometry = geometry.rename(columns={"Block": "PlanningArea"})

    assert drop_corner_contacts(graph, geometry, "PlanningArea") == 2


def test_a_corner_edge_that_alone_joins_two_pieces_is_kept():
    graph, geometry = _grid_2x2()
    # 0 reaches the rest only through its corner with 3 (an island's bridge).
    graph.remove_edges_from([(0, 1), (0, 2)])

    assert drop_corner_contacts(graph, geometry, "Block") == 1

    assert sorted(graph.edges()) == [(0, 3), (1, 3), (2, 3)]
    assert graph.graph["corner_contacts_kept_for_connectivity"] == [(2000, 2003)]
    assert nx.is_connected(graph)


def test_shared_boundary_lengths_measure_pairs():
    _graph, geometry = _grid_2x2()
    lengths = shared_boundary_lengths([(2000, 2001), (2000, 2003)], geometry, "Block")
    assert lengths == [10.0, 0.0]
