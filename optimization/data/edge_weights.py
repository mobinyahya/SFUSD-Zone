"""Shared-boundary edge weights for graph partitioning and optimization."""

from __future__ import annotations

import math
from collections.abc import Mapping

import networkx as nx


BOUNDARY_WEIGHT_ATTR = "boundary_weight"
SHARED_BOUNDARY_ATTR = "shared_boundary_m"
MANUAL_EDGE_ATTR = "manual_edge"
BOUNDARY_CRS = "EPSG:32610"
MANUAL_EDGE_QUANTILE = 0.1
MIN_BOUNDARY_WEIGHT = 1
#: Census layers share exact vertices, so their boundaries are intersected
#: exactly. The planning areas were digitized by hand, with gaps and overlaps
#: of up to 0.002 ft along shared edges, so two of them share the stretch of
#: boundary lying within the tolerance their adjacency was built with
#: (0.01 ft; ``analysis/data_prep/build_planning_area_unit.py``).
BOUNDARY_TOLERANCE_M = {"PlanningArea": 0.01 * 0.3048}
#: Two areas whose source adjacency rests on less shared boundary than this
#: touch only at a corner -- e.g. blocks diagonally across an intersection --
#: and are not adjacent: a zone cannot be contiguous through a point. Corners
#: share 0 m (a buffered tolerance leaves a stub of ~2x the tolerance); on the
#: 2020 blocks 8,022 of 21,835 source edges are corners and the next-shortest
#: real edges are a few metres, so 1 m separates them cleanly.
CORNER_CONTACT_MAX_M = 1.0


def boundary_tolerance(unit: str) -> float:
    """Metres within which two ``unit`` boundaries count as shared."""
    return BOUNDARY_TOLERANCE_M.get(unit, 0.0)


def shared_boundary_lengths(
    pairs: list[tuple[int, int]], geometry, unit: str
) -> list[float]:
    """Shared boundary, in metres, of each ``(area, area)`` pair of ``unit``."""
    import shapely

    projected = geometry.to_crs(BOUNDARY_CRS).dissolve(by=unit)
    boundary = {int(area): geom.boundary for area, geom in projected.geometry.items()}
    missing = sorted({area for pair in pairs for area in pair} - set(boundary))
    if missing:
        raise ValueError(f"Boundary geometry is missing {unit} ids: {missing[:5]}.")
    tolerance = boundary_tolerance(unit)
    first = [boundary[a] for a, _ in pairs]
    second = [boundary[b] for _, b in pairs]
    if tolerance:
        second = shapely.buffer(second, tolerance)
    lengths = shapely.length(shapely.intersection(first, second))
    return [float(value) for value in lengths]


def drop_corner_contacts(G: nx.Graph, geometry, unit: str) -> int:
    """Remove edges whose areas share under ``CORNER_CONTACT_MAX_M``.

    Run on a base graph's source adjacency, before manual edges are added
    (those join areas with no shared boundary on purpose). A corner edge whose
    removal would split the graph into more components is kept: in the Block
    Group and Tract adjacency rows a zero-length edge is how an island
    (Treasure Island) reaches the mainland. Of several such edges between the
    same two pieces, the longest contact (then the smallest ids) is kept.
    Returns the number of edges removed.
    """
    edges = list(G.edges())
    pairs = [(int(G.nodes[u]["area_id"]), int(G.nodes[v]["area_id"])) for u, v in edges]
    lengths = shared_boundary_lengths(pairs, geometry, unit) if pairs else []
    corners = sorted(
        (
            (length, pair, edge)
            for edge, pair, length in zip(edges, pairs, lengths, strict=True)
            if length < CORNER_CONTACT_MAX_M
        ),
        key=lambda item: (-item[0], item[1]),
    )
    component_count = nx.number_connected_components(G)
    G.remove_edges_from(edge for _length, _pair, edge in corners)
    kept: list[tuple[int, int]] = []
    if nx.number_connected_components(G) > component_count:
        piece = {
            node: index
            for index, members in enumerate(nx.connected_components(G))
            for node in members
        }
        parent = list(range(max(piece.values(), default=-1) + 1))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        for _length, pair, (u, v) in corners:
            a, b = find(piece[u]), find(piece[v])
            if a != b:
                parent[a] = b
                G.add_edge(u, v)
                kept.append(pair)
    dropped = len(corners) - len(kept)
    G.graph["adjacency_rule"] = adjacency_policy()
    G.graph["corner_contacts_dropped"] = dropped
    G.graph["corner_contacts_kept_for_connectivity"] = sorted(kept)
    return dropped


def adjacency_policy() -> dict:
    """The base-graph adjacency rule, for graph cache keys and metadata."""
    return {
        "source": "unit_adjacency_rows",
        "drop_shared_boundary_below_m": CORNER_CONTACT_MAX_M,
        "keep_if_disconnecting": "longest_contact_then_smallest_ids",
        "crs": BOUNDARY_CRS,
    }


def assign_boundary_weights(
    G: nx.Graph,
    geometry,
    unit: str,
    *,
    source_edges: set[tuple[int, int]],
    manual_area_edges: list[tuple[int, int]],
) -> None:
    """Measure shared boundaries and attach integer-metre edge costs."""
    tolerance = boundary_tolerance(unit)
    projected = geometry.to_crs(BOUNDARY_CRS)
    boundaries = {
        int(row[unit]): row.geometry.boundary
        for _, row in projected[[unit, "geometry"]].iterrows()
    }
    area_to_node = {int(attrs["area_id"]): node for node, attrs in G.nodes(data=True)}
    missing = sorted(set(area_to_node) - set(boundaries))
    if missing:
        raise ValueError(f"Boundary geometry is missing {unit} GEOIDs: {missing[:5]}.")

    manual_edges = {
        _edge_key(area_to_node[first], area_to_node[second])
        for first, second in manual_area_edges
    }
    lengths = {}
    for u, v in G.edges():
        area_u = int(G.nodes[u]["area_id"])
        area_v = int(G.nodes[v]["area_id"])
        other = boundaries[area_v]
        if tolerance:
            other = other.buffer(tolerance)
        length = float(boundaries[area_u].intersection(other).length)
        if not math.isfinite(length) or length < 0:
            raise ValueError(f"Invalid shared boundary length for edge {(u, v)}.")
        lengths[_edge_key(u, v)] = length

    synthetic_manual_edges = [
        edge for edge in manual_edges if lengths.get(edge, 0.0) == 0.0
    ]
    manual_weight_m = None
    if synthetic_manual_edges:
        reference = sorted(
            length
            for edge, length in lengths.items()
            if edge in source_edges and length > 0
        )
        if not reference:
            raise ValueError(
                "Cannot weight synthetic manual edges without positive source "
                "boundary lengths."
            )
        rank = max(0, math.ceil(MANUAL_EDGE_QUANTILE * len(reference)) - 1)
        manual_weight_m = reference[rank]

    for u, v in G.edges():
        edge = _edge_key(u, v)
        shared_length = lengths[edge]
        effective_length = (
            manual_weight_m
            if edge in manual_edges and shared_length == 0.0
            else shared_length
        )
        attrs = G.edges[u, v]
        attrs[SHARED_BOUNDARY_ATTR] = shared_length
        attrs[BOUNDARY_WEIGHT_ATTR] = max(
            MIN_BOUNDARY_WEIGHT, int(round(effective_length))
        )
        attrs[MANUAL_EDGE_ATTR] = edge in manual_edges

    G.graph.update(
        {
            "weight_edges": True,
            "boundary_crs": BOUNDARY_CRS,
            "boundary_weight_unit": "meter",
            "manual_edge_weight_m": manual_weight_m,
        }
    )


def edge_weight(
    G: nx.Graph,
    u: int,
    v: int,
    *,
    weighted: bool | None = None,
) -> int:
    """Return one validated edge coefficient."""
    enabled = bool(G.graph.get("weight_edges", False)) if weighted is None else weighted
    if not enabled:
        return 1
    value = G.edges[u, v].get(BOUNDARY_WEIGHT_ATTR)
    if isinstance(value, bool):
        raise ValueError(f"Invalid boundary weight {value!r} for edge {(u, v)}.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid boundary weight {value!r} for edge {(u, v)}."
        ) from exc
    if (
        not math.isfinite(number)
        or number < MIN_BOUNDARY_WEIGHT
        or not number.is_integer()
    ):
        raise ValueError(f"Invalid boundary weight {value!r} for edge {(u, v)}.")
    return int(number)


def boundary_cost(
    G: nx.Graph,
    assignment: Mapping[int, int],
    *,
    weighted: bool,
) -> int:
    """Return the cut-edge count or weighted boundary cost."""
    return sum(
        edge_weight(G, u, v, weighted=weighted)
        for u, v in G.edges()
        if assignment.get(u) != assignment.get(v)
    )


def weighting_policy(unit: str | None = None) -> dict:
    """Return the complete policy used in weighted graph cache keys."""
    policy = {
        "attribute": BOUNDARY_WEIGHT_ATTR,
        "measurement": "shared_polygon_boundary",
        "crs": BOUNDARY_CRS,
        "unit": "meter",
        "rounding": "nearest_integer_minimum_one",
        "manual_edge_quantile": MANUAL_EDGE_QUANTILE,
    }
    tolerance = boundary_tolerance(unit) if unit is not None else 0.0
    if tolerance:
        # Named only where it applies, so exact (Census) keys are unchanged.
        policy["boundary_tolerance_m"] = tolerance
    return policy


def _edge_key(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)
