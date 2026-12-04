"""The ``Block_PA`` level: district planning areas as aggregates of Block_0.

The district's planning areas (PAs) subdivide the 2013 attendance areas but do
not follow Census block lines. ``analysis/data_prep/build_planning_area_crosswalk.py``
assigns every block of a geography vintage to one PA (most students, else
most area), and this module replays that crosswalk onto the Block_0 graph
through ``graph_builder.aggregate_level``. Every node is a set of whole
blocks, so zonings solved here are block zonings like any other Block level.

How blocks become nodes (``planning_area_partition``):

1. A block takes its crosswalk PA. A block the crosswalk leaves blank (no PA
   touches it: water, off-shore) takes the PA most of its already-placed
   neighbours have, ties to the smaller ``pa_id``, in rounds until nothing
   changes -- the rule the attendance-area hint uses for units off the map.
   A block with no placed block in reach stays a node of its own.
2. School blocks stay singleton nodes, as on every aggregated level.
3. Treasure/Yerba Buena Island blocks (``max_distance_exempt``) never share a
   node with mainland blocks, as on the KaHIP levels.
4. Each connected piece of what remains of a PA is one node. Removing a
   school block can cut a PA in two, and a PA's blocks need not be adjacent
   on the block graph; one node per piece keeps every node contiguous, which
   the zone contiguity rows rely on to mean contiguity on the map.
"""

from __future__ import annotations

from collections import Counter

import networkx as nx

from loaders.tables import read_csv_source

PLANNING_AREA_ROLE = "optimization.planning_area_blocks"
#: Node attribute carrying a node's planning area (``None`` if it has none).
PLANNING_AREA_ATTR = "planning_area"
#: Version of the rules above; part of the graph cache key.
PARTITION_RULES_VERSION = 1


def partition_policy() -> dict:
    """The membership rules, for the graph cache namespace."""
    return {
        "planning_area_rules_version": PARTITION_RULES_VERSION,
        "unmapped_blocks": "neighbour_majority_rounds",
        "school_nodes_are_singletons": True,
        "max_distance_exempt_nodes_stay_separate": True,
        "disconnected_pieces": "separate_nodes",
    }


def load_block_planning_areas(data) -> dict[int, int]:
    """``{block id: pa_id}`` from the scenario's crosswalk; blank PAs omitted."""
    frame = read_csv_source(
        data.source(PLANNING_AREA_ROLE), dtype={"Block": "int64", "pa_id": "Int64"}
    )
    missing = {"Block", "pa_id"} - set(frame.columns)
    if missing:
        raise ValueError(f"Planning-area crosswalk lacks columns {sorted(missing)}.")
    if frame["Block"].duplicated().any():
        raise ValueError("Planning-area crosswalk lists a block more than once.")
    frame = frame.dropna(subset=["pa_id"])
    return dict(zip(frame["Block"].astype(int), frame["pa_id"].astype(int)))


def _is_school(attrs: dict) -> bool:
    return bool(attrs.get("school_ids")) or float(attrs.get("num_schools", 0)) > 0


def fill_unmapped(G: nx.Graph, label: dict[int, int | None]) -> dict[int, int | None]:
    """Give unlabelled nodes their labelled neighbours' majority label.

    Synchronous rounds in node order, ties to the smaller label, so the result
    depends on the graph alone. Nodes no labelled node reaches stay ``None``.
    """
    label = dict(label)
    while True:
        updates = {}
        for node in sorted(G):
            if label.get(node) is not None:
                continue
            votes = Counter(
                label[nb] for nb in G.neighbors(node) if label.get(nb) is not None
            )
            if votes:
                updates[node] = min(votes, key=lambda pa: (-votes[pa], pa))
        if not updates:
            return label
        label.update(updates)


def planning_area_partition(
    G: nx.Graph, block_pa: dict[int, int]
) -> tuple[dict[int, int], dict[int, int | None]]:
    """Membership of ``G`` (a Block_0 graph) under the rules in the module doc.

    Returns ``({node: part}, {part: pa_id or None})``; part numbers are
    provisional (``aggregate_level`` makes them canonical).
    """
    label = {node: block_pa.get(int(G.nodes[node]["area_id"])) for node in G}
    label = fill_unmapped(G, label)

    partition: dict[int, int] = {}
    part_pa: dict[int, int | None] = {}

    def new_part(nodes, pa):
        part = len(part_pa)
        part_pa[part] = pa
        for node in nodes:
            partition[node] = part

    groups: dict[tuple, list[int]] = {}
    for node in sorted(G):
        attrs = G.nodes[node]
        if _is_school(attrs) or label[node] is None:
            new_part([node], label[node])
            continue
        key = (label[node], bool(attrs.get("max_distance_exempt", False)))
        groups.setdefault(key, []).append(node)
    for (pa, _), nodes in sorted(groups.items()):
        pieces = nx.connected_components(G.subgraph(nodes))
        for piece in sorted(pieces, key=min):
            new_part(sorted(piece), pa)
    return partition, part_pa


def build_planning_area_graph(
    base_G: nx.Graph, block_pa: dict[int, int], program_population: str
) -> nx.Graph:
    """The ``Block_PA`` graph: ``base_G`` aggregated by planning area."""
    from optimization.data import graph_builder

    partition, part_pa = planning_area_partition(base_G, block_pa)
    coarse = graph_builder.aggregate_level(
        base_G,
        len(part_pa),
        program_population,
        partition=partition,
    )
    # aggregate_level renumbers parts canonically; carry each part's PA over.
    for base_node, part in partition.items():
        node = coarse.graph["partition"][base_node]
        coarse.nodes[node][PLANNING_AREA_ATTR] = part_pa[part]
    pieces = Counter(
        pa
        for node, pa in coarse.nodes(data=PLANNING_AREA_ATTR)
        if pa is not None and not _is_school(coarse.nodes[node])
    )
    coarse.graph.update(
        {
            "partition_backend": "planning_areas",
            "planning_area_count": len(pieces),
            "planning_area_split_count": sum(1 for n in pieces.values() if n > 1),
            "planning_area_rules_version": PARTITION_RULES_VERSION,
            "unassigned_node_count": sum(
                1 for _, pa in coarse.nodes(data=PLANNING_AREA_ATTR) if pa is None
            ),
        }
    )
    return coarse
