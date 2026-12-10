"""Build base graphs and school-preserving KaHIP graph hierarchies."""

from __future__ import annotations

import math
from importlib.metadata import version

import networkx as nx

from Config.Constants import AREA_ETHNICITIES
from loaders.edge_overrides import apply_block_edge_overrides
from optimization.data import edge_weights, loaders, node_areas
from optimization.data.geography import great_circle_distance_dict
from optimization.data.loaders import IngestConfig
from optimization.levels import LEVEL_NODE_TARGETS

# Node attributes summed when aggregating.
_SUM_ATTRS = [
    "ge_students",
    "ge_capacity",
    "all_prog_students",
    "all_prog_capacity",
    "num_schools",
    "FRL",
]
# Summed when the parent carries them. Every built graph does; a hand-built one
# without them counts every student in the capacity rows (see
# ``ZoneProblem.capacity_students``), and its aggregates keep that meaning.
_OPTIONAL_SUM_ATTRS = ["ge_enrolling_students", "all_prog_enrolling_students"]

# Bumped to 14 when coarse part numbering became canonical (derived from the
# stable area ids in each part rather than from KaHIP's own labels), and to 15
# when nodes gained the ``*_enrolling_students`` capacity-row counts, and to 16
# when Mission Bay's canonical school ID became 1731, and to 17 when coarse
# levels began balancing land area with students and isolating oversized nodes,
# and to 18 when the fractional Block_0.5 became Block_1 and every Block level
# was renumbered and coarsened from the one before it, and to 19 when areas
# meeting only at a corner stopped counting as adjacent
# (edge_weights.drop_corner_contacts) on every unit.
GRAPH_CACHE_SCHEMA_VERSION = 19
PARTITION_INITIAL_IMBALANCE = 0.8
PARTITION_MAX_ATTEMPTS = 14
PARTITION_SEED = 42
PARTITION_WEIGHT_SCALE = 1000
# Mixed student/land shares sum to 1 per partitioned graph; integer KaHIP
# weights keep seven digits of them.
PARTITION_AREA_WEIGHT_SCALE = 10_000_000
PARTITION_MODE = "strong"

# Version of the portable partition artifact written next to each cached graph.
PARTITION_ARTIFACT_VERSION = 1


# ====================================================================== #
# Base graph
# ====================================================================== #
def build_base_graph(cfg: IngestConfig, *, weight_edges: bool = False) -> nx.Graph:
    """Depth-0 graph for ``cfg.unit``."""
    area = loaders.load_area_table(cfg)
    area2idx = {int(a): idx for idx, a in zip(area.index, area[cfg.unit])}

    G = nx.Graph()
    distance_dict = loaders.load_distance_dict(cfg, area2idx)
    neighbors = loaders.load_neighbors(cfg, area2idx)

    exempt = loaders.max_distance_exempt_areas(cfg, area2idx)
    population_attr = population_attribute(cfg.program_population)
    total_students = 0.0
    total_frl = 0.0
    total_eth = {eth: 0.0 for eth in AREA_ETHNICITIES}

    for idx, row in area.iterrows():
        attrs = {
            "area_id": int(row[cfg.unit]),
            "ge_students": float(row["ge_students"]),
            "ge_capacity": float(row["ge_capacity"]),
            "all_prog_students": float(row["all_prog_students"]),
            "all_prog_capacity": float(row["all_prog_capacity"]),
            "ge_enrolling_students": float(row["ge_enrolling_students"]),
            "all_prog_enrolling_students": float(row["all_prog_enrolling_students"]),
            "num_schools": int(row["num_schools"]),
            "FRL": float(row["FRL"]),
            "school_ids": list(row["school_ids"]),
            "lat": float(row["Lat"]),
            "lon": float(row["Lon"]),
            "max_distance_exempt": int(row[cfg.unit]) in exempt,
        }
        for eth in AREA_ETHNICITIES:
            attrs[eth] = float(row[eth])
            total_eth[eth] += attrs[eth]
        total_students += attrs[population_attr]
        total_frl += attrs["FRL"]
        G.add_node(idx, **attrs)

    for idx in area.index:
        for nb in neighbors.get(idx, []):
            G.add_edge(idx, nb)
    # Areas meeting only at a corner are not adjacent (edge_weights).
    geometry = loaders.load_census_shapefile(cfg.unit, cfg.data)
    edge_weights.drop_corner_contacts(G, geometry, cfg.unit)

    source_edges = {_edge_key(u, v) for u, v in G.edges()}
    manual_edges = []
    if cfg.unit == "Block":
        manual_edges = loaders.load_manual_block_edges(cfg)
        apply_block_edge_overrides(G, manual_edges)
    elif cfg.unit == "PlanningArea":
        # Planning areas joined across water (the layer's manual_edges); the
        # 2026-11-17 layer lists none, so its graphs are unchanged.
        manual_edges = loaders.load_manual_planning_area_edges(cfg)
        if manual_edges:
            apply_block_edge_overrides(G, manual_edges)

    if weight_edges:
        edge_weights.assign_boundary_weights(
            G,
            geometry,
            cfg.unit,
            source_edges=source_edges,
            manual_area_edges=manual_edges,
        )

    G.graph["distance_dict"] = distance_dict
    G.graph["school_data"] = _school_data(cfg)
    G.graph["program_population"] = cfg.program_population
    G.graph["F"] = (total_frl / total_students) if total_students else 0.0
    G.graph["R"] = {
        eth: (total_eth[eth] / total_students if total_students else 0.0)
        for eth in AREA_ETHNICITIES
    }
    return G


def _school_data(cfg: IngestConfig) -> dict:
    schools = loaders.load_schools(cfg)
    data = {}
    for _, row in schools.iterrows():
        info = row.to_dict()
        sid = info.pop("school_id", None)
        data[sid] = info
    return data


# ====================================================================== #
# Aggregation
# ====================================================================== #
def aggregate(parent_G: nx.Graph, partition: dict[int, int]) -> nx.Graph:
    """Collapse ``parent_G`` under ``partition`` (``{parent_node: part_id}``).

    Sums per-area attributes, rederives adjacency from parent edges that cross
    parts, recomputes centroids/distances, and records the mapping in
    ``G.graph['partition']`` (and each node's ``block_ids``).
    """
    new_G = nx.Graph()

    for node, part in partition.items():
        if part not in new_G:
            new_G.add_node(
                part,
                **{a: 0.0 for a in _SUM_ATTRS},
                **{e: 0.0 for e in AREA_ETHNICITIES},
                school_ids=[],
                block_ids=[],
                lat=0.0,
                lon=0.0,
                max_distance_exempt=False,
            )
        n = new_G.nodes[part]
        b = parent_G.nodes[node]
        for a in _SUM_ATTRS:
            n[a] += float(b[a])
        for a in _OPTIONAL_SUM_ATTRS:
            if a in b:
                n[a] = n.get(a, 0.0) + float(b[a])
        for e in AREA_ETHNICITIES:
            n[e] += float(b[e])
        n["school_ids"].extend(b.get("school_ids", []))
        n["max_distance_exempt"] |= bool(b.get("max_distance_exempt", False))
        if "area_id" in b:
            n["block_ids"].append(b["area_id"])
        else:
            n["block_ids"].extend(b["block_ids"])

    # population-weighted centroids
    acc: dict[int, list[float]] = {p: [0.0, 0.0, 0.0] for p in new_G.nodes()}
    for node, part in partition.items():
        b = parent_G.nodes[node]
        w = float(b["ge_students"]) + 1e-9
        acc[part][0] += w * float(b["lat"])
        acc[part][1] += w * float(b["lon"])
        acc[part][2] += w
    for part, (slat, slon, w) in acc.items():
        new_G.nodes[part]["lat"] = slat / w if w else 0.0
        new_G.nodes[part]["lon"] = slon / w if w else 0.0

    # Adjacency from crossing parent edges also reattaches school singletons.
    weighted = bool(parent_G.graph.get("weight_edges", False))
    for u, v, attrs in parent_G.edges(data=True):
        pu, pv = partition[u], partition[v]
        if pu != pv:
            if not new_G.has_edge(pu, pv):
                new_G.add_edge(pu, pv)
                if weighted:
                    new_G.edges[pu, pv].update(
                        {
                            edge_weights.SHARED_BOUNDARY_ATTR: 0.0,
                            edge_weights.BOUNDARY_WEIGHT_ATTR: 0,
                            edge_weights.MANUAL_EDGE_ATTR: False,
                        }
                    )
            if weighted:
                edge = new_G.edges[pu, pv]
                edge[edge_weights.SHARED_BOUNDARY_ATTR] += float(
                    attrs[edge_weights.SHARED_BOUNDARY_ATTR]
                )
                edge[edge_weights.BOUNDARY_WEIGHT_ATTR] += edge_weights.edge_weight(
                    parent_G, u, v
                )
                edge[edge_weights.MANUAL_EDGE_ATTR] |= bool(
                    attrs.get(edge_weights.MANUAL_EDGE_ATTR, False)
                )

    # distances between aggregated centroids
    nodes = list(new_G.nodes())
    new_G.graph["distance_dict"] = great_circle_distance_dict(
        nodes,
        [new_G.nodes[i]["lat"] for i in nodes],
        [new_G.nodes[i]["lon"] for i in nodes],
    )
    new_G.graph["F"] = parent_G.graph["F"]
    new_G.graph["R"] = parent_G.graph["R"]
    new_G.graph["school_data"] = parent_G.graph["school_data"]
    new_G.graph["program_population"] = parent_G.graph["program_population"]
    new_G.graph["partition"] = dict(partition)
    if weighted:
        for key in (
            "weight_edges",
            "boundary_crs",
            "boundary_weight_unit",
            "manual_edge_weight_m",
        ):
            new_G.graph[key] = parent_G.graph[key]
    if "manual_block_edges" in parent_G.graph:
        new_G.graph["manual_block_edges"] = parent_G.graph["manual_block_edges"]
        new_G.graph["manual_block_edge_fingerprint"] = parent_G.graph[
            "manual_block_edge_fingerprint"
        ]
    return new_G


# ====================================================================== #
# Hierarchy partitioning
# ====================================================================== #
def partition_cache_policy(
    unit: str, weight_edges: bool = False, area_weight: float = 0.5
) -> dict:
    """Return the partition policy included in graph cache namespaces."""
    policy = {
        "backend": "kahip",
        "backend_version": version("kahip"),
        "mode": PARTITION_MODE,
        "seed": PARTITION_SEED,
        "initial_imbalance": PARTITION_INITIAL_IMBALANCE,
        "weight_scale": PARTITION_WEIGHT_SCALE,
        "school_nodes_are_singletons": True,
        "oversized_nodes_are_singletons": True,
        "area_weight": float(area_weight),
        "area_weight_scale": PARTITION_AREA_WEIGHT_SCALE,
        "max_distance_exempt_nodes_stay_separate": True,
        "hierarchical": True,
        "node_targets": {
            str(depth): target
            for depth, target in sorted(LEVEL_NODE_TARGETS.get(unit, {}).items())
        },
    }
    if weight_edges:
        policy["edge_weighting"] = edge_weights.weighting_policy(unit)
    return policy


def population_attribute(program_population: str) -> str:
    """Node attribute representing the population selected during ingestion."""
    return "ge_students" if program_population == "GE" else "all_prog_students"


def _is_school_node(attrs: dict) -> bool:
    return bool(attrs.get("school_ids")) or float(attrs.get("num_schools", 0)) > 0


def _integer_population_weights(
    G: nx.Graph, nodes: list[int], population_attr: str
) -> list[int]:
    weights = []
    for node in nodes:
        population = float(G.nodes[node][population_attr])
        if not math.isfinite(population) or population < 0:
            raise ValueError(
                f"Invalid {population_attr}={population!r} for node {node}."
            )
        weights.append(round(population * PARTITION_WEIGHT_SCALE))
    # KaHIP needs a meaningful balance dimension even for an empty population.
    return weights if any(weights) else [1] * len(nodes)


def _balance_shares(
    G: nx.Graph, nodes: list[int], population_attr: str, area_weight: float
) -> list[float]:
    """Each node's share of the students and of the land, mixed by ``area_weight``.

    Needs ``node_areas.LAND_AREA_ATTR`` on every node. An empty population
    leaves the land share alone, and an empty land total the student share.
    """
    populations = [float(G.nodes[node][population_attr]) for node in nodes]
    areas = [float(G.nodes[node][node_areas.LAND_AREA_ATTR]) for node in nodes]
    for name, values in ((population_attr, populations), ("land area", areas)):
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError(f"Invalid {name} on a node being partitioned.")
    total_population, total_area = sum(populations), sum(areas)
    weight = area_weight if total_population else 1.0
    weight = weight if total_area else 0.0
    return [
        (1.0 - weight) * (population / total_population if total_population else 0.0)
        + weight * (area / total_area if total_area else 0.0)
        for population, area in zip(populations, areas)
    ]


def _vertex_weights(
    G: nx.Graph, nodes: list[int], population_attr: str, area_weight: float
) -> list[int]:
    if not area_weight:
        return _integer_population_weights(G, nodes, population_attr)
    weights = [
        round(share * PARTITION_AREA_WEIGHT_SCALE)
        for share in _balance_shares(G, nodes, population_attr, area_weight)
    ]
    return weights if any(weights) else [1] * len(nodes)


def _partition_graph_kahip(
    G: nx.Graph,
    target_partition_count: int,
    population_attr: str,
    area_weight: float = 0.0,
) -> tuple[dict[int, list[int]], float]:
    """Partition one connected graph, relaxing balance until output is valid."""
    nodes = sorted(G.nodes())
    if not nodes:
        return {}, PARTITION_INITIAL_IMBALANCE
    if not nx.is_connected(G):
        raise ValueError("_partition_graph_kahip requires a connected graph.")
    if target_partition_count <= 1:
        return {0: nodes}, PARTITION_INITIAL_IMBALANCE
    if target_partition_count >= len(nodes):
        return (
            {idx: [node] for idx, node in enumerate(nodes)},
            PARTITION_INITIAL_IMBALANCE,
        )

    import kahip

    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    xadj = [0]
    adjncy: list[int] = []
    adjacency_weights: list[int] = []
    for node in nodes:
        for neighbor in sorted(G.neighbors(node)):
            adjncy.append(node_to_idx[neighbor])
            adjacency_weights.append(edge_weights.edge_weight(G, node, neighbor))
        xadj.append(len(adjncy))
    vertex_weights = _vertex_weights(G, nodes, population_attr, area_weight)

    imbalance = PARTITION_INITIAL_IMBALANCE
    last_reason = "KaHIP returned no result"
    for _ in range(PARTITION_MAX_ATTEMPTS):
        try:
            _, membership = kahip.kaffpa(
                vertex_weights,
                xadj,
                adjacency_weights,
                adjncy,
                target_partition_count,
                imbalance,
                True,
                PARTITION_SEED,
                kahip.STRONG,
            )
        except Exception as exc:
            raise RuntimeError(
                "KaHIP failed while partitioning "
                f"{len(nodes)} nodes into at most {target_partition_count} parts."
            ) from exc

        if len(membership) != len(nodes):
            raise RuntimeError(
                f"KaHIP returned {len(membership)} memberships for {len(nodes)} nodes."
            )
        if any(part < 0 or part >= target_partition_count for part in membership):
            raise RuntimeError("KaHIP returned an out-of-range partition id.")

        groups: dict[int, list[int]] = {}
        totals: dict[int, int] = {}
        for node, weight, part in zip(nodes, vertex_weights, membership):
            part = int(part)
            groups.setdefault(part, []).append(node)
            totals[part] = totals.get(part, 0) + weight

        average = math.ceil(sum(vertex_weights) / target_partition_count)
        upper_bound = (1 + imbalance) * average
        overweight = max(totals.values(), default=0) > upper_bound
        disconnected = any(
            not nx.is_connected(G.subgraph(group)) for group in groups.values()
        )
        if not overweight and not disconnected:
            compact = {
                new_part: groups[old_part]
                for new_part, old_part in enumerate(sorted(groups))
            }
            return compact, imbalance

        failures = []
        if overweight:
            failures.append("population imbalance")
        if disconnected:
            failures.append("disconnected aggregate")
        last_reason = " and ".join(failures)
        imbalance *= 2

    raise RuntimeError(
        f"KaHIP could not produce a valid partition after "
        f"{PARTITION_MAX_ATTEMPTS} attempts: {last_reason}."
    )


def _component_partition_counts(
    G: nx.Graph,
    components: list[list[int]],
    target_partition_count: int,
    population_attr: str,
    area_weight: float = 0.0,
) -> list[int]:
    """Allocate parts across components in proportion to the balanced weight."""
    if target_partition_count < len(components):
        raise ValueError(
            f"Cannot form at most {target_partition_count} connected aggregates from "
            f"{len(components)} connected components."
        )

    counts = [1] * len(components)
    if area_weight:
        nodes = [node for component in components for node in component]
        share = dict(
            zip(nodes, _balance_shares(G, nodes, population_attr, area_weight))
        )
        populations = [sum(share[node] for node in component) for component in components]
    else:
        populations = [
            sum(float(G.nodes[node][population_attr]) for node in component)
            for component in components
        ]
    if not any(populations):
        populations = [float(len(component)) for component in components]
    remaining = min(target_partition_count, sum(map(len, components))) - len(components)
    while remaining:
        candidates = [
            idx
            for idx, component in enumerate(components)
            if counts[idx] < len(component)
        ]
        chosen = max(
            candidates,
            key=lambda idx: (populations[idx] / counts[idx], -idx),
        )
        counts[chosen] += 1
        remaining -= 1
    return counts


def _oversized_nodes(
    G: nx.Graph,
    nodes: list[int],
    target_partition_count: int,
    population_attr: str,
    area_weight: float,
) -> list[int]:
    """Nodes too heavy for any part at the initial imbalance, kept as singletons.

    KaHIP bounds every part by ``(1 + imbalance)`` times the average, so one
    indivisible node above that bound (a 2.5 km^2 park block under area
    balancing, or a dense block under student balancing) forces the imbalance
    up for the whole level and the bound stops constraining anything else.
    Such nodes become their own parts instead, like school nodes; removing
    them lowers the average, so the test repeats until no node exceeds it.
    """
    remaining = sorted(nodes)
    oversized: list[int] = []
    while remaining and target_partition_count - len(oversized) > 1:
        weights = _vertex_weights(G, remaining, population_attr, area_weight)
        parts = target_partition_count - len(oversized)
        bound = (1 + PARTITION_INITIAL_IMBALANCE) * math.ceil(sum(weights) / parts)
        heavy = {node for node, weight in zip(remaining, weights) if weight > bound}
        if not heavy:
            break
        oversized.extend(sorted(heavy))
        remaining = [node for node in remaining if node not in heavy]
    return oversized


def _partition_non_school_nodes(
    G: nx.Graph,
    target_partition_count: int,
    population_attr: str,
    area_weight: float = 0.0,
) -> tuple[dict[int, int], list[float]]:
    if not G:
        return {}, []
    partition_graph = G.copy()
    partition_graph.remove_edges_from(
        (u, v)
        for u, v in G.edges()
        if bool(G.nodes[u].get("max_distance_exempt", False))
        != bool(G.nodes[v].get("max_distance_exempt", False))
    )
    components = [
        sorted(component) for component in nx.connected_components(partition_graph)
    ]
    components.sort(key=lambda component: (-len(component), component[0]))
    counts = _component_partition_counts(
        G,
        components,
        target_partition_count,
        population_attr,
        area_weight,
    )

    partition: dict[int, int] = {}
    imbalances = []
    offset = 0
    for component, count in zip(components, counts):
        groups, imbalance = _partition_graph_kahip(
            partition_graph.subgraph(component).copy(),
            count,
            population_attr,
            area_weight,
        )
        imbalances.append(imbalance)
        for part, nodes in groups.items():
            for node in nodes:
                partition[node] = offset + part
        offset += len(groups)
    return partition, imbalances


def stable_area_ids(parent_G: nx.Graph, node: int) -> list[int]:
    """Stable identifiers for the base areas behind one parent node.

    Node integers are positional and depend on the partitioner, so they cannot
    identify a part across machines. The underlying census area ids can.
    """
    attrs = parent_G.nodes[node]
    if "area_id" in attrs:
        return [int(attrs["area_id"])]
    return sorted(int(area_id) for area_id in attrs["block_ids"])


def canonical_partition(
    parent_G: nx.Graph, partition: dict[int, int]
) -> dict[int, int]:
    """Renumber parts by their smallest stable area id.

    KaHIP labels its parts arbitrarily, so two runs that agree on membership can
    still disagree on numbering - which would renumber every coarse node. Sorting
    parts by content makes the numbering a function of the membership alone.
    """
    members: dict[int, list[int]] = {}
    for node, part in partition.items():
        members.setdefault(int(part), []).append(node)
    order = sorted(
        members,
        key=lambda part: min(
            area_id
            for node in members[part]
            for area_id in stable_area_ids(parent_G, node)
        ),
    )
    relabelled = {old: new for new, old in enumerate(order)}
    return {node: relabelled[int(part)] for node, part in partition.items()}


def partition_to_portable(
    parent_G: nx.Graph, partition: dict[int, int]
) -> dict[str, object]:
    """Serialize a partition as stable area ids, one sorted list per part."""
    parts: dict[int, list[int]] = {}
    for node, part in partition.items():
        parts.setdefault(int(part), []).extend(stable_area_ids(parent_G, node))
    return {
        "artifact_version": PARTITION_ARTIFACT_VERSION,
        "parts": [sorted(parts[part]) for part in sorted(parts)],
    }


def partition_from_portable(
    parent_G: nx.Graph, artifact: dict[str, object]
) -> dict[int, int]:
    """Rebuild a partition over ``parent_G`` from a portable artifact.

    Raises if the artifact does not cover exactly this graph's areas, so a stale
    or foreign artifact fails loudly instead of yielding a wrong graph.
    """
    if artifact.get("artifact_version") != PARTITION_ARTIFACT_VERSION:
        raise ValueError(
            "Partition artifact version "
            f"{artifact.get('artifact_version')!r} is not supported."
        )
    part_of_area: dict[int, int] = {}
    for part, area_ids in enumerate(artifact["parts"]):
        for area_id in area_ids:
            area_id = int(area_id)
            if area_id in part_of_area:
                raise ValueError(f"Area {area_id} appears in more than one part.")
            part_of_area[area_id] = part

    partition: dict[int, int] = {}
    covered: set[int] = set()
    for node in parent_G:
        area_ids = stable_area_ids(parent_G, node)
        parts = {part_of_area.get(area_id) for area_id in area_ids}
        if None in parts:
            missing = sorted(a for a in area_ids if a not in part_of_area)
            raise ValueError(
                f"Partition artifact is missing area ids {missing[:5]} (node {node})."
            )
        if len(parts) != 1:
            raise ValueError(
                f"Node {node} spans parts {sorted(parts)}; the artifact was built "
                "for a different graph hierarchy."
            )
        partition[node] = parts.pop()
        covered.update(area_ids)

    extra = sorted(set(part_of_area) - covered)
    if extra:
        raise ValueError(
            f"Partition artifact covers {len(extra)} area ids absent from the "
            f"graph, starting at {extra[:5]}."
        )
    return partition


def aggregate_level(
    parent_G: nx.Graph,
    target_node_count: int,
    program_population: str,
    *,
    partition: dict[int, int] | None = None,
    area_weight: float = 0.0,
) -> nx.Graph:
    """Build one coarse graph from its immediate finer parent graph.

    Pass ``partition`` to replay a previously computed membership instead of
    calling KaHIP; the coarse graph is then reproducible on any machine, whatever
    its native KaHIP build does. A nonzero ``area_weight`` balances a mix of
    student and land-area shares and needs ``node_areas.LAND_AREA_ATTR`` on
    every parent node.
    """
    school_nodes = sorted(
        node for node, attrs in parent_G.nodes(data=True) if _is_school_node(attrs)
    )
    if len(school_nodes) > target_node_count:
        raise ValueError(
            f"Target {target_node_count} cannot preserve {len(school_nodes)} school "
            "nodes as singleton vertices."
        )
    school_node_set = set(school_nodes)
    non_school_nodes = [node for node in parent_G if node not in school_node_set]
    non_school_target = target_node_count - len(school_nodes)
    if non_school_nodes and non_school_target < 1:
        raise ValueError(
            f"Target {target_node_count} cannot preserve {len(school_nodes)} school "
            "nodes and aggregate the remaining nodes."
        )

    population_attr = population_attribute(program_population)
    oversized: list[int] = []
    if partition is None:
        oversized = _oversized_nodes(
            parent_G, non_school_nodes, non_school_target, population_attr, area_weight
        )
        oversized_set = set(oversized)
        rest = [node for node in non_school_nodes if node not in oversized_set]
        rest_target = non_school_target - len(oversized)
        if rest and rest_target < 1:
            raise ValueError(
                f"Target {target_node_count} cannot hold {len(school_nodes)} school "
                f"and {len(oversized)} oversized singletons and aggregate the rest."
            )
        partition, imbalances = _partition_non_school_nodes(
            parent_G.subgraph(rest).copy(),
            rest_target,
            population_attr,
            area_weight,
        )
        next_part = max(partition.values(), default=-1) + 1
        for node in [*school_nodes, *oversized]:
            partition[node] = next_part
            next_part += 1
        replayed = False
    else:
        imbalances = []
        replayed = True

    partition = canonical_partition(parent_G, partition)
    coarse = aggregate(parent_G, partition)
    coarse.graph.update(
        {
            "partition_backend": "replayed" if replayed else "kahip",
            "partition_mode": PARTITION_MODE,
            "partition_seed": PARTITION_SEED,
            "partition_population_attribute": population_attr,
            "partition_initial_imbalance": PARTITION_INITIAL_IMBALANCE,
            "partition_imbalance": max(imbalances, default=PARTITION_INITIAL_IMBALANCE),
            "partition_numbering": "canonical_min_area_id",
            "target_node_count": target_node_count,
            "actual_node_count": len(coarse),
            "school_singleton_count": len(school_nodes),
            "oversized_singleton_count": len(oversized),
        }
    )
    coarse.graph["partition_area_weight"] = float(area_weight)
    return coarse


def build_hierarchy(
    cfg: IngestConfig, *, weight_edges: bool = False, area_weight: float = 0.5
) -> dict[int, nx.Graph]:
    """Build every predefined level sequentially from its immediate parent."""
    graphs: dict[int, nx.Graph] = {0: build_base_graph(cfg, weight_edges=weight_edges)}
    for depth, target in sorted(LEVEL_NODE_TARGETS[cfg.unit].items()):
        parent = graphs[depth - 1]
        if area_weight:
            node_areas.attach_land_areas(parent, cfg.unit, cfg.data)
        graphs[depth] = aggregate_level(
            parent, target, cfg.program_population, area_weight=area_weight
        )
    return graphs


def _edge_key(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)
