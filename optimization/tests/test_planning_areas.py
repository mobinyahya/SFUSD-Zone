"""The Block_PA level: planning areas replayed onto a synthetic Block_0 graph."""

import networkx as nx
import pytest

from optimization.config import OptimizationConfig
from optimization.data import planning_areas
from optimization.data.dataset import Dataset
from optimization.levels import LevelSpec
from optimization.tests.synthetic import make_grid_graph


def _grid(rows=3, cols=4, schools=None):
    """``rows x cols`` grid; node ``r*cols + c`` is block ``1000 + node``."""
    return make_grid_graph(rows, cols, schools=schools if schools is not None else {})


def _block(node):
    return 1000 + node


def _members(G):
    """``{pa: sorted list of block-id tuples, one per node}``."""
    out = {}
    for _, attrs in G.nodes(data=True):
        pa = attrs[planning_areas.PLANNING_AREA_ATTR]
        out.setdefault(pa, []).append(tuple(sorted(attrs["block_ids"])))
    return {pa: sorted(nodes) for pa, nodes in out.items()}


def test_blocks_of_one_planning_area_become_one_node():
    # Columns 0-1 are PA 11, columns 2-3 PA 12.
    G = _grid()
    block_pa = {_block(n): 11 if n % 4 < 2 else 12 for n in G}

    coarse = planning_areas.build_planning_area_graph(G, block_pa, "GE")

    assert len(coarse) == 2
    assert _members(coarse) == {
        11: [tuple(_block(n) for n in (0, 1, 4, 5, 8, 9))],
        12: [tuple(_block(n) for n in (2, 3, 6, 7, 10, 11))],
    }
    assert coarse.number_of_edges() == 1
    assert sum(a["ge_students"] for _, a in coarse.nodes(data=True)) == 12
    assert coarse.graph["partition_backend"] == "planning_areas"
    assert coarse.graph["planning_area_count"] == 2
    assert coarse.graph["planning_area_split_count"] == 0


def test_school_blocks_stay_singletons_and_a_cut_pa_splits_into_pieces():
    # A 1x5 path, all one PA, with a school in the middle block: the school
    # node is its own vertex and the two sides become separate nodes.
    G = make_grid_graph(1, 5, schools={2: 500})
    block_pa = {_block(n): 7 for n in G}

    coarse = planning_areas.build_planning_area_graph(G, block_pa, "GE")

    assert _members(coarse) == {
        7: [
            (_block(0), _block(1)),
            (_block(2),),
            (_block(3), _block(4)),
        ]
    }
    school = [n for n, a in coarse.nodes(data=True) if a["school_ids"]]
    assert len(school) == 1 and coarse.nodes[school[0]]["school_ids"] == [500]
    assert coarse.degree(school[0]) == 2
    assert coarse.graph["school_singleton_count"] == 1
    assert coarse.graph["planning_area_split_count"] == 1


def test_noncontiguous_pa_blocks_become_separate_nodes():
    # PA 1 is the first column plus the far corner; PA 2 is everything else.
    G = _grid(3, 3)
    block_pa = {_block(n): 1 if n in {0, 3, 6, 8} else 2 for n in G}

    coarse = planning_areas.build_planning_area_graph(G, block_pa, "GE")

    assert _members(coarse)[1] == [
        (_block(0), _block(3), _block(6)),
        (_block(8),),
    ]
    for _, attrs in coarse.nodes(data=True):
        members = [n for n in G if _block(n) in attrs["block_ids"]]
        assert nx.is_connected(G.subgraph(members))


def test_unmapped_blocks_take_their_neighbours_majority_pa():
    # Block 5 (middle right) and 11 (bottom right) are off the crosswalk.
    # Block 5's mapped neighbours are 1 (PA 3), 4 (PA 3), 9 (PA 4): PA 3.
    # Block 11 then sees 7 (PA 4) and 10 (PA 4): PA 4.
    G = _grid(3, 4)
    block_pa = {_block(n): 3 if n < 5 else 4 for n in G if n not in {5, 11}}
    block_pa[_block(7)] = 4

    coarse = planning_areas.build_planning_area_graph(G, block_pa, "GE")

    members = _members(coarse)
    assert _block(5) in members[3][0]
    assert _block(11) in members[4][0]
    assert coarse.graph["unassigned_node_count"] == 0


def test_fill_breaks_ties_to_the_smaller_pa_and_leaves_unreachable_nodes():
    G = nx.Graph([(0, 1), (1, 2)])
    G.add_node(3)  # no neighbours at all
    filled = planning_areas.fill_unmapped(G, {0: 9, 1: None, 2: 5, 3: None})
    assert filled == {0: 9, 1: 5, 2: 5, 3: None}


def test_unreachable_unmapped_block_is_its_own_node():
    G = _grid(1, 3)
    G.add_node(99, **{**G.nodes[0], "area_id": 5000, "school_ids": []})
    block_pa = {_block(n): 1 for n in range(3)}

    coarse = planning_areas.build_planning_area_graph(G, block_pa, "GE")

    assert _members(coarse) == {
        1: [tuple(_block(n) for n in range(3))],
        None: [(5000,)],
    }
    assert coarse.graph["unassigned_node_count"] == 1


def test_max_distance_exempt_blocks_do_not_share_a_node_with_the_mainland():
    G = _grid(1, 4)
    for node in (2, 3):
        G.nodes[node]["max_distance_exempt"] = True
    block_pa = {_block(n): 1 for n in G}

    coarse = planning_areas.build_planning_area_graph(G, block_pa, "GE")

    assert _members(coarse) == {
        1: [(_block(0), _block(1)), (_block(2), _block(3))]
    }
    exempt = {
        tuple(sorted(a["block_ids"])): a["max_distance_exempt"]
        for _, a in coarse.nodes(data=True)
    }
    assert exempt == {(_block(0), _block(1)): False, (_block(2), _block(3)): True}


def test_node_numbering_is_canonical_by_smallest_block():
    G = _grid(2, 3)
    # PA ids deliberately run against block order.
    block_pa = {_block(n): 90 if n % 3 == 0 else 10 for n in G}

    first = planning_areas.build_planning_area_graph(G, block_pa, "GE")
    second = planning_areas.build_planning_area_graph(G.copy(), dict(block_pa), "GE")

    assert first.graph["partition"] == second.graph["partition"]
    assert first.nodes[0]["block_ids"][0] == _block(0)
    assert first.nodes[0][planning_areas.PLANNING_AREA_ATTR] == 90


def test_load_block_planning_areas_skips_blank_pas(tmp_path):
    path = tmp_path / "crosswalk.csv"
    path.write_text("Block,pa_id,method\n10,101,students\n11,,none\n12,102,area\n")

    data = _scenario_with_crosswalk(tmp_path, path)
    assert planning_areas.load_block_planning_areas(data) == {10: 101, 12: 102}


def _scenario_with_crosswalk(tmp_path, path):
    from loaders import DataScenario

    return DataScenario.load(
        {
            "scenario": "legacy",
            "overrides": {
                "roots": {"cache": str(tmp_path / "cache")},
                "sources": {planning_areas.PLANNING_AREA_ROLE: {"path": str(path)}},
            },
        }
    )


def test_duplicate_blocks_in_the_crosswalk_are_rejected(tmp_path):
    path = tmp_path / "crosswalk.csv"
    path.write_text("Block,pa_id\n10,101\n10,102\n")
    with pytest.raises(ValueError, match="more than once"):
        planning_areas.load_block_planning_areas(
            _scenario_with_crosswalk(tmp_path, path)
        )


# ---------------------------------------------------------------------- #
# Dataset
# ---------------------------------------------------------------------- #
def _config(tmp_path, crosswalk=None, **overrides):
    overrides_data = {"roots": {"cache": str(tmp_path / "cache")}}
    if crosswalk is not None:
        overrides_data["sources"] = {
            planning_areas.PLANNING_AREA_ROLE: {"path": str(crosswalk)}
        }
    params = {
        "centroids_type": "6-zone-3",
        "levels": ["Block_PA", "Block_0"],
        "data": {"scenario": "legacy", "overrides": overrides_data},
        "partition_area_weight": 0.0,
    }
    params.update(overrides)
    return OptimizationConfig(**params)


def test_config_accepts_block_pa_in_a_pipeline(tmp_path):
    config = _config(
        tmp_path,
        levels=None,
        steps=[
            {"name": "coarse", "level": "Block_PA"},
            {"name": "refine", "level": "Block_0", "inputs": [{"source": "coarse"}]},
        ],
    )
    assert [LevelSpec.parse(level).name for level in config.levels] == [
        "Block_PA",
        "Block_0",
    ]
    with pytest.raises(ValueError, match="Unknown named level|Malformed"):
        _config(tmp_path, levels=["Block_XX"])


def test_block_pa_cache_key_adds_the_crosswalk_and_keeps_block_0s(tmp_path):
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    first.write_text("Block,pa_id\n1000,1\n")
    second.write_text("Block,pa_id\n1000,2\n")
    one, two = Dataset(_config(tmp_path, first)), Dataset(_config(tmp_path, second))
    pa, base = LevelSpec.parse("Block_PA"), LevelSpec.parse("Block_0")

    assert one._graph_path(base) == two._graph_path(base)
    assert one._graph_path(pa) != two._graph_path(pa)
    assert one._graph_path(pa) != one._graph_path(base)
    # The crosswalk joins only the Block_PA key.
    assert planning_areas.PLANNING_AREA_ROLE not in (
        one._graph_namespace.source_manifest["sources"]
    )


def test_dataset_builds_block_pa_from_block_0(tmp_path, monkeypatch):
    base = _grid(2, 2, schools={0: 100})
    crosswalk = tmp_path / "crosswalk.csv"
    crosswalk.write_text(
        "Block,pa_id\n" + "".join(f"{_block(n)},{5 if n < 2 else 6}\n" for n in base)
    )
    monkeypatch.setattr(
        "optimization.data.graph_builder.build_base_graph",
        lambda cfg, **kwargs: base,
    )
    dataset = Dataset(_config(tmp_path, crosswalk))

    G = dataset.graph_for("Block_PA")

    assert _members(G) == {
        5: [(_block(0),), (_block(1),)],
        6: [(_block(2), _block(3))],
    }
    # Cached under its own payload name and reloaded without rebuilding.
    monkeypatch.setattr(
        planning_areas,
        "build_planning_area_graph",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("rebuilt")),
    )
    assert _members(Dataset(_config(tmp_path, crosswalk)).graph_for("Block_PA")) == (
        _members(G)
    )
