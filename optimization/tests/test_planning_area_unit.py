"""The ``PlanningArea`` base unit: ingestion, adjacency and unit plumbing."""

from types import SimpleNamespace

import geopandas as gpd
import networkx as nx
import pandas as pd
import pytest
from shapely.geometry import box

from benchmark.assignment import zone_building_blocks
from choice.estimate import student_area_column
from loaders.planning_areas import PLANNING_AREA_ADJACENCY_ROLE, planning_area_role
from loaders.tests.test_planning_areas import write_planning_areas
from metrics import spatial
from optimization.config import OptimizationConfig
from optimization.data import edge_weights, loaders
from optimization.data.loaders import IngestConfig
from optimization.levels import LevelSpec

PA_ROLE = planning_area_role("optimization")


def _students():
    """Two students in 41301 and 42001, one in a Block but outside every PA."""
    return pd.DataFrame(
        {
            "studentno": [1, 2, 3],
            "grade": ["KG", "KG", "KG"],
            "census_block": [1001, 1002, 1002],
            "census_blockgroup": [100, 100, 100],
            "census_tract": [10, 10, 10],
            "latitude": [37.705, 37.705, 37.705],
            "longitude": [-122.495, -122.475, -122.60],
            "idschoolattendance": [413, 420, 420],
            "enrolled_idschool": [413, 420, 420],
            "resolved_ethnicity": ["Hispanic", "White", "Asian"],
            "FRL Score": [1.0, 0.0, 1.0],
            "r1_ranked_idschool": ["[413]", "[420]", "[420]"],
            "r1_programs": ["['GE']", "['GE']", "['GE']"],
        }
    )


def _scenario(tmp_path, scenario_factory, **filters):
    cleaned = tmp_path / "Data" / "Cleaned"
    cleaned.mkdir(parents=True, exist_ok=True)
    student_path = cleaned / "enrolled_2122.csv"
    _students().to_csv(student_path, index=False)
    layer = write_planning_areas(tmp_path / "planning_areas.gpkg")
    adjacency = tmp_path / "adjacency_matrix_planning_area.csv"
    adjacency.write_text("41301,41302\n41302,41301,42001\n42001,41302\n")
    return scenario_factory(
        sources={
            "optimization.students": {"path": str(student_path)},
            PA_ROLE: {"path": str(layer)},
            PLANNING_AREA_ADJACENCY_ROLE: {"path": str(adjacency)},
        },
        filters={
            "optimization": {
                "years": ["2122"],
                "grades": ["KG"],
                "student_population": "enrolled",
                "rounds": [1],
                "program_population": "All",
                **filters,
            }
        },
        data_root=tmp_path,
    )


def _ingest(scenario, unit="PlanningArea"):
    return IngestConfig(unit=unit, data=scenario)


def test_students_are_placed_by_their_own_coordinates(tmp_path, scenario_factory):
    cfg = _ingest(_scenario(tmp_path, scenario_factory))

    students = loaders.load_students(cfg)
    stats = loaders.load_area_student_stats(cfg)

    # Student 3 has a Block but lies outside every PA, so ``ignore`` drops it.
    assert students["studentno"].tolist() == [1, 2]
    assert students["PlanningArea"].tolist() == [41301, 42001]
    assert stats.set_index("PlanningArea")["all_prog_students"].to_dict() == {
        41301: 1.0,
        42001: 1.0,
    }


def test_included_students_outside_every_planning_area_block_the_graph(
    tmp_path, scenario_factory
):
    cfg = _ingest(
        _scenario(tmp_path, scenario_factory, outside_district_students="include")
    )

    assert loaders.load_students(cfg)["studentno"].tolist() == [1, 2, 3]
    with pytest.raises(ValueError, match="Cannot construct a PlanningArea graph"):
        loaders.load_area_student_stats(cfg)


def test_census_units_keep_their_student_cache_keys(tmp_path, scenario_factory):
    with_layer = _scenario(tmp_path, scenario_factory)
    block_key = loaders._student_cache_namespace(_ingest(with_layer, "Block")).key
    unit_key = loaders._student_cache_namespace(_ingest(with_layer)).key

    # The census key reads neither the layer nor the unit.
    namespace = loaders._student_cache_namespace(_ingest(with_layer, "Block"))
    assert PA_ROLE not in namespace.source_manifest["sources"]
    assert "unit" not in namespace.parameters
    assert unit_key != block_key


def test_geometry_neighbors_and_island_exemption(tmp_path, scenario_factory):
    scenario = _scenario(tmp_path, scenario_factory)
    cfg = _ingest(scenario)

    assert loaders.census_geometry_roles(scenario, "PlanningArea") == [PA_ROLE]
    assert loaders.adjacency_role("PlanningArea") == PLANNING_AREA_ADJACENCY_ROLE
    assert loaders.adjacency_role("Block") == loaders.ADJACENCY_ROLE
    geometry = loaders.load_census_shapefile("PlanningArea", scenario)
    assert geometry["PlanningArea"].tolist() == [41301, 41302, 42001]
    neighbors = loaders.load_neighbors(cfg, {41301: 0, 41302: 1, 42001: 2})
    assert {node: sorted(nbs) for node, nbs in neighbors.items()} == {
        0: [1],
        1: [0, 2],
        2: [1],
    }
    assert loaders.max_distance_exempt_areas(cfg, [41301, 41302, 42001]) == {42001}
    latlon = loaders.load_area_latlon(cfg)
    assert latlon.loc[41301, "Lat"] == pytest.approx(37.705, abs=1e-6)


def test_planning_area_is_a_base_only_level():
    assert LevelSpec.parse("PlanningArea_0") == LevelSpec("PlanningArea", 0)
    assert OptimizationConfig(levels=["PlanningArea_0"]).unit == "PlanningArea"
    with pytest.raises(ValueError, match="No predefined graph size"):
        OptimizationConfig(levels=["PlanningArea_1"])
    with pytest.raises(ValueError, match="share one unit"):
        OptimizationConfig(levels=["Block_0", "PlanningArea_0"]).unit


def test_matching_reads_planning_areas_from_their_own_columns():
    problem = SimpleNamespace(level=LevelSpec("PlanningArea", 0))
    assert zone_building_blocks("PlanningArea") == "planning_area"
    assert student_area_column(problem) == "planning_area"


def test_boundary_weights_absorb_planning_area_digitizing_gaps():
    graph = nx.Graph()
    graph.add_nodes_from([(0, {"area_id": 41301}), (1, {"area_id": 41302})])
    graph.add_edge(0, 1)
    geometry = gpd.GeoDataFrame(
        {
            "PlanningArea": [41301, 41302],
            # A 1 mm gap, inside the 0.01 ft (3 mm) adjacency tolerance.
            "geometry": [box(0, 0, 100, 100), box(100.001, 0, 200, 100)],
        },
        crs="EPSG:32610",
    )
    edge_weights.assign_boundary_weights(
        graph, geometry, "PlanningArea", source_edges={(0, 1)}, manual_area_edges=[]
    )
    assert graph.edges[0, 1][edge_weights.SHARED_BOUNDARY_ATTR] == pytest.approx(
        100, abs=0.01
    )
    # Census layers keep exact intersections and their cache policy.
    assert edge_weights.boundary_tolerance("Block") == 0.0
    assert edge_weights.weighting_policy("Block") == edge_weights.weighting_policy()
    assert "boundary_tolerance_m" in edge_weights.weighting_policy("PlanningArea")


def test_spatial_metrics_stay_on_the_planning_area_graph():
    graph = nx.path_graph(3)
    solution = SimpleNamespace(
        level=LevelSpec("PlanningArea", 0),
        problem=SimpleNamespace(G=graph),
        assignment={0: 0, 1: 0, 2: 1},
    )
    assert spatial._block0_graph(solution, {}) is graph
    assert spatial._assignment_on_block0(solution, graph, {}) == solution.assignment
    assert spatial._metric_level(solution) == LevelSpec("PlanningArea", 0)
