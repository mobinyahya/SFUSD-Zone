from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from loaders import load_scenario
from loaders.geography import load_unit_geometry
from loaders.planning_areas import (
    PLANNING_AREA_ADJACENCY_ROLE,
    add_planning_areas,
    is_planning_area_id,
    load_planning_area_geometry,
    match_points_to_planning_areas,
    planning_area_role,
)


def write_planning_areas(path, ids=(41301, 41302, 42001), **columns):
    """Three side-by-side 0.01-degree squares; the last one an island."""
    boxes = [
        box(-122.50, 37.70, -122.49, 37.71),
        box(-122.49, 37.70, -122.48, 37.71),
        box(-122.48, 37.70, -122.47, 37.71),
    ]
    frame = {
        "PlanningArea": list(ids),
        "School_Cod": [int(value) // 100 for value in ids],
        "island": [False, False, True],
        **columns,
    }
    gpd.GeoDataFrame(frame, geometry=boxes, crs="EPSG:4326").to_file(
        path, layer="planning_areas", driver="GPKG"
    )
    return path


def _scenario(tmp_path, scenario_factory, group="optimization", **layer):
    path = write_planning_areas(tmp_path / "planning_areas.gpkg", **layer)
    return scenario_factory(
        sources={planning_area_role(group): {"path": str(path)}},
        filters={group: {"geography_vintage": "2020"}},
    )


def test_layer_loads_ids_schools_and_island_flags(tmp_path, scenario_factory):
    scenario = _scenario(tmp_path, scenario_factory)

    areas = load_planning_area_geometry(scenario, "optimization")

    assert areas["PlanningArea"].tolist() == [41301, 41302, 42001]
    assert areas["School_Cod"].tolist() == [413, 413, 420]
    assert areas["island"].tolist() == [False, False, True]
    unit = load_unit_geometry(scenario, "optimization", "PlanningArea")
    assert unit.columns.tolist() == ["PlanningArea", "geometry"]


@pytest.mark.parametrize(
    ("ids", "message"),
    [
        ((41301, 41302, 6075010100), "not 5 digits"),
        ((41301, 41301, 42001), "repeats ids"),
    ],
)
def test_layer_rejects_ids_that_are_not_planning_area_ids(
    tmp_path, scenario_factory, ids, message
):
    scenario = _scenario(tmp_path, scenario_factory, ids=ids)
    with pytest.raises(ValueError, match=message):
        load_planning_area_geometry(scenario, "optimization")


def test_layer_rejects_ids_without_their_school_prefix(tmp_path, scenario_factory):
    scenario = _scenario(
        tmp_path, scenario_factory, ids=(41301, 41302, 42001)
    )
    path = scenario.source(planning_area_role("optimization")).path
    frame = gpd.read_file(path)
    frame["School_Cod"] = [413, 413, 999]
    frame.to_file(path, layer="planning_areas", driver="GPKG")
    with pytest.raises(ValueError, match="start with their School_Cod"):
        load_planning_area_geometry(scenario, "optimization")


def test_points_take_their_own_planning_area(tmp_path, scenario_factory):
    scenario = _scenario(tmp_path, scenario_factory)
    points = pd.DataFrame(
        {
            "latitude": [37.705, 37.705, 37.705, 37.705, None, 95.0],
            "longitude": [-122.495, -122.475, -122.49, -122.60, -122.49, -122.49],
        }
    )

    matched = match_points_to_planning_areas(
        points,
        scenario,
        "optimization",
        latitude_column="latitude",
        longitude_column="longitude",
    )

    # A point on the shared edge takes the smaller id; one off the map, without
    # coordinates, or with invalid ones has none.
    assert matched.iloc[:3].tolist() == [41301, 42001, 41301]
    assert matched.iloc[3:].isna().all()
    assert str(matched.dtype) == "Int64"


def test_tables_gain_a_planning_area_column_only_when_bound(tmp_path, scenario_factory):
    students = pd.DataFrame({"latitude": [37.705], "longitude": [-122.485]})
    schools = pd.DataFrame({"school_id": [413], "lat": [37.705], "lon": [-122.495]})
    unbound = scenario_factory(sources={})
    assert add_planning_areas(students, unbound, "optimization", style="student") is (
        students
    )

    scenario = _scenario(tmp_path, scenario_factory, group="assignment")
    placed = add_planning_areas(students, scenario, "assignment", style="student")
    located = add_planning_areas(schools, scenario, "assignment", style="school")

    assert placed["planning_area"].tolist() == [41302]
    assert located["PlanningArea"].tolist() == [41301]
    assert "planning_area" not in students


def test_planning_area_ids_never_look_like_census_geoids_or_schools():
    assert is_planning_area_id(41301)
    assert not is_planning_area_id(413)
    assert not is_planning_area_id(1731)
    assert not is_planning_area_id(60750101001)
    assert not is_planning_area_id(60750101001000)


def test_base_geographies_bind_planning_areas_with_their_adjacency(tmp_path):
    import yaml

    from loaders.config import BASE_CONFIG_PATH

    base = yaml.safe_load(BASE_CONFIG_PATH.read_text(encoding="utf-8"))
    del base["geographies"]["2020"]["planning_area_adjacency"]
    path = tmp_path / "base.yaml"
    path.write_text(yaml.safe_dump(base), encoding="utf-8")
    with pytest.raises(ValueError, match="planning_area_adjacency together"):
        load_scenario({"scenario": "legacy", "overrides": {}}, base_path=path)


@pytest.mark.parametrize("vintage", ["2010", "2020"])
def test_both_registry_vintages_bind_the_same_planning_areas(vintage):
    scenario = load_scenario(
        {
            "scenario": "attendance-areas-2627",
            "overrides": {
                "filters": {
                    "optimization": {"geography_vintage": vintage, "frl_estimate": None},
                    "assignment": {"geography_vintage": vintage, "frl_estimate": None},
                }
            },
        }
    )

    layer = scenario.source(planning_area_role("optimization")).path
    assert layer.name == "planning_areas.gpkg"
    assert scenario.source(planning_area_role("assignment")).path == layer
    adjacency = scenario.source(PLANNING_AREA_ADJACENCY_ROLE).path
    assert adjacency.name == "adjacency_matrix_planning_area.csv"
    assert adjacency.parent == layer.parent
    assert scenario.source(planning_area_role("optimization")).geography_vintage is None
