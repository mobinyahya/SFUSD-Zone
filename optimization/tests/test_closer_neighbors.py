import pickle

import geopandas as gpd
import networkx as nx
import pandas as pd
import pytest
from shapely.geometry import box

from optimization.data.closer_neighbors import (
    CLOSER_NEIGHBOR_CACHE_SCHEMA_VERSION,
    CloserNeighborArtifactStore,
)
from optimization.levels import LevelSpec


def _base_geometry():
    return gpd.GeoDataFrame(
        {
            "Block": [10, 11, 12],
            "geometry": [
                box(-122.400, 37.740, -122.390, 37.760),
                box(-122.420, 37.770, -121.000, 37.780),
                box(-122.505, 37.745, -122.495, 37.755),
            ],
        },
        crs="EPSG:4326",
    )


def _schools():
    return pd.DataFrame({"school_id": [100], "lat": [37.750], "lon": [-122.500]})


def _graph():
    G = nx.path_graph(3)
    for node, area_id in enumerate((10, 11, 12)):
        G.nodes[node]["area_id"] = area_id
    G.graph["distance_dict"] = {2: {0: 1.0, 1: 2.0, 2: 0.0}}
    return G


def _scenario(tmp_path, scenario_factory):
    census = tmp_path / "areas.shp"
    crosswalk = tmp_path / "crosswalk.csv"
    schools = tmp_path / "schools.csv"
    census.write_bytes(b"geometry-source")
    crosswalk.write_text("Block,BlockGroup\n10,1\n", encoding="utf-8")
    schools.write_text("school_id,lat,lon\n100,37.75,-122.5\n", encoding="utf-8")
    return scenario_factory(
        sources={
            "optimization.census": {"path": str(census)},
            "optimization.crosswalk": {"path": str(crosswalk)},
            "optimization.schools": {"path": str(schools)},
        },
        cache_root=tmp_path / "cache",
    )


def test_geometry_uses_closest_polygon_points_not_neighbor_centroids(
    tmp_path, scenario_factory
):
    G = _graph()
    store = CloserNeighborArtifactStore(
        _scenario(tmp_path, scenario_factory),
        geometry_loader=lambda unit: _base_geometry(),
        school_loader=_schools,
    )

    data = store.for_graph("Block_0", G)

    # The long neighbor's centroid is much farther east, but its nearest polygon
    # point is closer to the school than node 0's nearest point.
    assert G.graph["distance_dict"][2][1] > G.graph["distance_dict"][2][0]
    assert data.distances_miles[1][100] < data.distances_miles[0][100]
    assert data.closer_neighbors[0][100] == frozenset({1})


def test_aggregated_level_dissolves_all_member_geometries(tmp_path, scenario_factory):
    G = nx.path_graph(2)
    G.nodes[0]["block_ids"] = [10, 12]
    G.nodes[1]["block_ids"] = [11]
    store = CloserNeighborArtifactStore(
        _scenario(tmp_path, scenario_factory),
        geometry_loader=lambda unit: _base_geometry(),
        school_loader=_schools,
    )

    data = store.for_graph("Block_1", G)

    assert data.distances_miles[0][100] == 0.0
    assert data.closer_neighbors[1][100] == frozenset({0})


def test_cache_is_shared_by_level_and_reused_without_source_loaders(
    tmp_path, scenario_factory
):
    G = _graph()
    scenario = _scenario(tmp_path, scenario_factory)
    first = CloserNeighborArtifactStore(
        scenario,
        geometry_loader=lambda unit: _base_geometry(),
        school_loader=_schools,
    )
    expected = first.for_graph("Block_0", G)
    (path,) = (first.cache_dir / "closer_neighbors_Block_0").glob("*.pickle")

    def fail(*args, **kwargs):
        raise AssertionError("valid cache should not reload source data")

    cached = CloserNeighborArtifactStore(
        scenario,
        geometry_loader=fail,
        school_loader=fail,
    ).for_graph("Block_0", G)

    assert cached == expected
    assert path == (
        tmp_path
        / "cache"
        / "closer_neighbors"
        / f"v{CLOSER_NEIGHBOR_CACHE_SCHEMA_VERSION}"
        / "closer_neighbors_Block_0"
        / path.name
    )
    with path.open("rb") as file:
        payload = pickle.load(file)
    assert payload["schema_version"] == CLOSER_NEIGHBOR_CACHE_SCHEMA_VERSION
    assert payload["level"] == "Block_0"
    assert len(payload["variants"]) == 1


def test_level_file_keeps_distinct_graph_membership_variants(
    tmp_path, scenario_factory
):
    store = CloserNeighborArtifactStore(
        _scenario(tmp_path, scenario_factory),
        geometry_loader=lambda unit: _base_geometry(),
        school_loader=_schools,
    )
    first = nx.path_graph(2)
    first.nodes[0]["block_ids"] = [10, 12]
    first.nodes[1]["block_ids"] = [11]
    second = nx.path_graph(2)
    second.nodes[0]["block_ids"] = [10]
    second.nodes[1]["block_ids"] = [11, 12]

    store.for_graph("Block_1", first)
    store.for_graph("Block_1", second)

    assert len(store.level_variants("Block_1")) == 2
    assert (
        len(list((store.cache_dir / "closer_neighbors_Block_1").glob("*.pickle"))) == 2
    )


def test_cache_schema_version_invalidates_stale_in_file_data(
    tmp_path, scenario_factory
):
    G = _graph()
    scenario = _scenario(tmp_path, scenario_factory)
    CloserNeighborArtifactStore(
        scenario,
        geometry_loader=lambda unit: _base_geometry(),
        school_loader=_schools,
    ).for_graph("Block_0", G)
    (path,) = (
        tmp_path
        / "cache"
        / "closer_neighbors"
        / f"v{CLOSER_NEIGHBOR_CACHE_SCHEMA_VERSION}"
        / "closer_neighbors_Block_0"
    ).glob("*.pickle")
    with path.open("wb") as file:
        pickle.dump(
            {
                "schema_version": CLOSER_NEIGHBOR_CACHE_SCHEMA_VERSION - 1,
                "level": "Block_0",
                "unit": "Block",
                "variants": {"stale": {}},
            },
            file,
        )
    store = CloserNeighborArtifactStore(
        scenario,
        geometry_loader=lambda unit: _base_geometry(),
        school_loader=_schools,
    )

    data = store.for_graph("Block_0", G)

    assert data.closer_neighbors[0][100] == frozenset({1})
    with path.open("rb") as file:
        payload = pickle.load(file)
    assert payload["schema_version"] == CLOSER_NEIGHBOR_CACHE_SCHEMA_VERSION
    assert "stale" not in payload["variants"]


def test_source_bytes_are_part_of_closer_neighbor_variant_identity(
    tmp_path, scenario_factory
):
    scenario = _scenario(tmp_path, scenario_factory)
    first = CloserNeighborArtifactStore(
        scenario,
        geometry_loader=lambda unit: _base_geometry(),
        school_loader=_schools,
    )
    first.for_graph("Block_0", _graph())

    scenario.source("optimization.schools").path.write_text(
        "school_id,lat,lon\n100,37.7500,-122.5000\n",
        encoding="utf-8",
    )
    second = CloserNeighborArtifactStore(
        scenario,
        geometry_loader=lambda unit: _base_geometry(),
        school_loader=_schools,
    )
    second.for_graph("Block_0", _graph())

    variants = second.level_variants("Block_0")
    assert len(variants) == 2
    assert len({variant["source_fingerprint"] for variant in variants.values()}) == 2


def test_crosswalk_bytes_are_part_of_closer_neighbor_variant_identity(
    tmp_path, scenario_factory
):
    scenario = _scenario(tmp_path, scenario_factory)
    first = CloserNeighborArtifactStore(
        scenario,
        geometry_loader=lambda unit: _base_geometry(),
        school_loader=_schools,
    )
    first.for_graph("Block_0", _graph())

    scenario.source("optimization.crosswalk").path.write_text(
        "Block,BlockGroup\n10,2\n", encoding="utf-8"
    )
    second = CloserNeighborArtifactStore(
        scenario,
        geometry_loader=lambda unit: _base_geometry(),
        school_loader=_schools,
    )
    second.for_graph("Block_0", _graph())

    variants = second.level_variants("Block_0")
    assert len(variants) == 2
    assert len({variant["source_fingerprint"] for variant in variants.values()}) == 2


@pytest.mark.parametrize(
    "level_name",
    [
        "Block_0",
        "Block_1",
        "Block_2",
        "Block_3",
        "Block_4",
        "BlockGroup_0",
        "BlockGroup_1",
        "BlockGroup_2",
    ],
)
def test_artifact_supports_every_predefined_level(
    tmp_path, level_name, scenario_factory
):
    level = LevelSpec.parse(level_name)
    geometry = _base_geometry().rename(columns={"Block": level.unit})
    if level.is_base:
        G = _graph()
    else:
        G = nx.path_graph(2)
        G.nodes[0]["block_ids"] = [10, 12]
        G.nodes[1]["block_ids"] = [11]
    store = CloserNeighborArtifactStore(
        _scenario(tmp_path, scenario_factory),
        geometry_loader=lambda unit: geometry,
        school_loader=_schools,
    )

    data = store.for_graph(level, G)

    assert set(data.closer_neighbors) == set(G.nodes())
    assert store.level_variants(level)


def test_a_split_legacy_cache_is_written_as_v5_and_not_served_as_current(
    tmp_path, scenario_factory
):
    import shutil

    from optimization.data.closer_neighbors import split_legacy_cache

    scenario = _scenario(tmp_path, scenario_factory)
    store = CloserNeighborArtifactStore(
        scenario,
        geometry_loader=lambda unit: _base_geometry(),
        school_loader=_schools,
    )
    first = nx.path_graph(2)
    first.nodes[0]["block_ids"] = [10, 12]
    first.nodes[1]["block_ids"] = [11]
    second = nx.path_graph(2)
    second.nodes[0]["block_ids"] = [10]
    second.nodes[1]["block_ids"] = [11, 12]
    expected = [store.for_graph("Block_1", G) for G in (first, second)]
    # Rewrite the cache in the v4 layout: one file holding every variant.
    legacy = tmp_path / "cache" / "closer_neighbors" / "v4"
    legacy.mkdir(parents=True)
    with (legacy / "closer_neighbors_Block_1.pickle").open("wb") as file:
        pickle.dump(
            {
                "schema_version": 4,
                "level": "Block_1",
                "unit": "Block",
                "variants": store.level_variants("Block_1"),
            },
            file,
        )
    shutil.rmtree(store.cache_dir)

    written = split_legacy_cache(tmp_path / "cache")
    assert len(written) == 2
    assert all("/closer_neighbors/v5/" in str(path) for path in written)
    assert expected  # built under the current version before the rewrite

    # v4/v5 variants predate the corner-contact rule (v6), so the current
    # cache rebuilds rather than serving them.
    def fail(*args, **kwargs):
        raise AssertionError("rebuilding")

    reader = CloserNeighborArtifactStore(
        scenario, geometry_loader=fail, school_loader=fail
    )
    with pytest.raises(AssertionError, match="rebuilding"):
        reader.for_graph("Block_1", first)
