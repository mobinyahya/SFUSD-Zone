from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import MultiPolygon, box

from analysis.data_prep.build_planning_area_unit import build

CRS = "EPSG:2227"  # US feet, as the district's shapefile


def _source(tmp_path):
    """Seven rows in feet: shared edges, corners, noise, a sliver, an island."""
    rows = [
        ("500", box(-6000, 0, 1000, 1000)),  # A: wide, so the mainland is largest
        ("500", box(1000, 0, 2000, 1000)),  # B: shares an edge with A
        # C: above A, corner-touching B, plus an island of 6.25M sq ft (0.58 km2)
        (
            "600",
            MultiPolygon([box(0, 1000, 1000, 2000), box(0, 10_000, 2500, 12_500)]),
        ),
        ("600", box(2000, 1000, 3000, 2000)),  # D: touches B at a corner only
        ("600", box(3000.001, 1000, 4000, 2000)),  # E: 0.001 ft from D
        ("700", box(4000.5, 1000, 5000, 2000)),  # F: 0.5 ft from E, so isolated
        ("500", box(2000, 0, 2000.5, 10)),  # a 5 sq ft sliver against B
    ]
    path = tmp_path / "Planning_Areas.shp"
    gpd.GeoDataFrame(
        {"School_Cod": [code for code, _ in rows]},
        geometry=[geometry for _, geometry in rows],
        crs=CRS,
    ).to_file(path)
    return path


@pytest.fixture
def built(tmp_path):
    output = tmp_path / "unit"
    output.mkdir()
    (output / "README.md").write_text("notes\n", encoding="utf-8")
    summary = build(_source(tmp_path), output, sliver_sqft=1000, tolerance=0.01)
    return summary, output


def _layer(output):
    layer = gpd.read_file(output / "planning_areas.gpkg", layer="planning_areas")
    return layer, dict(zip(layer["source_rows"], layer["PlanningArea"]))


def test_slivers_merge_into_their_schools_longest_neighbour(built):
    summary, output = built
    layer, _ = _layer(output)
    assert summary["slivers"] == {6: 1}
    assert summary["planning_areas"] == 6
    merged = layer.set_index("source_rows").loc["1+6"]
    assert merged["area_m2"] == pytest.approx((1000 * 1000 + 5) * 0.3048**2, rel=1e-4)


def test_ids_number_each_schools_areas_north_to_south_then_west_to_east(built):
    summary, output = built
    layer, ids = _layer(output)
    assert set(ids) == {"0", "1+6", "2", "3", "4", "5"}
    assert layer["School_Cod"].tolist() == (layer["PlanningArea"] // 100).tolist()
    points = layer.geometry.representative_point()
    layer["order"] = list(zip(-points.y, points.x))
    for _, school in layer.groupby("School_Cod"):
        ordered = school.sort_values("order")["PlanningArea"].tolist()
        first = int(ordered[0])
        assert first % 100 == 1
        assert ordered == list(range(first, first + len(ordered)))
    # C's representative point lies on its island, north of D and E; D is
    # west of E at the same latitude.
    assert (ids["2"], ids["3"], ids["4"]) == (60001, 60002, 60003)
    assert summary["id_range"] == (50001, 70001)


def test_adjacency_keeps_point_contacts_and_absorbs_digitizing_noise(built):
    summary, output = built
    _, ids = _layer(output)
    a, b, c, d, e, f = (ids[row] for row in ("0", "1+6", "2", "3", "4", "5"))
    rows = (output / "adjacency_matrix_planning_area.csv").read_text().splitlines()
    adjacency = {
        int(row.split(",")[0]): [int(value) for value in row.split(",")[1:]]
        for row in rows
    }
    assert list(adjacency) == sorted(adjacency)
    assert all(neighbours == sorted(neighbours) for neighbours in adjacency.values())
    assert {area: set(neighbours) for area, neighbours in adjacency.items()} == {
        a: {b, c},  # both along an edge
        b: {a, c, d},  # C and D at a corner only
        c: {a, b},
        d: {b, e},  # E across a 0.001 ft gap
        e: {d},
        f: set(),  # 0.5 ft away is not a neighbour
    }
    assert summary["components"] == [5, 1]
    assert summary["point_contacts"] == 2


def test_island_land_is_flagged_and_md5sums_cover_every_file(built):
    summary, output = built
    _, ids = _layer(output)
    assert summary["island_areas"] == [ids["2"]]
    names = [line.split()[1] for line in (output / "MD5SUMS").read_text().splitlines()]
    assert names == sorted(
        [
            "README.md",
            "adjacency_matrix_planning_area.csv",
            "planning_area_edges.csv",
            "planning_areas.csv",
            "planning_areas.gpkg",
        ]
    )


# -- the 2026-12-09 file: names only, a cut-out park, joins across water --------


def _named_source(tmp_path):
    """Four areas labelled by name only: west, a strip to be cut, east, an island."""
    rows = [
        ("West ES", box(0, 0, 1000, 1000)),
        ("West ES", box(1000, 0, 1400, 1000)),  # crossed by the park strip
        ("East ES", box(1400, 0, 2400, 1000)),
        ("East ES", box(10_000, 0, 11_000, 1000)),  # an island, out in the water
    ]
    path = tmp_path / "SFUSD_Updated_Planning_Areas.shp"
    gpd.GeoDataFrame(
        {"School_Nam": [name for name, _ in rows], "PlanID": [1, 2, 3, 3]},
        geometry=[geometry for _, geometry in rows],
        crs=CRS,
    ).to_file(path)
    reference = tmp_path / "reference.shp"
    gpd.GeoDataFrame(
        {"School_Nam": ["West ES", "East ES"], "School_Cod": ["500", "600"]},
        geometry=[box(0, 0, 1, 1), box(2, 2, 3, 3)],
        crs=CRS,
    ).to_file(reference)
    return path, reference


def test_school_codes_come_from_the_reference_names(tmp_path):
    source, reference = _named_source(tmp_path)
    summary = build(source, tmp_path / "unit", 1000, 0.01, school_codes=reference)
    layer, _ = _layer(tmp_path / "unit")
    assert sorted(layer["PlanningArea"]) == [50001, 50002, 60001, 60002]
    assert summary["schools"] == 2
    with pytest.raises(ValueError, match="pass --school-codes-from"):
        build(source, tmp_path / "other", 1000, 0.01)


def test_an_excluded_area_splits_the_areas_it_crosses(tmp_path):
    source, reference = _named_source(tmp_path)
    park = tmp_path / "park.gpkg"
    # A 100 ft strip through the middle of the 1000-1400 area, top to bottom.
    gpd.GeoDataFrame(geometry=[box(1150, -10, 1250, 1010)], crs=CRS).to_file(park)
    summary = build(
        source, tmp_path / "unit", 1000, 0.01, school_codes=reference, exclude=park
    )
    layer, _ = _layer(tmp_path / "unit")
    # The crossed area became two PAs, which no longer touch across the strip.
    assert summary["cut"]["rows_cut"] == 1
    assert summary["cut"]["pieces_after_cut"] == 2
    assert len(layer) == 5
    assert layer.geom_type.eq("Polygon").all()
    # 100 ft x 1000 ft, reported to the nearest 0.001 km2.
    assert summary["cut"]["removed_km2"] == pytest.approx(
        100 * 1000 * 0.3048**2 / 1e6, abs=5e-4
    )
    assert summary["components"] == [2, 2, 1]


def test_manual_block_edges_join_the_areas_they_cross(tmp_path):
    source, reference = _named_source(tmp_path)
    blocks = tmp_path / "blocks.shp"
    gpd.GeoDataFrame(
        {"GEOID20": ["060750000001001", "060750000002001"]},
        geometry=[box(2000, 400, 2100, 500), box(10_400, 400, 10_500, 500)],
        crs=CRS,
    ).to_file(blocks)
    edges = tmp_path / "edges.yaml"
    edges.write_text("edges:\n- - 60750000001001\n  - 60750000002001\n", encoding="utf-8")
    summary = build(
        source,
        tmp_path / "unit",
        1000,
        0.01,
        school_codes=reference,
        block_edges=(blocks, edges),
    )
    assert summary["manual_edges"] == [(60001, 60002)]
    assert summary["components"] == [4]
    manual = gpd.read_file(tmp_path / "unit" / "planning_areas.gpkg", layer="manual_edges")
    assert list(zip(manual["a"], manual["b"], strict=True)) == [(60001, 60002)]
