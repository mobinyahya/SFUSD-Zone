from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, box

from analysis.data_prep.build_planning_area_crosswalk import (
    METRIC_CRS,
    block_pa_crosswalk,
    misplaced_students,
    read_unit_planning_areas,
)


def _frame(rows, **columns):
    return gpd.GeoDataFrame(
        columns, geometry=[geometry for geometry in rows], crs=METRIC_CRS
    )


def _pas():
    # Two PAs of school 500 side by side (west 0-100, east 100-200), one of
    # school 600 to the north (y 100-200).
    return _frame(
        [box(0, 0, 100, 100), box(100, 0, 200, 100), box(0, 100, 200, 200)],
        pa_id=[50001, 50002, 60001],
        school_code=[500, 500, 600],
    )


def _points(*xy):
    return _frame([Point(x, y) for x, y in xy])


def _row(crosswalk, block):
    return crosswalk.set_index("Block").loc[block]


def test_unit_planning_areas_keep_their_ids_and_school(tmp_path):
    unit = gpd.GeoDataFrame(
        {
            "PlanningArea": [70102, 70101],
            "School_Cod": [701, 701],
            "source_rows": ["3", "1+250"],
            "island": [False, False],
        },
        geometry=[box(0, 0, 10, 10), box(0, 50, 10, 60)],
        crs=METRIC_CRS,
    )
    path = tmp_path / "planning_areas.gpkg"
    unit.to_file(path, layer="planning_areas", driver="GPKG")
    out = read_unit_planning_areas(path)
    assert out["pa_id"].tolist() == [70101, 70102]
    assert out["school_code"].tolist() == [701, 701]
    assert out["source_rows"].tolist() == ["1+250", "3"]
    assert out["rep_y"].iloc[0] > out["rep_y"].iloc[1]


def test_block_goes_to_the_pa_with_most_students_even_against_area():
    # Block straddles west (70% of its area) and east (30%), but holds more
    # students in the east.
    blocks = _frame([box(30, 0, 130, 50)], Block=[1])
    students = _points((40, 10), (110, 10), (120, 10), (125, 40))
    crosswalk = block_pa_crosswalk(blocks, _pas(), students)
    row = _row(crosswalk, 1)
    assert row["pa_id"] == 50002
    assert row["school_code"] == 500
    assert row["method"] == "students"
    assert (row["students"], row["students_in_pa"]) == (4, 3)
    assert row["area_share"] == pytest.approx(0.3)
    assert row["pa_count"] == 2


def test_empty_block_goes_to_the_pa_covering_most_of_it():
    blocks = _frame([box(30, 0, 130, 50)], Block=[1])
    crosswalk = block_pa_crosswalk(blocks, _pas(), _points())
    row = _row(crosswalk, 1)
    assert (row["pa_id"], row["method"]) == (50001, "area")
    assert row["area_share"] == pytest.approx(0.7)


def test_student_ties_fall_to_area_then_to_the_smaller_pa():
    blocks = _frame([box(40, 0, 200, 40), box(50, 50, 150, 100)], Block=[1, 2])
    students = _points((60, 10), (160, 10), (70, 70), (130, 70))
    crosswalk = block_pa_crosswalk(blocks, _pas(), students)
    # Block 1: one student each side, the east holds 100 of its 160 width.
    assert _row(crosswalk, 1)["pa_id"] == 50002
    # Block 2: one student each side, equal halves: the smaller pa_id.
    assert _row(crosswalk, 2)["pa_id"] == 50001


def test_block_outside_every_pa_gets_no_pa():
    blocks = _frame([box(0, 0, 50, 50), box(500, 500, 550, 550)], Block=[2, 1])
    crosswalk = block_pa_crosswalk(blocks, _pas(), _points((520, 520)))
    assert crosswalk["Block"].tolist() == [1, 2]
    row = _row(crosswalk, 1)
    assert pd.isna(row["pa_id"]) and pd.isna(row["school_code"])
    assert row["method"] == "none"
    assert (row["students"], row["students_in_pa"], row["pa_count"]) == (1, 0, 0)


def test_students_outside_every_pa_do_not_vote():
    # The block runs past the PAs' south edge; its only students live there.
    blocks = _frame([box(0, -100, 100, 50)], Block=[1])
    crosswalk = block_pa_crosswalk(blocks, _pas(), _points((50, -50), (50, -60)))
    row = _row(crosswalk, 1)
    assert (row["pa_id"], row["method"], row["students"]) == (50001, "area", 2)


def test_misplaced_students_counts_students_in_another_pa():
    blocks = _frame([box(30, 0, 130, 50)], Block=[1])
    students = _points((40, 10), (110, 10), (120, 10))
    crosswalk = block_pa_crosswalk(blocks, _pas(), students)
    assert misplaced_students(crosswalk, blocks, _pas(), students) == 1
