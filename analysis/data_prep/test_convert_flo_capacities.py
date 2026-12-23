from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from analysis.data_prep.convert_flo_capacities import convert

SEATS = ["Code", "School", "Grade", "Prg", "Pathway", "Revised capacity", "Notes"]
ZONES = ["School", "FLO School Name Abbreviated", "Pathway", "Sum Capacity", "Notes"]


def _write(tmp_path: Path, extra=(), alamo_zone_seats: int = 66) -> Path:
    rows = [
        (413, "Alamo ES", "K", "GE", "General Education", 66, None),
        (413, "Alamo ES", "K", "SA", "SDC", 5, None),
        (413, "Alamo ES", 1, "GE", "General Education", 60, None),
        (786, "Parks (Rosa) ES", "K", "GE", "General Education", 88, None),
        (786, "Parks (Rosa) ES", "K", "JE", "Japanese", 0, "moved to GE"),
        (420, "Alvarado ES", "K", "GE", "General Education", 44, None),
        (420, "Alvarado ES", "K", "SE", "Spanish", 18, None),
        (420, "Alvarado ES", "K", "SN", "Spanish", 26, None),
        (731, "Mission Bay ES", "K", "GE", "General Education", 66, None),
        (814, "SF Public Montessori ES", "K", "GE", "General Education", 44, None),
        *extra,
    ]
    zones = [
        ("Alamo ESGE", "Alamo ES", None, alamo_zone_seats, None),
        ("Parks (Rosa) ESGE", "Parks ES", None, 88, None),
        ("Alvarado ESGE", "Alvarado ES", None, 44, None),
        ("Mission Bay ESGE", "Mission Bay ES", None, 66, None),
        (None, None, None, None, None),
        ("SF Public Montessori ESGE", None, None, 44, "No Attendance area"),
    ]
    path = tmp_path / "flo.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame(rows, columns=SEATS).to_excel(writer, sheet_name="Caps", index=False)
        pd.DataFrame(zones, columns=ZONES).to_excel(
            writer, sheet_name="FLO - K Capacity 12.10", index=False
        )
    return path


def test_seats_zones_and_pools(tmp_path):
    frame = convert(_write(tmp_path), "x").set_index(["SchNum", "PathwayCode"])
    capacity = frame["Scenario_x_Capacity"]
    assert capacity.to_dict() == {
        (413, "GE"): 66,
        (420, "GE"): 44,
        (420, "SE"): 18,
        (420, "SN"): 26,
        (786, "GE"): 88,
        (786, "JE"): 0,
        (786, "JN"): 0,  # the pool the workbook leaves out
        (814, "GE"): 44,
        (1731, "GE"): 66,
    }
    zone_seats = frame["Scenario_x_AttendanceAreaCapacity"]
    assert zone_seats[zone_seats.gt(0)].to_dict() == {
        (413, "GE"): 66,
        (420, "GE"): 44,
        (786, "GE"): 88,
        (1731, "GE"): 66,
    }
    category = frame["Scenario_x_Category"]
    assert set(category.loc[[413, 420, 786, 1731]]) == {"Attendance"}
    assert category[814, "GE"] == "Citywide"


def test_disagreeing_tabs_and_unknown_programs_stop_it(tmp_path):
    with pytest.raises(ValueError, match="GE seats differ.*Alamo"):
        convert(_write(tmp_path, alamo_zone_seats=44), "x")
    with pytest.raises(ValueError, match="unmapped program codes"):
        convert(_write(tmp_path, extra=[(413, "Alamo ES", "K", "ZZ", "?", 1, None)]), "x")
    with pytest.raises(ValueError, match="repeats"):
        convert(_write(tmp_path, extra=[(413, "Alamo ES", "K", "GE", "?", 1, None)]), "x")
