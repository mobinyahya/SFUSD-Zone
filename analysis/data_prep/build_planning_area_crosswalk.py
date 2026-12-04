#!/usr/bin/env python
"""Approximate the district's planning areas by whole Census blocks.

The district demographers' planning areas (PAs,
``shapefiles/planning_areas_2026-11-17/Planning_Areas.shp``) subdivide the
2013 elementary attendance areas. They do not follow Census block lines, so
the ``Block_PA`` optimization level (``optimization/data/planning_areas.py``)
approximates each PA by the blocks this script assigns to it, and every
zoning stays keyed by Census blocks.

Usage
-----

.. code-block:: bash

    uv run python analysis/data_prep/build_planning_area_crosswalk.py

writes, below ``--out`` (default ``<PA folder>/block_crosswalk``):

* ``planning_areas.csv`` -- one row per kept PA: ``pa_id``, the source
  shapefile row (``source_fid``), its school, a representative point and
  its area;
* ``block_planning_area_<vintage>.csv`` -- one row per Census block of each
  geography vintage (2010 and 2020): its ``pa_id`` and how it was chosen;
* ``build_report.json`` -- the fit counts per vintage;
* ``MD5SUMS`` -- over every other file there, including the hand-written
  ``README.md`` (update its numbers from the report when they change).

Then register any new file in ``loaders/configs/base.yaml``.

Rules
-----

* **Slivers.** PAs smaller than ``SLIVER_MAX_AREA_M2`` are digitizing
  slivers and are dropped before anything else, so a block they touch goes to
  a real PA. The 2026-11-17 file has exactly eight (``EXPECTED_SLIVER_FIDS``);
  any other count stops the script.
* **PA ids.** ``pa_id = School_Cod * 100 + k``: ``k`` numbers one school's
  PAs from 1, north to south by representative point (ties west to east), in
  EPSG:26910. The ids depend only on the geometry, not the row order.
* **Blocks.** A block goes to the PA holding the most of its students; a
  block with none to the PA covering most of its area. Ties fall to the
  larger area, then the smaller ``pa_id``. A block no PA touches (water,
  off-shore) gets a blank ``pa_id``; the level gives it a neighbour's PA, as
  the attendance-area hint does for units off the map.
* **Students.** Every registered year's ``applicant`` table (all grades),
  pooled; the artifact README says why.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml

from loaders import DataScenario
from loaders.config import BASE_CONFIG_PATH

DATA_ROOT = Path("/soalnas/share/data/school_choice")
PA_FOLDER = DATA_ROOT / "shapefiles" / "planning_areas_2026-11-17"
PA_SHAPEFILE = PA_FOLDER / "Planning_Areas.shp"
VINTAGES = ("2010", "2020")
#: Equal-area projection every area and distance is measured in (metres).
METRIC_CRS = "EPSG:26910"
SLIVER_MAX_AREA_M2 = 4000.0
EXPECTED_SLIVER_FIDS = (63, 71, 96, 204, 206, 220, 250, 274)
PA_ID_SCHOOL_FACTOR = 100
STUDENT_POPULATION = "applicant"
CROSSWALK_COLUMNS = [
    "Block",
    "pa_id",
    "school_code",
    "method",
    "students",
    "students_in_pa",
    "area_share",
    "pa_count",
]


# ---------------------------------------------------------------------- #
# Planning areas
# ---------------------------------------------------------------------- #
def drop_slivers(
    pas: gpd.GeoDataFrame, max_area_m2: float = SLIVER_MAX_AREA_M2
) -> tuple[gpd.GeoDataFrame, list[int]]:
    """Drop PAs below ``max_area_m2``; return the rest and the dropped rows."""
    area = pas.to_crs(METRIC_CRS).area
    small = area < max_area_m2
    return pas.loc[~small].copy(), sorted(int(fid) for fid in pas.index[small])


def assign_pa_ids(pas: gpd.GeoDataFrame, school_column: str = "School_Cod"):
    """Number PAs ``school * 100 + k``, north to south within each school.

    Returns a copy with ``pa_id``, ``school_code``, ``source_fid`` (the input
    index) and the metric representative point (``rep_x``/``rep_y``).
    """
    out = pas.copy()
    out["source_fid"] = out.index.astype(int)
    out["school_code"] = out[school_column].astype(int)
    points = out.to_crs(METRIC_CRS).representative_point()
    out["rep_x"], out["rep_y"] = points.x.to_numpy(), points.y.to_numpy()
    out = out.sort_values(
        ["school_code", "rep_y", "rep_x"], ascending=[True, False, True]
    )
    rank = out.groupby("school_code").cumcount() + 1
    if int(rank.max()) >= PA_ID_SCHOOL_FACTOR:
        raise ValueError("A school has too many PAs for school * 100 + k ids.")
    out["pa_id"] = out["school_code"] * PA_ID_SCHOOL_FACTOR + rank
    return out.sort_values("pa_id").reset_index(drop=True)


# ---------------------------------------------------------------------- #
# Blocks
# ---------------------------------------------------------------------- #
def block_pa_crosswalk(
    blocks: gpd.GeoDataFrame,
    pas: gpd.GeoDataFrame,
    students: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """Assign every block to one PA (``CROSSWALK_COLUMNS``, sorted by Block).

    ``blocks`` holds ``Block`` and geometry; ``pas`` holds ``pa_id`` and
    ``school_code``; ``students`` holds one point per student record.
    """
    blocks = blocks[["Block", "geometry"]].to_crs(METRIC_CRS)
    pas = pas[["pa_id", "school_code", "geometry"]].to_crs(METRIC_CRS)
    points = students[["geometry"]].to_crs(METRIC_CRS)
    if blocks["Block"].duplicated().any():
        blocks = blocks.dissolve(by="Block", as_index=False)

    pieces = gpd.overlay(blocks, pas, how="intersection", keep_geom_type=True)
    pieces["area"] = pieces.area
    pieces = pieces.loc[pieces["area"] > 0]
    overlap = pieces.groupby(["Block", "pa_id"], as_index=False)["area"].sum()
    overlap["area_share"] = overlap["area"] / overlap["Block"].map(
        blocks.set_index("Block").area
    )

    in_block = gpd.sjoin(points, blocks, how="inner", predicate="within")
    in_block = in_block.loc[~in_block.index.duplicated(keep="first")]
    totals = in_block.groupby("Block").size()
    located = gpd.sjoin(
        in_block.drop(columns="index_right"),
        pas[["pa_id", "geometry"]],
        how="inner",
        predicate="within",
    )
    located = located.loc[~located.index.duplicated(keep="first")]
    counts = located.groupby(["Block", "pa_id"]).size().rename("students_in_pa")

    candidates = overlap.merge(
        counts.reset_index(), on=["Block", "pa_id"], how="outer"
    ).fillna({"area": 0.0, "area_share": 0.0, "students_in_pa": 0})
    candidates["students_in_pa"] = candidates["students_in_pa"].astype(int)
    candidates = candidates.sort_values(
        ["Block", "students_in_pa", "area", "pa_id"],
        ascending=[True, False, False, True],
    )
    chosen = candidates.drop_duplicates("Block", keep="first").set_index("Block")
    pa_count = overlap.groupby("Block").size()

    out = pd.DataFrame({"Block": sorted(int(b) for b in blocks["Block"])})
    pick = chosen.reindex(out["Block"])
    out["pa_id"] = pick["pa_id"].astype("Int64").array
    out["school_code"] = (
        out["pa_id"].map(pas.set_index("pa_id")["school_code"]).astype("Int64")
    )
    has_students = pick["students_in_pa"].fillna(0).to_numpy() > 0
    out["method"] = np.where(
        has_students, "students", np.where(out["pa_id"].notna(), "area", "none")
    )
    out["students"] = totals.reindex(out["Block"], fill_value=0).to_numpy()
    out["students_in_pa"] = pick["students_in_pa"].fillna(0).astype(int).to_numpy()
    out["area_share"] = pick["area_share"].fillna(0.0).round(6).to_numpy()
    out["pa_count"] = pa_count.reindex(out["Block"], fill_value=0).to_numpy()
    return out[CROSSWALK_COLUMNS]


def misplaced_students(
    crosswalk: pd.DataFrame, blocks: gpd.GeoDataFrame, pas, students
) -> int:
    """Students in a PA other than the one their block is assigned to."""
    points = students[["geometry"]].to_crs(METRIC_CRS)
    joined = gpd.sjoin(
        points, blocks[["Block", "geometry"]].to_crs(METRIC_CRS), predicate="within"
    ).drop(columns="index_right")
    joined = joined.loc[~joined.index.duplicated(keep="first")]
    joined = gpd.sjoin(
        joined, pas[["pa_id", "geometry"]].to_crs(METRIC_CRS), predicate="within"
    )
    joined = joined.loc[~joined.index.duplicated(keep="first")]
    assigned = joined["Block"].map(crosswalk.set_index("Block")["pa_id"])
    return int((assigned != joined["pa_id"]).sum())


# ---------------------------------------------------------------------- #
# Inputs
# ---------------------------------------------------------------------- #
def registered_years() -> list[str]:
    base = yaml.safe_load(BASE_CONFIG_PATH.read_text())
    return [
        year
        for year, entry in base["school_years"].items()
        if STUDENT_POPULATION in entry.get("optimization", {}).get("students", {})
    ]


def scenario_for(vintage: str, years: list[str]) -> DataScenario:
    return DataScenario.load(
        {
            "scenario": "legacy",
            "overrides": {
                "filters": {
                    "optimization": {
                        "geography_vintage": vintage,
                        "student_population": STUDENT_POPULATION,
                        "years": years,
                    }
                }
            },
        }
    )


def load_student_points(scenario: DataScenario) -> tuple[gpd.GeoDataFrame, dict]:
    """One point per located applicant record of every selected year."""
    frames, per_file = [], {}
    for source in scenario.sources("optimization.students"):
        frame = pd.read_csv(source.path, usecols=["latitude", "longitude"])
        frame = frame.apply(pd.to_numeric, errors="coerce").dropna()
        per_file[source.path.name] = len(frame)
        frames.append(frame)
    points = pd.concat(frames, ignore_index=True)
    geometry = gpd.points_from_xy(points["longitude"], points["latitude"])
    return gpd.GeoDataFrame(geometry=geometry, crs="EPSG:4326"), per_file


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--planning-areas", type=Path, default=PA_SHAPEFILE)
    parser.add_argument("--out", type=Path, default=PA_FOLDER / "block_crosswalk")
    args = parser.parse_args(argv)

    from optimization.data import loaders as optimization_loaders

    raw = gpd.read_file(args.planning_areas)
    kept, slivers = drop_slivers(raw)
    if tuple(slivers) != EXPECTED_SLIVER_FIDS:
        raise ValueError(
            f"Expected sliver rows {EXPECTED_SLIVER_FIDS}, found {slivers}; "
            "review the new shapefile and update EXPECTED_SLIVER_FIDS."
        )
    pas = assign_pa_ids(kept)
    args.out.mkdir(parents=True, exist_ok=True)
    rep = gpd.GeoSeries(
        gpd.points_from_xy(pas["rep_x"], pas["rep_y"]), crs=METRIC_CRS
    ).to_crs("EPSG:4326")
    table = pd.DataFrame(
        {
            "pa_id": pas["pa_id"],
            "source_fid": pas["source_fid"],
            "school_code": pas["school_code"],
            "school_name": pas["School_Nam"],
            "rep_lon": rep.x.round(6),
            "rep_lat": rep.y.round(6),
            "area_km2": (pas.to_crs(METRIC_CRS).area / 1e6).round(6),
        }
    )
    table.to_csv(args.out / "planning_areas.csv", index=False)

    years = registered_years()
    report = {
        "planning_areas": len(pas),
        "dropped_slivers": slivers,
        "years": years,
    }
    for vintage in VINTAGES:
        scenario = scenario_for(vintage, years)
        blocks = optimization_loaders.load_census_shapefile("Block", scenario)
        students, per_file = load_student_points(scenario)
        crosswalk = block_pa_crosswalk(blocks, pas, students)
        crosswalk.to_csv(args.out / f"block_planning_area_{vintage}.csv", index=False)
        report[vintage] = {
            "blocks": len(crosswalk),
            "method_counts": crosswalk["method"].value_counts().to_dict(),
            "blocks_under_99pct_in_their_pa": int(
                (crosswalk["pa_id"].notna() & (crosswalk["area_share"] < 0.99)).sum()
            ),
            "blocks_with_students_outside_their_pa": int(
                (crosswalk["students_in_pa"] < crosswalk["students"]).sum()
            ),
            "pas_with_blocks": int(crosswalk["pa_id"].nunique()),
            "student_records": int(sum(per_file.values())),
            "misplaced_students": misplaced_students(crosswalk, blocks, pas, students),
        }
        print(vintage, json.dumps(report[vintage]))
    (args.out / "build_report.json").write_text(json.dumps(report, indent=2) + "\n")

    names = sorted(p.name for p in args.out.iterdir() if p.name != "MD5SUMS")
    (args.out / "MD5SUMS").write_text(
        "".join(f"{_md5(args.out / name)}  {name}\n" for name in names)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
