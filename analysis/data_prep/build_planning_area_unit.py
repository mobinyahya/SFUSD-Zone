#!/usr/bin/env python
"""Build the ``PlanningArea`` geographic unit from the district's shapefile.

SFUSD's demographers drew "planning areas" (PAs): 284 polygons, each inside
one 2013 elementary attendance area (ESAA), carrying only the owning school
code ``School_Cod`` and no PA id. This script turns them into the inputs the
loaders read for the ``PlanningArea`` base unit (``PlanningArea_0``):

* ``planning_areas.gpkg`` -- one row per PA: ``PlanningArea`` (stable id),
  ``School_Cod``, ``source_rows``, ``island``, ``area_m2`` and the geometry,
  in the shapefile's own CRS (EPSG:2227, US feet);
* ``planning_areas.csv`` -- the same attributes plus each PA's
  representative point in WGS84, without geometry, for inspection;
* ``adjacency_matrix_planning_area.csv`` -- adjacency rows in the format of
  the Census ``adjacency_matrix_*.csv`` files: each row is one PA id followed
  by its neighbours, every PA exactly once, ascending;
* ``planning_area_edges.csv`` -- the same edges as pairs, with their shared
  boundary length (feet) and whether they meet only at a point;
* ``MD5SUMS``.

Decisions (also written to the output README):

* **Slivers.** Rows smaller than ``--sliver-sqft`` (default 40,000 sq ft,
  about 0.004 km2) are digitizing slivers with no students. Each is merged
  into the touching PA of the same school with which it shares the longest
  boundary (ties: lowest row), so the district's outer lines are kept
  exactly. A sliver touching no PA of its school is dropped (none does in
  the 2026-11-17 file: rows 63, 71, 96, 204, 206, 220, 250 and 274 merge).
* **Ids.** ``PlanningArea = School_Cod * 100 + k`` where ``k = 1, 2, ...``
  numbers a school's PAs by representative point, north to south, then west
  to east. Ids are five digits (41301 to 87604 here), so they cannot be
  confused with Census GEOIDs (11-15 digits) or school ids (3-4 digits).
* **Adjacency** mirrors the Census files, which were generated with Shapely
  ``touches`` and so include corner (point) contacts: two PAs are neighbours
  when they lie within ``--tolerance-ft`` (default 0.01 ft) of each other.
  The tolerance absorbs the file's digitizing noise (gaps up to 0.002 ft and
  three overlaps of up to 20 sq m, where ``touches`` would be false); the next
  nearest pairs are corners 0.9 ft and more apart, which are left out.
* **Islands.** A PA owning land on a piece of the PAs' union other than the
  mainland that is larger than 0.5 km2 (Treasure and Yerba Buena Islands) is
  flagged ``island``; the optimization exempts it from ``max_distance``, as
  it does Treasure Island's Blocks. The district split Treasure Island
  between two multipolygon PAs that also hold mainland land (Chin and
  Sherman), so the adjacency is connected without manual edges.

Usage::

    PA=/soalnas/share/data/school_choice/shapefiles/planning_areas_2026-11-17
    uv run python analysis/data_prep/build_planning_area_unit.py \\
        "$PA/Planning_Areas.shp" "$PA/unit"
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import geopandas as gpd
import networkx as nx
import pandas as pd
from shapely.ops import unary_union

ID_COLUMN = "PlanningArea"
SCHOOL_COLUMN = "School_Cod"
SQFT_PER_SQM = 1 / 0.3048**2
ISLAND_MIN_AREA_SQM = 500_000.0
WGS84 = "EPSG:4326"


def _shared_length(a, b, tolerance: float) -> float:
    return float(a.boundary.intersection(b.buffer(tolerance)).length)


def merge_slivers(
    frame: gpd.GeoDataFrame, sliver_sqft: float, tolerance: float
) -> tuple[gpd.GeoDataFrame, dict[int, int | None]]:
    """Merge each sliver into its longest-boundary same-school neighbour.

    Returns the merged frame (``source_rows`` lists every original row) and
    ``{sliver row: row it joined, or None if dropped}``.
    """
    frame = frame.copy()
    frame["source_rows"] = [[int(row)] for row in frame.index]
    slivers = sorted(int(row) for row in frame.index[frame.area < sliver_sqft])
    keep = [row for row in frame.index if row not in set(slivers)]
    merged_into: dict[int, int | None] = {}
    for row in slivers:
        geometry = frame.geometry[row]
        school = frame.at[row, SCHOOL_COLUMN]
        candidates = [
            (_shared_length(geometry, frame.geometry[other], tolerance), -other)
            for other in keep
            if frame.at[other, SCHOOL_COLUMN] == school
            and geometry.distance(frame.geometry[other]) <= tolerance
        ]
        if not candidates:
            merged_into[row] = None
            continue
        target = -max(candidates)[1]
        merged_into[row] = target
        frame.at[target, "geometry"] = unary_union(
            [frame.geometry[target], geometry]
        )
        frame.at[target, "source_rows"] = sorted(
            frame.at[target, "source_rows"] + [row]
        )
    return frame.loc[keep].copy(), merged_into


def assign_ids(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """``School_Cod * 100 + k``, ``k`` by representative point (N to S, W to E)."""
    frame = frame.copy()
    points = frame.geometry.representative_point()
    frame["_y"], frame["_x"] = points.y, points.x
    frame["_school"] = frame[SCHOOL_COLUMN].astype(int)
    frame = frame.sort_values(["_school", "_y", "_x"], ascending=[True, False, True])
    frame["_k"] = frame.groupby("_school").cumcount() + 1
    if (frame["_k"] >= 100).any():
        raise ValueError("A school has 100 or more planning areas.")
    frame[ID_COLUMN] = frame["_school"] * 100 + frame["_k"]
    frame[SCHOOL_COLUMN] = frame["_school"]
    return frame.drop(columns=["_y", "_x", "_school", "_k"]).sort_values(ID_COLUMN)


def island_flags(frame: gpd.GeoDataFrame) -> pd.Series:
    """PAs holding land on a non-mainland piece of the union over 0.5 km2."""
    union = unary_union(list(frame.geometry))
    pieces = sorted(getattr(union, "geoms", [union]), key=lambda p: -p.area)
    to_sqm = 1 / SQFT_PER_SQM
    islands = [p for p in pieces[1:] if p.area * to_sqm > ISLAND_MIN_AREA_SQM]
    return frame.geometry.map(
        lambda geometry: any(geometry.intersection(p).area > 0 for p in islands)
    )


def adjacency(
    frame: gpd.GeoDataFrame, tolerance: float
) -> tuple[nx.Graph, pd.DataFrame]:
    """Pairs within ``tolerance`` of each other, with their shared boundary."""
    ids = frame[ID_COLUMN].to_list()
    geometries = list(frame.geometry)
    index = frame.sindex
    graph = nx.Graph()
    graph.add_nodes_from(ids)
    rows = []
    for i, geometry in enumerate(geometries):
        for j in index.query(geometry.buffer(tolerance)):
            j = int(j)
            if j <= i or geometry.distance(geometries[j]) > tolerance:
                continue
            length = _shared_length(geometry, geometries[j], tolerance)
            graph.add_edge(ids[i], ids[j])
            rows.append(
                {
                    "a": ids[i],
                    "b": ids[j],
                    "shared_boundary_ft": round(length, 3),
                    # A point contact within the tolerance leaves a boundary
                    # stretch of about twice the tolerance.
                    "point_contact": length <= 4 * tolerance,
                }
            )
    edges = pd.DataFrame(rows, columns=["a", "b", "shared_boundary_ft", "point_contact"])
    return graph, edges.sort_values(["a", "b"]).reset_index(drop=True)


def write_adjacency(graph: nx.Graph, path: Path) -> None:
    lines = [
        ",".join(str(value) for value in [node, *sorted(graph.neighbors(node))])
        for node in sorted(graph.nodes)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_md5sums(folder: Path, names: list[str]) -> None:
    lines = []
    for name in sorted(names):
        digest = hashlib.md5((folder / name).read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}")
    (folder / "MD5SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(source: Path, output: Path, sliver_sqft: float, tolerance: float) -> dict:
    raw = gpd.read_file(source)
    if raw.crs is None:
        raise ValueError(f"{source} has no CRS.")
    if not raw.crs.is_projected:
        raise ValueError(f"{source} must be in a projected CRS (feet).")
    raw = raw.reset_index(drop=True)
    invalid = ~raw.geometry.is_valid
    raw.loc[invalid, "geometry"] = raw.loc[invalid, "geometry"].make_valid()

    merged, merged_into = merge_slivers(raw, sliver_sqft, tolerance)
    frame = assign_ids(merged)
    frame["island"] = island_flags(frame)
    frame["area_m2"] = (frame.area / SQFT_PER_SQM).round(1)
    frame["source_rows"] = frame["source_rows"].map(
        lambda rows: "+".join(str(row) for row in rows)
    )
    graph, edges = adjacency(frame, tolerance)

    output.mkdir(parents=True, exist_ok=True)
    columns = [ID_COLUMN, SCHOOL_COLUMN, "source_rows", "island", "area_m2"]
    layer = gpd.GeoDataFrame(frame[columns], geometry=frame.geometry, crs=raw.crs)
    gpkg = output / "planning_areas.gpkg"
    gpkg.unlink(missing_ok=True)
    layer.to_file(gpkg, layer="planning_areas", driver="GPKG")

    points = gpd.GeoSeries(
        frame.geometry.representative_point(), crs=raw.crs
    ).to_crs(WGS84)
    table = frame[columns].copy()
    table["rep_lat"] = points.y.round(7).to_numpy()
    table["rep_lon"] = points.x.round(7).to_numpy()
    table.to_csv(output / "planning_areas.csv", index=False)
    write_adjacency(graph, output / "adjacency_matrix_planning_area.csv")
    edges.to_csv(output / "planning_area_edges.csv", index=False)
    write_md5sums(
        output,
        [
            "planning_areas.gpkg",
            "planning_areas.csv",
            "adjacency_matrix_planning_area.csv",
            "planning_area_edges.csv",
            *(["README.md"] if (output / "README.md").exists() else []),
        ],
    )
    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    return {
        "source_rows": len(raw),
        "planning_areas": len(frame),
        "schools": int(frame[SCHOOL_COLUMN].nunique()),
        "slivers": merged_into,
        "edges": graph.number_of_edges(),
        "point_contacts": int(edges["point_contact"].sum()),
        "components": [len(component) for component in components],
        "island_areas": frame.loc[frame["island"], ID_COLUMN].tolist(),
        "id_range": (int(frame[ID_COLUMN].min()), int(frame[ID_COLUMN].max())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="Planning_Areas.shp")
    parser.add_argument("output", type=Path, help="output folder (unit/)")
    parser.add_argument("--sliver-sqft", type=float, default=40_000.0)
    parser.add_argument("--tolerance-ft", type=float, default=0.01)
    args = parser.parse_args()
    summary = build(args.source, args.output, args.sliver_sqft, args.tolerance_ft)
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
