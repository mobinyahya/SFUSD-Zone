"""SFUSD planning areas: a non-Census base unit placed by coordinates.

The district's demographers drew planning areas (PAs), each inside one 2013
attendance area. Their lines do not follow Census Blocks, so a student or a
school is placed in a PA by its own latitude/longitude, never through a
Census crosswalk; that gives the district's exact lines and makes the unit
independent of ``geography_vintage``.

``analysis/data_prep/build_planning_area_unit.py`` turns the district's
shapefile into the layer read here (``<group>.geography.planning_areas``):
one row per PA with its stable id ``PlanningArea`` (``School_Cod * 100 + k``,
five digits, so never a Census GEOID or a school id), its ``School_Cod`` and
an ``island`` flag. When a scenario binds that layer, the normalized student
and school tables of the group carry each row's PA in ``planning_area``
(students) and ``PlanningArea`` (schools); a row outside every PA, or without
coordinates, has none.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

from loaders.config import DataScenario
from loaders.table_cache import TableKey, cached_table

PLANNING_AREA_UNIT = "PlanningArea"
#: The PA column of each table style, as ``GEOGRAPHY_COLUMNS`` names the
#: Census ones.
PLANNING_AREA_COLUMNS = {"student": "planning_area", "school": PLANNING_AREA_UNIT}
#: ``School_Cod * 100 + k``: every id has exactly this many digits.
PLANNING_AREA_ID_DIGITS = 5
_COORDINATE_COLUMNS = {
    "student": ("latitude", "longitude"),
    "school": ("lat", "lon"),
}
_WGS84 = "EPSG:4326"


def planning_area_role(group: str) -> str:
    """The role of a group's planning-area layer."""
    if group not in {"optimization", "assignment"}:
        raise ValueError(f"Unknown filter group {group!r}.")
    return f"{group}.geography.planning_areas"


#: Adjacency rows of the planning areas, in the Census adjacency format.
PLANNING_AREA_ADJACENCY_ROLE = "optimization.geography.planning_area_adjacency"


def has_planning_areas(scenario: DataScenario, group: str) -> bool:
    """Whether the scenario binds an existing planning-area layer for ``group``.

    The layer only enriches the tables, so a binding whose file is absent (a
    data root without it) leaves them as they are; the ``PlanningArea`` unit
    itself then fails, naming the missing layer.
    """
    role = planning_area_role(group)
    return role in scenario.roles and scenario.source(role).path.is_file()


def is_planning_area_id(value: int) -> bool:
    """Whether an integer has the shape of a planning-area id."""
    return 10 ** (PLANNING_AREA_ID_DIGITS - 1) <= int(value) < 10**PLANNING_AREA_ID_DIGITS


def load_planning_area_geometry(
    scenario: DataScenario, group: str = "optimization"
) -> gpd.GeoDataFrame:
    """The group's planning areas: ``PlanningArea``, ``School_Cod``, ``island``.

    Cached by source contents (``loaders.table_cache``); every call returns a
    new frame the caller may modify.
    """
    role = planning_area_role(group)
    key = TableKey(
        artifact="loader_planning_area_geometry",
        roles=frozenset({role}),
        filters=frozenset(),
        parameters={"group": group},
    )
    return cached_table(scenario, key, lambda: _build_geometry(scenario, role))


#: The optional layer of ``planning_areas.gpkg`` listing the manual edges: PA
#: pairs that share no boundary but are joined anyway (the Bay Bridge to
#: Treasure Island once the island is its own PA). Columns ``a``, ``b``.
MANUAL_EDGE_LAYER = "manual_edges"


def load_planning_area_manual_edges(
    scenario: DataScenario, group: str = "optimization"
) -> list[tuple[int, int]]:
    """The layer's manual edges, ``[]`` when it has none (the 2026-11-17 one).

    They live in the planning-area file itself, so the source that keys every
    graph and table built from it also keys them.
    """
    from pyogrio import list_layers

    path = scenario.source(planning_area_role(group)).path
    if MANUAL_EDGE_LAYER not in {str(name) for name, _ in list_layers(path)}:
        return []
    frame = gpd.read_file(path, layer=MANUAL_EDGE_LAYER)
    return sorted(
        tuple(sorted((int(a), int(b)))) for a, b in zip(frame["a"], frame["b"], strict=True)
    )


def _build_geometry(scenario: DataScenario, role: str) -> gpd.GeoDataFrame:
    source = scenario.source(role)
    frame = gpd.read_file(source.path)
    label = f"Planning-area layer {source.path}"
    required = {PLANNING_AREA_UNIT, "School_Cod"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}.")
    if frame.crs is None:
        raise ValueError(f"{label} has no coordinate reference system.")
    if frame.empty or frame.geometry.isna().any() or frame.geometry.is_empty.any():
        raise ValueError(f"{label} contains no rows or empty geometries.")
    invalid = ~frame.geometry.is_valid
    if invalid.any():
        frame.loc[invalid, "geometry"] = frame.loc[invalid, "geometry"].make_valid()
    ids = pd.to_numeric(frame[PLANNING_AREA_UNIT], errors="raise").astype("int64")
    malformed = ids[~ids.map(is_planning_area_id)]
    if len(malformed):
        raise ValueError(
            f"{label} has ids that are not {PLANNING_AREA_ID_DIGITS} digits: "
            f"{malformed.head(5).tolist()}."
        )
    if ids.duplicated().any():
        raise ValueError(
            f"{label} repeats ids {ids[ids.duplicated()].head(5).tolist()}."
        )
    schools = pd.to_numeric(frame["School_Cod"], errors="raise").astype("int64")
    if not (ids // 100).eq(schools).all():
        raise ValueError(f"{label} has ids that do not start with their School_Cod.")
    island = (
        frame["island"].astype(bool)
        if "island" in frame.columns
        else pd.Series(False, index=frame.index)
    )
    result = gpd.GeoDataFrame(
        {PLANNING_AREA_UNIT: ids, "School_Cod": schools, "island": island},
        geometry=frame.geometry,
        crs=frame.crs,
    )
    return result.sort_values(PLANNING_AREA_UNIT).reset_index(drop=True)


def match_points_to_planning_areas(
    frame: pd.DataFrame,
    scenario: DataScenario,
    group: str,
    *,
    latitude_column: str,
    longitude_column: str,
    row_mask: pd.Series | np.ndarray | None = None,
) -> pd.Series:
    """Each WGS84 point's planning area, or ``<NA>`` outside every PA.

    A point on a shared edge, or in one of the layer's small overlaps, takes
    the smallest id, as ``match_points_to_census`` takes the smallest Block.
    """
    missing = {latitude_column, longitude_column} - set(frame.columns)
    if missing:
        raise ValueError(
            f"Point data is missing coordinate columns: {sorted(missing)}."
        )
    latitude = pd.to_numeric(frame[latitude_column], errors="coerce")
    longitude = pd.to_numeric(frame[longitude_column], errors="coerce")
    requested = (
        pd.Series(True, index=frame.index)
        if row_mask is None
        else pd.Series(np.asarray(row_mask, dtype=bool), index=frame.index)
    )
    valid = (
        requested
        & latitude.between(-90, 90, inclusive="both")
        & longitude.between(-180, 180, inclusive="both")
    )
    result = pd.Series(pd.NA, index=frame.index, dtype="Int64", name=PLANNING_AREA_UNIT)
    if not valid.any():
        return result
    areas = load_planning_area_geometry(scenario, group)
    positions = np.flatnonzero(valid.to_numpy())
    points = gpd.GeoDataFrame(
        {"row_position": positions},
        geometry=gpd.points_from_xy(
            longitude.loc[valid].to_numpy(), latitude.loc[valid].to_numpy()
        ),
        crs=_WGS84,
    ).to_crs(areas.crs)
    matches = gpd.sjoin(
        points,
        areas[[PLANNING_AREA_UNIT, "geometry"]],
        how="inner",
        predicate="intersects",
    )
    matches = matches.sort_values(["row_position", PLANNING_AREA_UNIT])
    matches = matches.drop_duplicates("row_position", keep="first")
    result.iloc[matches["row_position"].to_numpy(dtype=int)] = matches[
        PLANNING_AREA_UNIT
    ].to_numpy(dtype="int64")
    return result


def add_planning_areas(
    frame: pd.DataFrame, scenario: DataScenario, group: str, *, style: str
) -> pd.DataFrame:
    """``frame`` with its rows' planning areas, when the scenario binds them.

    Returns ``frame`` itself when the group has no planning-area layer or the
    table has no coordinates; otherwise a copy with the ``style``'s column.
    """
    if style not in PLANNING_AREA_COLUMNS:
        raise ValueError(f"Unknown geography column style {style!r}.")
    if not has_planning_areas(scenario, group):
        return frame
    latitude_column, longitude_column = _COORDINATE_COLUMNS[style]
    if not {latitude_column, longitude_column} <= set(frame.columns):
        return frame
    result = frame.copy()
    result.attrs.update(frame.attrs)
    result[PLANNING_AREA_COLUMNS[style]] = match_points_to_planning_areas(
        frame,
        scenario,
        group,
        latitude_column=latitude_column,
        longitude_column=longitude_column,
    )
    return result


__all__ = [
    "PLANNING_AREA_ADJACENCY_ROLE",
    "PLANNING_AREA_COLUMNS",
    "PLANNING_AREA_ID_DIGITS",
    "PLANNING_AREA_UNIT",
    "add_planning_areas",
    "has_planning_areas",
    "is_planning_area_id",
    "load_planning_area_geometry",
    "load_planning_area_manual_edges",
    "MANUAL_EDGE_LAYER",
    "match_points_to_planning_areas",
    "planning_area_role",
]
