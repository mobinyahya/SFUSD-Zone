"""Shared CSV loading and normalization for optimization and assignment."""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from loaders.config import (
    ATTENDANCE_AREA_FILL_ROLE,
    ENROLLED_STUDENT_POPULATIONS,
    DataScenario,
    ResolvedSource,
)
from loaders.table_cache import TableKey, cached_table, loader_warn

_SCHOOL_ROUND = re.compile(r"r(\d+)_ranked_idschool")
_PROGRAM_ROUND = re.compile(r"r(\d+)_programs")
_SCALAR_SCHOOL_COLUMNS = {
    "school_id",
    "idschoolattendance",
    "attendance_area",
    "enrolled_idschool",
    "final_school",
    "msf",
    # The school half of a TK-to-K promotion claim. Aliased and blanked with
    # the rest so that a run excluding Mission Bay cannot be left holding a
    # feeder at a school it does not have.
    "feeder_school",
}
_SCHOOL_LIST_COLUMNS = ("sibling", "aaprek", "prek")
#: Per-student columns holding a list of *program* IDs the student holds a
#: priority claim on, rather than a list of school IDs. ``currentlpsibling``
#: is the language-pathway sibling claim; ``promote`` is the TK-to-K
#: auto-promotion claim, which is program-level for the same reason -- the
#: entitlement is to one pathway at one school, not to the school.
_PROGRAM_LIST_COLUMNS = ("currentlpsibling", "promote")
_ROUND_ALIGNED_LIST_SUFFIXES = ("listed_ranks", "cohortstring", "randomnumber")
_ROUND_PREFERENCE_COLUMN = re.compile(
    r"r(\d+)_(ranked_idschool|programs|listed_ranks|cohortstring|randomnumber|"
    r"designation_randomnumber)"
)
#: Mission Bay ES's district school code, the one the SY26-27 transfer and the
#: district's capacity workbooks issue it. Older tables carry the repository's
#: placeholders instead -- 999 and, before that, 909 -- which every loader reads
#: as 1731 when Mission Bay is included and drops with it when it is not.
MISSION_BAY_SCHOOL_ID = 1731
#: Retired Mission Bay placeholders, most recent first. Where one table holds
#: rows under several, the canonical ID wins, then the most recent placeholder.
MISSION_BAY_LEGACY_IDS = (999, 909)
MISSION_BAY_SCHOOL_IDS = frozenset({MISSION_BAY_SCHOOL_ID, *MISSION_BAY_LEGACY_IDS})
#: SFUSD's placeholder school for a student on record with no school -- the
#: district names it "Central Enrollment". A student recorded as enrolled at it
#: is not enrolled anywhere, so no enrolled population ever contains one; see
#: ``_enrolled_mask``. It is also the post-run's
#: ``idCurrentSchool`` for an applicant with no current SFUSD school, which is
#: the same fact at an earlier date.
NOT_ENROLLED_SCHOOL_ID = 899
SPECIAL_PROGRAMS = frozenset({"AF", "DA", "DT", "ED", "MM", "MS", "SA", "TC", "AO"})
#: K-8 schools. At grade 6 most of their published seats are held by students
#: continuing from grade 5, so the seats open to sixth-grade applicants are
#: approximated by the program's Main Round assignment count, ``r1_assigned``.
K8_SCHOOL_IDS = frozenset({618, 449, 676, 479, 760, 796, 493, 485})
SOTA_PROGRAM_ID = "815-GE-09"
LOWELL_PROGRAM_ID = "697-GE-09"
#: Program column holding how many of its seats are attendance-area seats.
AA_CAPACITY = "attendance_area_capacity"
#: Capacity of a selective high school, which admits every eligible applicant.
UNCAPPED_CAPACITY = 10000
_FRL_COUNT_COLUMNS = ("Not FRL", "FRLunch", "Students")


def _missing(value: Any) -> bool:
    if value is None:
        return True
    # Fast paths with ``pd.isna``'s answers for the scalars that dominate the
    # student tables: a string or an integer is never missing, and a float is
    # missing exactly when it is NaN.
    if isinstance(value, str | int):
        return False
    if isinstance(value, float):
        return value != value
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if isinstance(result, bool | np.bool_) else False


def normalize_grade(value: Any) -> str:
    """Normalize grade labels while retaining standard KG/TK/PK labels."""
    if _missing(value):
        return ""
    text = str(value).strip().upper()
    if text in {"K", "KG", "KINDERGARTEN"}:
        return "KG"
    if text in {"PRE-K", "PREK", "PK"}:
        return "PK"
    if text in {"TRANSITIONAL KINDERGARTEN", "TK"}:
        return "TK"
    try:
        number = float(text)
    except ValueError:
        return text
    if np.isfinite(number) and number.is_integer():
        return str(int(number)).zfill(2)
    return text


#: Tokens of a flat list literal that :func:`_simple_literal_list` converts
#: itself, each exactly as ``ast.literal_eval`` reads it: a decimal integer
#: (no leading zeros, which Python rejects), a decimal float, and a quoted
#: string free of quotes, backslashes, newlines, and NUL. Anything else -- and
#: any cell whose commas might sit inside a string -- falls back to
#: ``ast.literal_eval``.
_LITERAL_INT = re.compile(r"-?(?:0|[1-9][0-9]*)")
_LITERAL_FLOAT = re.compile(
    r"-?(?:(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)"
)
_LITERAL_STRING = re.compile(r"'[^'\"\\\r\n\x00]*'|\"[^'\"\\\r\n\x00]*\"")


def _simple_literal_list(value: str) -> list[Any] | None:
    """Parse ``[a, b, ...]`` of plain scalars, or ``None`` to defer to ``ast``.

    The result equals ``ast.literal_eval(value)`` whenever it is not ``None``;
    it only covers the cells the cleaned tables hold, ten times faster.
    """
    if len(value) < 2 or value[0] != "[" or value[-1] != "]":
        return None
    inner = value[1:-1]
    if not inner.strip(" \t"):
        return []
    parsed: list[Any] = []
    for token in inner.split(","):
        token = token.strip(" \t")
        if not token:
            return None
        first = token[0]
        if first == "'" or first == '"':
            if not _LITERAL_STRING.fullmatch(token):
                return None
            parsed.append(token[1:-1])
        elif _LITERAL_INT.fullmatch(token):
            parsed.append(int(token))
        elif _LITERAL_FLOAT.fullmatch(token):
            parsed.append(float(token))
        else:
            return None
    return parsed


def _literal_list(value: Any, label: str) -> list[Any]:
    if isinstance(value, list | tuple | np.ndarray):
        return list(value)
    if _missing(value) or (isinstance(value, str) and not value.strip()):
        return []
    if not isinstance(value, str):
        raise ValueError(f"Expected {label} to contain a list, got {value!r}.")
    simple = _simple_literal_list(value)
    if simple is not None:
        return simple
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"Could not safely parse {label} list {value!r}.") from exc
    if not isinstance(parsed, list | tuple):
        raise ValueError(f"Expected {label} to contain a list, got {value!r}.")
    return list(parsed)


def _school_identity(value: Any) -> int:
    if isinstance(value, bool) or _missing(value):
        raise ValueError(f"Invalid school ID {value!r}.")
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid school ID {value!r}.") from exc
    if not np.isfinite(number) or not number.is_integer():
        raise ValueError(f"Invalid school ID {value!r}.")
    return int(number)


def parse_ranked_schools(value: Any) -> list[int]:
    """Safely parse one ranked-school cell into integer school IDs."""
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if not (text.startswith("[") and text.endswith("]")):
            raise ValueError(f"Could not safely parse ranked-school list {value!r}.")
        items: list[Any] = text[1:-1].split(",")
    else:
        items = _literal_list(value, "ranked-school")

    schools = []
    for item in items:
        if isinstance(item, str):
            item = item.strip().strip("'\"")
            if not item:
                continue
        schools.append(_school_identity(item))
    return schools


def parse_ranked_programs(value: Any) -> list[str]:
    """Safely parse one ranked-program cell into non-empty program codes."""
    programs = []
    for item in _literal_list(value, "ranked-program"):
        if _missing(item):
            raise ValueError("Ranked-program lists cannot contain null values.")
        program = str(item).strip()
        if program:
            programs.append(program)
    return programs


def read_csv_source(
    source: ResolvedSource,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """Read one resolved CSV source."""
    if not isinstance(source, ResolvedSource):
        raise TypeError("source must be a ResolvedSource.")
    return pd.read_csv(source.path, **read_csv_kwargs)


def read_csv(
    scenario: DataScenario,
    role: str,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """Read and concatenate every CSV configured for a source role."""
    frames = [
        read_csv_source(source, **read_csv_kwargs) for source in scenario.sources(role)
    ]
    if len(frames) == 1:
        return frames[0]
    return pd.concat(frames, ignore_index=True, sort=False)


def _filter_group(role: str, filter_group: str | None) -> str:
    if filter_group is not None:
        if filter_group not in {"optimization", "assignment"}:
            raise ValueError(f"Unknown filter group {filter_group!r}.")
        return filter_group
    prefix = role.split(".", 1)[0]
    if prefix not in {"optimization", "assignment"}:
        raise ValueError(
            f"Cannot infer filters from role {role!r}; pass filter_group explicitly."
        )
    return prefix


def _selected_grades(scenario: DataScenario, group: str) -> tuple[str, ...]:
    """Return the canonical grades a filter group selects.

    Optimization selects a list; an assignment market is exactly one grade.
    """
    if group == "assignment":
        return (scenario.filter(group, "grade"),)
    return tuple(scenario.filter(group, "grades"))


def school_id_aliases(scenario: DataScenario, group: str) -> dict[int, int]:
    """Return centrally derived school-ID aliases for one filter group."""
    if not scenario.filter(group, "include_mission_bay"):
        return {}
    return {legacy: MISSION_BAY_SCHOOL_ID for legacy in MISSION_BAY_LEGACY_IDS}


def _alias_preference(original: Any, mapped: Any) -> int:
    """Rank a row's source school ID among rows aliased onto the same ID.

    Lower wins: the canonical ID itself, then legacy placeholders from most to
    least recent, then anything else.
    """
    original = _safe_school_identity(original)
    if original == _safe_school_identity(mapped):
        return 0
    if original in MISSION_BAY_LEGACY_IDS:
        return 1 + MISSION_BAY_LEGACY_IDS.index(original)
    return 1 + len(MISSION_BAY_LEGACY_IDS)


def _map_scalar_school(value: Any, aliases: Mapping[int, int]) -> Any:
    if _missing(value) or (isinstance(value, str) and not value.strip()):
        return value
    try:
        key = _school_identity(value)
    except ValueError:
        return value
    return aliases.get(key, value)


def _is_scalar_school_column(column: str) -> bool:
    return column in _SCALAR_SCHOOL_COLUMNS or bool(
        re.fullmatch(r"r\d+_idschool", column)
    )


def _selected_rounds(configured: Any, discovered: set[int]) -> list[int]:
    if configured == "all":
        return sorted(discovered)
    requested = sorted(configured)
    missing = sorted(set(requested) - discovered)
    if missing:
        raise ValueError(f"Configured preference rounds are absent: {missing}.")
    return requested


def _set_source_attrs(
    frame: pd.DataFrame, source_rows: np.ndarray, source_row_count: int
) -> None:
    frame.attrs["source_rows"] = source_rows.tolist()
    frame.attrs["source_row_count"] = source_row_count


def _filter_student_rows(
    frame: pd.DataFrame,
    source_rows: np.ndarray,
    keep: pd.Series | np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    mask = np.asarray(keep, dtype=bool)
    source_rows = source_rows[mask]
    frame = frame.loc[mask].copy()
    frame.attrs.pop("source_rows", None)
    frame.attrs.pop("source_row_count", None)
    return frame, source_rows


def filter_outside_district_students(
    frame: pd.DataFrame,
    scenario: DataScenario,
    group: str,
) -> pd.DataFrame:
    """Apply the configured policy to students without a district Census Block."""
    if scenario.filter(group, "outside_district_students") == "include":
        return frame
    if "census_block" not in frame.columns:
        return frame

    source_row_count = int(frame.attrs.get("source_row_count", len(frame)))
    source_rows = np.asarray(
        frame.attrs.get("source_rows", np.arange(len(frame))), dtype=int
    )
    if len(source_rows) != len(frame):
        raise ValueError("Student source_rows metadata must align with the table rows.")
    filtered, source_rows = _filter_student_rows(
        frame,
        source_rows,
        frame["census_block"].notna(),
    )
    filtered = filtered.reset_index(drop=True)
    _set_source_attrs(filtered, source_rows, source_row_count)
    return filtered


def _enrolled_mask(
    frame: pd.DataFrame, scenario: DataScenario, group: str
) -> pd.Series | None:
    """Rows of an assignment enrolled population that did enroll somewhere.

    A student with a blank ``enrolled_idschool`` or one at
    ``NOT_ENROLLED_SCHOOL_ID`` did not enroll, whatever table they appear in:
    the checked-in 2023-24 ``enrolled_2324.csv`` is every KG applicant, 794 of
    them with no enrolled school. The transfer years' converter already drops
    its 899 students, so there this removes only the handful of seated
    students with neither an enrolment record nor a post-run school.

    ``None`` outside the assignment group's enrolled population. Optimization's
    enrolled population keeps these rows and weights them out of the GE
    population through ``enrolled_students`` instead; filtering them there
    would change every existing optimization graph for 2023-24.
    """
    if group != "assignment" or (
        scenario.filter(group, "student_population")
        not in ENROLLED_STUDENT_POPULATIONS
    ):
        return None
    if "enrolled_idschool" not in frame.columns:
        raise ValueError(
            "The enrolled student population requires column 'enrolled_idschool'."
        )
    school = pd.to_numeric(frame["enrolled_idschool"], errors="coerce")
    return school.notna() & school.ne(NOT_ENROLLED_SCHOOL_ID)


def _validate_student_identities(frame: pd.DataFrame) -> None:
    if "studentno" not in frame.columns:
        raise ValueError("Student data is missing required column 'studentno'.")
    values = frame["studentno"]
    missing = values.isna() | values.astype("string").str.strip().eq("")
    if missing.fillna(True).any():
        raise ValueError("Student data contains a missing studentno identity.")
    duplicates = values[values.duplicated(keep=False)]
    if not duplicates.empty:
        duplicate_values = duplicates.astype(str).unique().tolist()
        raise ValueError(
            "Student data contains duplicate studentno identities: "
            f"{duplicate_values[:10]}."
        )


def _table_key(
    scenario: DataScenario,
    artifact: str,
    role: str,
    group: str,
    read_csv_kwargs: Mapping[str, Any],
) -> TableKey:
    """Cache identity of one normalised table (see ``loaders.table_cache``).

    The roles are every one the table's build may resolve: the table itself
    and its catalog, the group's capacity overlay, FRL estimate, school table
    (programs take school locations, students the attendance-area fill's
    school points), the attendance-area fill map, and the selected vintage's
    Census layers and crosswalk, and the group's planning areas. The build may
    read any of the group's filters.
    """
    from loaders.geography import _geography_role
    from loaders.planning_areas import planning_area_role

    roles = {
        role,
        f"{role}.catalog",
        f"{group}.capacity",
        f"{group}.frl_estimate",
        f"{group}.schools",
        *(
            _geography_role(scenario, group, suffix)
            for suffix in ("blocks", "blockgroups", "tracts", "crosswalk")
        ),
        planning_area_role(group),
    }
    if group == "assignment":
        roles.add(ATTENDANCE_AREA_FILL_ROLE)
    return TableKey(
        artifact=artifact,
        roles=frozenset(roles),
        filters=frozenset({(group, "*")}),
        parameters={
            "role": role,
            "group": group,
            "read_csv_kwargs": dict(read_csv_kwargs),
        },
    )


def load_student_records(
    scenario: DataScenario,
    role: str = "optimization.students",
    *,
    filter_group: str | None = None,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """Load students and normalize selectors, preferences, and school IDs.

    Cached by source contents and selectors (``loaders.table_cache``); every
    call returns a new frame the caller may modify.
    """
    group = _filter_group(role, filter_group)
    return cached_table(
        scenario,
        _table_key(scenario, "loader_students", role, group, read_csv_kwargs),
        lambda: _build_student_records(scenario, role, group, read_csv_kwargs),
    )


def _build_student_records(
    scenario: DataScenario,
    role: str,
    group: str,
    read_csv_kwargs: Mapping[str, Any],
) -> pd.DataFrame:
    frame = read_csv(scenario, role, **read_csv_kwargs)
    frame = normalize_student_records(frame, scenario, group)
    from loaders.geography import normalize_census_geography

    frame = normalize_census_geography(
        frame,
        scenario,
        group,
        source_vintage=_role_geography_vintage(scenario, role),
        style="student",
    )
    frame = apply_student_frl_estimate(frame, scenario, group)
    frame = filter_outside_district_students(frame, scenario, group)
    if group == "assignment":
        frame = fill_attendance_areas(frame, scenario)
    from loaders.planning_areas import add_planning_areas

    return add_planning_areas(frame, scenario, group, style="student")


def _attendance_area_polygon_schools(scenario: DataScenario, areas, lived_in):
    """Name each attendance-area polygon by the attendance school inside it.

    The map carries no attributes, so a polygon is identified by the
    ``Attendance`` school located within it. A polygon holding two (Webster
    497 and Mission Bay 1731 share one) is the school some student's district
    record already names; any other ambiguity fails.
    """
    import geopandas as gpd

    schools = load_school_records(
        scenario, "assignment.schools", filter_group="assignment"
    )
    schools = schools.loc[schools["category"] == "Attendance"].dropna(
        subset=["lat", "lon"]
    )
    points = gpd.GeoDataFrame(
        {"school_id": schools["school_id"].map(_school_identity).to_numpy()},
        geometry=gpd.points_from_xy(schools["lon"], schools["lat"]),
        crs="EPSG:4326",
    ).to_crs(areas.crs)
    joined = gpd.sjoin(points, areas, how="inner", predicate="within")
    named = {}
    for polygon, ids in joined.groupby("index_right")["school_id"]:
        candidates = sorted(set(ids))
        if len(candidates) > 1:
            candidates = [school for school in candidates if school in lived_in]
        if len(candidates) != 1:
            raise ValueError(
                f"Attendance-area polygon {polygon} holds schools "
                f"{sorted(set(ids))}, and student records do not single one out."
            )
        named[polygon] = candidates[0]
    return named


def fill_attendance_areas(frame: pd.DataFrame, scenario: DataScenario) -> pd.DataFrame:
    """Fill blank ``idschoolattendance`` from the student's location.

    Only when the scenario binds :data:`ATTENDANCE_AREA_FILL_ROLE` to a map.
    A district value is never overwritten: the map and the district disagree
    for about 1% of students who have both, so it is used for the gaps only.
    ``attendance_area_source`` records ``district``, ``map``, or nothing for a
    student the map cannot place.
    """
    if ATTENDANCE_AREA_FILL_ROLE not in scenario.roles:
        return frame
    if not scenario.sources(ATTENDANCE_AREA_FILL_ROLE):
        return frame
    required = {"idschoolattendance", "latitude", "longitude"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Filling attendance areas needs student columns {missing}.")
    import geopandas as gpd

    frame = frame.copy()
    known = frame["idschoolattendance"].notna()
    frame["attendance_area_source"] = np.where(known, "district", None)
    blank = ~known & frame[["latitude", "longitude"]].notna().all(axis=1)
    if not blank.any():
        return frame
    areas = gpd.read_file(scenario.source(ATTENDANCE_AREA_FILL_ROLE).path)
    if areas.crs is None:
        raise ValueError("The attendance-area fill map must define a CRS.")
    areas = areas[["geometry"]].reset_index(drop=True)
    lived_in = {
        _school_identity(value) for value in frame.loc[known, "idschoolattendance"]
    }
    named = _attendance_area_polygon_schools(scenario, areas, lived_in)
    students = frame.loc[blank]
    points = gpd.GeoDataFrame(
        index=students.index,
        geometry=gpd.points_from_xy(students["longitude"], students["latitude"]),
        crs="EPSG:4326",
    ).to_crs(areas.crs)
    joined = gpd.sjoin(points, areas, how="left", predicate="within")
    joined = joined.loc[~joined.index.duplicated(keep="first")]
    school = joined["index_right"].map(named)
    filled = school.dropna()
    frame.loc[filled.index, "idschoolattendance"] = filled.astype(float)
    frame.loc[filled.index, "attendance_area_source"] = "map"
    unplaced = int((~known).sum()) - len(filled)
    loader_warn(
        f"Filled {len(filled)} blank attendance areas from the attendance-area "
        f"map; {unplaced} remain blank.",
        stacklevel=2,
    )
    return frame


def attendance_area_units(
    scenario: DataScenario, units, unit_column: str, lived_in
) -> dict[int, int]:
    """``{unit id: attendance-area school}`` for Census units on the map.

    Each unit takes the polygon holding its representative point, named as in
    :func:`fill_attendance_areas`; ``lived_in`` (attendance-area schools named
    by student records) settles the polygon two schools share. Units off the
    map are left out.
    """
    if ATTENDANCE_AREA_FILL_ROLE not in scenario.roles or not scenario.sources(
        ATTENDANCE_AREA_FILL_ROLE
    ):
        raise ValueError(
            f"The scenario binds no {ATTENDANCE_AREA_FILL_ROLE!r} map, so "
            "attendance areas cannot be placed."
        )
    import geopandas as gpd

    areas = gpd.read_file(scenario.source(ATTENDANCE_AREA_FILL_ROLE).path)
    if areas.crs is None:
        raise ValueError("The attendance-area fill map must define a CRS.")
    areas = areas[["geometry"]].reset_index(drop=True)
    named = _attendance_area_polygon_schools(
        scenario, areas, {_school_identity(value) for value in lived_in}
    )
    points = gpd.GeoDataFrame(
        {unit_column: units[unit_column].to_numpy()},
        geometry=units.to_crs(areas.crs).representative_point().to_numpy(),
        crs=areas.crs,
    )
    joined = gpd.sjoin(points, areas, how="inner", predicate="within")
    joined = joined.loc[~joined.index.duplicated(keep="first")]
    return {
        int(unit): int(named[polygon])
        for unit, polygon in zip(joined[unit_column], joined["index_right"])
        if polygon in named
    }


def _frl_count_rates(source: ResolvedSource) -> pd.Series:
    frame = read_csv_source(source, dtype={"BlockID": "string"})
    required = {"BlockID", *_FRL_COUNT_COLUMNS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"Student FRL estimate is missing columns {sorted(missing)}: {source.path}."
        )

    block_ids = frame["BlockID"].astype("string").str.strip()
    block_ids = block_ids.str.replace(r"\.0$", "", regex=True)
    invalid_ids = block_ids.isna() | ~block_ids.str.fullmatch(r"\d+").fillna(False)
    if invalid_ids.any():
        examples = frame.loc[invalid_ids, "BlockID"].head(5).tolist()
        raise ValueError(f"Student FRL estimate contains invalid BlockIDs: {examples}.")
    numeric_ids = pd.to_numeric(block_ids, errors="raise").astype("int64")
    if numeric_ids.duplicated().any():
        duplicates = numeric_ids[numeric_ids.duplicated(False)].unique()[:5].tolist()
        raise ValueError(
            f"Student FRL estimate contains duplicate BlockIDs: {duplicates}."
        )

    counts = frame.loc[:, list(_FRL_COUNT_COLUMNS)].apply(
        pd.to_numeric, errors="coerce"
    )
    invalid_counts = counts.isna() | ~np.isfinite(counts) | counts.lt(0)
    fractional_counts = counts.mod(1).ne(0)
    if invalid_counts.any().any() or fractional_counts.any().any():
        invalid_rows = (invalid_counts | fractional_counts).any(axis=1)
        examples = frame.loc[invalid_rows, ["BlockID", *_FRL_COUNT_COLUMNS]].head(5)
        raise ValueError(
            "Student FRL estimate counts must be non-negative integers; invalid "
            f"rows include {examples.to_dict('records')}."
        )
    inconsistent = counts["Not FRL"] + counts["FRLunch"] != counts["Students"]
    if inconsistent.any():
        examples = frame.loc[inconsistent, ["BlockID", *_FRL_COUNT_COLUMNS]].head(5)
        raise ValueError(
            "Student FRL estimate Students must equal Not FRL + FRLunch; rows "
            f"include {examples.to_dict('records')}."
        )

    rates = counts["FRLunch"].div(counts["Students"].replace(0, np.nan))
    return pd.Series(rates.to_numpy(), index=numeric_ids.to_numpy(), dtype=float)


def apply_student_frl_estimate(
    frame: pd.DataFrame, scenario: DataScenario, group: str
) -> pd.DataFrame:
    """Apply the selected block-count FRL estimate with source-data fallback."""
    estimate = scenario.filter(group, "frl_estimate")
    if estimate is None:
        return frame
    if "census_block" not in frame.columns:
        raise ValueError("Student data is missing required column 'census_block'.")

    role = f"{group}.frl_estimate"
    rates = _frl_count_rates(scenario.source(role))
    block_ids = pd.to_numeric(frame["census_block"], errors="coerce").astype("Int64")
    estimated = block_ids.map(rates)

    result = frame.copy()
    if group == "optimization":
        if "FRL Score" not in result.columns:
            raise ValueError("Student data is missing required column 'FRL Score'.")
        legacy = pd.to_numeric(result["FRL Score"], errors="coerce")
        result["FRL Score"] = estimated.fillna(legacy)
    elif group == "assignment":
        required = {"freelunch_prob", "reducedlunch_prob"}
        missing = required - set(result.columns)
        if missing:
            raise ValueError(f"Student data is missing columns {sorted(missing)}.")
        legacy = pd.to_numeric(result["freelunch_prob"], errors="coerce").fillna(
            0
        ) + pd.to_numeric(result["reducedlunch_prob"], errors="coerce").fillna(0)
        effective = estimated.fillna(legacy)
        result["freelunch_prob"] = effective
        result["reducedlunch_prob"] = 0.0
        if "FRL Score" in result.columns:
            legacy_score = pd.to_numeric(result["FRL Score"], errors="coerce")
            result["FRL Score"] = estimated.fillna(legacy_score)
        else:
            result["FRL Score"] = effective
    else:  # pragma: no cover - validated by DataScenario.filter
        raise ValueError(f"Unknown filter group {group!r}.")
    return result


def normalize_student_records(
    frame: pd.DataFrame,
    scenario: DataScenario,
    group: str,
) -> pd.DataFrame:
    """Normalize an already-loaded student table using scenario filters."""
    if group not in {"optimization", "assignment"}:
        raise ValueError(f"Unknown filter group {group!r}.")

    source_row_count = int(frame.attrs.get("source_row_count", len(frame)))
    source_rows = np.asarray(
        frame.attrs.get("source_rows", np.arange(len(frame))), dtype=int
    )
    if len(source_rows) != len(frame):
        raise ValueError("Student source_rows metadata must align with the table rows.")
    if "grade" not in frame.columns:
        raise ValueError("Student data is missing required column 'grade'.")
    grades = _selected_grades(scenario, group)
    normalized_grades = frame["grade"].map(normalize_grade)
    grade_mask = normalized_grades.isin(grades)
    frame, source_rows = _filter_student_rows(frame, source_rows, grade_mask)
    frame["grade"] = normalized_grades.loc[frame.index]
    # Before any Mission Bay blanking, which would make a Mission Bay
    # enrollee look like a student with no enrolled school.
    enrolled = _enrolled_mask(frame, scenario, group)
    if enrolled is not None and not enrolled.all():
        loader_warn(
            f"{int((~enrolled).sum())} of {len(frame)} students in the enrolled "
            "population have no enrolled school (blank or "
            f"{NOT_ENROLLED_SCHOOL_ID}) and are excluded as not enrolled.",
            stacklevel=2,
        )
        frame, source_rows = _filter_student_rows(frame, source_rows, enrolled)
    _validate_student_identities(frame)

    school_rounds = {
        int(match.group(1))
        for column in frame.columns
        if (match := _SCHOOL_ROUND.fullmatch(str(column)))
    }
    program_rounds = {
        int(match.group(1))
        for column in frame.columns
        if (match := _PROGRAM_ROUND.fullmatch(str(column)))
    }
    if school_rounds != program_rounds:
        raise ValueError(
            "Ranked school/program columns must occur in pairs; "
            f"missing school rounds={sorted(program_rounds - school_rounds)}, "
            f"missing program rounds={sorted(school_rounds - program_rounds)}."
        )

    rounds = _selected_rounds(scenario.filter(group, "rounds"), school_rounds)
    if not rounds:
        raise ValueError("Student data contains no selected preference rounds.")
    unselected = school_rounds - set(rounds)
    frame = frame.drop(
        columns=[
            column
            for column in frame.columns
            if (match := _ROUND_PREFERENCE_COLUMN.fullmatch(str(column)))
            and int(match.group(1)) in unselected
        ],
    )

    aliases = school_id_aliases(scenario, group)
    include_mission_bay = scenario.filter(group, "include_mission_bay")
    special_mode = scenario.filter(group, "special_programs")
    proxies = _planned_demand_proxies(scenario, group)
    proxied = 0
    any_special = np.zeros(len(frame), dtype=bool)
    # Column-wise rather than ``iterrows``: the cells are the same objects, and
    # each distinct cell text is parsed once (see ``_memoized_parser``).
    parse_schools = _memoized_parser(parse_ranked_schools)
    parse_programs = _memoized_parser(parse_ranked_programs)
    for round_number in rounds:
        school_column = f"r{round_number}_ranked_idschool"
        program_column = f"r{round_number}_programs"
        parsed_schools: list[list[int]] = []
        parsed_programs: list[list[str]] = []
        aligned_columns = [
            f"r{round_number}_{suffix}"
            for suffix in _ROUND_ALIGNED_LIST_SUFFIXES
            if f"r{round_number}_{suffix}" in frame.columns
        ]
        parsed_aligned: dict[str, list[list[Any]]] = {
            column: [] for column in aligned_columns
        }
        aligned_parsers = {
            column: _memoized_parser(
                lambda value, column=column: _literal_list(value, column)
            )
            for column in aligned_columns
        }
        aligned_cells = {column: frame[column].tolist() for column in aligned_columns}
        for position, (identity, school_cell, program_cell) in enumerate(
            zip(
                frame["studentno"].tolist(),
                frame[school_column].tolist(),
                frame[program_column].tolist(),
                strict=True,
            )
        ):
            try:
                schools = parse_schools(school_cell)
                programs = parse_programs(program_cell)
                aligned = {
                    column: aligned_parsers[column](aligned_cells[column][position])
                    for column in aligned_columns
                }
            except ValueError as exc:
                raise ValueError(
                    f"Invalid round {round_number} preferences for student "
                    f"{identity}: {exc}"
                ) from exc
            if len(schools) != len(programs):
                raise ValueError(
                    f"Student {identity} round {round_number} has "
                    f"{len(schools)} ranked schools but {len(programs)} "
                    "ranked programs."
                )
            for column, values in aligned.items():
                if values and len(values) != len(schools):
                    raise ValueError(
                        f"Student {identity} round {round_number} has "
                        f"{len(schools)} ranked schools but {len(values)} "
                        f"values in {column}."
                    )
            special_positions = {
                position
                for position, program in enumerate(programs)
                if program in SPECIAL_PROGRAMS
            }
            if special_positions:
                any_special[position] = True
            keep_positions = list(range(len(schools)))
            if not include_mission_bay:
                keep_positions = [
                    position
                    for position in keep_positions
                    if schools[position] not in MISSION_BAY_SCHOOL_IDS
                ]
            if special_mode == "exclude_only_special":
                keep_positions = [
                    position
                    for position in keep_positions
                    if position not in special_positions
                ]
            if len(keep_positions) != len(schools):
                schools = [schools[position] for position in keep_positions]
                programs = [programs[position] for position in keep_positions]
                aligned = {
                    column: (
                        [values[position] for position in keep_positions]
                        if values
                        else []
                    )
                    for column, values in aligned.items()
                }
            if include_mission_bay:
                schools = [aliases.get(school, school) for school in schools]
            if proxies:
                schools, programs, aligned, added = _add_planned_demand(
                    schools, programs, aligned, proxies
                )
                proxied += added
            parsed_schools.append(schools)
            parsed_programs.append(programs)
            for column, values in aligned.items():
                parsed_aligned[column].append(values)
        frame[school_column] = pd.Series(
            parsed_schools, index=frame.index, dtype=object
        )
        frame[program_column] = pd.Series(
            parsed_programs, index=frame.index, dtype=object
        )
        for column, values in parsed_aligned.items():
            frame[column] = pd.Series(values, index=frame.index, dtype=object)

    if proxies:
        loader_warn(
            f"Planned-school demand proxy added {proxied} preference entries "
            f"(schools {sorted({school for school, _, _ in proxies})}).",
            stacklevel=2,
        )
    if special_mode == "exclude_any_special":
        frame, source_rows = _filter_student_rows(frame, source_rows, ~any_special)

    for column in _SCHOOL_LIST_COLUMNS:
        if column not in frame.columns:
            continue
        parsed_values: list[list[int]] = []
        for identity, value in zip(
            frame["studentno"].tolist(), frame[column].tolist(), strict=True
        ):
            try:
                schools = parse_schools(value)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid {column} schools for student {identity}: {exc}"
                ) from exc
            if not include_mission_bay:
                schools = [
                    school for school in schools if school not in MISSION_BAY_SCHOOL_IDS
                ]
            parsed_values.append(
                [aliases.get(school, school) for school in schools]
                if include_mission_bay
                else schools
            )
        frame[column] = pd.Series(parsed_values, index=frame.index, dtype=object)

    for column in _PROGRAM_LIST_COLUMNS:
        if column not in frame.columns:
            continue
        parsed_program_values: list[list[str]] = []
        for identity, value in zip(
            frame["studentno"].tolist(), frame[column].tolist(), strict=True
        ):
            try:
                programs = parse_programs(value)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid {column} programs for student {identity}: {exc}"
                ) from exc
            if not include_mission_bay:
                programs = [
                    program
                    for program in programs
                    if _program_school_identity(program) not in MISSION_BAY_SCHOOL_IDS
                ]
            parsed_program_values.append(
                [
                    str(_program_id_alias(program, aliases))
                    if include_mission_bay
                    else program
                    for program in programs
                ]
            )
        frame[column] = pd.Series(
            parsed_program_values, index=frame.index, dtype=object
        )

    for column in frame.columns:
        if _is_scalar_school_column(str(column)):
            if not include_mission_bay:
                frame[column] = frame[column].map(
                    lambda value: (
                        pd.NA
                        if not _missing(value)
                        and _safe_school_identity(value) in MISSION_BAY_SCHOOL_IDS
                        else value
                    )
                )
            if include_mission_bay:
                frame[column] = frame[column].map(
                    lambda value: _map_scalar_school(value, aliases)
                )

    participating = pd.Series(False, index=frame.index)
    for round_number in rounds:
        participating |= frame[f"r{round_number}_ranked_idschool"].map(bool)
    dropped = int((~participating).sum())
    frame, source_rows = _filter_student_rows(frame, source_rows, participating)
    if dropped:
        # Every downstream market indexes students by their ranked list, so a
        # student with no list in any selected round cannot be represented.
        # From 2024-25 the kindergarten applicant pool includes students who
        # filed no request at all -- SFUSD auto-promotes TK students into K --
        # and the transfer years' tables hold them (mr_applicant = 0). The
        # converter gives each one a list, from the TK requests they filed the
        # year before or from their feeder and attendance-area program, so
        # they survive this filter. Anyone still dropped here has no placeable
        # program anywhere in the transfer, which the conversion report counts
        # under market_KG_students_with_no_list. Dropping them silently would
        # quietly shrink the population a metric is computed over, so say so.
        loader_warn(
            f"{dropped} of {dropped + len(frame)} students in the "
            f"{scenario.filter(group, 'student_population')} population rank no "
            f"school in round(s) {sorted(rounds)} and are excluded from this "
            "table, so no metric computed over it counts them.",
            stacklevel=2,
        )

    first_rounds: list[int] = []
    first_ordinals: list[int] = []
    ranked_by_round = [
        frame[f"r{round_number}_ranked_idschool"].tolist() for round_number in rounds
    ]
    for position in range(len(frame)):
        ordinal = next(
            index for index, ranked in enumerate(ranked_by_round) if ranked[position]
        )
        first_rounds.append(rounds[ordinal])
        first_ordinals.append(ordinal)
    frame["first_participating_round"] = first_rounds
    frame["first_participating_round_ordinal"] = first_ordinals

    selected_suffixes = {
        "ranked_idschool": "selected_ranked_idschool",
        "programs": "selected_programs",
        "listed_ranks": "selected_listed_ranks",
        "randomnumber": "selected_randomnumber",
        "cohortstring": "selected_cohortstring",
    }
    for suffix, selected_column in selected_suffixes.items():
        if suffix not in {"ranked_idschool", "programs"} and not any(
            f"r{round_number}_{suffix}" in frame.columns for round_number in rounds
        ):
            continue
        cells = _round_cells(frame, rounds, suffix)
        frame[selected_column] = pd.Series(
            [
                cells[round_number][position] if round_number in cells else []
                for position, round_number in enumerate(first_rounds)
            ],
            index=frame.index,
            dtype=object,
        )
    if any(
        f"r{round_number}_designation_randomnumber" in frame.columns
        for round_number in rounds
    ):
        cells = _round_cells(frame, rounds, "designation_randomnumber")
        frame["selected_designation_randomnumber"] = [
            cells[round_number][position] if round_number in cells else pd.NA
            for position, round_number in enumerate(first_rounds)
        ]

    frame = frame.reset_index(drop=True)
    _set_source_attrs(frame, source_rows, source_row_count)
    return frame


def _memoized_parser(parse):
    """Wrap a cell parser so each distinct cell string is parsed once.

    Every call returns a new list, as the wrapped parser does; a parse error is
    raised again for every cell holding the failing text.
    """
    parsed: dict[str, tuple[Any, ...]] = {}

    def run(value: Any) -> list[Any]:
        if not isinstance(value, str):
            return parse(value)
        result = parsed.get(value)
        if result is None:
            result = parsed[value] = tuple(parse(value))
        return list(result)

    return run


def _round_cells(
    frame: pd.DataFrame, rounds: list[int], suffix: str
) -> dict[int, list[Any]]:
    """``{round: column cells}`` for the selected rounds holding ``r<n>_<suffix>``.

    The cells are the objects ``DataFrame.iterrows`` would hand out for the
    row: a column's ``tolist()`` converts each numpy scalar to its Python
    equivalent exactly as the row's object-dtype interleave does.
    """
    return {
        round_number: frame[f"r{round_number}_{suffix}"].tolist()
        for round_number in rounds
        if f"r{round_number}_{suffix}" in frame.columns
    }


def _safe_school_identity(value: Any) -> int | None:
    try:
        return _school_identity(value)
    except ValueError:
        return None


def _program_id_alias(value: Any, aliases: Mapping[int, int]) -> Any:
    if _missing(value):
        return value
    text = str(value)
    prefix, separator, suffix = text.partition("-")
    if not separator:
        return value
    try:
        school = _school_identity(prefix)
    except ValueError:
        return value
    mapped = aliases.get(school, school)
    return f"{mapped}-{suffix}"


def _program_school_identity(value: Any) -> int | None:
    if _missing(value):
        return None
    prefix, separator, _ = str(value).partition("-")
    if not separator:
        return None
    return _safe_school_identity(prefix)


def _drop_alias_duplicates(
    frame: pd.DataFrame,
    original_ids: pd.Series,
) -> pd.DataFrame:
    """Prefer canonical source IDs, then drop exact alias collisions."""
    if "school_id" not in frame.columns or not frame["school_id"].duplicated().any():
        return frame
    drop: list[Any] = []
    for _, positions in frame.groupby(
        "school_id", sort=False, dropna=False
    ).groups.items():
        group_positions = list(positions)
        if len(group_positions) < 2:
            continue
        mapped_id = frame.loc[group_positions[0], "school_id"]
        ranks = {
            position: _alias_preference(original_ids.loc[position], mapped_id)
            for position in group_positions
        }
        best = min(ranks.values())
        preferred = [
            position for position in group_positions if ranks[position] == best
        ]
        if len(preferred) < len(group_positions):
            drop.extend(
                position for position in group_positions if ranks[position] != best
            )
            group_positions = preferred
        if len(group_positions) < 2:
            continue
        if original_ids.loc[group_positions].nunique(dropna=False) < 2:
            continue
        group = frame.loc[group_positions]
        comparison_columns = [
            column for column in group.columns if not str(column).startswith("Unnamed:")
        ]
        duplicates = group.duplicated(subset=comparison_columns, keep="first")
        drop.extend(group.index[duplicates])
    return frame.drop(index=drop)


def _load_school_keyed_records(
    scenario: DataScenario,
    role: str,
    group: str,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    frame = read_csv(scenario, role, **read_csv_kwargs)
    return normalize_school_records(frame, scenario, group)


def _role_geography_vintage(scenario: DataScenario, role: str) -> str | None:
    vintages = {
        source.geography_vintage
        for source in scenario.sources(role)
        if source.geography_vintage is not None
    }
    if len(vintages) > 1:
        raise ValueError(
            f"Source role {role!r} mixes Census geography vintages: {sorted(vintages)}."
        )
    return next(iter(vintages), None)


def normalize_school_records(
    frame: pd.DataFrame,
    scenario: DataScenario,
    group: str,
) -> pd.DataFrame:
    """Normalize school-keyed rows already loaded by a shared table reader."""
    if group not in {"optimization", "assignment"}:
        raise ValueError(f"Unknown filter group {group!r}.")
    frame = frame.copy()
    if "school_id" not in frame.columns:
        raise ValueError("School-keyed data is missing required column 'school_id'.")
    original_ids = frame["school_id"].copy()
    include_mission_bay = scenario.filter(group, "include_mission_bay")
    if not include_mission_bay:
        keep = ~frame["school_id"].map(_safe_school_identity).isin(
            MISSION_BAY_SCHOOL_IDS
        )
        frame = frame.loc[keep].copy()
        original_ids = original_ids.loc[frame.index]

    aliases = school_id_aliases(scenario, group)
    if include_mission_bay:
        frame["school_id"] = frame["school_id"].map(
            lambda value: _map_scalar_school(value, aliases)
        )
        for column in frame.columns:
            if column != "school_id" and _is_scalar_school_column(str(column)):
                frame[column] = frame[column].map(
                    lambda value: _map_scalar_school(value, aliases)
                )
        if "program_id" in frame.columns:
            frame["program_id"] = frame["program_id"].map(
                lambda value: _program_id_alias(value, aliases)
            )
    frame = _drop_alias_duplicates(frame, original_ids)
    return frame.reset_index(drop=True)


def _program_grades(frame: pd.DataFrame, label: str) -> pd.Series:
    if "grade" in frame.columns:
        return frame["grade"].map(normalize_grade)
    elif "program_id" in frame.columns:
        return frame["program_id"].map(
            lambda value: (
                normalize_grade(str(value).rsplit("-", 1)[-1])
                if not _missing(value) and "-" in str(value)
                else ""
            )
        )
    else:
        raise ValueError(
            f"{label} must contain 'grade' or grade-suffixed 'program_id' values."
        )


def _filter_program_records(
    frame: pd.DataFrame, scenario: DataScenario, group: str, label: str
) -> pd.DataFrame:
    grades = _selected_grades(scenario, group)
    program_grades = _program_grades(frame, label)
    available = set(program_grades) - {""}
    missing = sorted(set(grades) - available)
    if missing:
        raise ValueError(
            f"{label} does not contain requested grades {missing}; available grades "
            f"are {sorted(available)}."
        )
    frame = frame.loc[program_grades.isin(grades)].copy()
    if "grade" in frame.columns:
        frame["grade"] = program_grades.loc[frame.index]

    if scenario.filter(group, "special_programs") != "include":
        if "program_type" not in frame.columns:
            raise ValueError(
                f"{label} is missing required column 'program_type' for special-"
                "program exclusion."
            )
        frame = frame.loc[~frame["program_type"].astype(str).isin(SPECIAL_PROGRAMS)]
    if frame.empty:
        raise ValueError(f"{label} contains no programs after selector filtering.")
    return frame.reset_index(drop=True)


def lowell_selective(year: str) -> bool:
    """Whether Lowell admits by eligibility in a canonical school year.

    Lowell ran an ordinary lottery in 2021-22 and 2022-23.
    """
    return year not in {"2122", "2223"}


def _k8_continuation_capacity(frame: pd.DataFrame, year: str) -> pd.DataFrame:
    rows = pd.to_numeric(frame["school_id"], errors="coerce").isin(K8_SCHOOL_IDS)
    if not rows.any():
        return frame
    if "r1_assigned" not in frame.columns:
        raise ValueError(
            "Grade 06 programs at K-8 schools require column 'r1_assigned'."
        )
    open_seats = frame.loc[rows, "r1_assigned"].fillna(0)
    frame.loc[rows, "capacity"] = open_seats
    frame.loc[rows, "r2_capacity"] = open_seats
    return frame


def _selective_high_school_capacity(frame: pd.DataFrame, year: str) -> pd.DataFrame:
    selective = [
        SOTA_PROGRAM_ID,
        *([LOWELL_PROGRAM_ID] if lowell_selective(year) else []),
    ]
    frame.loc[frame["program_id"].astype(str).isin(selective), "capacity"] = (
        UNCAPPED_CAPACITY
    )
    return frame


#: Capacity rules that hold for every assignment market at a grade. They model
#: the grade's admissions, so they precede any ``capacity_scenario``, which can
#: still override the rows they touch.
_ASSIGNMENT_GRADE_CAPACITY_RULES = {
    "06": _k8_continuation_capacity,
    "09": _selective_high_school_capacity,
}


def _apply_grade_capacity_rules(
    frame: pd.DataFrame, scenario: DataScenario, group: str
) -> pd.DataFrame:
    if group != "assignment":
        return frame
    rule = _ASSIGNMENT_GRADE_CAPACITY_RULES.get(scenario.filter(group, "grade"))
    if rule is None:
        return frame
    return rule(frame.copy(), scenario.filter(group, "year"))


def _apply_capacity_adjustments(
    frame: pd.DataFrame,
    scenario: DataScenario,
    group: str,
    definition: Mapping[str, Any],
) -> pd.DataFrame:
    """Apply one registered ``capacity_scenarios`` entry from ``base.yaml``.

    Each adjustment names exactly one selected program by school and program
    type, optionally checks its current capacity, then adds to or sets it.
    """
    name = scenario.filter(group, "capacity_scenario")
    year = definition["year"]
    include_mission_bay = definition.get("include_mission_bay")
    if (
        group != "assignment"
        or scenario.filter(group, "year") != year
        or (
            include_mission_bay is not None
            and scenario.filter(group, "include_mission_bay") != include_mission_bay
        )
    ):
        policy = {None: "", True: " with Mission Bay", False: " without Mission Bay"}
        raise ValueError(
            f"{name} requires {year} assignment data{policy[include_mission_bay]}."
        )
    school_ids = pd.to_numeric(frame["school_id"], errors="coerce")
    if include_mission_bay is False and school_ids.isin(MISSION_BAY_SCHOOL_IDS).any():
        raise ValueError(f"{name} requires no Mission Bay programs.")
    program_types = frame["program_type"].astype(str)
    result = frame.copy()
    for adjustment in definition["adjust"]:
        school_id, program_type = adjustment["school_id"], adjustment["program_type"]
        rows = school_ids.eq(school_id) & program_types.eq(program_type)
        if rows.sum() != 1:
            raise ValueError(
                f"{name} requires exactly one {program_type} program at school "
                f"{school_id}; found {int(rows.sum())}."
            )
        if "expect" in adjustment:
            current = pd.to_numeric(frame.loc[rows, "capacity"], errors="coerce")
            if current.iloc[0] != adjustment["expect"]:
                raise ValueError(
                    f"{name} expects {adjustment['expect']} seats in the "
                    f"{program_type} program at school {school_id}; found "
                    f"{current.iloc[0]}."
                )
        if "set" in adjustment:
            result.loc[rows, "capacity"] = adjustment["set"]
        else:
            result.loc[rows, "capacity"] = (
                pd.to_numeric(frame.loc[rows, "capacity"], errors="raise")
                + adjustment["add"]
            )
    return result


def _split_pooled_capacity(total: float, weights: pd.Series) -> pd.Series:
    """Split seats over lottery pools in proportion to their current seats.

    The proportion is the program table's, so the split is the district's.
    Pools with no current seats at all give no proportion, and nothing is
    assumed in its place: a positive total then fails. A whole-seat total
    stays whole and exact: floors first, then the largest remainders take one
    seat each.
    """
    weights = weights.fillna(0).clip(lower=0).astype(float)
    if weights.sum() <= 0:
        if total > 0:
            raise ValueError(
                f"Cannot split {total:g} seats over lottery pools "
                f"{list(weights.index)} that hold no seats now: the program "
                "table gives no native/non-native proportion to follow."
            )
        return weights
    shares = total * weights / weights.sum()
    if not float(total).is_integer():
        return shares
    seats = np.floor(shares)
    remainder = int(round(total - seats.sum()))
    order = (shares - seats).sort_values(ascending=False, kind="stable").index
    seats.loc[order[:remainder]] += 1
    return seats


def _expand_pooled_overrides(
    overrides: pd.DataFrame, result: pd.DataFrame, keys: list[str]
) -> pd.DataFrame:
    """Expand ``+``-joined program types onto the selected pool programs.

    An overlay row such as ``SE+SN`` sets one program's seats; the program
    tables split it into lottery pools, so the seats are divided among the
    selected rows of those types at the same school (and grade). A pooled row
    that matches no selected program is dropped like any unmatched row.
    """
    pooled = overrides["program_type"].str.contains("+", regex=False)
    if not pooled.any():
        return overrides
    other_keys = [key for key in keys if key != "program_type"]
    rows = [overrides.loc[~pooled]]
    for _, row in overrides.loc[pooled].iterrows():
        codes = row["program_type"].split("+")
        targets = result["program_type"].isin(codes)
        for key in other_keys:
            targets &= result[key].eq(row[key])
        targets = result.loc[targets]
        if targets.empty:
            continue
        if targets["program_type"].duplicated().any():
            raise ValueError(
                f"Cannot split {row['program_type']} seats at school "
                f"{row['school_id']}: a pool appears more than once."
            )
        weights = pd.to_numeric(targets["capacity"], errors="coerce")
        try:
            seats = _split_pooled_capacity(row["capacity"], weights)
            attendance = (
                _split_pooled_capacity(row[AA_CAPACITY], weights)
                if AA_CAPACITY in row.index
                else None
            )
        except ValueError as exc:
            raise ValueError(
                f"School {row['school_id']} {row['program_type']}: {exc}"
            ) from exc
        expanded = pd.DataFrame([row] * len(targets)).reset_index(drop=True)
        expanded["program_type"] = targets["program_type"].to_numpy()
        expanded["capacity"] = seats.to_numpy()
        if attendance is not None:
            expanded[AA_CAPACITY] = np.minimum(attendance, seats).to_numpy()
        rows.append(expanded)
    return pd.concat(rows, ignore_index=True)


def apply_capacity_scenario(
    frame: pd.DataFrame,
    scenario: DataScenario,
    group: str,
) -> pd.DataFrame:
    """Overlay an explicit capacity scenario on selected program records."""
    scenario_name = scenario.filter(group, "capacity_scenario")
    result = frame.copy()
    if scenario_name == "programs":
        return result
    adjustments = scenario.capacity_adjustments(group)
    if adjustments is not None:
        return _apply_capacity_adjustments(result, scenario, group, adjustments)

    required_program_columns = {"school_id", "program_type", "capacity"}
    missing = required_program_columns - set(result.columns)
    if missing:
        raise ValueError(
            f"Selected program data is missing capacity columns: {sorted(missing)}."
        )

    capacity_column = f"Scenario_{scenario_name}_Capacity"
    overrides = read_csv(scenario, f"{group}.capacity", low_memory=False)
    overrides = overrides.rename(
        columns={
            "SchNum": "school_id",
            "PathwayCode": "program_type",
            capacity_column: "capacity",
            f"Scenario_{scenario_name}_AttendanceAreaCapacity": AA_CAPACITY,
        }
    )
    has_attendance_seats = AA_CAPACITY in overrides.columns
    required_override_columns = {"school_id", "program_type", "capacity"}
    missing = required_override_columns - set(overrides.columns)
    if missing:
        raise ValueError(
            f"Capacity scenario {scenario_name!r} is missing columns: "
            f"{sorted(missing)}."
        )

    keys = ["school_id", "program_type"]
    if "Grade" in overrides.columns:
        overrides["_capacity_grade"] = overrides["Grade"].map(normalize_grade)
        selected_grades = set(_selected_grades(scenario, group))
        overrides = overrides.loc[
            overrides["_capacity_grade"].isin(selected_grades)
        ].copy()
        if overrides.empty:
            raise ValueError(
                f"Capacity scenario {scenario_name!r} has no rows for selected "
                f"grades {sorted(selected_grades)}."
            )
        result["_capacity_grade"] = _program_grades(result, "Selected program data")
        keys.append("_capacity_grade")

    overrides["_source_school_id"] = pd.to_numeric(
        overrides["school_id"], errors="coerce"
    )
    overrides = normalize_school_records(overrides, scenario, group)
    overrides["program_type"] = overrides["program_type"].astype(str)
    result["program_type"] = result["program_type"].astype(str)
    overrides["capacity"] = pd.to_numeric(overrides["capacity"], errors="coerce")
    invalid_capacity = (
        overrides["capacity"].isna()
        | ~np.isfinite(overrides["capacity"])
        | (overrides["capacity"] < 0)
    )
    if invalid_capacity.any():
        examples = overrides.loc[invalid_capacity, keys].head(10).to_dict("records")
        raise ValueError(
            f"Capacity scenario {scenario_name!r} has invalid capacities for "
            f"{examples}."
        )
    if overrides[keys].isna().any().any():
        raise ValueError(
            f"Capacity scenario {scenario_name!r} contains blank matching keys."
        )
    if has_attendance_seats:
        overrides[AA_CAPACITY] = pd.to_numeric(overrides[AA_CAPACITY], errors="coerce")
        invalid = ~overrides[AA_CAPACITY].between(0, overrides["capacity"])
        if invalid.any():
            examples = overrides.loc[invalid, keys].head(10).to_dict("records")
            raise ValueError(
                f"Capacity scenario {scenario_name!r} has attendance-area seats "
                f"outside [0, capacity] for {examples}."
            )
    selected_schools = set(result["school_id"].map(_safe_school_identity))
    unplaced = sorted(
        set(
            overrides.loc[overrides["capacity"] > 0, "school_id"].map(
                _safe_school_identity
            )
        )
        - selected_schools
    )
    if unplaced:
        loader_warn(
            f"Capacity scenario {scenario_name!r} gives seats to schools {unplaced}, "
            "which have no selected program; their seats are not modelled.",
            stacklevel=2,
        )
    overrides = _expand_pooled_overrides(overrides, result, keys)

    resolved_rows = []
    for _, candidates in overrides.groupby(keys, sort=False, dropna=False):
        if len(candidates) == 1:
            resolved_rows.append(candidates.iloc[0])
            continue
        ranks = [
            _alias_preference(source, mapped)
            for source, mapped in zip(
                candidates["_source_school_id"], candidates["school_id"], strict=True
            )
        ]
        canonical = candidates.loc[[rank == min(ranks) for rank in ranks]]
        if len(canonical) == 1:
            resolved_rows.append(canonical.iloc[0])
        elif candidates["capacity"].nunique() == 1:
            resolved_rows.append(candidates.iloc[0])
        else:
            duplicate_keys = candidates[keys].iloc[0].to_dict()
            raise ValueError(
                f"Capacity scenario {scenario_name!r} has conflicting rows for "
                f"{duplicate_keys}."
            )
    overrides = pd.DataFrame(resolved_rows)

    def key_tuples(frame: pd.DataFrame) -> list[tuple[Any, ...]]:
        # The cells ``iterrows`` would give: ``tolist`` converts numpy scalars
        # to Python ones exactly as the row's object interleave does.
        if frame.empty:
            return []
        return list(zip(*(frame[key].tolist() for key in keys)))

    override_keys = key_tuples(overrides)
    result_keys = key_tuples(result)

    def matched(column: str) -> pd.Series:
        by_key = (
            {
                key: float(value)
                for key, value in zip(override_keys, overrides[column].tolist())
            }
            if override_keys
            else {}
        )
        return pd.Series(
            [by_key.get(key, np.nan) for key in result_keys],
            index=result.index,
            dtype=float,
        )

    matched_capacity = matched("capacity")
    if not result.empty and matched_capacity.notna().sum() == 0:
        raise ValueError(
            f"Capacity scenario {scenario_name!r} has no rows matching the "
            "selected programs."
        )
    result["capacity"] = matched_capacity.combine_first(
        pd.to_numeric(result["capacity"], errors="coerce")
    )
    if has_attendance_seats:
        # Unmatched programs stay blank, for attach_attendance_area_capacity.
        result[AA_CAPACITY] = matched(AA_CAPACITY)
    return result.drop(columns=["_capacity_grade"], errors="ignore")


def attach_attendance_area_capacity(
    programs: pd.DataFrame, schools: pd.DataFrame
) -> pd.DataFrame:
    """Give every program its attendance-area seat count, ``AA_CAPACITY``.

    A capacity scenario that labels seats (the district's workbooks) sets it
    for the programs it lists. Every other program falls back to the rule the
    workbooks follow: a GE program at an attendance-area school holds only
    attendance-area seats, and no other program holds any. A table without
    seats or program types is returned unchanged.
    """
    if not {"school_id", "program_type", "capacity"} <= set(programs.columns):
        return programs
    result = programs.copy()
    category = (
        schools.drop_duplicates("school_id").set_index("school_id")["category"]
        if "category" in schools.columns
        else pd.Series(dtype=object)
    )
    at_attendance_school = (
        result["school_id"].map(_safe_school_identity).map(category).eq("Attendance")
    )
    fallback = pd.to_numeric(result["capacity"], errors="coerce").where(
        result["program_type"].astype(str).eq("GE") & at_attendance_school, 0.0
    )
    if AA_CAPACITY in result.columns:
        fallback = pd.to_numeric(result[AA_CAPACITY], errors="coerce").combine_first(
            fallback
        )
    result[AA_CAPACITY] = fallback.fillna(0.0)
    _check_attendance_area_seats(result, at_attendance_school)
    return result


def _check_attendance_area_seats(
    programs: pd.DataFrame, at_attendance_school: pd.Series
) -> None:
    """Require attendance-area seats to be exactly the GE seats of AA schools.

    A program's seat label decides who may apply: attendance-area seats are
    tied to the zone owning the school, citywide seats are open to everyone.
    MID and assignment both name a school's attendance-area program as its GE
    program, so anything else -- a program holding both seat types, a non-GE
    program holding attendance-area seats, or a GE program at an
    attendance-area school holding citywide seats -- is not modelled and fails
    here rather than being matched under the wrong access rule.
    """
    seats = pd.to_numeric(programs["capacity"], errors="coerce").fillna(0.0)
    attendance = programs[AA_CAPACITY]
    is_ge = programs["program_type"].astype(str).eq("GE")
    expected = seats.where(is_ge & at_attendance_school, 0.0)
    wrong = ~np.isclose(attendance, expected)
    if not wrong.any():
        return
    label = programs["program_id"] if "program_id" in programs else programs.index
    details = [
        f"{name} ({int(aa)} of {int(total)} seats attendance-area)"
        for name, aa, total in zip(label[wrong], attendance[wrong], seats[wrong])
    ]
    raise ValueError(
        "Attendance-area seats must be exactly the GE seats of attendance-area "
        "schools; mixed or non-GE attendance-area seats are not supported: "
        + ", ".join(details[:20])
        + (f" and {len(details) - 20} more." if len(details) > 20 else ".")
    )


#: School categories a capacity scenario may assign.
SCHOOL_CATEGORIES = frozenset({"Attendance", "Citywide"})


def apply_school_category_scenario(
    frame: pd.DataFrame,
    scenario: DataScenario,
    group: str,
) -> pd.DataFrame:
    """Set school categories from the selected capacity scenario, if it has any.

    An overlay file may carry ``Scenario_<name>_Category`` beside its capacity
    column: ``Attendance`` or ``Citywide`` per school, for the scenario's
    grades. When that scenario is selected it decides, for every school it
    lists, whether the school is an attendance-area school -- which owns a
    graph node in zoning and attendance-area priority in assignment -- or a
    citywide one. Schools it does not list keep their table category.
    """
    scenario_name = scenario.filter(group, "capacity_scenario", "programs")
    if scenario_name == "programs" or scenario.capacity_adjustments(group) is not None:
        return frame
    try:
        scenario.resolved(f"{group}.capacity")
    except KeyError:
        return frame
    column = f"Scenario_{scenario_name}_Category"
    overlay = read_csv(scenario, f"{group}.capacity", low_memory=False)
    if column not in overlay.columns:
        return frame
    overlay = overlay.rename(columns={"SchNum": "school_id", column: "category"})
    if "Grade" in overlay.columns:
        selected_grades = set(_selected_grades(scenario, group))
        overlay = overlay.loc[
            overlay["Grade"].map(normalize_grade).isin(selected_grades)
        ]
    overlay = overlay.loc[overlay["category"].notna(), ["school_id", "category"]]
    invalid = sorted(set(overlay["category"]) - SCHOOL_CATEGORIES)
    if invalid:
        raise ValueError(
            f"Capacity scenario {scenario_name!r} has unknown school categories "
            f"{invalid}; expected {sorted(SCHOOL_CATEGORIES)}."
        )
    overlay = normalize_school_records(overlay, scenario, group).drop_duplicates()
    conflicting = overlay.loc[overlay["school_id"].duplicated(), "school_id"]
    if not conflicting.empty:
        raise ValueError(
            f"Capacity scenario {scenario_name!r} gives schools "
            f"{sorted(conflicting.unique().tolist())} more than one category."
        )
    categories = overlay.set_index(overlay["school_id"].map(_safe_school_identity))[
        "category"
    ]
    listed = frame["school_id"].map(_safe_school_identity).map(categories)
    result = frame.copy()
    result["category"] = listed.combine_first(
        result["category"] if "category" in result.columns else listed
    )
    return result


def load_program_records(
    scenario: DataScenario,
    role: str = "assignment.programs",
    *,
    filter_group: str | None = None,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """Load programs selected by grade, special mode, and Mission Bay policy.

    Cached by source contents and selectors (``loaders.table_cache``); every
    call returns a new frame the caller may modify.
    """
    group = _filter_group(role, filter_group)
    return cached_table(
        scenario,
        _table_key(scenario, "loader_programs", role, group, read_csv_kwargs),
        lambda: _build_program_records(scenario, role, group, read_csv_kwargs),
    )


def _build_program_records(
    scenario: DataScenario,
    role: str,
    group: str,
    read_csv_kwargs: Mapping[str, Any],
) -> pd.DataFrame:
    frame = _load_school_keyed_records(scenario, role, group, **read_csv_kwargs)
    frame = _filter_program_records(frame, scenario, group, "Program capacity data")
    catalog_role = f"{role}.catalog"
    try:
        scenario.resolved(catalog_role)
    except KeyError:
        selected = frame
    else:
        catalog = _load_school_keyed_records(
            scenario, catalog_role, group, **read_csv_kwargs
        )
        catalog = _filter_program_records(
            frame=catalog,
            scenario=scenario,
            group=group,
            label="Program catalog",
        )
        missing = {"program_id", "capacity"} - set(frame.columns)
        if missing:
            raise ValueError(
                f"Program capacity data is missing columns: {sorted(missing)}."
            )
        if frame["program_id"].duplicated().any():
            duplicates = frame.loc[
                frame["program_id"].duplicated(False), "program_id"
            ].tolist()
            raise ValueError(
                f"Program capacity data has duplicate program IDs: {duplicates[:10]}."
            )

        updates = pd.to_numeric(frame["capacity"], errors="coerce")
        updates.index = frame["program_id"].astype(str)
        mapped = catalog["program_id"].astype(str).map(updates)
        if "capacity" in catalog.columns:
            catalog["capacity"] = mapped.combine_first(catalog["capacity"])
        else:
            catalog["capacity"] = mapped
        selected = catalog
    selected = _append_planned_programs(selected, scenario, group)
    selected = _apply_grade_capacity_rules(selected, scenario, group)
    selected = apply_capacity_scenario(selected, scenario, group)
    return _attach_program_geography(selected, scenario, group)


def _attach_program_geography(
    frame: pd.DataFrame, scenario: DataScenario, group: str
) -> pd.DataFrame:
    """Attach each program's attendance-area seats and selected-vintage school
    location when the group has a school table."""
    if "school_id" not in frame.columns:
        return frame
    role = f"{group}.schools"
    try:
        schools = load_school_records(scenario, role, filter_group=group)
    except KeyError:
        return frame
    frame = attach_attendance_area_capacity(frame, schools)
    location_columns = [
        column
        for column in ("Block", "BlockGroup", "Tract", "lat", "lon")
        if column in schools.columns
    ]
    if not location_columns:
        return frame
    locations = schools[["school_id", *location_columns]].drop_duplicates()
    if locations["school_id"].duplicated().any():
        duplicates = locations.loc[
            locations["school_id"].duplicated(False), "school_id"
        ].tolist()
        raise ValueError(
            f"School locations contain duplicate school IDs: {duplicates[:10]}."
        )
    result = frame.drop(columns=location_columns, errors="ignore").merge(
        locations, how="left", on="school_id", validate="m:1"
    )
    return result


def load_school_records(
    scenario: DataScenario,
    role: str = "assignment.schools",
    *,
    filter_group: str | None = None,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """Load schools with central aliases and deterministic collision handling.

    Cached by source contents and selectors (``loaders.table_cache``); every
    call returns a new frame the caller may modify.
    """
    group = _filter_group(role, filter_group)
    return cached_table(
        scenario,
        _table_key(scenario, "loader_schools", role, group, read_csv_kwargs),
        lambda: _build_school_records(scenario, role, group, read_csv_kwargs),
    )


def _build_school_records(
    scenario: DataScenario,
    role: str,
    group: str,
    read_csv_kwargs: Mapping[str, Any],
) -> pd.DataFrame:
    frame = _load_school_keyed_records(scenario, role, group, **read_csv_kwargs)
    planned = _planned_school_rows(scenario, group, frame)
    frame = pd.concat([frame, planned], ignore_index=True) if len(planned) else frame
    frame = apply_school_category_scenario(frame, scenario, group)
    from loaders.geography import (
        GEOGRAPHY_COLUMNS,
        match_points_to_census,
        normalize_census_geography,
    )

    result = normalize_census_geography(
        frame,
        scenario,
        group,
        source_vintage=_role_geography_vintage(scenario, role),
        style="school",
    )
    if len(planned):
        # A planned school has only a point; place it in the selected vintage.
        rows = result["school_id"].isin(planned["school_id"])
        matched = match_points_to_census(
            result,
            scenario,
            group,
            latitude_column="lat",
            longitude_column="lon",
            row_mask=rows,
        )
        for unit, column in GEOGRAPHY_COLUMNS["school"].items():
            located = matched[unit].where(rows)
            if column in result.columns:
                located = located.combine_first(result[column])
            result[column] = located.astype("Int64")
    from loaders.planning_areas import add_planning_areas

    # Every school, planned or not, is placed in a planning area by its point.
    return add_planning_areas(result, scenario, group, style="school")


def _planned_demand_proxies(
    scenario: DataScenario, group: str
) -> tuple[tuple[int, frozenset[int], frozenset[str]], ...]:
    """``(planned school, proxy schools, proxy programs)`` for included schools."""
    proxies = []
    for definition in scenario.selected_planned_schools(group):
        proxy = definition.get("demand_proxy")
        if not proxy:
            continue
        proxies.append(
            (
                int(definition["school_id"]),
                frozenset(int(school) for school in proxy["schools"]),
                frozenset(str(program) for program in proxy["programs"]),
            )
        )
    return tuple(proxies)


def _add_planned_demand(
    schools: list[int],
    programs: list[str],
    aligned: dict[str, list[Any]],
    proxies: tuple[tuple[int, frozenset[int], frozenset[str]], ...],
) -> tuple[list[int], list[str], dict[str, list[Any]], int]:
    """Rank each planned school right after the student's first proxy choice.

    The planned program is the proxy's pathway at the planned school. The
    added entry copies the proxy's lottery number and cohort string. It takes
    the listed rank right after the proxy's, and every later choice moves down
    one, because matching requires distinct whole-number ranks; the choices
    the student ranked above it keep their ranks.
    """
    added = 0
    for planned, proxy_schools, proxy_programs in proxies:
        if planned in schools:
            continue
        position = next(
            (
                index
                for index, (school, program) in enumerate(
                    zip(schools, programs, strict=True)
                )
                if school in proxy_schools and program in proxy_programs
            ),
            None,
        )
        if position is None:
            continue
        insert = position + 1
        schools = [*schools[:insert], planned, *schools[insert:]]
        programs = [*programs[:insert], programs[position], *programs[insert:]]
        updated = {}
        for column, values in aligned.items():
            if not values:
                updated[column] = values
                continue
            value = values[position]
            if column.endswith("listed_ranks"):
                rank = int(float(value))
                later = [
                    int(float(v)) + 1 if int(float(v)) > rank else int(float(v))
                    for v in values[insert:]
                ]
                updated[column] = [*values[:insert], rank + 1, *later]
                continue
            updated[column] = [*values[:insert], value, *values[insert:]]
        aligned = updated
        added += 1
    return schools, programs, aligned, added


def _planned_school_rows(
    scenario: DataScenario, group: str, frame: pd.DataFrame
) -> pd.DataFrame:
    """School-table rows for the planned schools a group's filters include."""
    rows = []
    existing = set(
        frame.get("school_id", pd.Series(dtype=object)).map(_safe_school_identity)
    )
    for definition in scenario.selected_planned_schools(group):
        school_id, name = definition["school_id"], definition["school_name"]
        if school_id in existing:
            raise ValueError(
                f"Planned school {name} ({school_id}) is already in the school "
                "table; remove it from base planned_schools."
            )
        rows.append(
            {
                "school_id": school_id,
                "school_name": name,
                "category": definition["category"],
                "lat": float(definition["lat"]),
                "lon": float(definition["lon"]),
            }
        )
    return pd.DataFrame(rows)


def _append_planned_programs(
    frame: pd.DataFrame, scenario: DataScenario, group: str
) -> pd.DataFrame:
    """Add the included planned schools' programs at the selected grades.

    Their seats are the registry's, which ``load_scenario`` has checked are all
    present; a selected capacity scenario applies to them afterwards like any
    other program.
    """
    grades = _selected_grades(scenario, group)
    rows = []
    for definition in scenario.selected_planned_schools(group):
        school_id = definition["school_id"]
        for grade in grades:
            for program_type, seats in definition["programs"].get(grade, {}).items():
                rows.append(
                    {
                        "program_id": f"{school_id}-{program_type}-{grade}",
                        "school_id": school_id,
                        "program_type": program_type,
                        "capacity": float(seats),
                    }
                )
    if not rows:
        return frame
    added = pd.DataFrame(rows)
    if (
        "program_id" in frame.columns
        and frame["program_id"].isin(added["program_id"]).any()
    ):
        raise ValueError(
            "Planned programs are already in the program table: "
            f"{sorted(set(frame['program_id']) & set(added['program_id']))}."
        )
    if "programno" in frame.columns:
        start = int(pd.to_numeric(frame["programno"], errors="coerce").max()) + 1
        added["programno"] = range(start, start + len(added))
    return pd.concat([frame, added], ignore_index=True)


__all__ = [
    "AA_CAPACITY",
    "ATTENDANCE_AREA_FILL_ROLE",
    "K8_SCHOOL_IDS",
    "MISSION_BAY_LEGACY_IDS",
    "MISSION_BAY_SCHOOL_ID",
    "MISSION_BAY_SCHOOL_IDS",
    "SCHOOL_CATEGORIES",
    "SPECIAL_PROGRAMS",
    "apply_school_category_scenario",
    "attach_attendance_area_capacity",
    "fill_attendance_areas",
    "load_program_records",
    "load_school_records",
    "load_student_records",
    "lowell_selective",
    "normalize_school_records",
    "normalize_student_records",
    "normalize_grade",
    "parse_ranked_programs",
    "parse_ranked_schools",
    "read_csv",
    "read_csv_source",
    "school_id_aliases",
]
