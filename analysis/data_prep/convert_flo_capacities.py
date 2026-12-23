#!/usr/bin/env python
"""Convert FLO's functional-capacity workbook into a capacity overlay.

``2028-29 Functional Capacities for FLO.xlsx`` is laid out differently from the
scenario workbooks ``convert_capacity_workbook.py`` reads: one row per school,
grade and district program code, one capacity column, and no seat types. This
writes the same three overlay columns
(``Scenario_<name>_{Capacity,AttendanceAreaCapacity,Category}``) that
``loaders.tables.apply_capacity_scenario`` reads.

* **Seats** come from the workbook's first tab (``--seats-tab``), column
  ``Revised capacity``. The other row-level tabs are older or working copies.
* **Attendance-area schools** come from the ``FLO - K Capacity ...`` tab: every
  school listed there except those noted "No Attendance area". Their GE seats
  are attendance-area seats and every other seat is citywide. That tab's seats
  must equal the first tab's GE seats, or the conversion stops.
* **Programs** are already split into lottery pools (SE/SN, JE/JN, ...), so
  each keeps the workbook's own split. A pool the workbook leaves out at a
  school where it lists another pool of the same program gets 0 seats, since
  the loaders leave unlisted programs at their program-table capacity.
* **Special education (SDC) and Newcomer** rows are dropped, as in the other
  converter; the seats dropped are printed. An unknown code stops it.

Usage
-----

.. code-block:: bash

    CAP=/soalnas/share/data/school_choice/Data/capacity_management
    uv run python analysis/data_prep/convert_flo_capacities.py \\
        "$CAP/raw/2028-29 Functional Capacities for FLO.xlsx" \\
        "$CAP/sfusd_capacities_flo_2829.csv" \\
        --name flo_functional_2829_dec_10_2026
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from analysis.data_prep.convert_capacity_workbook import (  # noqa: E402
    PROGRAM_CODES,
    SCHOOL_CODE_CORRECTIONS,
)

#: Lottery program code -> every pool of the program it belongs to.
POOLS = {code: codes for codes in PROGRAM_CODES.values() for code in codes}
#: Special-education and Newcomer codes, outside the overlay.
IGNORED_CODES = ("AF", "AO", "ED", "MM", "MS", "SA", "TC", "NS")
#: Prefix of the tab listing the schools with an attendance area.
ZONES_TAB_PREFIX = "FLO - K Capacity"
NO_ZONE_NOTE = "no attendance area"


def _seats(book: dict[str, pd.DataFrame], tab: str, grade: str) -> pd.DataFrame:
    rows = book[tab]
    rows = rows.loc[rows["Grade"].astype(str).str.strip().eq(grade)]
    rows = pd.DataFrame(
        {
            "SchNum": pd.to_numeric(rows["Code"], errors="raise"),
            "PathwayCode": rows["Prg"].astype(str).str.strip(),
            "Grade": grade,
            "SheetSchoolCode": rows["Code"],
            "SchoolName": rows["School"].astype(str).str.strip(),
            "PathwayName": rows["Pathway"],
            "capacity": pd.to_numeric(rows["Revised capacity"], errors="raise"),
        }
    )
    if rows.empty:
        raise ValueError(f"{tab!r} has no rows for grade {grade!r}.")
    unknown = sorted(set(rows["PathwayCode"]) - set(POOLS) - set(IGNORED_CODES))
    if unknown:
        raise ValueError(f"{tab!r}: unmapped program codes {unknown}.")
    if rows[["SchNum", "capacity"]].isna().any().any() or rows["capacity"].lt(0).any():
        raise ValueError(f"{tab!r}: codes and seats must be present, seats >= 0.")
    if (
        not rows["capacity"].mod(1).eq(0).all()
        or not rows["SchNum"].mod(1).eq(0).all()
    ):
        raise ValueError(f"{tab!r}: codes and seats must be whole numbers.")
    rows["SchNum"] = rows["SchNum"].astype(int).replace(SCHOOL_CODE_CORRECTIONS)
    rows["capacity"] = rows["capacity"].astype(int)
    repeated = rows.duplicated(["SchNum", "PathwayCode"], keep=False)
    if repeated.any():
        raise ValueError(
            f"{tab!r} repeats {rows.loc[repeated, 'SchoolName'].unique().tolist()}."
        )
    ignored = rows["PathwayCode"].isin(IGNORED_CODES)
    if ignored.any():
        print(
            f"dropped {rows.loc[ignored, 'capacity'].sum()} special-education and "
            "Newcomer seats",
            file=sys.stderr,
        )
    return rows.loc[~ignored]


def _zone_seats(book: dict[str, pd.DataFrame]) -> pd.Series:
    """GE seats of each school that draws an attendance area, by school name."""
    tabs = [title for title in book if title.startswith(ZONES_TAB_PREFIX)]
    if len(tabs) != 1:
        raise ValueError(f"Expected one {ZONES_TAB_PREFIX!r} tab, found {tabs}.")
    rows = book[tabs[0]]
    rows = rows.loc[rows["School"].notna()]
    excluded = rows["Notes"].astype(str).str.strip().str.lower().eq(NO_ZONE_NOTE)
    rows = rows.loc[~excluded]
    # The key is the school name with the program code appended ("Alamo ESGE").
    names = rows["School"].astype(str).str.strip()
    if not names.str.endswith("GE").all():
        raise ValueError(f"{tabs[0]!r} lists programs other than GE.")
    seats = pd.Series(
        pd.to_numeric(rows["Sum Capacity"], errors="raise").to_numpy(),
        index=names.str.removesuffix("GE"),
    )
    if seats.index.has_duplicates:
        raise ValueError(f"{tabs[0]!r} repeats a school.")
    return seats


def convert(
    path: Path, name: str, *, grade: str = "K", seats_tab: str | None = None
) -> pd.DataFrame:
    """Return the overlay table of one workbook, under scenario ``name``."""
    book = pd.read_excel(path, sheet_name=None, dtype=object)
    rows = _seats(book, seats_tab or next(iter(book)), grade)
    zones = _zone_seats(book)

    ge = rows.loc[rows["PathwayCode"].eq("GE")].set_index("SchoolName")["capacity"]
    different = {
        school: (int(seats), None if school not in ge else int(ge[school]))
        for school, seats in zones.items()
        if school not in ge or ge[school] != seats
    }
    if different:
        raise ValueError(
            f"GE seats differ between the zones tab and the seats tab: {different}."
        )

    listed = set(zip(rows["SchNum"], rows["PathwayCode"]))
    missing = [
        {**row, "PathwayCode": pool, "PathwayName": None, "capacity": 0}
        for row in rows.to_dict("records")
        for pool in POOLS[row["PathwayCode"]]
        if (row["SchNum"], pool) not in listed
    ]
    rows = pd.concat([rows, pd.DataFrame(missing, columns=rows.columns)])
    rows = rows.drop_duplicates(["SchNum", "PathwayCode"])

    in_zone = rows["SchoolName"].isin(zones.index)
    prefix = f"Scenario_{name}"
    rows[f"{prefix}_Capacity"] = rows["capacity"]
    rows[f"{prefix}_AttendanceAreaCapacity"] = rows["capacity"].where(
        in_zone & rows["PathwayCode"].eq("GE"), 0
    )
    rows[f"{prefix}_Category"] = in_zone.map({True: "Attendance", False: "Citywide"})
    return (
        rows.drop(columns="capacity")
        .sort_values(["SchNum", "PathwayCode"], kind="stable")
        .reset_index(drop=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("workbook", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--name", required=True, help="capacity scenario name")
    parser.add_argument("--grade", default="K", help="as the workbook writes it")
    parser.add_argument("--seats-tab", help="default: the workbook's first tab")
    args = parser.parse_args()
    frame = convert(
        args.workbook, args.name, grade=args.grade, seats_tab=args.seats_tab
    )
    frame.to_csv(args.output, index=False)
    prefix = f"Scenario_{args.name}"
    schools = frame.drop_duplicates("SchNum")[f"{prefix}_Category"].value_counts()
    print(
        f"Wrote {len(frame)} rows: {frame[f'{prefix}_Capacity'].sum()} seats, "
        f"{frame[f'{prefix}_AttendanceAreaCapacity'].sum()} attendance-area; "
        f"{schools.to_dict()} schools"
    )


if __name__ == "__main__":
    main()
