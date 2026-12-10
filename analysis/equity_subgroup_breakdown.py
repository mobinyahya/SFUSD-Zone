#!/usr/bin/env python
"""What non-tiebreaker, low-income students get under each policy, and where.

For every matched run under ``ROOTS`` (a folder holding ``matching/config.json``)
and every policy variant matched there, the saved lotteries are crossed with
four fixed student groups, so the same students are compared across policies:

``tiebreaker``
    ``ctip1`` (the student file's CTIP1 flag, ``ctip-options: 1``) or ``etb``
    (2024 Equity Tiebreaker blocks, ``ctip-options: new_ctip``). A student is
    *non-tiebreaker* when the flag is 0.
``low income``
    Diversity Category 0 of ``frl_dc`` (``freelunch_prob`` at or above its
    market median, ``dcet_base``'s reserve split) or of ``income_dc``
    (block median household income at or below its median, ``dcet_income_dc``).

Each policy also gets its own groups (``policy`` tiebreaker / ``policy`` DC),
which equal one of the fixed ones when the policy has a tiebreaker and
reserves. Rows average the policy's lotteries.

Writes ``subgroups.csv`` (one row per run, policy, group) and
``subgroup_schools.csv`` (mean students of each group per assigned school).

Usage::

    uv run python analysis/equity_subgroup_breakdown.py ROOT [ROOT ...] --output DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from assignment.student_assignment.definitions.constants import LANGUAGE_PATHWAYS
from assignment.student_assignment.lottery_files import DATA_SUFFIX, read_lotteries
from assignment.student_assignment.market_generator.policy_market import _reserves
from assignment.student_assignment.market_generator.school_choice_market import (
    load_market_data,
)
from loaders.config import DataScenario

REPO = Path(__file__).resolve().parents[1]
POLICY_DIR = REPO / "assignment" / "configs" / "policy_configs"
#: The reference splits are the dcet policies' own reserve settings.
FRL_DC = yaml.safe_load((POLICY_DIR / "dcet_base.yaml").read_text())
INCOME_DC = yaml.safe_load((POLICY_DIR / "dcet_income_dc.yaml").read_text())


def _dc0(config, frame, programs, schools) -> np.ndarray:
    # Classes do not depend on how citywide seats are split; older policies
    # leave those keys out.
    config = {
        "citywide-separate-reserves": False,
        "citywide-reserve-ratios": [0.5, 0.5],
        **config,
    }
    classes = _reserves(config, frame, programs.program_df, schools.citywide_schools)[0]
    return np.asarray(classes) == 0


class Market:
    """The student flags and lookups one data scenario's matches need."""

    def __init__(self, data: dict):
        scenario = DataScenario.load(data)
        programs, schools, students = load_market_data(scenario)
        frame = students.student_data
        self.students = students
        self.frame = frame
        self.programs = programs
        self.schools = schools
        self.grade = scenario.filter("assignment", "grade")
        self.citywide = {int(s) for s in schools.citywide_schools}
        self.flags = {
            "ctip1": frame["ctip1"].fillna(0).to_numpy(dtype=int) == 1,
            "etb": students.new_ctip[:, 0] == 1,
        }
        self.dc0 = {
            "frl_dc": _dc0(FRL_DC, frame, programs, schools),
            "income_dc": _dc0(INCOME_DC, frame, programs, schools),
        }
        aa = pd.to_numeric(frame["idschoolattendance"], errors="coerce")
        self.own_ge = np.where(
            aa.notna(), aa.fillna(0).astype(int).astype(str) + f"-GE-{self.grade}", ""
        )
        self.distances = students.distance_data.loc[frame.index]

    def policy_groups(self, policy: dict) -> dict[str, np.ndarray]:
        """The four fixed groups plus the policy's own (when it has both parts)."""
        groups = {}
        for tb, flag in self.flags.items():
            for dc, low in self.dc0.items():
                groups[f"non-{tb} & {dc} cat 0"] = ~flag & low
                groups[f"{tb} & {dc} cat 0"] = flag & low
        options = policy.get("ctip-options") or [0]
        option = options[0]
        own_flag = {1: self.flags["ctip1"], "new_ctip": self.flags["etb"]}.get(option)
        if int(policy.get("guard-rails", -1)) != -1 and own_flag is not None:
            own_low = _dc0(policy, self.frame, self.programs, self.schools)
            groups["policy: non-tiebreaker & DC cat 0"] = ~own_flag & own_low
            groups["policy: tiebreaker & DC cat 0"] = own_flag & own_low
        groups["all students"] = np.ones(len(self.frame), dtype=bool)
        return groups


def _outcomes(market: Market, lottery: pd.DataFrame):
    """Per-student outcome columns of one lottery, in market row order."""
    lottery = lottery.set_index("studentno").reindex(market.frame.index)
    code = lottery["programcodes"].fillna("").astype(str).to_numpy()
    programno = lottery["programno"].fillna(0).to_numpy()
    assigned = programno > 0
    designated = lottery["designation"].fillna(0).to_numpy() != 0
    rank = lottery["rank"].to_numpy(dtype=float)
    parts = pd.Series(code).str.split("-", expand=True)
    school = pd.to_numeric(parts[0], errors="coerce").to_numpy()
    ptype = parts[1].fillna("").to_numpy() if 1 in parts else np.full(len(code), "")
    distance = np.full(len(code), np.nan)
    columns = market.distances.columns.get_indexer(code)
    rows = np.flatnonzero(assigned & (columns >= 0))
    distance[rows] = market.distances.to_numpy()[rows, columns[rows]]
    chosen = assigned & ~designated
    return {
        "unassigned": ~assigned,
        "designated": assigned & designated,
        "top 1": chosen & (rank == 1),
        "top 3": chosen & (rank <= 3),
        "own attendance-area GE": assigned & (code == market.own_ge),
        "other attendance-area GE": assigned
        & (ptype == "GE")
        & (code != market.own_ge)
        & ~np.isin(school, list(market.citywide)),
        "citywide school": assigned & np.isin(school, list(market.citywide)),
        "language program": assigned & np.isin(ptype, sorted(LANGUAGE_PATHWAYS)),
        "_distance": distance,
        "_school": school,
    }


def _policy_rows(market, policy, lotteries, labels):
    groups = market.policy_groups(policy)
    totals: dict[tuple, dict] = {}
    school_counts: dict[tuple, float] = {}
    for number in lotteries.lotteries:
        outcome = _outcomes(market, lotteries.frame(number))
        for group, mask in groups.items():
            row = totals.setdefault(group, {"students": int(mask.sum())})
            n = max(int(mask.sum()), 1)
            for name, values in outcome.items():
                if name.startswith("_"):
                    continue
                row[name] = row.get(name, 0.0) + values[mask].sum() / n
            d = outcome["_distance"][mask]
            row["mean distance (assigned)"] = row.get(
                "mean distance (assigned)", 0.0
            ) + (np.nanmean(d) if np.isfinite(d).any() else np.nan)
            schools = outcome["_school"][mask]
            for school in schools[np.isfinite(schools)].astype(int):
                key = (group, school)
                school_counts[key] = school_counts.get(key, 0.0) + 1
    count = len(lotteries.lotteries)
    rows = []
    for group, row in totals.items():
        rows.append(
            {
                **labels,
                "group": group,
                "students": row.pop("students"),
                **{k: v / count for k, v in row.items()},
            }
        )
    schools = [
        {**labels, "group": g, "school_id": s, "mean students": c / count}
        for (g, s), c in school_counts.items()
    ]
    return rows, schools


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    markets: dict[str, Market] = {}
    rows, school_rows = [], []
    for root in args.roots:
        for config_path in sorted(root.rglob("matching/config.json")):
            config = json.loads(config_path.read_text())
            key = json.dumps(config["data"], sort_keys=True)
            if key not in markets:
                markets[key] = Market(config["data"])
            market = markets[key]
            run = config_path.parent.parent
            for data_path in sorted(config_path.parent.glob(f"*/*/*{DATA_SUFFIX}")):
                policy_name = data_path.parent.parent.name.split(":", 1)[-1]
                policy = {
                    **config,
                    **yaml.safe_load((POLICY_DIR / f"{policy_name}.yaml").read_text()),
                }
                labels = {
                    "run": str(run.relative_to(root)),
                    "root": str(root),
                    "policy": policy_name,
                }
                new_rows, new_schools = _policy_rows(
                    market, policy, read_lotteries(data_path), labels
                )
                rows += new_rows
                school_rows += new_schools
                print(f"{labels['run']} {policy_name}: {len(new_rows)} groups", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output / "subgroups.csv", index=False)
    pd.DataFrame(school_rows).to_csv(args.output / "subgroup_schools.csv", index=False)
    print(f"wrote {args.output}/subgroups.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
