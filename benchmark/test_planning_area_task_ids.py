"""The planning-area layer keys the task ids of runs on planning areas only."""

from __future__ import annotations

import pytest

from benchmark.config import optimization_config_hash
from optimization.config import OptimizationConfig

FILTERS = {"capacity_scenario": "ideal_baseline_nov_13_2026", "student_population": "applied_or_enrolled"}


def _data(layer: str | None):
    overrides = {"filters": {"optimization": FILTERS, "assignment": FILTERS}}
    if layer:
        overrides["sources"] = {
            "optimization.geography.planning_areas": f"planning_areas.{layer}",
            "optimization.geography.planning_area_adjacency": f"planning_areas.adjacency.{layer}",
            "assignment.geography.planning_areas": f"planning_areas.{layer}",
        }
    return {"scenario": "attendance-areas-2627", "overrides": overrides}


def _hash(level: str, layer: str | None) -> str:
    try:
        config = OptimizationConfig(levels=[level], data=_data(layer))
        return optimization_config_hash(config)
    except FileNotFoundError as error:  # pragma: no cover - needs the data root
        pytest.skip(f"real data not available: {error}")


@pytest.mark.real_data
def test_a_revised_planning_area_layer_is_a_new_task():
    assert _hash("PlanningArea_0", None) != _hash("PlanningArea_0", "2026_12_09")
    assert _hash("PlanningArea_0", "2026_12_09") != _hash("PlanningArea_0", "2026_12_09_ggp")


@pytest.mark.real_data
def test_census_level_runs_do_not_read_the_planning_areas():
    assert _hash("BlockGroup_0", None) == _hash("BlockGroup_0", "2026_12_09")
