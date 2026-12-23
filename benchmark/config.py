"""Simulation sweep configuration for optimization-native benchmarks."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
from dataclasses import asdict, dataclass, field, fields
from itertools import product
from pathlib import Path
from typing import Any, Iterator, Mapping

import yaml

from loaders import DataScenario, anchor_data_config
from optimization.config import OptimizationConfig
from optimization.data.conversion import ATTENDANCE_AREA_HINT
from optimization.objectives import get_objective


SEQUENCE_OPTIMIZATION_FIELDS = {
    "levels",
    "solve_time_limits",
    "gap_limits",
    "steps",
}
SPECIAL_FLOATS = {"Infinity": math.inf, "-Infinity": -math.inf}
OPTIMIZATION_SOURCE_ROLES = (
    "optimization.students",
    "optimization.frl_estimate",
    "optimization.schools",
    "optimization.programs",
    "optimization.census",
    "optimization.crosswalk",
    "optimization.adjacency",
    "optimization.centroids",
    "optimization.manual_edges",
)
PLANNING_AREA_SOURCE_ROLES = (
    "optimization.geography.planning_areas",
    "optimization.geography.planning_area_adjacency",
    "optimization.planning_area_blocks",
    "assignment.geography.planning_areas",
)
MNL_ASSIGNMENT_FILTERS = (
    "year",
    "grades",
    "student_population",
    "rounds",
    "special_programs",
    "capacity_profile",
    "capacity_scenario",
    "include_mission_bay",
    "geography_vintage",
    "frl_estimate",
    "outside_district_students",
)


@dataclass(frozen=True)
class ExecutionConfig:
    """How a simulation sweep should be executed."""

    output_dir: str = "./benchmark_output"
    capacity: int | None = None
    max_workers: int | None = None
    max_tasks_per_worker: int | None = 25
    skip_existing: bool = True
    rerun_failed: bool = True
    sequential: bool = False
    fail_fast: bool = False
    task_capacity: int | None = None
    output_template: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "ExecutionConfig":
        return _dataclass_from_dict(cls, data or {})


@dataclass(frozen=True)
class MetricsRunConfig:
    """Metric and aggregation settings for a simulation sweep."""

    strict: bool = True
    compute_stage_metrics: bool = False
    summary_csv: str = "summary.csv"
    stages_csv: str = "stages.csv"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "MetricsRunConfig":
        return _dataclass_from_dict(cls, data or {})


@dataclass(frozen=True)
class VisualizationRunConfig:
    """Solution-map settings for every run in a simulation sweep."""

    enabled: bool = False
    stages: str = "final"
    artifact_dir: str | None = None

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any] | None, *, base_dir: Path | None = None
    ) -> "VisualizationRunConfig":
        raw = _known_keys(cls, data)
        stages = str(raw.get("stages", "final"))
        if stages not in {"final", "all"}:
            raise ValueError("visualization.stages must be 'final' or 'all'.")
        return cls(
            enabled=bool(raw.get("enabled", False)),
            stages=stages,
            artifact_dir=_anchored_path(raw.get("artifact_dir"), base_dir),
        )


@dataclass(frozen=True)
class MatchingRunConfig:
    """Assignment base config used with generated benchmark zones."""

    enabled: bool = False
    config: str | None = None
    compute_stage_assignments: bool = False
    #: Folder under ``execution.output_dir`` the assignments are written to, so
    #: one sweep's zonings can be matched under several assignment configs.
    assignment_dir: str = "assignments"
    #: ``own``: a run optimized for one ``matching_policy`` is matched under
    #: that policy alone. ``all``: every run is matched under every policy of
    #: the matching config, whatever it was optimized for.
    policies: str = "own"
    #: Assignment-filter overrides to match each run in, besides none: every
    #: entry is one more evaluation of the same zoning, in the run's data with
    #: these ``overrides.filters.assignment`` keys replaced (e.g. another
    #: ``student_population``). Empty: the run's own data only.
    evaluate_in: tuple[tuple[tuple[str, Any], ...], ...] = ()

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any] | None, *, base_dir: Path | None = None
    ) -> "MatchingRunConfig":
        raw = _known_keys(cls, data)
        config = _anchored_path(raw.get("config"), base_dir)
        if raw.get("enabled") and config is None:
            raise ValueError("matching.config is required when matching is enabled.")

        assignment_dir = str(raw.get("assignment_dir", "assignments"))
        if (
            not assignment_dir
            or Path(assignment_dir).is_absolute()
            or len(Path(assignment_dir).parts) != 1
            or assignment_dir in {".", ".."}
        ):
            raise ValueError(
                "matching.assignment_dir must be a single folder name under "
                f"execution.output_dir, not {assignment_dir!r}."
            )
        policies = str(raw.get("policies", "own"))
        if policies not in {"own", "all"}:
            raise ValueError("matching.policies must be 'own' or 'all'.")
        evaluate_in = raw.get("evaluate_in") or []
        if isinstance(evaluate_in, (list, tuple)):
            # A Slurm plan saves the frozen form: each entry as its item pairs.
            evaluate_in = [
                dict(entry) if entry and isinstance(entry, (list, tuple)) else entry
                for entry in evaluate_in
            ]
        if not isinstance(evaluate_in, list) or not all(
            isinstance(entry, Mapping) and entry for entry in evaluate_in
        ):
            raise ValueError(
                "matching.evaluate_in must be a list of non-empty maps of "
                "assignment filter overrides."
            )
        frozen = tuple(tuple(sorted(dict(entry).items())) for entry in evaluate_in)
        if len(set(frozen)) != len(frozen):
            raise ValueError("matching.evaluate_in repeats an entry.")
        return cls(
            enabled=bool(raw.get("enabled", False)),
            config=config,
            compute_stage_assignments=bool(raw.get("compute_stage_assignments", False)),
            assignment_dir=assignment_dir,
            policies=policies,
            evaluate_in=frozen,
        )


@dataclass(frozen=True)
class BenchmarkTask:
    """One concrete optimization run generated from a simulation sweep."""

    task_id: str
    config_hash: str
    config: dict[str, Any]
    output_dir: str
    capacity_slots: int

    def optimization_config(self) -> OptimizationConfig:
        return optimization_config_from_dict(self.config)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "BenchmarkTask":
        """Rebuild a task from its ``asdict`` snapshot, as a Slurm plan saves it."""
        return cls(
            task_id=str(value["task_id"]),
            config_hash=str(value["config_hash"]),
            config=dict(value["config"]),
            output_dir=str(value["output_dir"]),
            capacity_slots=int(value["capacity_slots"]),
        )

    @classmethod
    def from_manifest(
        cls, manifest: Mapping[str, Any], output_dir: str
    ) -> "BenchmarkTask":
        """Rebuild the task that wrote ``manifest`` into ``output_dir``."""
        config = {k: v for k, v in manifest["config"].items() if k != "unit"}
        return cls(
            task_id=str(manifest["task_id"]),
            config_hash=str(
                manifest.get("config_hash") or optimization_config_hash(config)
            ),
            config=config,
            output_dir=output_dir,
            capacity_slots=int(
                manifest.get("capacity_slots") or config.get("workers") or 1
            ),
        )


@dataclass(frozen=True)
class SimulationSweep:
    """Top-level YAML-backed benchmark description."""

    name: str = "simulation_sweep"
    mode: str = "run"
    optimization_defaults: dict[str, Any] = field(default_factory=dict)
    sweep: dict[str, Any] = field(default_factory=dict)
    tasks: list[dict[str, Any]] = field(default_factory=list)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    metrics: MetricsRunConfig = field(default_factory=MetricsRunConfig)
    visualization: VisualizationRunConfig = field(
        default_factory=VisualizationRunConfig
    )
    matching: MatchingRunConfig = field(default_factory=MatchingRunConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "SimulationSweep":
        config_path = Path(path).expanduser().resolve()
        with config_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, Mapping):
            raise ValueError("Simulation sweep YAML must be a mapping.")
        allowed_top_level = {
            "name",
            "mode",
            "optimization_defaults",
            "sweep",
            "tasks",
            "execution",
            "metrics",
            "visualization",
            "matching",
        }
        unknown_top_level = set(raw) - allowed_top_level
        if unknown_top_level:
            raise ValueError(f"Unknown sweep YAML keys: {sorted(unknown_top_level)}")

        name = str(raw.get("name") or config_path.stem)
        mode = str(raw.get("mode", "run"))
        if mode not in {"run", "metrics", "matching"}:
            raise ValueError("mode must be one of: run, metrics, matching")

        optimization_defaults = dict(raw.get("optimization_defaults") or {})
        sweep = dict(raw.get("sweep") or {})
        raw_tasks = list(raw.get("tasks") or [])
        _validate_optimization_keys(optimization_defaults, "optimization_defaults")
        _validate_optimization_keys(sweep, "sweep")
        _anchor_section_data(optimization_defaults, config_path.parent)
        _anchor_section_data(sweep, config_path.parent, sweep_values=True)

        tasks = []
        for idx, task in enumerate(raw_tasks):
            if not isinstance(task, Mapping):
                raise ValueError(f"tasks[{idx}] must be a mapping.")
            _validate_optimization_keys(task, f"tasks[{idx}]")
            task = dict(task)
            _anchor_section_data(task, config_path.parent, sweep_values=True)
            tasks.append(task)

        return cls(
            name=name,
            mode=mode,
            optimization_defaults=_restore_special_values(optimization_defaults),
            sweep=_restore_special_values(sweep),
            tasks=[_restore_special_values(dict(task)) for task in tasks],
            execution=ExecutionConfig.from_dict(raw.get("execution")),
            metrics=MetricsRunConfig.from_dict(raw.get("metrics")),
            visualization=VisualizationRunConfig.from_dict(
                raw.get("visualization"), base_dir=config_path.parent
            ),
            matching=MatchingRunConfig.from_dict(
                raw.get("matching"), base_dir=config_path.parent
            ),
        )

    def generate_tasks(self) -> list[BenchmarkTask]:
        overrides = list(_sweep_overrides(self.sweep)) or [{}]
        explicit_tasks: list[dict[str, Any]] = []
        for task in self.tasks or [{}]:
            expanded = list(_sweep_overrides(task))
            explicit_tasks.extend(expanded if expanded else [task])
        tasks: list[BenchmarkTask] = []
        scenarios: dict[str, DataScenario] = {}
        source_manifests: dict[str, dict[str, Any]] = {}
        for sweep_values, task_values in product(overrides, explicit_tasks):
            config_data = dict(self.optimization_defaults)
            config_data.update(sweep_values)
            config_data.update(task_values)
            data_key = stable_hash(
                config_data.get("data", {"scenario": "legacy", "overrides": {}})
            )
            config = optimization_config_from_dict(
                config_data, data_scenario=scenarios.get(data_key)
            )
            scenarios.setdefault(data_key, config.data_scenario)
            config_dict = optimization_config_to_dict(config)
            # Market dependencies may occur in any pipeline step. Runs with
            # the same source requirements share this expensive resolution,
            # even when their methods, seeds or time limits differ.
            reads_market = _reads_assignment_market(config)
            manifest_key = stable_hash(
                (
                    data_key,
                    config.capacity_scenario,
                    reads_market,
                    getattr(config, "matching_policy", None),
                )
            )
            source_manifest = source_manifests.get(manifest_key)
            if source_manifest is None:
                source_manifest = _benchmark_source_manifest(
                    config, reads_market=reads_market
                )
                source_manifests[manifest_key] = source_manifest
            config_hash = optimization_config_hash(
                config, source_manifest=source_manifest
            )
            output_dir = os.path.join(
                os.path.expanduser(self.execution.output_dir),
                format_output_path(
                    config_dict, config_hash, self.execution.output_template
                ),
            )
            tasks.append(
                BenchmarkTask(
                    task_id=config_hash[:12],
                    config_hash=config_hash,
                    config=config_dict,
                    output_dir=output_dir,
                    capacity_slots=capacity_slots(config_dict, self.execution),
                )
            )
        return tasks


def optimization_config_from_dict(
    data: Mapping[str, Any], *, data_scenario: DataScenario | None = None
) -> OptimizationConfig:
    """Construct a :class:`OptimizationConfig` from a saved config snapshot."""

    restored = _apply_renamed_keys(_restore_special_values(dict(data)))
    field_names = _optimization_field_names()
    unknown = set(restored) - field_names - {"unit"}
    if unknown:
        raise ValueError(f"Unknown optimization config keys: {sorted(unknown)}")
    kwargs = {k: v for k, v in restored.items() if k in field_names}
    return OptimizationConfig(**kwargs, _resolved_data_scenario=data_scenario)


def optimization_config_to_dict(
    config: OptimizationConfig | Mapping[str, Any],
) -> dict[str, Any]:
    if isinstance(config, OptimizationConfig):
        data = asdict(config)
    else:
        data = dict(config)
        data.pop("unit", None)
    return _restore_special_values(data)


def config_snapshot(config: OptimizationConfig | Mapping[str, Any]) -> dict[str, Any]:
    # Typed configs are already normalized. Reusing them avoids rereading the
    # source catalog and revalidating every step whenever an artifact is saved.
    cfg = (
        config
        if isinstance(config, OptimizationConfig)
        else optimization_config_from_dict(optimization_config_to_dict(config))
    )
    snapshot = optimization_config_to_dict(cfg)
    snapshot["unit"] = cfg.unit
    return snapshot


def stable_hash(value: Any) -> str:
    payload = json.dumps(json_ready(value), sort_keys=True, separators=(",", ":"))
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=16).hexdigest()


def optimization_config_hash(
    config: OptimizationConfig | Mapping[str, Any],
    *,
    source_manifest: Mapping[str, Any] | None = None,
) -> str:
    """Hash optimization semantics and resolved source contents deterministically."""
    resolved = (
        config
        if isinstance(config, OptimizationConfig)
        else optimization_config_from_dict(config)
    )
    semantic = copy.deepcopy(optimization_config_to_dict(resolved))
    semantic.pop("data", None)
    for step in semantic.get("steps", []):
        if step.get("capacity_reference") is None:
            step.pop("capacity_reference", None)
    # Empty pipeline fields add no semantics to a legacy run. Keep the task
    # identity it had before pipeline configuration was introduced.
    for name, default in {
        "method": None,
        "objective": "cut_edges",
        "steps": [],
        "constraints": {},
    }.items():
        if semantic.get(name) == default:
            semantic.pop(name, None)
    if semantic.get("weight_edges") is False:
        semantic.pop("weight_edges")
    # At its default, so task ids from before the setting existed still hold.
    if semantic.get("partition_area_weight") == 0.5:
        semantic.pop("partition_area_weight")
    # The weights only matter once school_distance is selected.
    if not _contains_value(semantic, "school_distance"):
        semantic.pop("school_distance_area_weight", None)
        semantic.pop("school_distance_student_weight", None)
    if not _contains_value(semantic, "feasible"):
        semantic.pop("feasible_hint_time_limit", None)
    # Release settings drop out at their defaults so existing task ids hold.
    # The defaults changed (from all/0) without new ids: a task saved before
    # the change was refined with the old release.
    if semantic.get("release_paths") == "shortest":
        semantic.pop("release_paths")
    if semantic.get("keep_centroid_radius") is None:
        semantic.pop("keep_centroid_radius", None)
    # Contraction is exact: on (the default) it changes no task id.
    if semantic.get("contract_fixed") is True:
        semantic.pop("contract_fixed")
    # Unrestricted boundary domains are what every run before the setting
    # solved; the default (4 hops) is a different model and a new task id.
    if semantic.get("boundary_domain_hops", 0) is None:
        semantic.pop("boundary_domain_hops")
    if semantic.get("objective_weights") is None:
        semantic.pop("objective_weights", None)
    # Off (plain connectivity) is what every ReCom run before it walked.
    if semantic.get("recom_closer_contiguity") is False:
        semantic.pop("recom_closer_contiguity")
    for step in semantic.get("steps", []):
        options = step.get("options") or {}
        if options.get("recom_closer_contiguity") is False:
            options.pop("recom_closer_contiguity")
    # The status-quo market, and the lottery settings only a matching_policy
    # market reads, keep the task ids of runs from before they existed.
    if semantic.get("matching_policy") is None:
        semantic.pop("matching_policy", None)
        semantic.pop("mid_lottery_seed", None)
        semantic.pop("mid_lotteries", None)
    if semantic.get("hint_zoning") is None:
        semantic.pop("hint_zoning", None)
    elif semantic["hint_zoning"] == ATTENDANCE_AREA_HINT:
        pass  # Built from the scenario's attendance-area map source.
    else:
        # Name the zoning by content, so a moved or re-mounted file keeps its
        # task id and a rewritten one does not.
        with open(semantic["hint_zoning"], "rb") as f:
            semantic["hint_zoning"] = hashlib.blake2b(
                f.read(), digest_size=16
            ).hexdigest()
    if source_manifest is None:
        source_manifest = _benchmark_source_manifest(resolved)
    return stable_hash(
        {
            "optimization": semantic,
            "source_manifest": source_manifest,
        }
    )


def _contains_value(value: Any, target: str) -> bool:
    """Include nested step settings when deciding which defaults matter."""
    if isinstance(value, Mapping):
        return any(_contains_value(item, target) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_value(item, target) for item in value)
    return value == target


def _reads_assignment_market(config: OptimizationConfig) -> bool:
    return (
        config.make_strategy().reads_assignment_market
        or get_objective(config.objective).reads_assignment_market
    )


def _uses_planning_areas(config: OptimizationConfig) -> bool:
    """Whether any level the run solves on is built from the planning areas."""
    from optimization.levels import LevelSpec

    levels = list(config.levels or [])
    levels += [
        getattr(step, "level", None) for step in (config.steps or [])
    ]
    levels = [level for level in levels if level]
    for level in levels:
        spec = LevelSpec.parse(level)
        if spec.unit == "PlanningArea" or spec.is_named:
            return True
    return False


def _benchmark_source_manifest(
    config: OptimizationConfig, *, reads_market: bool | None = None
) -> dict[str, Any]:
    scenario = config.data_scenario
    roles = [
        role for role in OPTIMIZATION_SOURCE_ROLES if _scenario_has_role(scenario, role)
    ]
    # A run on the planning areas (PlanningArea_0, or Block_PA's crosswalk) is
    # keyed by them, so a revised layer is a new task. Census-level runs never
    # read them and keep their ids.
    if _uses_planning_areas(config):
        roles.extend(
            role
            for role in PLANNING_AREA_SOURCE_ROLES
            if _scenario_has_role(scenario, role)
        )
    if config.capacity_scenario != "programs" and _scenario_has_role(
        scenario, "optimization.capacity"
    ):
        roles.append("optimization.capacity")
    # Each strategy declares whether it reads the assignment-side market; so
    # do the adaptive short bursts' choice objectives, under any strategy.
    matching_strategy = (
        _reads_assignment_market(config) if reads_market is None else reads_market
    )
    roles.extend(
        role
        for role in (
            "assignment.students",
            "assignment.frl_estimate",
            "assignment.geography.blocks",
            "assignment.geography.crosswalk",
            "choice.estimate",
        )
        if _scenario_has_role(scenario, role)
    )
    if scenario.filter("assignment", "capacity_scenario") != "programs" and (
        _scenario_has_role(scenario, "assignment.capacity")
    ):
        roles.append("assignment.capacity")
    if matching_strategy:
        from assignment.student_assignment.market_generator.school_choice_market import (
            vintage_geography_roles,
        )

        roles.extend(
            role
            for role in (
                "assignment.programs",
                "assignment.schools",
                "assignment.school_coordinates",
                "assignment.program_codes",
                "assignment.ctip",
            )
            if _scenario_has_role(scenario, role)
        )
        roles.extend(vintage_geography_roles(scenario))

    manifest = scenario.source_manifest(dict.fromkeys(roles))
    filters = manifest["filters"]
    manifest["filters"] = {
        "optimization": json_ready(filters["optimization"]),
        "assignment": {
            key: json_ready(filters["assignment"][key])
            for key in MNL_ASSIGNMENT_FILTERS
        },
    }
    if matching_strategy:
        from optimization.data.mid import policy_config_path

        root = Path(__file__).resolve().parents[1]
        # The market is base_config plus the run's own policy config (the
        # status quo without a matching_policy), so both files key the run.
        policy = getattr(config, "matching_policy", None)
        policy_files = (
            root / "assignment/configs/base_config.yaml",
            root / "assignment/configs/policy_configs/status_quo.yaml"
            if policy is None
            else policy_config_path(policy),
        )
        manifest["matching_policy"] = {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in policy_files
        }
    return manifest


def _scenario_has_role(scenario: Any, role: str) -> bool:
    try:
        scenario.resolved(role)
    except KeyError:
        return False
    return True


def json_ready(value: Any) -> Any:
    """Return a JSON-safe value while preserving infinity round-trips."""

    if isinstance(value, Mapping):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_ready(v) for v in value]
    if hasattr(value, "item"):
        return json_ready(value.item())
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
    return value


def capacity_slots(config: Mapping[str, Any], execution: ExecutionConfig) -> int:
    if execution.task_capacity is not None:
        return max(1, int(execution.task_capacity))
    return max(1, optimization_worker_count(config))


def optimization_worker_count(config: Mapping[str, Any]) -> int:
    """Peak threads used by sequential optimization steps."""
    default = int(config.get("workers", 1))
    # Steps execute sequentially: only the largest effective demand matters.
    return max(
        int((step.get("options") or {}).get("workers", default))
        for step in config.get("steps") or [{}]
    )


def format_output_path(
    config: Mapping[str, Any], config_hash: str, template: str | None = None
) -> str:
    levels_key = "-".join(str(v) for v in config.get("levels", []))
    times_key = "-".join(str(v) for v in config.get("solve_time_limits", []))
    format_values = {
        **config,
        "config_hash": config_hash[:12],
        "levels_key": levels_key,
        "solve_time_limits_key": times_key,
    }
    if template:
        return _safe_path(template.format(**format_values))

    parts = [
        _safe_path(str(config.get("centroids_type", "centroids"))),
        f"seed{_safe_path(str(config.get('seed', 'na')))}",
        (
            f"frl{_safe_path(str(config.get('frl_dev', 'na')))}_"
            f"racial{_safe_path(str(config.get('racial_dev', 'na')))}"
        ),
        (
            f"overage{_safe_path(str(config.get('overage', 'na')))}_"
            f"shortage{_safe_path(str(config.get('shortage', 'na')))}"
        ),
        _safe_path(
            f"{config.get('strategy', 'strategy')}_{config.get('solver', 'solver')}_"
            f"{levels_key}_tl_{times_key}_{config_hash[:8]}"
        ),
    ]
    return os.path.join(*parts)


def _sweep_overrides(sweep: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    if not sweep:
        return
    keys = list(sweep)
    value_lists = [_normalize_sweep_values(key, sweep[key]) for key in keys]
    for combo in product(*value_lists):
        yield dict(zip(keys, combo))


def _normalize_sweep_values(key: str, value: Any) -> list[Any]:
    if key in SEQUENCE_OPTIMIZATION_FIELDS:
        if not isinstance(value, list):
            return [value]
        if not value or all(not isinstance(v, list) for v in value):
            return [value]
        return value
    if isinstance(value, list):
        return value
    return [value]


def _dataclass_from_dict(cls, data: Mapping[str, Any]):
    return cls(**_known_keys(cls, data))


def _known_keys(cls, data: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return ``data`` as a dict, rejecting keys that are not ``cls`` fields."""
    raw = dict(data or {})
    unknown = set(raw) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    return raw


def _anchored_path(value: Any, base_dir: Path | None) -> str | None:
    """Resolve a config path, relative ones against the sweep YAML's folder."""
    if value is None:
        return None
    path = Path(str(value)).expanduser()
    if base_dir is not None and not path.is_absolute():
        path = base_dir / path
    return str(path.resolve())


# Config keys that were renamed. Accepted on read and mapped to the current
# name, because saved `result.json` snapshots are reloaded by `mode: metrics`
# and by the analysis scripts long after a rename.
_RENAMED_OPTIMIZATION_KEYS = {"saa_disaggregate_cuts": "saa_multicut"}


def _apply_renamed_keys(data: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``data`` with legacy key names mapped to their current ones."""
    if not any(key in data for key in _RENAMED_OPTIMIZATION_KEYS):
        return dict(data)
    migrated = dict(data)
    for legacy, current in _RENAMED_OPTIMIZATION_KEYS.items():
        if legacy not in migrated:
            continue
        value = migrated.pop(legacy)
        # An explicit current-name entry wins; the legacy one only fills a gap.
        migrated.setdefault(current, value)
    return migrated


def _validate_optimization_keys(data: Mapping[str, Any], section: str) -> None:
    unknown = set(_apply_renamed_keys(data)) - _optimization_field_names()
    if unknown:
        raise ValueError(f"Unknown keys in {section}: {sorted(unknown)}")


def _anchor_section_data(
    section: dict[str, Any],
    base_dir: Path,
    *,
    sweep_values: bool = False,
) -> None:
    if "data" not in section:
        return
    value = section["data"]
    if sweep_values and isinstance(value, list):
        section["data"] = [anchor_data_config(item, base_dir) for item in value]
        return
    section["data"] = anchor_data_config(value, base_dir)


def _optimization_field_names() -> set[str]:
    return {f.name for f in fields(OptimizationConfig)}


def _restore_special_values(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _restore_special_values(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_restore_special_values(v) for v in value]
    if isinstance(value, str) and value in SPECIAL_FLOATS:
        return SPECIAL_FLOATS[value]
    return value


def _safe_path(value: str) -> str:
    parts = []
    for part in value.split(os.sep):
        clean = re.sub(r"[^A-Za-z0-9_.=-]+", "-", part).strip("-.")
        parts.append(clean or "value")
    return os.sep.join(parts)
