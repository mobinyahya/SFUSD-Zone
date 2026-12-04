# CLAUDE.md

SFUSD-Zone optimizes school district zoning for San Francisco Unified School District using OR-Tools CP-SAT (primary) and Gurobi MIP. It creates geographically contiguous zones balancing demographic diversity, geographic access, school capacity, program access, and school quality.

## Commands

All commands use `uv`. Python 3.13+ required.

```bash
uv sync                          # Install dependencies
uv run python -m optimization.run optimization/config.example.yaml  # Single optimization run

# Benchmarking (from project root)
uv run python -m benchmark.run path/to/sweep.yaml
uv run python -m benchmark.run path/to/sweep.yaml --mode metrics
```

## Directory Structure

- `Config/` - centroids.yaml, Constants.py
- `loaders/` - shared source catalog, scenarios, normalized table readers, and content-addressed caches
- `optimization/` - config.py, problem.py, solution.py, solvers/, strategies/, data/
- `assignment/` - student-assignment simulation, policy configs, and assignment analysis
- `benchmark/` - config.py, runner.py, results.py, parallel.py
- `metrics/` - calculator.py, diversity.py, distance.py, programs.py, quality.py, choice.py, spatial.py

## Data Registry and Selectors

`loaders/configs/base.yaml` schema 2 is the single source catalog and central
`school_years` registry. Scenarios under `loaders/configs/scenarios/` provide
invariant sources and complete selector defaults; `data.overrides.filters`
selects a run, while explicit source overrides are reserved for exceptional
experimental inputs and take precedence over registry-derived sources.

Optimization selectors are canonical `years`, `grades`, `student_population`,
`rounds`, `special_programs`, `program_population`, `capacity_scenario`, and the
`include_k8`, `include_citywide_zoning`, `include_citywide_choice_opt`, and
`include_mission_bay` flags. The two citywide selectors are independent and
documented in `loaders/README.md`. Optimization alone also selects an optional
`enrollment_share` (default `null`): the share of each attendance area's
residents expected to enrol, which scales the students the capacity
(`overage`/`shortage`) rows count and nothing else. `include_citywide_zoning` governs the school
table, so it decides whether a citywide school occupies a graph node and joins
the capacity and school-count balance of the zone containing it.
`include_citywide_choice_opt` governs the welfare markets built by
`optimization/data/mid.py` and `optimization/data/saa.py`, and the MNL zoning
utility in `choice/mnl.py`; those markets draw their programs from the
*assignment* table, which carries no such selector, so they apply it
themselves. The default pairing is `zoning: false, choice_opt: true`: no zone
owns a citywide school, but every student may still choose one, which the
markets model with `school_node=None` and every oracle reads as reachable from
every zone. Both groups
also select an optional `frl_estimate`. Assignment
uses canonical `year`, a scalar `grade`, `student_population`, `rounds`,
`special_programs`, `capacity_profile`, `capacity_scenario`, and
`include_mission_bay`: one year and one grade per market. Unsupported registry
combinations fail rather than falling back.

**Enrolled is not assigned.** School **899** ("Central Enrollment",
`loaders.tables.NOT_ENROLLED_SCHOOL_ID`) means enrolled nowhere. It is never
a school. For 2024-25 on, `enrolled_<year>.csv` holds only seated students
whose fall enrolment record (demographics `SCHOOL_CODE`/`GRADE`) is at
kindergarten at a real school. A record at 899, a missing record, or a record
at another grade all mean not enrolled. Its
`enrolled_idschool`/`enrolled_programcode` come from that record,
while `final_school`, `r1_*`, and the student table's `enrolled_idschool`
stay the Main Round seat. The assignment group's enrolled population also
drops blank-or-899 rows at load, which is what removes 2023-24's 794
non-enrollees. Optimization keeps them. See `loaders/README.md`.

`capacity_scenario` defaults to `programs` for both groups. Assignment uses the
capacity values in its year/profile-selected program table; optimization uses
the current 2023-24 program table. Explicit scenarios such as `A` through `D`
overlay matching school/program/grade capacities from the shared scenario table.
The district's 2026-27 KG workbook scenarios (`ideal_baseline_aug_2026`,
`ideal_baseline_nov_13_2026`, `ideal_bessie_ge_10_23_26`,
`ideal_*_w2w_10_23_26`; named after their sheet and its date; converted by
`analysis/data_prep/convert_capacity_workbook.py`) also set each listed school's
`category`: a school with any attendance-area seats is `Attendance`, so it owns
a graph node under `program_population: All`; the rest are `Citywide`.
They also label each program's attendance-area seats, which loaded programs
carry as `attendance_area_capacity` and the `aa_capacity_match` objective scores.
**The seat label decides access, not the school.** Attendance-area seats are
tied to the zone owning the school; citywide seats are open to every zone, even
at an attendance-area school (its language and special programs). The MID and
SAA markets (`optimization/data/mid.py`) read access off the label. Assignment
names a school's attendance-area program as its GE program, so the loaders
require attendance-area seats to be exactly the GE seats of attendance-area
schools and reject anything else at load: a program mixing both seat types, a
non-GE program with attendance-area seats, or a GE program at an
attendance-area school with citywide seats.
The workbook's new Mandarin Immersion TK-8 (placeholder school `400`) is in no
data file; both groups' `include_mandarin_immersion` (default `false`) adds it
from base `planned_schools`. Its site (midpoint of Ortega 746 and Starr King
838) and its 27 ME / 39 MN seat split are placeholders until the district
names a site; its `demand_proxy` makes every student ranking an ME/MN program
at 746 or 838 also rank the same pathway at 400, right after that choice.

**Student populations.** Every year registers `applicant` (the Main Round
market) and `enrolled` (the part of it that enrolled). 2026-27 also registers
`enrolled_all` (everyone the Oct 2026 CBEDS roster enrols at KG at a real
school) and `applied_or_enrolled` (the market plus those enrollees), built by
`analysis/data_prep/convert_sfusd_transfer.py --enrollment-transfer`. From
that transfer, enrolment comes from CBEDS, not the demographics extract.

**School-level FRL dissimilarity.** `frl_dissimilarity` is a ReCom/MID
objective term: the two-group FRL index across schools after the match, in
percentage points. Matching reports the same quantity as
`Dissimilarity (FRL)`. `min_zone_residents` is a per-zone floor on
`all_prog_students`, and `hint_zoning: attendance_areas` starts from (or, with
`recom_iterations: 0`, scores) today's 2013 attendance areas. A step with a
`capacity_reference` can set `frl_reference_dev`: each zone's FRL residents
sent to attendance-area GE seats must stay within that relative band of the
FRL students the reference match put on its school's seats (schema v3 of the
reference; v2 stages still load, without the row).

**Mission Bay ES is school 1731** (`loaders.tables.MISSION_BAY_SCHOOL_ID`). The
2023-24 tables and the 2023-24 choice estimate carry the old placeholders 999
and 909; with `include_mission_bay: true` every loader reads them as 1731, and
with `false` all three are dropped.

`frl_estimate` defaults to `null`, which retains the student table's FRL fields.
Named estimates come from the central `student_frl_estimates` registry. The
`updated_2526` estimate derives exact block rates from FRL/student counts and
requires `geography_vintage: "2020"`; missing and zero-student blocks fall back
to the student table.

Both groups select `geography_vintage` (`2010` or `2020`). Same-vintage Census
columns are retained; other location-bearing sources are spatially mapped from
lat/lon. Points outside the district geometry retain blank Census geography.
`outside_district_students` defaults to `ignore`, which filters these students;
`include` retains them for non-graph workflows, but optimization graph
construction rejects included students without its selected geography. Programs
inherit geography from their school.

## Graph Object Structure

The optimization uses NetworkX undirected graphs. Nodes are geographic areas and edges are adjacency. `optimization/data/graph_builder.py` creates these predefined hierarchies:
- **Block_0** - Direct Census Block units
- **Block_1** - Up to 3,000 nodes, built from Block_0
- **Block_2** - Up to 1,200 nodes, built from Block_1
- **Block_3** - Up to 579 nodes, built from Block_2
- **Block_4** - Up to 250 nodes, built from Block_3
- **BlockGroup_0** - Direct Census BlockGroup units
- **BlockGroup_1** - Up to 250 nodes, built from BlockGroup_0
- **BlockGroup_2** - Up to 125 nodes, built from BlockGroup_1
- **Tract_0** - Direct Census Tract units
- **PlanningArea_0** - The district's 276 planning areas (2026-11-17), each
  inside one 2013 attendance area, with no coarser depths. Students and
  schools are placed in them by their own lat/lon, not through Census Blocks,
  so the unit works under either `geography_vintage`; ids are
  `School_Cod * 100 + k`. Spatial metrics stay on this graph (no Block_0
  projection), so its cut edges are not comparable to Block runs'. Matching
  uses `zone-building-blocks: planning_area`. See `loaders/README.md`.
- **Block_PA** - The same planning areas (same ids), each approximated by
  whole Census blocks and replayed onto Block_0 (no KaHIP): 347 nodes on
  2020 blocks, 58 school singletons plus 289 contiguous pieces of the 276 PAs.
  Zonings stay block zonings. A *named* level (`optimization/levels.py`
  `NAMED_LEVELS`; depth is the token `PA`, its parent is Block_0). The
  crosswalk is the vintage's `geographies.<vintage>.planning_area_blocks`
  source (role `optimization.planning_area_blocks`), built from the unit's
  `planning_areas.gpkg`; rules in `optimization/data/planning_areas.py` and
  `analysis/data_prep/build_planning_area_crosswalk.py`. Its graph cache
  namespace adds the crosswalk to the usual key, so no other level's key moved.

### Node Attributes

```python
{
    'area_id': int,              # Census GEOID (or planning-area id) for the selected unit
    'ge_students': float,        # General education students (count)
    'ge_capacity': float,        # GE school seats
    'all_prog_students': float,  # All program students
    'all_prog_capacity': float,  # All program capacity
    'ge_enrolling_students': float,        # ge_students scaled by enrollment_share (capacity rows only)
    'all_prog_enrolling_students': float,  # all_prog_students scaled likewise
    'num_schools': int,
    'school_ids': list,
    'FRL': float,                # Free/Reduced Lunch students (count, not proportion)
    'lat': float,
    'lon': float,
    # Ethnicity counts (see AREA_ETHNICITIES in Constants.py):
    'Ethnicity_Black_or_African_American': float,
    'Ethnicity_Hispanic/Latinx': float,
    'Ethnicity_White': float,
    'Ethnicity_Asian': float,
    'Ethnicity_Pacific_Islander': float,
    'block_ids': list,           # Only on aggregated graphs: original base-unit GEOIDs
}
```

### Graph-Level Attributes (G.graph)

```python
{
    'distance_dict': dict,  # {node_idx: {node_idx: distance}} - indexed by node index, NOT area_id
    'school_data': dict,    # {school_id: school_info_dict}
    'F': float,             # District-wide FRL proportion (0-1)
    'R': dict,              # District-wide ethnicity proportions {ethnicity: proportion}
    'partition': dict,      # Aggregated graphs only: {parent_node: aggregated_node}
}
```

### Edges

Unweighted undirected edges from the unit's adjacency rows, minus corner contacts: two areas sharing under 1 m of boundary (`edge_weights.CORNER_CONTACT_MAX_M`; blocks diagonally across an intersection) are not adjacent, unless that edge alone joins two pieces of the graph (an island's bridge). Manual Block edges are added afterwards. Used to enforce zone contiguity.

### Hierarchical Aggregation

`optimization/data/graph_builder.py` builds multi-level graphs:
1. `build_base_graph()` creates depth 0 directly from the selected census units.
2. Each coarser level uses its immediate parent (`depth - 1`) rather than repartitioning level 0.
3. School nodes are removed and retained as singleton vertices, and so is any node heavier than the initial bound (`(1 + 0.8)` times the average part, rechecked as the average falls), since one indivisible node would otherwise loosen the bound for the whole level. KaHIP strong mode partitions the remaining nodes on a weight mixing each node's share of the students selected by `program_population` with its share of land area, by `partition_area_weight` (default 0.5; 0 balances students only, 1 land only); imbalance starts at 0.8 and doubles until validation passes.
4. `aggregate()` sums node attributes, flattens base area IDs, recomputes distances, and derives every child edge from crossing parent edges. This also reconnects school nodes to every aggregate containing one of their former neighbors.
5. Requested node counts include school singletons and are upper targets because KaHIP can return fewer nonempty partitions.

Graphs are cached by exact source contents, data filters, and partition-policy
parameters under `/soalnas/share/data/school_choice/Data/caches/graphs/v<N>/<sha256>/`,
where `<N>` is `graph_builder.GRAPH_CACHE_SCHEMA_VERSION` (19 at time of writing).

## Benchmarking

### CLI Commands

Benchmarking is configured from one simulation sweep YAML file. The same entrypoint can run the full sweep or recalculate metrics from saved stage results. Aggregation always runs after either mode.

- `mode: run` - Generate tasks from YAML and run the full optimization sweep.
- `mode: metrics` - Reconstruct saved `ZoneSolution` stages, rewrite `result.json` with updated metrics, and aggregate outputs.

See `benchmark/sweep.example.yaml` for the YAML shape.

### Output Structure

Each run produces a folder at `{centroids_type}/seed{seed}/frl{frl}_racial{racial}/...`:
```
benchmark_manifest.json  # Task id, config hash, stage records, status, timing
result.json              # Status, metrics, zone_data, config, run metadata
zonings.json.xz          # Every stage: node + area assignment, status, full metadata, config
solver_progress.json.xz  # Only with save_solver_progress: every stage's incumbents
zoning_config.yaml       # The generating config, runnable by optimization.run as is
stages/<stage>/          # Only assignment targets (assignment_zones.csv), when matching
matching/                # Slurm sweeps with matching: this run's raw assignments,
                         # aggregate_metrics/metrics_*.csv, heatmaps/, matching_complete.json
```

On Slurm (`benchmark.slurm`), a matching-enabled sweep is matched inside its
optimization allocations. Each task runs optimize and evaluate in one process,
with evaluate reusing the in-memory dataset and stages, then match in a fresh
process on the task's CPU, into its own `matching/` folder. The locked
end-of-allocation aggregation rebuilds the sweep's
`<assignment_dir>/aggregate_metrics/metrics_*.csv` by streaming the runs'
reports. A plan is at most 12 jobs (40 CPUs, `--mem-per-cpu=4G`), with no
downstream assignment graph. With `skip_existing`, a run optimized but
unmatched is planned for its matching alone. The allocations claim tasks from
one shared queue (plan schema 7) via `O_EXCL` claim files in
`<output_dir>/.slurm/claims/`. A task is claimed only when a slot is free to
start it. Tasks are claimed longest first, with tasks sharing a policy market
kept together. A claim whose process has not started within 10 min is
released for other allocations (a node-local start token stops the late
process from running it too). Stale claims are recovered by heartbeat and by
`squeue`, which each recovery check re-reads at most once a minute. An idle
allocation waits up to 30 min before exiting while any claim is unstarted or
belongs to a job squeue no longer lists. Each allocation peeks at its first
tasks, without claiming them, and warms their datasets once
(`benchmark/warmup.py`). Phase processes fork from a `forkserver` that
preloads the environment once per allocation. Each phase records its timings
and peak RSS in the run's `phase_timings.json`. See `benchmark/README.md`. The local `benchmark.run` path still matches
the whole sweep at once into `<assignment_dir>/`.

`optimization/run_archive.py` owns the archive: area ids are stored once per
unit and each stage only its zones, and LZMA's window folds the metadata stages
repeat (a pipeline's `capacity_reference`), so a three-stage pipeline run that
took 2.8 MB in 18 JSON files takes ~30 KB. The manifest and `result.json` carry
`summary_metadata` (containers over 2 KB dropped, named in
`archived_metadata_keys`), since both are read for every run on resume and
aggregation; full metadata is in the archive. Readers go through
`run_archive.load_run_zonings`, which also reads runs saved in the old
one-folder-per-stage layout; `uv run python -m benchmark.compact <root>`
rewrites those (`--delete-legacy` removes the old files once verified; the root
`zone_dict_area_<level>.json` stays unless `--drop-root-zoning`, because sweep
configs name it as `hint_zoning`). `hint_zoning` accepts a `zonings.json.xz`
(read at its final stage) as well as an `{area_id: zone}` JSON.

Aggregation produces `summary.csv` with one row per run and `stages.csv` with one row per saved stage.

### Key Classes

- `SimulationSweep` (benchmark/config.py) - YAML-backed sweep definition
- `BenchmarkTask` (benchmark/config.py) - Concrete optimization task
- `run_sweep` (benchmark/parallel.py) - Capacity-aware process executor with worker recycling
- `MetricsCalculator` (metrics/calculator.py) - Optimization-native metrics over `ZoneSolution` stages

## Config Reference (`optimization/config.example.yaml`)

| Parameter | Example | Description |
|---|---|---|
| `centroids_type` | `'5-zone-AF'` | Zone count and centroid configuration; `all` makes every school the zoning problem holds a centroid (the attendance-area schools, plus citywide ones under `include_citywide_zoning`), in ascending id order |
| `frl_dev` | `0.3` | Max FRL deviation from district average |
| `racial_dev` | `0.3` | Max racial/ethnic deviation |
| `solver` | `'cp_int'` | Solver: cp_int, cp_bool, or mip |
| `levels` | `['BlockGroup_1','BlockGroup_0']` | Hierarchical solve order |
| `solve_time_limits` | `[30, 30]` | Seconds per pipeline step (`recursive` level; `single` uses the last); iterative strategies use the last entry as one total run budget |
| `budget_accounting` | `wall_clock` | What that budget pays for: `wall_clock` (everything) or `solver_time` (iterative solves only; for `recom`, the walk, not its hint or objective/market setup) |
| `overage` / `shortage` | `0.8` / `0.2` | Capacity tolerance (proportion) |
| `capacity_scenario` | `programs` | Program-table capacities, or an explicit scenario overlay |
| `hints` | `voronoi` | Warm-start method: `feasible`, `voronoi`, or `none` |
| `hint_zoning` | `attendance_areas` | Start from a saved zoning (`zonings.json.xz` or `{area_id: zone}` JSON), or from today's 2013 attendance areas |
| `min_zone_residents` | `20` | Per-zone floor on resident students (`all_prog_students`); negative disables |
| `frl_reference_dev` | `0.10` | Steps with a `capacity_reference` only: relative band on each zone's frozen school FRL count; negative disables |
| `objective_weights` | `{capacity_match: 1, frl_dissimilarity: 10}` | `weighted_sum` terms (ReCom); `frl_dissimilarity` is in percentage points |
| `seed` | `42` | Solver seed |
| `boundary_domain_hops` | `4` | CP-SAT/MIP refinement steps with fixed nodes: a free block may take only its own source zone and those of blocks within this many hops, then pairs the closer-neighbour contiguity rows cannot satisfy are pruned exactly (`optimization/data/boundary_domain.py`); blocks within 2 hops of a source block breaking the closer rule stay unrestricted, and a still-infeasible step re-solves unrestricted; `null` = unrestricted (and drops out of task ids) |
| `contract_fixed` | `true` | CP-SAT and MIP refinement steps with fixed nodes solve on a problem with each connected fixed group contracted to one node (`optimization/data/contraction.py`); exact, so `true` keeps task ids |

**Pipeline refinement.** A step's `inputs` project an earlier step onto its
level. `{mode: assign, select: interior, radius: r}` fixes every block
outside the boundary band, which is the endpoints of every cut edge plus `r`
hops. `{mode: hint, select: boundary, radius: r}` warm-starts the band
itself. Blocks within `keep_centroid_radius` hops of their school (default:
the interior radius) stay fixed even inside the band. A fixed block with no
same-zone neighbor closer to its school is released along one shortest path
toward it (`release_paths: shortest`). Free blocks are then limited to the
zones within `boundary_domain_hops` (keeping their own source zone and every
zone that release opened) and pruned to the zones a closer neighbour can
support, before the hint and the contraction. `capacity_reference: <step>` replaces the
capacity rows' counts with that step's MID match: each zone's AA GE residents
against the seats its school used there, within `overage`/`shortage`. With
`frl_reference_dev`, the same holds for FRL residents.

Cache paths carry the artifact's schema version, which lives in code and moves
without this file: `graph_builder.GRAPH_CACHE_SCHEMA_VERSION` (19),
`initial_solutions.FEASIBLE_HINT_CACHE_SCHEMA_VERSION` (4). Read the constant
rather than the number quoted here.

Graph cache path: `.../caches/graphs/v19/<sha256>/`.

Feasible-hint cache path: `.../caches/feasible_hint/v4/<sha256>/`, keyed by the
*feasible set* and nothing else: `feasibility_fingerprint(problem)` plus
`_hint_model_identity` (the hint solver, `CP_SAT_SCALE`,
`COEFFICIENT_ROUNDING`, and `centroid_neighbor_radius`). Search settings are
excluded by construction — `workers`, `seed`, `feasible_hint_time_limit` and
the CP-SAT tuning knobs (`linearization_level`, `cp_model_probing_level`,
`symmetry_level`, `cp_sat_search_strategy`) all change how hard a run looks,
never which assignments satisfy the model. So a hint solved once with many
workers and a long limit is served to every later run whatever its own budget,
which is what makes warming hints up front worth doing. Every hint is
revalidated with `check_zoning` on write and on read, so a stale or
solver-specific one is rejected rather than reused.

`boundary_prop` is part of that fingerprint, and `Dataset.problem_for` does
*not* set it — it returns `-1.0` (constraint off). Every strategy builds its
problems through `Strategy.problem_for`, which applies its own
`options["boundary_prop"]` and, for the welfare strategies
(`capacity_balance = False`), switches off `overage`/`shortage`. Anything that
builds a problem outside a strategy and expects to share the strategy's hints
has to go through the same hook (`analysis/warm_feasible_hints.py` does), or it
keys a different feasible set.

Zoned-transport bound cache path: `.../caches/zoned_transport_bound/v3/<sha256>/`
(`zoned_transport.ZONED_TRANSPORT_CACHE_SCHEMA_VERSION`), keyed by the zoning feasible set, the market, the contiguity description (`neighbors` or `flow`), and `centroid_neighbor_radius`. `zoned_transport_workers` is deliberately excluded: threads change how long the LP takes, not its value.
