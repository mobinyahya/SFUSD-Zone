# Zoning optimization

## Composable runs

The primary API is a sequence of named solves. Each step independently chooses
a graph level, method, and objective. The run owns its data scenario and default
constraints; steps override constraints and search options locally. A shared
`Dataset` loads graphs, centroid definitions, geometry, and saved hint files
once and reuses them throughout the sequence.

```yaml
method: cp_bool
objective: cut_edges
constraints: {frl_dev: 0.3, racial_dev: 0.3, max_distance: 5}
steps:
  - name: coarse
    level: Block_2
    time_limit: 30
  - name: refine
    level: Block_0
    method: cp_int
    time_limit: 60
    inputs:
      - {source: coarse, mode: hint}
      - {source: coarse, mode: assign, select: interior, radius: 2}
```

`hint` supplies a warm start. `assign` fixes selected units to their projected
zones. Inputs project through base-area IDs, so the sequence can move between
non-nested levels or revisit a previously used level. All levels in a run use
one Census unit and the same data selectors and graph weighting.

An input's `select` is `all` (default), `interior`, or `boundary`. A boundary
band contains both endpoints of every cut edge and all units within `radius`
additional adjacency hops. `interior` fixes units outside that band, leaving
the band free to change zones. Optional `nodes: [1, 4, 10]` intersects the
selection with target graph node indices. Multiple inputs can draw from any
earlier named step or `previous`; contradictory hard assignments fail clearly.
Hard inputs must satisfy the target step's candidate constraints.

Omitting `inputs` hints from the previous step. `inputs: []` starts a step
independently. Hints never impose constraints, and hard assignments never
silently soften. A failed solve stops the sequence and remains a saved stage.
Each successful step emits one `ZoneSolution`; the last is the run's result.

For a single solve, omit `steps` and specify `levels: [Block_0]`, `method`, and
`objective`.

`strategy: single` and `strategy: recursive` are shorthand for steps, expanded
when the config loads (`optimization.pipeline.shorthand_steps`); every saved
config records the expanded `steps` and `strategy: pipeline`.

- `single` is one step at `levels[-1]` under the last `solve_time_limits` and
  `gap_limits` entries. `cp_single_zone` needs a single-step run.
- `recursive` is one step per level. Each finer step takes
  `[{mode: assign, select: interior, radius: boundary_radius}, {mode: hint}]`
  from the previous step (the hint is dropped under `hints: none`), so only the
  boundary band is re-decided, over every zone within `max_distance`.
  `looseness` becomes each coarser step's `constraints`
  (`frl_dev`/`racial_dev`/`overage`/`shortage` times
  `looseness ** (levels after it)`).

Hard inputs are then loosened until the solver can satisfy them. Blocks out of
`max_distance` are freed. A projected block with no same-zone neighbor closer
to its school is freed, and its zone opened along closer-neighbor paths toward
the school: one shortest path ending at the first supported block of that zone
(`release_paths: shortest`, the default) or every such path (`all`, which can
release most of the city). Any fixed
piece left reaching its centroid only through freed blocks becomes a hint, and
the two releases repeat until neither frees more, so every zone's fixed blocks
form one piece with its centroid. A school on its zone's boundary sits in the
band, which can cut the whole interior off from it, so the blocks within
`keep_centroid_radius` hops of each centroid (walking that zone's blocks) stay
fixed. It defaults to the radius of the step's interior hard input
(`boundary_radius` in a recursive run, 0 for a step without one); 0 keeps only
the centroid. Both settings are step options too, and drop
out of task ids at their defaults, so tasks saved before these defaults keep
their ids although they were refined with the old release (`all`, radius 0).

Once the split is final, `boundary_domain_hops` (default 4; a run field and a
step option) restricts each free block of a CP-SAT/MIP step with fixed blocks
to its own source zone plus the source zones of blocks within that many graph
hops, the source being the zoning the step's hints come from
(`optimization/data/boundary_domain.py`). Zones the relaxation above opened
are kept: blocks it widened keep their candidates untouched, and the zones it
opens along closer-neighbor paths are kept on free blocks too, as is every
free block's own source zone, so the hint stays inside every domain. Then any
(block, zone) pair with no closer neighbor that can still take that zone is
removed, to a fixed point; that pruning is exact for the closer-neighbor
contiguity rows (skipped under `contiguity_model: flow`). It runs before the
initial hint and the fixed-group contraction, which contracts a free block
pruned to one zone with its fixed neighbors. `null` keeps today's distance
candidates and drops out of task ids; the default changed them. The source
zoning can break the closer-neighbor rows at some blocks (a ReCom shape does,
at ~50 Block_0 blocks), and repairing such a block can need zones no nearby
source block holds (k=1 is then infeasible). So free blocks within 2 hops of
a broken block (`REPAIR_RADIUS`) keep every candidate zone and only the rest
are restricted; a source the model accepts (a CP-SAT step's output) has no
broken blocks and is always inside the restricted domains. As a backstop, a
restricted step that still comes back `INFEASIBLE` is solved again with the
full domains (`boundary_domain_fallback`, the restricted attempt's time in
`boundary_domain_restricted_wall_time`). Stages record
`boundary_domain_*` metadata (free blocks, mean/max zones per block and pairs
before and after, pruned pairs, seconds).

A step's objective defaults to the run's `objective`. Stages report
the solver's own `wall_time`, and `carry_over_compute` hands that unused
solver time to the next step. A step that is not the last whose coarse graph
merges two centroids into one node is saved as `SKIPPED`, and `previous`
then names the step before it. Full examples are in [config.example.yaml](config.example.yaml)
and [the benchmark pipeline sweep](../benchmark/sweep.pipeline.example.yaml).
The CLI is unchanged:

```bash
uv run python -m optimization.run optimization/config.example.yaml -o ./out
uv run python -m benchmark.run benchmark/sweep.pipeline.example.yaml
```

### Objectives and methods

| Objective | cp_bool | cp_int | mip | recom |
|---|---|---|---|---|
| `cut_edges` | yes | yes | yes | yes |
| `boundary_perimeter` | yes | yes | yes | yes |
| `average_distance` | yes | yes | yes | yes |
| `school_distance` | yes | yes | yes | yes |
| `matching_welfare` | yes | yes | — | yes |
| `saa_welfare` | yes | yes | yes | yes |
| `choice_welfare` | yes | yes | yes | yes |
| `capacity_match` | — | — | — | yes |
| `aa_capacity_match` | — | — | — | yes |
| `fill_polarization` | — | — | — | yes |
| `weighted_sum` | — | — | — | yes |

`objective` is one setting for every route: a pipeline step's `objective`, or
the run's top-level `objective`, which the steps default to and which
`strategy: single` and `strategy: recursive` solve directly (`recursive` takes
the boundary and distance objectives only; the other strategies bring their
own objective). Every name resolves through `optimization/objectives.py`, so a
given objective is the same cost whichever method and route solve it.

Unsupported combinations fail during configuration, before loading graphs.
Methods are `cp_bool`, `cp_int`, `mip`, and `recom`. There is no implicit
substitution of methods.
SAA's recourse LPs require Gurobi even when the zoning search uses CP or ReCom.

`matching_welfare` is finite-grid MID program welfare, using a joint CP model
or matching oracle. `saa_welfare` is expected stable matching welfare across
sampled lotteries. `choice_welfare` is MNL school-availability utility (`logsum`
by default, or `choice_model_method: max`). These remain distinct objectives in
saved results and benchmark tables. `capacity_match` minimizes weighted
unassigned and designated student counts. `aa_capacity_match` is the same
count over attendance-area seats only. Every program is cut to its
`attendance_area_capacity` -- the seats the district's capacity workbook labels
attendance-area when a workbook `capacity_scenario` is selected for the
assignment group, otherwise every seat of a GE program at an attendance-area
school -- so language pathways, citywide schools, and the citywide share of a
GE program take no one; a student the match leaves out is designated to the
attendance-area seats their zone has free. Matching/SAA/capacity objectives need
`data.overrides.filters.optimization.program_population: All` and matching
optimization/assignment geography vintages.

`average_distance` minimizes the student-weighted mean distance to each node's
assigned centroid school: `sum_n students_n * d(n, centroid_zone(n)) / total_students`,
reported in miles. It does not load land areas and is distinct from the reporting
metric that averages distances to all GE schools in a zone.

`school_distance` minimizes `sum_n w_n * d(n, centroid_zone(n))^2`,
reported in miles squared. ReCom measures it to each zone's centroid, as the
CP/MIP models do. The weights default to 75% land-area
share and 25% student share, controlled by `school_distance_area_weight` and
`school_distance_student_weight`. Set them to `0` and `1` for a purely
student-weighted squared mean. All methods use the same cost coefficients.

`boundary_perimeter` reuses the existing integer-metre shared-boundary cost:
each edge crossing between zones is charged once by its boundary length.
This is a perimeter proxy, with the existing rounding, point-touch minimum,
and synthetic-bridge weights. Exact total zone perimeter differs by twice the
internal boundary length plus the fixed district exterior. Boundary lengths
are loaded automatically when any step needs them; other steps still use their
own objectives. No `weight_edges: true` flag is needed. The legacy flag remains
supported and continues to make `cut_edges` use weighted lengths when explicitly set.

For example, this sequence counts edges, reduces boundary length, then reduces
student travel distance, with each step hinted from its predecessor:

```yaml
steps:
  - {name: counts, level: Block_2, method: cp_int, objective: cut_edges}
  - {name: perimeter, level: Block_0, method: cp_bool, objective: boundary_perimeter}
  - {name: distance, level: Block_0, method: recom, objective: average_distance}
  - {name: squared, level: Block_0, method: cp_int, objective: school_distance,
     options: {school_distance_area_weight: 0, school_distance_student_weight: 1}}
```

Pipeline methods enforce
centroid anchors, distance candidate domains, explicit hard assignments, and
centroid neighborhoods. CP's monotone closer-neighbor contiguity model and
ReCom's connected-zone walks retain their respective formulations.

Capacity bands stay configured across **all** objectives. To disable them for
welfare, explicitly set `overage: -1, shortage: -1` at run or step scope.
Step `constraints` accepts FRL/racial deviations, overage/shortage, maximum
distance, boundary proportion, and centroid neighborhood radius. The school
count is not configurable: every zone holds floor(schools / zones) to
ceil(schools / zones) schools. Step `options` accepts validated search and objective
settings such as `workers`, `hints`, `recom_burst_length`, `mid_lottery_scale`,
`saa_num_seeds`, and `max_iterations`; unknown keys are errors.

`time_limit` and `gap_limit` override the run's indexed `solve_time_limits`
and `gap_limits` defaults. Limits apply to a solve or a welfare objective's
internal cut loop; pipeline metadata separately records total elapsed time.
`carry_over_compute: true` transfers time left after the entire previous step.
Each step has its own log directory, preventing repeated levels from overwriting
solver logs. Welfare cut loops retain iteration diagnostics and return the best
evaluated incumbent, with certification only when established.

Each stage records its name, method, objective, effective constraints, and hard
assignments. Benchmarks reconstruct those constraints for metrics-only runs,
reserve the largest worker count requested by any step, and fingerprint nested
settings plus every welfare market's sources. Root and per-stage area assignment
files continue to feed assignment simulations, including repeated graph levels.

### Extending the pipeline

`optimization/pipeline.py` contains the serializable `SolveStep` and
`SolutionInput` values. `strategies/pipeline.py` handles dependency projection,
selection, and execution. `objectives.py` owns the capability table and dispatch;
`welfare_objectives.py` adapts existing cut loops to one constrained problem.
Solvers consume `ZoneProblem` and return `ZoneSolution` throughout. New objective
evaluators use a shared batch-score interface for all heuristic methods.

## Existing strategy API

Existing `solver`/`strategy` configurations remain supported. The sections below
describe those standalone entrypoints; new composable runs use the API above.

A standalone, three-layer rewrite of the zone-generation optimizer. Every layer
is swappable in isolation, levels are first-class, and graph generation, level
conversion, and contiguity all live inside the package.

```
OptimizationConfig ──▶ Dataset ──build──▶ ZoneProblem ──┐
                  (Data layer)                       │
                                                     ▼
              Strategy ◀── composes ──▶ Solver ──▶ ZoneSolution ──▶ JSON
            (orchestration)            (algorithm)
```

This top-level package is the optimization implementation used by the benchmark
runner.

## The three layers

| Layer | Contract | Built-ins | Add a new one |
|-------|----------|-----------|---------------|
| **Data** | `Dataset` → `ZoneProblem` | Predefined Block / BlockGroup hierarchies and `Tract_0` | extend `data/loaders.py` / `graph_builder.py` |
| **Solver** | `Solver.solve(problem) → ZoneSolution` | `cp_int`, `cp_bool`, `cp_single_zone`, `mip`, `recom` | subclass `Solver`, `@register("name")` |
| **Strategy** | `Strategy.run(dataset, solver) → [ZoneSolution]` | `pipeline` (also `single`/`recursive`, see above), `iterative_choice`, `mid`, `mid_decomp`, `saa`, `direct_samples`, `priced_access`, `stable_cutoff` | subclass `Strategy`, `@register("name")` |

The two layers communicate only through `ZoneProblem` (a solver-agnostic
instance) and `ZoneSolution` (its result), so solvers and strategies vary
independently.

## Key design points

- **Solver-owned implementations.** `cp_bool`, `cp_int`, `mip`, and `recom`
  each build their own solver-specific representation from `ZoneProblem`.
  The CP-SAT solvers share common helpers, while the Gurobi MIP implementation
  stays separate.
- **One ReCom, many methods.** `recom` (`solvers/recom.py`) is one walk: a
  move merges two adjacent zones, draws a spanning tree, and cuts it;
  moves run in bursts of `recom_burst_length`, each burst restarting from the
  best state it visited (feasible, then objective, else the policy's merit).
  `solvers/recom_policy.py` makes the choices from one merit, the weighted
  linear violation, through independent settings: `recom_weights` (`fixed`,
  `hedge`, `dual`), `recom_pair_selection` (`uniform`, `proportional`,
  `softmax`, `zone`, `exp3`), `recom_pair_score` (`pressure`, `pooled`),
  `recom_cut_selection` (`uniform`, `softmax`),
  `recom_tree_sampler` (`random_mst`, the default: fresh independent uniform
  random edge weights followed by a minimum spanning tree; `wilson_uniform`:
  Wilson's uniform spanning tree),
  `recom_temperature` or `recom_entropy`, `recom_exploration`,
  `recom_learning_rate`, `recom_bandit_window`, `recom_objective_weight`, and
  `recom_reject_infeasible`. `recom_policy.PRESETS` names the studied methods:
  `chain` (rejection ReCom, `recom_burst_length: 0`), `uniform_bursts`,
  `entropy` (the defaults), `exact_penalty`, `bandit`, `hedge`, and `dual`.
  `entropy` is the default because it was the most robust: from a Voronoi
  start at 240 s, it reached a feasible zoning in 58 of 75 runs over five
  instances (59 zones and 6/10/13/18 zones), against 39 for the old
  Adam-weighted adaptive short bursts, with the best objective at 6-13 zones.
  Those comparisons used Wilson trees. Random-weight MSTs have a different,
  nonuniform distribution over spanning trees. Both samplers use the run's
  seeded RNG, independently of boundary edge weights, and `sample_feasible`
  also honors `recom_tree_sampler`.
- **ReCom label semantics.** ReCom uses centroids to determine the zone count and
  to generate an optional Voronoi hint, but does not enforce centroid anchors or
  `max_distance` during the walk. Explicit `candidates` and `fixed` restrictions
  are still hard constraints.
- **Strict contiguity** (`data/contiguity.py`) uses the shortest-path-tree
  formulation: a non-centroid node may join a zone only if a strictly-closer
  neighbor does too. Same module validates contiguity and repairs assignments.
- **Levels are data, not file edits.** A `LevelSpec` is `(unit, depth)`
  (`"BlockGroup_0"`, `"Block_3"`, or a named depth such as `"Block_PA"`). `Dataset` generates and caches whatever
  graph a level needs; `LevelConverter` maps assignments between any two
  levels (across depth or unit).
- **Nested graph hierarchy.** Level 0 contains the source census units. Every
  coarser level is built from its immediate finer parent with KaHIP strong mode.
  School nodes remain singleton vertices; only non-school nodes are partitioned,
  balancing the population selected by `program_population` with progressively
  relaxed imbalance. Requested sizes are upper targets because KaHIP may return
  fewer nonempty partitions.
- **Planning-area level `Block_PA`.** A *named* level (`levels.NAMED_LEVELS`):
  the district's planning areas, each approximated by whole Census blocks
  (`data/planning_areas.py`), replayed onto `Block_0` rather than partitioned
  by KaHIP, so its zonings are block zonings like every other Block level.
  The block -> PA crosswalk is the scenario's `optimization.planning_area_blocks`
  source (`geographies.<vintage>.planning_area_blocks`, built by
  `analysis/data_prep/build_planning_area_crosswalk.py`). School blocks stay
  singletons, island (`max_distance_exempt`) blocks stay apart from the
  mainland, a block the crosswalk leaves blank takes its neighbours' majority
  PA, and every connected piece of a PA is its own node, so every node is
  contiguous. With the 2020 blocks that is 347 nodes: 58 schools and 289
  pieces of the 276 PAs. It is cached in a graph namespace of its own whose key
  adds the crosswalk's bytes and the rules' version, leaving the other levels'
  keys unchanged. Use it as `levels: [Block_PA]` or as a pipeline step,
  e.g. `Block_PA` then `Block_0`.
- **Shared graph cache.** Parameter-specific graph namespaces are stored below
  `/soalnas/share/data/school_choice/Data/caches/graphs/v11` by default. The cache key
  includes scenario filters, exact source contents, and the partition policy.
- **Cached feasible hints.** `hints: feasible` runs an objective-free CP-SAT
  solve for a warm start, using the shared `workers` setting (default: 8).
  Results are stored below
  `/soalnas/share/data/school_choice/Data/caches/feasible_hint/v2` and keyed by a
  fingerprint of the feasibility model alone (candidate zones, balance inputs,
  closer-neighbor supports, edges, fixed nodes, plus `centroid_neighbor_radius`,
  which fixes centroid neighborhoods). Search settings are deliberately not in
  the key: `seed`, `workers`, `feasible_hint_time_limit`, and the CP-SAT tuning
  parameters change only how hard the search works, not which assignments are
  feasible, so every run of one model shares one hint. Cached assignments are
  re-validated against the problem before use.

## Running

```bash
uv run python -m optimization.run optimization/config.example.yaml -o ./out
```

Save a PNG visualization of the final solution:

```bash
uv run python -m optimization.run optimization/config.example.yaml -o ./out --visualize
```

For recursive zoning or iterative choice, save every produced stage:

```bash
uv run python -m optimization.run optimization/config.example.yaml -o ./out --visualize --viz-stages all
```

Rendered maps are written to the optimization output directory as
`visualization_<stage>.png`. Cached geometry artifacts are written under
`/soalnas/share/data/school_choice/Data/caches/visualization_geometry/v4/<sha256>/` as
`geometry.pkl` with a validated `manifest.json`. This does not use benchmark,
choice, or heatmap code.

Switch granularity, solver, or strategy purely in the config:

```yaml
levels: ['Block_3', 'Block_2', 'Block_0']
solver: 'cp_bool'
strategy: 'recursive'
data:
  scenario: legacy
  overrides:
    filters:
      optimization:
        years: ["2122", "2223", "2324"]
        grades: [KG]
        student_population: enrolled  # applicant | enrolled
        rounds: [1]                    # or all
        special_programs: include     # include | exclude_only_special | exclude_any_special
        program_population: GE
        capacity_scenario: programs    # programs | A | B | C | D
        include_k8: false
        include_citywide_zoning: false
        include_citywide_choice_opt: true
        include_mission_bay: true
        geography_vintage: "2020"
        outside_district_students: ignore  # ignore | include
```

`loaders/configs/base.yaml` schema 2 is the central source catalog and
`school_years` registry. A scenario supplies invariant geography/capacity roles
and complete selector defaults; run filter overrides select annual registry
sources. Years must be canonical strings and grades canonical labels. Multiple
years and grades are accepted where the optimization ingestion supports them.
Missing registry combinations fail and never use a neighboring year or legacy
fallback.

`capacity_scenario: programs` is the default and aggregates `capacity` from the
current 2023-24 program table into GE and all-program school capacity. Explicit
scenarios such as `A` through `D` overlay matching school/program/grade rows
from the central scenario table before aggregation.

Spatial conversion assigns Census geography only when a student point intersects
the selected district geometry. `outside_district_students: ignore` filters rows
with blank Blocks and is the default. `include` keeps them available to non-graph
consumers, but optimization graph construction fails if an included student has
no geography for the graph unit.

Explicit `data.overrides.sources` take precedence over registry-derived roles,
but are intended only for exceptional experimental inputs. The shared student
normalizer sorts selected rounds and retains one row per unique student whose
filtered choices are nonempty in any selected round. Its authoritative choices
come from that student's earliest remaining selected round.

## Anchored whole-zone Dantzig-Wolfe decomposition

Run `uv run python -m optimization.run optimization/dantzig_wolfe.example.yaml`.
`strategy: dantzig_wolfe` runs **branch-and-price** over whole-zone columns.
Each column is one label's admissible zone and its exact welfare; the master
covers every vertex once and takes one zone per label. `solver: cp_bool` is
required: the master LP is Gurobi and the subproblem is CP-SAT, and `cp_bool` is
named because it produces the feasible hint and because its feasible set is the
one the decomposition reproduces label by label.

### One feasible set, shared by three places

`zone_family.py` is the single definition of "which sets are legal zones for
label z", and the seeding filter, the column pool and the pricing model all read
it. It is the base model's label-z rows: the centroid and its
`centroid_neighbor_radius` ball forced in, every other label's ball and
centroid excluded, `candidate_zones` (hence `max_distance`) respected,
closer-neighbour contiguity, and the FRL/racial/aggregate-capacity and
school-count rows *in the integer-rounded form `cp_bool` writes*. Because both
sides evaluate the same integers there is no feasibility tolerance anywhere.

Closer-neighbour contiguity implies connectedness and is strictly stronger than
it, so the pricing model needs no rooted flow: connectedness costs one clause
per candidate vertex instead of `2|E|` arc variables with big-`M` capacities.
Anchoring is what keeps a label's pricing problem near its own centroid; the
previous unanchored build returned zones of 340 to 392 of 579 vertices.

### Three welfare definitions

`dw_objective` selects what a zone is worth. All three are additive across a
partition, which is why `include_citywide_choice_opt: false` is required: a
citywide program's seats are contested by every zone, so zone welfare would
stop being additive. The two welfare objectives also need `program_population: All` and
matching geography vintages.

- `mid` -- finite-grid least-cutoff MID welfare, scored by
  `finite_grid_oracle`. `mid_lottery_scale` sets the lottery lattice; original
  floating-point utilities are retained.
- `stable_matching` -- the welfare of the applicant-proposing
  deferred-acceptance outcome on the zone submarket under **one** tie-breaking
  draw, taken from `saa_tie_breaking_method` and `seed`. Maximizing utility over
  a market's stable-admissions polytope returns DA welfare, so the column value
  is one run of the mechanism: no LP, no MIP, and *exactly* realized welfare
  rather than the +195 to +252 over-report the `saa` strategy's aggregated
  recourse row carries.
- `boundary` -- minus half the zone perimeter, reproducing the base compactness
  objective. Its reported objective is the boundary cost, i.e. the negative of
  the internal maximized score.

### Pricing

One CP-SAT model per label and phase, built once and re-aimed between
column-generation rounds: branch fixings are assumptions (released with
`ClearAssumptions`) and the duals are a fresh objective, so nothing is rebuilt
when only the prices move. `dw_pricing_models` reports the count.
`dw_pricing_parallel` prices the labels in threads against one deadline, each
with `workers / Z` search workers; sequential pricing splits the round evenly
instead. A solution callback harvests up to `dw_pricing_columns_per_call`
improving zones per call rather than only the last one.
`dw_pricing_time_limit` caps what one column-generation round spends pricing
and doubles only when a round neither adds a column nor proves a bound --
uncapped, the first round on a real instance eats the whole budget (measured:
240s bought two master LPs).

CP-SAT needs integer coefficients, so the objective is scaled by
`dw_pricing_scale` and rounded *directionally*: utilities up, duals down. The
scaled objective therefore dominates the true reduced welfare, and CP-SAT's
proven bound stays a valid upper bound on it. The price is a reported absolute
tolerance, `dw_bound_slack`, which is what the residual rounding is worth;
raising `dw_pricing_scale` shrinks it and slows each solve. Nothing else is
trusted: a returned zone is re-validated by the family, scored by the exact
oracle, and its reduced cost recomputed by the master.

### Two-zone redraws

Pricing asks a question about one label and the answer is a *bound*, which is
what the guarantee needs. But `Z` labels priced independently are under no
pressure to be mutually complementary, so the pool can grow by hundreds of
individually improving zones while still holding only the one tiling it was
seeded with -- and then every entering column is a degenerate pivot, positive
reduced cost and zero step length. That, not the dual point, is what kept the
master LP pinned to its seed value.

`zone_redraw.py` is the second column source. It fixes an admissible partition,
picks two labels, and re-partitions their joint territory `U = A_a u A_b`
optimally, leaving the other `Z - 2` zones alone -- ReCom's move, with the split
chosen by CP-SAT under the run's real welfare objective and admissibility as a
constraint rather than a rejection test. Every feasible solution of that model
is a complete admissible tiling of `V`, so it is the only source here that grows
the number of ways the master can cover the district. It needs no duals: the two
new zones cover `U` exactly once, so the cover prices on `U` are the same
constant for every solution and maximizing pair welfare also maximizes the
pair's summed reduced cost. The boundary cap is enforced exactly, as an integer
row on the pair's own cut indicators.

It is strictly **additive** to pricing and never replaces it. Its optimum ranges
over a subset of one label's family, so it is a lower bound rather than an upper
one and contributes no `R_z`; `branch_price.py` never writes a node bound from a
redraw, and a node still closes only when every label proved optimality with no
improving zone. `dw_redraw: false` switches it off.

It fires before the search from the seeded incumbent, and inside the search
whenever a round's restricted LP fails to improve or pricing stops adding
columns. `dw_redraw_time_limit` bounds one sweep, `dw_redraw_splits_per_call`
how many splits a call harvests. Solved pairs are memoized on
`(pair, territory, fixings)`, which expires exactly when another pair disturbs
one of the two zones, so sweeps after the incumbent settles cost ~0s.

Measured on Block_3 (501 units, `Z = 6`, 4,154 applicants,
`max_distance: 3.1`, six workers, 600s), seeded with one `cp_bool` feasibility
hint and ReCom off so the comparison isolates the redraw: `mid` goes
10,307.2692 -> 11,822.4615 (**+14.70%**) and `stable_matching` goes
10,344.5486 -> 12,105.1983 (**+17.02%**), with the pool going from one tiling
to 25+ in both. With the redraw off the improvement is **+0.000%** -- exact,
not rounded: 21 rounds and 542-555 columns of strictly positive reduced cost,
and the restricted LP never leaves the hint value. Extending `mid` to 1800s
reaches 12,050.5995 (+16.91%), so ten minutes is budget-limited rather than
neighbourhood-limited, and that partition re-validates independently (cover,
disjointness, per-zone family admissibility, and a fresh oracle re-score
matching to 1e-6).

The certified bound is *identical* with the redraw and without it, and equals
the first-choice constant in every run at every budget. That is the point and
the limitation together: this construction converges on the primal side and
does nothing whatever for the certificate. See
[the formulation](DANTZIG_WOLFE.md) for the traces and the arithmetic.

### The master and its duals

`dw_master_method: barrier` (the default) solves the master LP by barrier
without crossover, so the duals are an *interior* point of the dual polyhedron
rather than a degenerate set-partitioning vertex. `dw_dual_smoothing` adds
Wentges smoothing on top. Both are free in rigour -- the pricing-corrected bound
holds at any dual point with a non-negative boundary multiplier -- and both cost
bit-for-bit reproducibility; `dual` restores the old vertex duals. When a
smoothed point mis-prices, the round re-prices at the raw LP duals before
concluding anything, and moves the smoothing centre there.

Neither is the binding problem. The measured obstruction is that the master
LP's feasible set is essentially the single tiling the pool holds, so *every*
entering column has a zero step length and which dual you read off that point
cannot matter. `dw_overlap_prop` is the repair that addresses the primal: the
Phase-II cover rows become `sum(lambda) + d_v - e_v = 1` with one row rationing
`sum_v w_v (d_v + e_v) <= K`, which makes the LP full-dimensional in `lambda`
so a colliding priced column can enter with a positive step. It is a budget
rather than a penalty because the row's dual *is* the penalty `M`, chosen by
the LP each round instead of guessed in welfare-per-node units. A relaxation at
every `K`, so the bound stays valid and a loose `K` costs bound quality only;
`0.0` is the exact master and the default until `K` has been swept. See
[the formulation](DANTZIG_WOLFE.md) for the tuning table and the diagnostics
each round reports.

### Seeding and budget

`hints: feasible` runs one `cp_bool` feasibility solve, which is the only
seeding step that reliably yields an *admissible* partition, and it is cached
across runs. ReCom then samples from that hint with `dw_recom_samples` /
`dw_recom_chains` / `dw_recom_time_limit` (also capped at 25% of the remaining
budget), and every sampled zone is rejection-filtered against the family. The
filter runs *before* the welfare oracle, so a rejected sample is nearly free,
and it is per zone rather than per partition -- a recombination step rewrites
two zones and leaves the rest of an admissible partition alone. Neither stage is
required: Phase I recovers feasibility from an empty pool by pricing with
deficit artificials.

The last `solve_time_limits` entry is the total wall-clock budget after strategy
entry; `.inf` runs the complete search. `max_iterations` does not truncate
branch-and-price, and only `budget_accounting: wall_clock` is supported.

`OPTIMAL` means the whole tree closed to `tolerance + dw_bound_slack`, not
merely that a collected-column master was solved. On a time limit the result is
`FEASIBLE` or `UNKNOWN` with a valid global upper bound and the incumbent gap.
Bounds use ordinary floating-point LP arithmetic and CP-SAT's integer bounds,
not formal exact-arithmetic certificates. See
[the formulation and finite-convergence proof](DANTZIG_WOLFE.md).

### Known limitation

Pricing is fast -- anchoring plus the CP-SAT formulation took a label's solve
from ~600s for a 0.62% gap to 0.1-8s proved optimal -- and two-zone redraws
now move the incumbent 15-17% off the feasibility hint on Block_3, but the
*bound* side is untouched. The certified bound is the first-choice constant in
every run: for it to stay at 16,830.95 while the restricted LP sits at
12,050.60, the per-label pricing residuals must sum to ~4,780, against total
headroom to the transportation bound of 3,906. Each label separately reports
more available improvement than provably exists, and no six of the zones they
return can tile the district -- which is the per-label question doing exactly
what it is asked, not a defect in the pricing model.

So the reported ~25% gap is mostly certificate slack. `DANTZIG_WOLFE.md` names
the untried repairs on the decomposition's own duals (elastic master,
completability-targeted pricing, a wider redraw neighbourhood); the cheaper
route is to replace the constant the bound falls back on with one of the
zoning-aware bounds developed for `saa`/`priced_access`, which requires nothing
of the decomposition.

## Tests

`tests/` holds data-free unit tests for the level/contiguity/conversion logic:

```bash
uv run python -m pytest optimization/tests
```

End-to-end runs require the SFUSD source data (census shapefiles, student/
school/distance/adjacency files) on the shared non-local data paths.

## Status / follow-ups

- `MNLChoiceModel` evaluates welfare and builds choice cuts using student choice data.
