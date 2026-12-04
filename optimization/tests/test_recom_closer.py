"""ReCom under the CP models' closer-neighbour contiguity rule."""

from __future__ import annotations

import random

import pytest

from benchmark.config import optimization_config_hash
from optimization.config import OptimizationConfig
from optimization.data.boundary_domain import closer_rule_violations
from optimization.solvers import get_solver
from optimization.solvers.recom import _ReComContext, _ReComKernel
from optimization.solvers.recom_policy import PRESETS, TREE_SAMPLERS, Policy
from optimization.tests.synthetic import make_grid_problem

SCHOOLS = {0: 100, 5: 200, 33: 300}


def _problem(**overrides):
    return make_grid_problem(6, 6, schools=SCHOOLS, **overrides)


def _context(problem, **options):
    return _ReComContext(problem, closer_contiguity=True, **options)


def _brute_unsupported(context, assignment, zone):
    nodes = [pos for pos, z in enumerate(assignment) if z == zone]
    return context.unsupported(assignment, zone, nodes)


def _rows_hint():
    return {n: 2 if n // 6 >= 4 else (0 if n % 6 < 3 else 1) for n in range(36)}


def test_rows_count_nodes_without_a_closer_same_zone_neighbour():
    problem = _problem()
    context = _context(problem)
    state = context.build_state(context.validate_hint(_rows_hint()))

    assert context.violation_labels()[-1] == "closer_unsupported"
    assert [s.unsupported for s in state.zone_stats] == [
        _brute_unsupported(context, state.assignment, zone) for zone in range(3)
    ]
    # A unit of the row is one unsupported node, never negative.
    unsupported = state.zone_stats[2].unsupported
    assert state.zone_residuals[2][-1] == 100.0 * unsupported
    assert context.row_students(state.zone_stats[2])[-1] == 1.0


@pytest.mark.parametrize("tree_sampler", TREE_SAMPLERS)
def test_every_cut_counts_unsupported_nodes_exactly(tree_sampler):
    problem = _problem()
    context = _context(problem)
    state = context.build_state(context.validate_hint(_rows_hint()))
    rng = random.Random(3)
    kernel = _ReComKernel(context, rng, None, tree_sampler=tree_sampler)
    policy = Policy(context, rng, PRESETS["uniform_bursts"], objective_local=True)
    checked = nonzero = 0
    for _ in range(60):
        pairs = sorted(state.boundary_pairs)
        zone_a, zone_b = pairs[rng.randrange(len(pairs))]
        union = state.zone_nodes[zone_a] | state.zone_nodes[zone_b]
        adjacency = {
            node: tuple(n for n in context.adjacency[node] if n in union)
            for node in union
        }
        preorder, parent, depth = kernel._root_tree(
            kernel._random_spanning_tree(sorted(union), adjacency)
        )
        for cut in kernel._cuts(state, zone_a, zone_b, preorder, parent, depth, union):
            subtree = set(preorder[cut.tin : cut.tin + cut.size])
            assignment = list(state.assignment)
            for pos in union:
                inside = pos in subtree
                assignment[pos] = zone_a if inside == cut.subtree_to_a else zone_b
            assert cut.stats_a.unsupported == _brute_unsupported(
                context, assignment, zone_a
            )
            assert cut.stats_b.unsupported == _brute_unsupported(
                context, assignment, zone_b
            )
            checked += 1
            nonzero += cut.stats_a.unsupported + cut.stats_b.unsupported > 0
        move = kernel.propose(state, policy)
        kernel.apply(state, move)
    assert checked > 100
    assert nonzero > 10  # cuts the rule rejects are counted too


@pytest.mark.parametrize("preset", ["uniform_bursts", "entropy", "hedge", "dual"])
def test_incremental_state_matches_a_full_rebuild(preset):
    problem = _problem()
    context = _context(problem)
    state = context.build_state(context.validate_hint(_rows_hint()))
    rng = random.Random(5)
    kernel = _ReComKernel(context, rng, None)
    policy = Policy(context, rng, PRESETS[preset], objective_local=True)
    for _ in range(80):
        kernel.apply(state, kernel.propose(state, policy))
        rebuilt = context.build_state(list(state.assignment))
        assert [s.unsupported for s in state.zone_stats] == [
            s.unsupported for s in rebuilt.zone_stats
        ]
        assert state.violations == pytest.approx(rebuilt.violations)


def test_centroids_and_their_neighbourhoods_are_owned():
    problem = _problem()
    context = _context(problem, centroid_neighbor_radius=1)
    for zone, centroid in enumerate(problem.centroids):
        for node in [centroid, *problem.G.neighbors(centroid)]:
            assert context.allowed[context.node_to_pos[node]] == frozenset({zone})


def test_distance_candidates_bind_under_the_rule():
    problem = _problem(max_distance=4.0)
    plain = _ReComContext(problem)
    closer = _context(problem)
    far = plain.node_to_pos[30]  # (5, 0): 5 from node 0's school
    assert len(plain.allowed[far]) == 3
    assert closer.allowed[far] == frozenset(problem.candidate_zones(30))
    assert len(closer.allowed[far]) < 3


@pytest.mark.parametrize("preset", ["entropy", "hedge", "chain"])
def test_a_feasible_walk_satisfies_the_cp_contiguity_rule(preset):
    problem = _problem()
    solution = get_solver(
        "recom",
        **{**PRESETS[preset].as_options(), "recom_closer_contiguity": True},
        recom_iterations=300,
        seed=1,
        hints="voronoi",
    ).solve(problem)

    assert solution.feasible
    assert closer_rule_violations(problem, solution.assignment) == []
    assert "closer_unsupported" in solution.metadata["violation_labels"]


def test_off_by_default_keeps_task_ids():
    base = dict(levels=["BlockGroup_0"], solver="recom")
    assert optimization_config_hash(
        OptimizationConfig(**base)
    ) == optimization_config_hash(
        OptimizationConfig(**base, recom_closer_contiguity=False)
    )
    assert optimization_config_hash(
        OptimizationConfig(**base)
    ) != optimization_config_hash(
        OptimizationConfig(**base, recom_closer_contiguity=True)
    )


def test_config_rejects_a_non_boolean():
    with pytest.raises(ValueError, match="recom_closer_contiguity"):
        OptimizationConfig(levels=["BlockGroup_0"], recom_closer_contiguity=1)
