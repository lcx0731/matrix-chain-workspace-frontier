from dataclasses import replace
from itertools import product
import random

import numpy as np
import pytest

from chain_workspace import Leaf, Join, frontier, select_plan, measure, describe
from chain_workspace.execute import execute
from chain_workspace.reference import exhaustive_plans, nondominated_pairs, integer_product


SHAPE = (5, 64, 12, 48, 8, 5, 3)


def pairs(plans):
    return [(p.scalar_multiplications, p.peak_workspace_elements) for p in plans]


def check_exhaustive(dims):
    exhaustive = exhaustive_plans(dims)
    optimal = frontier(dims)
    assert pairs(optimal) == nondominated_pairs(exhaustive)
    for p in optimal:
        audit = measure(dims, p.tree)
        assert (audit.scalar_multiplications, audit.peak_workspace_elements) == (
            p.scalar_multiplications, p.peak_workspace_elements)
    # Test every feasibility transition, including one element below each.
    limits = {0}
    for p in exhaustive:
        limits.update([p.peak_workspace_elements, max(0, p.peak_workspace_elements - 1)])
    for limit in limits:
        feasible = [p for p in exhaustive if p.peak_workspace_elements <= limit]
        if feasible:
            assert select_plan(optimal, limit).scalar_multiplications == min(p.scalar_multiplications for p in feasible)
        else:
            with pytest.raises(ValueError, match='no feasible'):
                select_plan(optimal, limit)
    return len(exhaustive)


def test_three_matrix_hand_calculation():
    p, = frontier([10, 100, 5, 50])
    assert (p.scalar_multiplications, p.peak_workspace_elements) == (7500, 550)
    alternative = describe([10, 100, 5, 50], Join(Leaf(0), Join(Leaf(1), Leaf(2))))
    assert (alternative.scalar_multiplications, alternative.peak_workspace_elements) == (75000, 5500)


def test_two_inputs_include_final_output_but_exclude_input_storage():
    p, = frontier([2, 3, 4])
    assert pairs([p]) == [(24, 8)]
    arrays = [np.ones((2, 3)), np.ones((3, 4))]
    run = execute(p, arrays, workspace_limit=8)
    assert np.array_equal(run.result, np.full((2, 4), 3.0))
    assert run.input_elements == 18 and run.final_workspace_elements == 8


def test_single_input_is_borrowed_without_allocating_output():
    p, = frontier([2, 3])
    array = np.ones((2, 3))
    run = execute(p, [array], workspace_limit=0)
    assert run.result is array and run.events == ()
    assert pairs([p]) == [(0, 0)] and run.final_workspace_elements == 0


def test_three_way_cost_memory_tradeoff_and_budget_boundaries():
    plans = frontier(SHAPE)
    assert pairs(plans) == [(6264, 228), (7020, 180), (9036, 156)]
    for limit, expected in [(156, 9036), (179, 9036), (180, 7020), (227, 7020), (228, 6264)]:
        assert select_plan(plans, limit).scalar_multiplications == expected
    with pytest.raises(ValueError, match='156 elements'):
        select_plan(plans, 155)


def test_evaluation_order_changes_peak_without_changing_parenthesization():
    right_first = frontier(SHAPE)[1]
    assert not right_first.tree.left_first
    left_first = describe(SHAPE, replace(right_first.tree, left_first=True))
    assert left_first.expression == right_first.expression
    assert left_first.scalar_multiplications == right_first.scalar_multiplications == 7020
    assert left_first.peak_workspace_elements == 240
    assert right_first.peak_workspace_elements == 180
    arrays = [np.ones((a, b)) for a, b in zip(SHAPE, SHAPE[1:])]
    left_run, right_run = execute(left_first, arrays), execute(right_first, arrays)
    assert np.array_equal(left_run.result, right_run.result)
    assert left_run.peak_workspace_elements == 240 and right_run.peak_workspace_elements == 180


def test_peak_is_sum_of_simultaneously_live_arrays_not_largest_intermediate():
    dims = [2, 7, 5, 11, 3]
    tree = Join(Join(Leaf(0), Leaf(1)), Join(Leaf(2), Leaf(3)))
    p = describe(dims, tree)
    assert p.peak_workspace_elements == 10 + 15 + 6 == 31
    run = execute(p, [np.ones((a, b)) for a, b in zip(dims, dims[1:])])
    assert max(e.elements for e in run.events) == 15
    assert max(e.live_elements for e in run.events) == 31
    assert np.array_equal(run.result, np.full((2, 3), 385.0))
    active = {}
    for event in run.events:
        if event.kind == 'allocate':
            assert event.label not in active
            active[event.label] = event.elements
        else:
            assert active.pop(event.label) == event.elements
        assert sum(active.values()) == event.live_elements
    assert active == {'0:4': 6}


def test_all_small_dimension_words_against_every_schedule():
    cases = schedules = 0
    for n in range(1, 6):
        for dims in product([1, 3], repeat=n + 1):
            schedules += check_exhaustive(dims)
            cases += 1
    assert cases == 124 and schedules == 15764


def test_larger_seeded_chains_against_exhaustive_schedule_enumeration():
    rng = random.Random(20261222)
    schedules = 0
    for _ in range(10):
        dims = [rng.randrange(1, 9) for _ in range(7)]
        schedules += check_exhaustive(dims)
    schedules += check_exhaustive([2, 7, 3, 5, 2, 8, 4, 3])
    assert schedules == 21888


def test_executed_values_match_python_integer_triple_loop_oracle():
    rng = random.Random(23)
    for _ in range(12):
        dims = [rng.randrange(1, 6) for _ in range(7)]
        integers = [[[rng.randrange(-2, 3) for _ in range(b)] for _ in range(a)]
                    for a, b in zip(dims, dims[1:])]
        expected = integer_product(integers)
        arrays = [np.array(a, dtype=np.float64) for a in integers]
        before = [a.copy() for a in arrays]
        for p in frontier(dims):
            run = execute(p, arrays, workspace_limit=p.peak_workspace_elements)
            assert np.array_equal(run.result, np.array(expected, dtype=np.float64))
            assert run.final_workspace_elements == dims[0] * dims[-1]
        assert all(np.array_equal(a, b) for a, b in zip(arrays, before))


def test_random_float_products_match_numpy_multi_dot_with_tolerance():
    rng = np.random.default_rng(7)
    arrays = [rng.standard_normal((a, b)) / np.sqrt(b) for a, b in zip(SHAPE, SHAPE[1:])]
    expected = np.linalg.multi_dot(arrays)
    for p in frontier(SHAPE):
        np.testing.assert_allclose(execute(p, arrays).result, expected, rtol=1e-12, atol=1e-12)


def test_dimension_scaling_has_quadratic_memory_and_cubic_work():
    base = (2, 12, 64, 2, 3, 20, 5)
    for scale in [2, 3]:
        assert pairs(frontier([scale * d for d in base])) == [
            (c * scale**3, m * scale**2) for c, m in pairs(frontier(base))]


@pytest.mark.parametrize('dims', [[], [2], [1] * 14, [0, 2], [257, 2], [True, 2], [2.0, 2], '23'])
def test_invalid_dimensions(dims):
    with pytest.raises(ValueError):
        frontier(dims)


def test_invalid_trees_cannot_reorder_duplicate_or_omit_inputs():
    bad = [Join(Leaf(1), Leaf(0)), Join(Leaf(0), Leaf(0)), Leaf(0),
           Join(Leaf(0), Leaf(1), 1), Join(Leaf(True), Leaf(1)),
           Join(Leaf(0), Join(Leaf(1), Leaf(2))), Join(Leaf(0), Leaf(-1))]
    for tree in bad:
        with pytest.raises(ValueError):
            measure([2, 3, 4], tree)


def test_invalid_runtime_inputs_are_rejected():
    p = frontier([2, 2, 2])[0]
    good = np.ones((2, 2))
    invalid = [np.ones((2, 3)), np.ones((2, 2), dtype=np.float32),
               np.full((2, 2), np.nan), np.full((2, 2), np.inf),
               np.ones((2, 4))[:, ::2]]
    for array in invalid:
        with pytest.raises(ValueError):
            execute(p, [good, array])
    with pytest.raises(ValueError, match='overlap'):
        execute(p, [good, good])
    with pytest.raises(ValueError, match='number'):
        execute(p, [good])


def test_budget_and_forged_metadata_are_rejected_before_output_allocation(monkeypatch):
    p = frontier([2, 3, 4])[0]
    arrays = [np.ones((2, 3)), np.ones((3, 4))]

    def forbidden(*args, **kwargs):
        raise AssertionError('output allocation or multiplication must not run')

    monkeypatch.setattr(np, 'empty', forbidden)
    monkeypatch.setattr(np, 'matmul', forbidden)
    with pytest.raises(ValueError, match='budget'):
        execute(p, arrays, workspace_limit=7)
    for fake in [replace(p, peak_workspace_elements=1), replace(p, scalar_multiplications=0),
                 replace(p, peak_workspace_elements=True)]:
        with pytest.raises(ValueError, match='metadata'):
            execute(fake, arrays)


def test_equal_work_and_workspace_do_not_guarantee_numerical_stability():
    left = describe([1, 1, 1, 1], Join(Join(Leaf(0), Leaf(1)), Leaf(2)))
    right = describe([1, 1, 1, 1], Join(Leaf(0), Join(Leaf(1), Leaf(2))))
    assert pairs([left]) == pairs([right]) == [(2, 2)]
    arrays = [np.array([[x]]) for x in [1e200, 1e200, 1e-200]]
    with pytest.raises(FloatingPointError):
        execute(left, arrays)
    assert np.isclose(execute(right, arrays).result[0, 0], 1e200, rtol=1e-14)


def test_deterministic_ties_and_invalid_selection():
    plans = frontier([2, 2, 2, 2])
    assert pairs(plans) == [(16, 8)] and plans == frontier([2, 2, 2, 2])
    for limit in [-1, True, 1.0]:
        with pytest.raises(ValueError):
            select_plan(plans, limit)
    with pytest.raises(ValueError):
        select_plan([])
    with pytest.raises(ValueError, match='same dimensions'):
        select_plan([plans[0], frontier([2, 3])[0]])
    with pytest.raises(ValueError, match='capped'):
        exhaustive_plans([2] * 9)
