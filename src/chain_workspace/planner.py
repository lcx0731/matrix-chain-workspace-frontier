"""Exact two-objective dynamic programming over ordered matrix chains."""

from dataclasses import dataclass
from .model import Leaf, Join, Plan, dimensions, budget, expression


@dataclass(frozen=True)
class _State:
    cost: int
    peak: int
    tree: Leaf | Join


def _prune(states):
    # Sorted cost, then peak: retain only strictly improving peak values.
    # Equal objective pairs keep one deterministic schedule, not every tree.
    ordered = sorted(states, key=lambda s: (s.cost, s.peak, expression(s.tree, schedule=True)))
    result = []
    best_peak = None
    for state in ordered:
        if best_peak is None or state.peak < best_peak:
            result.append(state)
            best_peak = state.peak
    return tuple(result)


def frontier(shape):
    """Nondominated (scalar multiplications, peak live workspace) plans.

    Inputs stay resident and are excluded. Every internal node gets a fresh
    output before either child output is released. No recomputation, overlap,
    in-place kernels, or interleaving between sibling subtrees is allowed.
    """
    dims = dimensions(shape)
    n = len(dims) - 1
    table = {(i, i + 1): (_State(0, 0, Leaf(i)),) for i in range(n)}
    for length in range(2, n + 1):
        for start in range(n - length + 1):
            stop = start + length
            states = []
            output_size = dims[start] * dims[stop]
            for split in range(start + 1, stop):
                left_size = 0 if split - start == 1 else dims[start] * dims[split]
                right_size = 0 if stop - split == 1 else dims[split] * dims[stop]
                multiply_cost = dims[start] * dims[split] * dims[stop]
                combine_peak = left_size + right_size + output_size
                for left in table[start, split]:
                    for right in table[split, stop]:
                        cost = left.cost + right.cost + multiply_cost
                        peak_lr = max(left.peak, left_size + right.peak, combine_peak)
                        peak_rl = max(right.peak, right_size + left.peak, combine_peak)
                        states.append(_State(cost, peak_lr, Join(left.tree, right.tree, True)))
                        states.append(_State(cost, peak_rl, Join(left.tree, right.tree, False)))
            table[start, stop] = _prune(states)
    return tuple(Plan(dims, s.tree, s.cost, s.peak) for s in table[0, n])


def select_plan(plans, workspace_limit=None):
    """Choose minimum arithmetic work from a computed frontier under a hard cap."""
    budget(workspace_limit)
    plans = tuple(plans)
    if not plans or any(type(p) is not Plan for p in plans):
        raise ValueError('provide a nonempty sequence of Plans')
    if any(p.dimensions != plans[0].dimensions for p in plans):
        raise ValueError('plans must refer to the same dimensions')
    feasible = [p for p in plans if workspace_limit is None or p.peak_workspace_elements <= workspace_limit]
    if not feasible:
        minimum = min(p.peak_workspace_elements for p in plans)
        raise ValueError(f'no feasible plan: minimum modeled workspace is {minimum} elements')
    return min(feasible, key=lambda p: (p.scalar_multiplications, p.peak_workspace_elements, p.schedule))
