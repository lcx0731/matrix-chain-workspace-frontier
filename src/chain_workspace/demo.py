"""Declared synthetic chains, exhaustive references, and NumPy execution audits."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import random

import numpy as np

from . import Leaf, Join, frontier, select_plan, describe
from .execute import execute
from .reference import exhaustive_plans, nondominated_pairs


FEATURED = (5, 64, 12, 48, 8, 5, 3)


def plan_record(plan):
    return {'scalar_multiplications': plan.scalar_multiplications,
            'peak_workspace_elements': plan.peak_workspace_elements,
            'peak_workspace_bytes_float64': 8 * plan.peak_workspace_elements,
            'expression': plan.expression, 'schedule': plan.schedule}


def experiment():
    rng = random.Random(20261222)
    shapes = [FEATURED] + [tuple(rng.choice([2, 3, 5, 8, 12, 20, 32, 48, 64]) for _ in range(7))
                           for _ in range(24)]
    numeric_rng = np.random.default_rng(20261222)
    rows = []
    enumerated = executed = 0
    maximum_error = 0.0
    featured_arrays = None
    for case_id, dims in enumerate(shapes):
        plans = frontier(dims)
        all_plans = exhaustive_plans(dims)
        observed = [(p.scalar_multiplications, p.peak_workspace_elements) for p in plans]
        if observed != nondominated_pairs(all_plans):
            raise AssertionError('Pareto dynamic program disagrees with exhaustive reference')
        enumerated += len(all_plans)
        arrays = [numeric_rng.standard_normal((a, b)) / np.sqrt(b) for a, b in zip(dims, dims[1:])]
        reference = np.linalg.multi_dot(arrays)
        results = []
        for plan in plans:
            run = execute(plan, arrays, workspace_limit=plan.peak_workspace_elements)
            error = float(np.max(np.abs(run.result - reference)) / max(1.0, float(np.max(np.abs(reference)))))
            if error > 1e-12:
                raise AssertionError('NumPy product discrepancy exceeds the synthetic comparison tolerance')
            maximum_error = max(maximum_error, error)
            executed += 1
            results.append({**plan_record(plan), 'normalized_max_abs_numpy_discrepancy': error,
                            'final_workspace_elements': run.final_workspace_elements})
        rows.append({'case_id': case_id, 'dimensions': dims,
                     'input_elements': sum(a * b for a, b in zip(dims, dims[1:])),
                     'enumerated_schedules': len(all_plans), 'frontier': results})
        if case_id == 0:
            featured_arrays = arrays

    plans = frontier(FEATURED)
    right_first = plans[1]
    left_first = describe(FEATURED, replace(right_first.tree, left_first=True))
    left_run = execute(left_first, featured_arrays)
    right_run = execute(right_first, featured_arrays)
    np.testing.assert_array_equal(left_run.result, right_run.result)
    budget_rows = []
    for limit in range(150, 246):
        try:
            selected = select_plan(plans, limit)
            budget_rows.append({'budget_elements': limit, 'feasible': True, **plan_record(selected)})
        except ValueError:
            budget_rows.append({'budget_elements': limit, 'feasible': False})

    unstable = describe([1, 1, 1, 1], Join(Join(Leaf(0), Leaf(1)), Leaf(2)))
    finite = describe([1, 1, 1, 1], Join(Leaf(0), Join(Leaf(1), Leaf(2))))
    scalar_arrays = [np.array([[x]]) for x in [1e200, 1e200, 1e-200]]
    did_overflow = False
    try:
        execute(unstable, scalar_arrays)
    except FloatingPointError:
        did_overflow = True
    if not did_overflow:
        raise AssertionError('expected the deliberate intermediate-overflow counterexample')
    finite_value = float(execute(finite, scalar_arrays).result[0, 0])
    if not np.isclose(finite_value, 1e200, rtol=1e-14):
        raise AssertionError('right-associated scalar reference failed')
    return {
        'data': 'Synthetic shapes and seeded Gaussian arrays; no external data or throughput measurements',
        'seed': 20261222,
        'model': 'Resident input payload excluded; fresh internal outputs including final output; serial depth-first execution',
        'cases': rows,
        'featured_all_schedule_objective_pairs': sorted(set((p.scalar_multiplications, p.peak_workspace_elements)
                                                          for p in exhaustive_plans(FEATURED))),
        'budget_sweep': budget_rows,
        'evaluation_order': {
            'left_first': {**plan_record(left_first), 'events': [asdict(e) for e in left_run.events]},
            'right_first': {**plan_record(right_first), 'events': [asdict(e) for e in right_run.events]},
        },
        'numerical_limit': {'left_overflowed': did_overflow, 'right_result': finite_value,
                            'both_scalar_multiplications': 2, 'both_peak_workspace_elements': 2},
        'summary': {'chain_cases': len(rows), 'exhaustively_measured_schedules': enumerated,
                    'executed_frontier_plans': executed,
                    'cases_with_cost_workspace_tradeoff': sum(len(row['frontier']) > 1 for row in rows),
                    'maximum_normalized_numpy_discrepancy': maximum_error}
    }


def plot_report(report, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    fig.suptitle('Matrix-chain work and live workspace: explicit tradeoffs', fontsize=15)
    featured = report['cases'][0]
    candidates = featured['frontier']
    ax = axes[0, 0]
    all_pairs = report['featured_all_schedule_objective_pairs']
    ax.scatter([m for c, m in all_pairs], [c for c, m in all_pairs], s=15, color='#94a3b8', alpha=.65,
               label='All distinct schedule objective pairs')
    ax.plot([p['peak_workspace_elements'] for p in candidates],
            [p['scalar_multiplications'] for p in candidates], 'o-', color='#0f766e', label='Pareto frontier')
    ax.set(xlabel='Peak workspace (float64 elements)', ylabel='Scalar multiplications (log scale)',
           yscale='log', title='All 1,344 schedules, one six-matrix chain')
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0, 1]
    feasible = [r for r in report['budget_sweep'] if r['feasible']]
    ax.step([r['budget_elements'] for r in feasible], [r['scalar_multiplications'] for r in feasible],
            where='post', color='#0f766e')
    ax.axvspan(150, 156, color='#fed7aa', alpha=.8, label='Infeasible below 156')
    for p in candidates:
        ax.plot(p['peak_workspace_elements'], p['scalar_multiplications'], 'o', color='#c2410c')
    ax.set(xlim=(150, 245), xlabel='Hard workspace budget (elements)', ylabel='Minimum scalar multiplications',
           title='Budget transitions select different plans')
    ax.legend(frameon=False, fontsize=8, loc='upper right')

    ax = axes[1, 0]
    for name, color in [('left_first', '#c2410c'), ('right_first', '#0f766e')]:
        row = report['evaluation_order'][name]
        live = [0] + [e['live_elements'] for e in row['events']]
        ax.step(range(len(live)), live, where='post', color=color,
                label=f"{name.replace('_', ' ')}: peak {row['peak_workspace_elements']}")
    ax.axhline(180, linestyle='--', color='#64748b', linewidth=1)
    ax.set(xlabel='Allocation/release event index', ylabel='Live workspace elements',
           title='Same parentheses and work; different child order')
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1, 1]
    baseline = featured['input_elements']
    x = range(len(candidates))
    workspace = [p['peak_workspace_elements'] for p in candidates]
    ax.bar(x, [baseline] * len(candidates), color='#cbd5e1', label='Resident input payload')
    ax.bar(x, workspace, bottom=baseline, color='#0f766e', label='Peak explicit output payload')
    for i, m in enumerate(workspace):
        ax.text(i, baseline + m + 35, str(baseline + m), ha='center', fontsize=9)
    ax.set(xticks=list(x), xticklabels=[str(p['scalar_multiplications']) for p in candidates],
           xlabel='Plan work (scalar multiplications)', ylabel='Modeled payload elements',
           ylim=(0, (baseline + max(workspace)) * 1.3), title='Workspace savings exclude a fixed input baseline')
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    fig.savefig(output / 'frontier.png', dpi=160, metadata={'Software': 'matrix chain workspace demo'})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    report = experiment()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    plot_report(report, args.output)
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
