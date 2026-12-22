# Matrix-chain workspace frontier

Choose how to multiply a short chain of dense matrices when both arithmetic
work and live intermediate storage matter. This project computes the complete
Pareto frontier of scalar multiplication count versus peak explicit array
payload, selects a plan under a hard workspace budget, and executes it with a
NumPy allocation/release trace. An exhaustive small-tree oracle independently
checks the planning recurrence.

The optimization is exact for the stated execution model. It does not optimize
wall-clock time, numerical accuracy, or total process memory. All example shapes
and matrix values are synthetic. No real workload or hardware benchmark is claimed.

![Matrix-chain workspace frontier](results/frontier.png)

## A concrete decision

For six matrices with dimensions `[5, 64, 12, 48, 8, 5, 3]`, the frontier is:

| Scalar multiplications | Peak workspace elements | Float64 workspace bytes |
| ---: | ---: | ---: |
| 6,264 | 228 | 1,824 |
| 7,020 | 180 | 1,440 |
| 9,036 | 156 | 1,248 |

A budget of 180 elements selects the middle plan. A budget of 179 selects the
last plan. Below 156, no plan in this model is feasible. The six inputs already
occupy 2,103 elements, excluded from the workspace budget. Including that fixed
payload gives modeled totals of 2,331, 2,283, and 2,259 elements. These totals
still exclude Python, allocator and BLAS overhead.

Evaluation order also matters within a fixed parenthesization. The middle
plan's root evaluates its right subtree first and peaks at 180 elements.
Evaluating its left subtree first uses the same 7,020 multiplications and the
same parentheses, but peaks at 240 elements.

## Reproduce

Python 3.11 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps .
python -m pip check
python -m pytest -q
chain-workspace-demo --output results
```

The demo writes a JSON report and PNG figure. GitHub Actions runs the tests
and example on Python 3.11 and 3.13. Planning uses standard-library integers;
execution uses NumPy float64. NumPy, Matplotlib and pytest versions are pinned
in `requirements.txt`. Floating-point discrepancies and plot rendering may
vary across platforms; integer planning objectives do not depend on BLAS.

```python
import numpy as np
from chain_workspace import frontier, select_plan
from chain_workspace.execute import execute

dims = [5, 64, 12, 48, 8, 5, 3]
plans = frontier(dims)
plan = select_plan(plans, workspace_limit=180)
assert plan.scalar_multiplications == 7020
assert plan.peak_workspace_elements == 180

arrays = [np.ones((a, b), dtype=np.float64) for a, b in zip(dims, dims[1:])]
run = execute(plan, arrays, workspace_limit=180)
assert run.result.shape == (5, 3)
assert run.peak_workspace_elements == 180
assert run.final_workspace_elements == 15
```

## Exactly what the budget counts

- All input matrices remain resident throughout execution; their payload is
  reported separately and excluded from the workspace cap.
- Each multiplication allocates a fresh dense output while both child results
  still exist. Intermediate child outputs are released immediately afterward.
- The final output **is included** in the workspace cap. For a one-matrix chain,
  the input is borrowed and returned directly, with zero new workspace.
- Execution is serial and depth-first. Either sibling subtree may run first,
  but the two subtrees are not interleaved or run concurrently.
- The model excludes recomputation, input disposal, in-place overwriting,
  matrix tiling, sparse structure, fusion and alternative multiplication kernels.

The executor records the `nbytes / 8` of every float64 output it allocates.
The live ledger models output payload lifetimes, **not measured RSS or reserved
allocator bytes**. BLAS may use additional packing buffers or threads, NumPy
may use internal temporaries, and input validation itself uses temporary
arrays. None of those are covered by this budget. The executor therefore does
not promise that an operating-system memory limit will be respected.

The peak is not the largest intermediate. For `(A0 @ A1) @ (A2 @ A3)` with
dimensions `[2, 7, 5, 11, 3]`, the two child outputs contain 10 and 15 elements
and the final output contains 6. All three are live during the final multiply:
the peak is **31**, although the largest single output has only 15 elements.

## Planning recurrence and why pruning is valid

A subproblem is a contiguous matrix interval. Each retained state records a
tree, work C, and peak workspace P. Its final output size S is fixed by its
interval; for a leaf, S=0 because that array is a resident input. Let S_L and
S_R be child workspace outputs and S_O the newly allocated parent output.

```text
C_parent = C_left + C_right + rows_left * shared_dimension * cols_right

P_left_first  = max(P_left,  S_left + P_right, S_left + S_right + S_output)
P_right_first = max(P_right, S_right + P_left,  S_left + S_right + S_output)
```

The planner considers every contiguous split, all pairs of retained child
states, and both evaluation orders. A state is discarded only if another has
no larger C or P and is strictly better in at least one objective. Equal
objective pairs retain one deterministic representative schedule.

Substitution is safe because a child interval's output size is fixed, and
both parent peak formulas are nondecreasing in each child peak. Replacing a
dominated child cannot improve any parent's objective pair. Induction over
interval length therefore gives the complete nondominated objective set for
this model. It does **not** retain every tied parenthesization: tied schedules
may have different numerical behavior or runtime.

With n matrices and at most F states in any interval, each split combines up
to 2F² states. Enumeration work is O(n³F²) before sorting/pruning; frontier
sizes are data-dependent, not assumed constant. This deliberately small
implementation accepts 1–12 matrices and dimensions in 1–256. It does not
truncate the frontier or replace an exact result with a heuristic.

Work means the classic count of scalar multiplications for a dense matrix
product; additions are not included. The objective is neither a precise
instruction count nor a throughput prediction. Faster kernels, cache behavior
and parallelism can change which plan is fastest on a particular machine.

## Independent checks and executable contracts

`ledger.measure` walks the selected schedule and explicitly maintains the set
of live output sizes. It does not use the planner's max recurrence. Before
execution, the input leaf order, dimensions, plan metadata and workspace cap
are checked. During execution, actual output sizes and releases must match
the simulated trace exactly.

`reference.exhaustive_plans` enumerates every parenthesization and both child
orders at every internal node, without Pareto pruning. It is capped at seven
matrices. A separate pairwise-dominance implementation computes its frontier.

The tests cover:

- All 124 dimension words in `{1,3}` for chains of one through five matrices,
  totaling 15,764 schedules, including every budget feasibility transition.
- Ten seeded six-matrix chains and one seven-matrix chain, totaling another
  21,888 schedules.
- Python-integer triple-loop products for small integer matrices, plus NumPy
  `multi_dot` comparisons for seeded floating-point matrices.
- Live-buffer sums, final-output accounting, evaluation order, dimensions and
  budget boundaries, forged cost metadata, invalid trees and input rejection.

The executor accepts finite, C-contiguous, nonoverlapping float64 arrays with
the planned shapes. Inputs are never modified. Negative budgets, booleans in
integer parameters, malformed trees, mismatched metadata and budget violations
are rejected. `select_plan` expects plans from the same computed frontier;
passing an arbitrary incomplete list does not establish global optimality.

## Synthetic experiment and interpretation

The featured six-matrix shape was deliberately selected to make the tradeoff
visible. A further 24 shape vectors are sampled with Python seed `20261222`,
using dimensions from `{2,3,5,8,12,20,32,48,64}`. All 25 cases have six matrices.
For each case, all 1,344 parenthesization/order schedules are measured, and the
complete frontier is compared with the dynamic program. Every frontier plan
is then executed on seeded Gaussian matrices, scaled by the square root of
each matrix's column count, and checked against NumPy `multi_dot`.

The committed run passes all 24 tests and checks 33,600 exhaustive schedules
across the 25 demo cases. It executes 36 frontier plans; nine cases have more
than one cost/workspace tradeoff point. The largest normalized NumPy discrepancy
in this run is approximately 5.71e-16. These observations describe only this
declared synthetic experiment.

The discrepancy reported is maximum absolute entrywise difference divided
by `max(1, maximum absolute reference entry)`. The synthetic acceptance tolerance
is 1e-12. This is an implementation comparison on these arrays, not a general
forward-error guarantee. JSON includes every frontier, the featured allocation
traces, the budget sweep, exact planning objectives and measured discrepancies.

Arithmetic/workspace optimality does not ensure numerical stability. For
three 1×1 matrices containing `1e200`, `1e200`, and `1e-200`, both associations
require two scalar multiplications and two workspace elements. Left association
overflows at its first product; right association returns a finite result near
`1e200`. The test suite and demo explicitly check this counterexample. The
executor raises on overflow or invalid arithmetic; it does not automatically
replan for stability, and underflow/rounding are still possible.

## Sources and layout

The classical matrix-chain work recurrence is described in
[Stony Brook's dynamic-programming notes](https://www3.cs.stonybrook.edu/~pramod.ganapathi/doc/algorithms/dynamicprogramming.html).
[NumPy's multi_dot documentation](https://numpy.org/doc/stable/reference/generated/numpy.linalg.multi_dot.html)
describes optimal parenthesization and the scalar multiplication cost model.
This project is an original educational implementation extending the stated
model with explicit live-output accounting, not a claim of a new optimization
algorithm. No source implementation or external dataset is copied.

- `model.py`: immutable trees, plan records, dimensions and leaf-order validation.
- `planner.py`: Pareto dynamic program and budget selection.
- `ledger.py`: independent allocation-event simulation.
- `execute.py`: NumPy execution and actual output-payload trace.
- `reference.py`: exhaustive schedules and Python-integer arithmetic oracle.
- `demo.py`: synthetic comparisons, JSON and figure.
- `tests/`: behavioral, exhaustive and numerical-limit checks.

Released under the [MIT License](LICENSE).
