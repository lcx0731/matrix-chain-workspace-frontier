"""Execute a validated plan and record the live NumPy output payloads."""

from dataclasses import dataclass
import numpy as np

from .model import Leaf, Plan, Event, dimensions, spans, budget
from .ledger import measure


@dataclass
class Execution:
    result: np.ndarray
    events: tuple[Event, ...]
    peak_workspace_elements: int
    input_elements: int
    final_workspace_elements: int


def execute(plan, arrays, *, workspace_limit=None):
    """Allocate each float64 output before matmul; then release child outputs.

    The budget controls this explicit array-payload model, not OS/BLAS memory.
    All inputs must already be finite, C-contiguous, nonoverlapping float64
    arrays. No input is modified. A one-matrix chain returns its borrowed input.
    """
    if type(plan) is not Plan:
        raise ValueError('expected a Plan')
    dims = dimensions(plan.dimensions)
    expected = measure(dims, plan.tree)
    if (type(plan.scalar_multiplications) is not int or type(plan.peak_workspace_elements) is not int
            or plan.scalar_multiplications != expected.scalar_multiplications
            or plan.peak_workspace_elements != expected.peak_workspace_elements):
        raise ValueError('plan metadata disagrees with its allocation schedule')
    budget(workspace_limit)
    if workspace_limit is not None and expected.peak_workspace_elements > workspace_limit:
        raise ValueError('plan exceeds the modeled workspace budget')
    arrays = tuple(arrays)
    if len(arrays) != len(dims) - 1:
        raise ValueError('wrong number of input arrays')
    for i, array in enumerate(arrays):
        if (type(array) is not np.ndarray or array.dtype != np.dtype('float64')
                or array.shape != (dims[i], dims[i + 1]) or not array.flags.c_contiguous
                or not np.isfinite(array).all()):
            raise ValueError('inputs must be finite C-contiguous float64 matrices with the planned shapes')
        if any(np.shares_memory(array, previous) for previous in arrays[:i]):
            raise ValueError('input arrays must not overlap in memory')
    ranges = spans(dims, plan.tree)
    active = {}
    events = []
    peak = 0

    def visit(node):
        nonlocal peak
        if type(node) is Leaf:
            return arrays[node.index], None
        if node.left_first:
            left, left_token = visit(node.left)
            right, right_token = visit(node.right)
        else:
            right, right_token = visit(node.right)
            left, left_token = visit(node.left)
        start, stop = ranges[id(node)]
        output = np.empty((left.shape[0], right.shape[1]), dtype=np.float64)
        token = f'{start}:{stop}'
        size = output.nbytes // np.dtype('float64').itemsize
        active[token] = size
        live = sum(active.values())
        peak = max(peak, live)
        events.append(Event('allocate', token, size, live))
        if workspace_limit is not None and live > workspace_limit:
            raise AssertionError('actual explicit output payload exceeds planned budget')
        with np.errstate(over='raise', invalid='raise'):
            np.matmul(left, right, out=output)
        # Delete this frame's array references before recording each release.
        del left
        if left_token is not None:
            released = active.pop(left_token)
            events.append(Event('release', left_token, released, sum(active.values())))
        del right
        if right_token is not None:
            released = active.pop(right_token)
            events.append(Event('release', right_token, released, sum(active.values())))
        return output, token

    result, _ = visit(plan.tree)
    if tuple(events) != expected.events or peak != expected.peak_workspace_elements:
        raise AssertionError('executed allocation trace disagrees with independent simulation')
    return Execution(result, tuple(events), peak, sum(a.size for a in arrays), sum(active.values()))
