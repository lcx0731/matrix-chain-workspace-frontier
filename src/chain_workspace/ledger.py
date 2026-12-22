"""Allocation-event simulation, independent of the planner's max recurrence."""

from .model import Leaf, Plan, Event, Measurement, dimensions, spans


def measure(shape, tree):
    dims = dimensions(shape)
    ranges = spans(dims, tree)
    active = {}
    events = []
    peak = cost = 0

    def visit(node):
        nonlocal peak, cost
        if type(node) is Leaf:
            return None
        if node.left_first:
            left, right = visit(node.left), visit(node.right)
        else:
            right, left = visit(node.right), visit(node.left)
        i, j = ranges[id(node)]
        k = ranges[id(node.left)][1]
        label = f'{i}:{j}'
        size = dims[i] * dims[j]
        active[label] = size
        live = sum(active.values())
        peak = max(peak, live)
        events.append(Event('allocate', label, size, live))
        cost += dims[i] * dims[k] * dims[j]
        for child in (left, right):
            if child is not None:
                released = active.pop(child)
                events.append(Event('release', child, released, sum(active.values())))
        return label

    visit(tree)
    return Measurement(cost, peak, sum(active.values()), tuple(events))


def describe(shape, tree):
    dims = dimensions(shape)
    result = measure(dims, tree)
    return Plan(dims, tree, result.scalar_multiplications, result.peak_workspace_elements)
