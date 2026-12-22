"""Small, immutable matrix-chain descriptions and strict shape contracts."""

from __future__ import annotations
from dataclasses import dataclass


def dimensions(values):
    if type(values) not in (tuple, list) or not 2 <= len(values) <= 13:
        raise ValueError('provide 2..13 dimensions for a chain of 1..12 matrices')
    if any(type(d) is not int or not 1 <= d <= 256 for d in values):
        raise ValueError('dimensions must be Python integers in 1..256')
    return tuple(values)


def budget(value):
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError('workspace budget must be a nonnegative Python integer or None')
    return value


@dataclass(frozen=True)
class Leaf:
    index: int


@dataclass(frozen=True)
class Join:
    left: Leaf | Join
    right: Leaf | Join
    left_first: bool = True


Tree = Leaf | Join


def expression(tree, *, schedule=False):
    if isinstance(tree, Leaf):
        return f'A{tree.index}'
    tag = ('L' if tree.left_first else 'R') if schedule else ''
    return f'{tag}({expression(tree.left, schedule=schedule)} @ {expression(tree.right, schedule=schedule)})'


def spans(dims, tree):
    """Validate exactly the original ordered leaf sequence, with bounded depth."""
    dims = dimensions(dims)
    result = {}
    visited = 0

    def visit(node):
        nonlocal visited
        visited += 1
        if visited > 2 * (len(dims) - 1) - 1:
            raise ValueError('tree has too many nodes for this chain')
        if type(node) is Leaf:
            if type(node.index) is not int or not 0 <= node.index < len(dims) - 1:
                raise ValueError('invalid leaf index')
            interval = (node.index, node.index + 1)
        elif type(node) is Join and type(node.left_first) is bool:
            left, right = visit(node.left), visit(node.right)
            if left[1] != right[0]:
                raise ValueError('tree must preserve adjacent matrix order')
            interval = (left[0], right[1])
        else:
            raise ValueError('invalid tree node or evaluation-order flag')
        result[id(node)] = interval
        return interval

    if visit(tree) != (0, len(dims) - 1):
        raise ValueError('tree must cover the complete matrix chain')
    return result


@dataclass(frozen=True)
class Plan:
    dimensions: tuple[int, ...]
    tree: Tree
    scalar_multiplications: int
    peak_workspace_elements: int

    @property
    def expression(self):
        return expression(self.tree)

    @property
    def schedule(self):
        return expression(self.tree, schedule=True)


@dataclass(frozen=True)
class Event:
    kind: str
    label: str
    elements: int
    live_elements: int


@dataclass(frozen=True)
class Measurement:
    scalar_multiplications: int
    peak_workspace_elements: int
    final_workspace_elements: int
    events: tuple[Event, ...]
