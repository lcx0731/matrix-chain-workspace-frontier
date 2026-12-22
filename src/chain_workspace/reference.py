"""Exhaustive small-tree and arithmetic oracles; no Pareto DP is reused."""

from functools import lru_cache
from .model import Leaf, Join, dimensions
from .ledger import describe


@lru_cache(maxsize=None)
def _trees(start, stop):
    if stop - start == 1:
        return (Leaf(start),)
    return tuple(Join(left, right, first)
                 for split in range(start + 1, stop)
                 for left in _trees(start, split)
                 for right in _trees(split, stop)
                 for first in (True, False))


def exhaustive_plans(shape):
    """All parenthesizations AND depth-first child orders, capped at 7 matrices."""
    dims = dimensions(shape)
    if len(dims) > 8:
        raise ValueError('exhaustive reference is capped at 7 matrices')
    return tuple(describe(dims, tree) for tree in _trees(0, len(dims) - 1))


def nondominated_pairs(plans):
    """Quadratic pairwise dominance oracle, separate from sorted DP pruning."""
    pairs = {(p.scalar_multiplications, p.peak_workspace_elements) for p in plans}
    return sorted((c, m) for c, m in pairs
                  if not any(c2 <= c and m2 <= m and (c2, m2) != (c, m) for c2, m2 in pairs))


def integer_product(matrices):
    """Left-to-right Python-integer triple loops, for small exact test matrices."""
    result = [list(row) for row in matrices[0]]
    for right in matrices[1:]:
        result = [[sum(result[i][k] * right[k][j] for k in range(len(right)))
                   for j in range(len(right[0]))] for i in range(len(result))]
    return result
