"""Unit tests for Polytope geometry and HiGHS LP helpers."""
from __future__ import annotations

import numpy as np
import pytest

from gcsgc import Polytope


def test_aabb_and_containment() -> None:
    box = Polytope.from_aabb([[-1.0, 2.0], [0.0, 4.0]])
    assert box.dim == 2
    assert box.contains(np.array([0.5, 2.0]))
    assert not box.contains(np.array([2.5, 2.0]))

    lo, hi = box.aabb()
    np.testing.assert_allclose(lo, [-1.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(hi, [2.0, 4.0], atol=1e-7)

    center, radius = box.chebyshev_center()
    assert center is not None
    assert radius == pytest.approx(1.5, abs=1e-6)
    assert box.contains(center)


def test_intersection_and_expansion() -> None:
    left = Polytope.from_aabb([[0.0, 1.0], [0.0, 1.0]])
    right = Polytope.from_aabb([[1.0, 2.0], [0.0, 1.0]])

    # Exact shared facet has zero interior radius
    thin = left.intersect(right)
    c_thin, r_thin = thin.chebyshev_center()
    assert c_thin is not None
    assert r_thin == pytest.approx(0.0, abs=1e-9)

    # Expanding each by eps gives a slab of thickness 2*eps (radius = eps)
    eps = 1e-3
    slab = left.expand(eps).intersect(right.expand(eps))
    c_slab, r_slab = slab.chebyshev_center()
    assert c_slab is not None
    assert r_slab == pytest.approx(eps, abs=1e-6)


def test_distances_and_linear_extrema() -> None:
    p1 = Polytope.from_aabb([[0.0, 1.0], [0.0, 1.0]])
    p2 = Polytope.from_aabb([[3.0, 4.0], [0.0, 1.0]])

    assert p1.min_distance_to(p2) == pytest.approx(2.0, abs=1e-5)
    assert p1.max_distance_to(p2) == pytest.approx(np.hypot(4.0, 1.0), abs=1e-5)
    assert p1.min_distance_to(p1) == pytest.approx(0.0, abs=1e-6)

    c = np.array([2.0, -3.0])
    assert p1.min_linear(c) == pytest.approx(-3.0, abs=1e-6)
    assert p1.max_linear(c) == pytest.approx(2.0, abs=1e-6)
