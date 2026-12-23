"""End-to-end tests for GCSGCRoadmap, SLP representative graph, and GCSGCPlanner."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gcsgc import (
    CostNetwork,
    GCSGCParams,
    GCSGCPlanner,
    GCSGCRoadmap,
    LinearCostRegion,
    Polytope,
    decompose_relu_network,
    integrate_cost_polyline,
)


def _eggbox(q: np.ndarray) -> np.ndarray:
    return np.sin(q[..., 0]) * np.sin(q[..., 1]) + 1.25


def _four_corridors() -> list[Polytope]:
    return [
        Polytope.from_aabb([[-3.0, -0.8], [-3.0, 3.0]]),
        Polytope.from_aabb([[0.8, 3.0], [-3.0, 3.0]]),
        Polytope.from_aabb([[-3.0, 3.0], [0.8, 3.0]]),
        Polytope.from_aabb([[-3.0, 3.0], [-3.0, -0.8]]),
    ]


def _segment_is_collision_free(a: np.ndarray, b: np.ndarray, regions: list[Polytope]) -> bool:
    return any(r.contains(a, tol=1e-4) and r.contains(b, tol=1e-4) for r in regions)


def test_gcsgc_2d_eggbox_beats_shortest_path_and_roundtrips(tmp_path: Path) -> None:
    bounds = np.array([[-3.0, 3.0], [-3.0, 3.0]])
    cf = _four_corridors()

    net = CostNetwork.fit(_eggbox, bounds=bounds, hidden_sizes=(7, 7), n_samples=2000, steps=80, seed=0)
    decomp = decompose_relu_network(net, bounds=bounds)
    roadmap = GCSGCRoadmap.build(cf, decomp, facet_expansion=1e-4)

    init_edge_sum = sum(d["rep_cost"] for _, _, d in roadmap.graph.edges(data=True))
    roadmap.compute_representative_graph(max_iters=25)
    opt_edge_sum = sum(d["rep_cost"] for _, _, d in roadmap.graph.edges(data=True))
    assert opt_edge_sum <= init_edge_sum + 1e-6

    # Verify save / load roundtrip
    save_path = tmp_path / "roadmap.npz"
    roadmap.save(save_path)
    loaded = GCSGCRoadmap.load(save_path)
    assert loaded.num_regions == roadmap.num_regions
    assert loaded.num_vertices == roadmap.num_vertices
    assert loaded.num_edges == roadmap.num_edges

    q_start = np.array([-2.6, -2.6])
    q_goal = np.array([2.2, 2.2])

    planner = GCSGCPlanner(loaded, GCSGCParams(alpha=1.05, k_paths=400, seed=0))
    traj = planner.add_start(q_start).add_goal(q_goal).solve(true_cost_fn=_eggbox)

    np.testing.assert_allclose(traj.waypoints[0], q_start, atol=1e-6)
    np.testing.assert_allclose(traj.waypoints[-1], q_goal, atol=1e-6)
    assert traj.relaxed_cost <= traj.linear_cost + 1e-3

    # Every trajectory segment must remain inside a collision-free polytope
    for a, b in zip(traj.waypoints[:-1], traj.waypoints[1:]):
        assert _segment_is_collision_free(a, b, cf)

    # Compare against shortest path around the central obstacle
    # Shortest collision-free polyline goes through (-0.8, 0.8) or (0.8, -0.8)
    short_a = np.array([q_start, [-0.8, 0.8], q_goal])
    short_b = np.array([q_start, [0.8, -0.8], q_goal])
    short_cost = min(integrate_cost_polyline(short_a, _eggbox), integrate_cost_polyline(short_b, _eggbox))
    assert traj.cost < short_cost

    # Verify arc-length interpolation
    mid = traj.evaluate(0.5)
    assert mid.shape == (2,)
    np.testing.assert_allclose(traj.evaluate(0.0), q_start, atol=1e-6)
    np.testing.assert_allclose(traj.evaluate(1.0), q_goal, atol=1e-6)


def test_gcsgc_direct_segment_and_3d_sanity() -> None:
    bounds = np.array([[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]])
    cf = [Polytope.from_aabb(bounds)]

    # Positive ridge along x = 0: cost is high near x=0, low for |x| large
    ridge = lambda q: 0.5 + 2.0 * np.exp(-4.0 * q[..., 0] ** 2)
    net = CostNetwork.fit(ridge, bounds=bounds, hidden_sizes=(5,), n_samples=1200, steps=60, seed=1)
    decomp = decompose_relu_network(net, bounds=bounds)
    roadmap = GCSGCRoadmap.build(cf, decomp, facet_expansion=1e-4)
    roadmap.compute_representative_graph(max_iters=15)

    q_s = np.array([-0.8, -0.8, -0.8])
    q_g = np.array([0.8, 0.8, 0.8])
    traj = GCSGCPlanner(roadmap, GCSGCParams(alpha=1.05, k_paths=200, seed=0)).add_start(q_s).add_goal(q_g).solve()
    np.testing.assert_allclose(traj.waypoints[0], q_s, atol=1e-6)
    np.testing.assert_allclose(traj.waypoints[-1], q_g, atol=1e-6)
    assert traj.cost > 0.0
    assert traj.length >= float(np.linalg.norm(q_g - q_s)) - 1e-6


def test_hyperplane_adjacency_rejects_corner_only_touches() -> None:
    # 2x2 grid of cost regions meeting at origin (0, 0):
    # True shared facets = 4 (N-S on left/right, E-W on top/bottom).
    # Diagonal quadrants only touch at the 0-D corner (0, 0) and must NOT form vertices.
    bounds = np.array([[-1.0, 1.0], [-1.0, 1.0]])
    cf = [Polytope.from_aabb(bounds)]
    quads = [
        ([[-1.0, 0.0], [-1.0, 0.0]], np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([0.0, 0.0])),
        ([[0.0, 1.0], [-1.0, 0.0]], np.array([[-1.0, 0.0], [0.0, 1.0]]), np.array([0.0, 0.0])),
        ([[-1.0, 0.0], [0.0, 1.0]], np.array([[1.0, 0.0], [0.0, -1.0]]), np.array([0.0, 0.0])),
        ([[0.0, 1.0], [0.0, 1.0]], np.array([[-1.0, 0.0], [0.0, -1.0]]), np.array([0.0, 0.0])),
    ]
    cost_regions = [
        LinearCostRegion(
            polytope=Polytope.from_aabb(box),
            p=np.zeros(2),
            o=1.0,
            witness=np.mean(box, axis=1),
            activation_A=act_A,
            activation_b=act_b,
        )
        for box, act_A, act_b in quads
    ]
    roadmap = GCSGCRoadmap.build(cf, cost_regions, facet_expansion=1e-2)
    assert roadmap.num_regions == 4
    assert roadmap.num_vertices == 4
    assert roadmap.num_edges == 4

