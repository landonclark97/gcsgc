"""2-D Eggbox nonconvex trajectory planning example (reproducing Paper Section V-A)."""
from __future__ import annotations

import numpy as np

from gcsgc import (
    CostNetwork,
    GCSGCParams,
    GCSGCPlanner,
    GCSGCRoadmap,
    Polytope,
    decompose_relu_network,
    integrate_cost_polyline,
)


def eggbox_cost(q: np.ndarray) -> np.ndarray:
    """Nonconvex eggbox cost from Paper Fig. 2: f(q1, q2) = sin(q1) * sin(q2) + 1.25."""
    return np.sin(q[..., 0]) * np.sin(q[..., 1]) + 1.25


def make_four_box_free_space() -> list[Polytope]:
    """Four overlapping collision-free polytopes around a central obstacle [-0.9, 0.9]^2."""
    return [
        Polytope.from_aabb([[-3.0, -0.9], [-3.0, 3.0]]),  # left corridor
        Polytope.from_aabb([[0.9, 3.0], [-3.0, 3.0]]),    # right corridor
        Polytope.from_aabb([[-3.0, 3.0], [0.9, 3.0]]),    # top corridor
        Polytope.from_aabb([[-3.0, 3.0], [-3.0, -0.9]]),  # bottom corridor
    ]


def main() -> None:
    bounds = np.array([[-3.0, 3.0], [-3.0, 3.0]])
    collision_free = make_four_box_free_space()

    print("1) Training ReLU cost network on 2-D eggbox...")
    cost_net = CostNetwork.fit(
        eggbox_cost,
        bounds=bounds,
        hidden_sizes=(7, 7),
        n_samples=3000,
        optimizer="lbfgs",
        steps=100,
        seed=0,
    )
    rng = np.random.default_rng(1)
    test_pts = rng.uniform(bounds[:, 0], bounds[:, 1], size=(500, 2))
    mae = float(np.mean(np.abs(cost_net.predict(test_pts) - eggbox_cost(test_pts))))
    print(f"   Cost network MAE: {mae:.4f}")

    print("2) Enumerating exact ReLU linear-cost regions (persistent HiGHS DFS)...")
    decomp = decompose_relu_network(cost_net, bounds=bounds)
    recon_err = decomp.max_reconstruction_error(cost_net, test_pts[:200])
    print(
        f"   Found {len(decomp)} linear-cost regions in {decomp.stats['seconds']:.3f}s "
        f"(LP solves={decomp.stats['lp_solves']}, witness reuses={decomp.stats['witness_reuses']}, "
        f"max recon err={recon_err:.2e})"
    )

    print("3) Building collision-free linear-cost GCS roadmap & SLP representative graph...")
    roadmap = GCSGCRoadmap.build(collision_free, decomp, facet_expansion=1e-4)
    roadmap.compute_representative_graph()
    print(
        f"   Roadmap: {roadmap.num_regions} CF linear-cost regions, "
        f"{roadmap.num_vertices} vertices, {roadmap.num_edges} edges "
        f"(build {roadmap.stats['build_seconds']:.3f}s, SLP {roadmap.stats['rep_graph_seconds']:.3f}s)"
    )

    # Compare GCSGC vs. uniform-cost (shortest-distance) GCS on a cross-domain query
    q_start = np.array([-2.5, -2.5])
    q_goal = np.array([2.0, 2.0])

    print("4) Solving online GCSGC query with graph preprocessing (alpha=1.02)...")
    planner = GCSGCPlanner(roadmap, GCSGCParams(alpha=1.02, k_paths=500, seed=0))
    planner.add_start(q_start).add_goal(q_goal)
    traj = planner.solve(true_cost_fn=eggbox_cost)

    # Shortest-distance baseline (constant cost c(q) = 1.0)
    unit_regions = [
        type(decomp.regions[0])(
            polytope=Polytope.from_aabb(bounds),
            p=np.zeros(2),
            o=1.0,
            witness=np.zeros(2),
        )
    ]
    dist_roadmap = GCSGCRoadmap.build(collision_free, unit_regions, facet_expansion=0.0)
    dist_roadmap.compute_representative_graph()
    dist_planner = GCSGCPlanner(dist_roadmap, GCSGCParams(preprocess=False, seed=0))
    dist_planner.add_start(q_start).add_goal(q_goal)
    dist_traj = dist_planner.solve(true_cost_fn=eggbox_cost)

    print(
        f"   GCSGC:             true eggbox cost = {traj.cost:.3f}, "
        f"length = {traj.length:.3f}, time = {traj.total_time:.3f}s "
        f"(pruned {traj.stats['pruned_vertices']}v / {traj.stats['pruned_edges']}e)"
    )
    print(
        f"   Shortest-distance: true eggbox cost = {dist_traj.cost:.3f}, "
        f"length = {dist_traj.length:.3f}"
    )
    print(f"   Cost reduction vs. shortest-distance: {100.0 * (dist_traj.cost - traj.cost) / dist_traj.cost:.1f}%")


if __name__ == "__main__":
    main()
