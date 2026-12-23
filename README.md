# GCSGC — Graph of Convex Sets with General Costs

A Python package and official codebase for the IEEE Transactions on Robotics (T-RO) paper *"Plan Optimal Collision-Free Trajectories With Nonconvex Cost Functions Using Graphs of Convex Sets."*

> C. L. Clark and B. Xie, *"Plan Optimal Collision-Free Trajectories With Nonconvex Cost Functions Using Graphs of Convex Sets,"* **IEEE Transactions on Robotics**, vol. 41, pp. 5604–5623, 2025. DOI: `10.1109/TRO.2025.3610175`

## Method Overview

1. **Exact ReLU linear-cost partitioning**: Approximate any nonconvex positive configuration cost $c(\mathbf{q}) > 0$ with a ReLU MLP and enumerate all exact affine-cost polytopes $\mathcal{H}_i$ via incremental HiGHS LP depth-first search with Chebyshev interior checks and witness reuse.
2. **Collision-free linear-cost graph**: Intersect $\mathcal{H}_i$ with collision-free polytopes $\mathcal{Q}_j$ and discover exact $(n-1)$-dimensional shared-facet vertices via canonical hyperplane-bucket adjacency, precomputing tight offline McCormick edge-cost bounds for all interior edges.
3. **Offline representative graph (SLP)**: Minimize collective edge costs over all graph vertices via trust-region sequential linear programming (Eq. 29) to obtain heuristic edge costs.
4. **Online graph preprocessing**: Given $(\mathbf{q}_s, \mathbf{q}_g)$, compute cost-to-go with zero-copy Dijkstra and sample $k$ acyclic directed paths within tolerance $\alpha \, C_{\min}$ (Eqs. 30–31) to remove cycles and high-cost branches.
5. **McCormick-relaxed GCS**: Convexify the bilinear edge costs $\ell_e(\mathbf{q}_e, \mathbf{q}'_e) = \bigl(\tfrac{1}{2}\mathbf{p}_e^\top(\mathbf{q}_e + \mathbf{q}'_e) + o_e\bigr)\|\mathbf{q}_e - \mathbf{q}'_e\|_2$ via perspective McCormick envelopes (Eq. 27), round candidate region paths, and refine each path via Eq. (28).

## Installation

```bash
pip install -e .
# Optional: MOSEK solver / matplotlib / pytest
pip install -e ".[mosek,plot,dev]"
```

## Quickstart

```python
import numpy as np
from gcsgc import (
    Polytope,
    CostNetwork,
    decompose_relu_network,
    GCSGCRoadmap,
    GCSGCPlanner,
    GCSGCParams,
)

# Nonconvex 2-D eggbox cost function
def eggbox_cost(q: np.ndarray) -> np.ndarray:
    return np.sin(q[..., 0]) * np.sin(q[..., 1]) + 1.25

bounds = np.array([[-3.0, 3.0], [-3.0, 3.0]])
collision_free_regions = [Polytope.from_aabb(bounds)]  # or any collision-free polytopes

# 1) Fit a ReLU MLP and decompose into exact affine-cost regions
cost_net = CostNetwork.fit(eggbox_cost, bounds=bounds, hidden_sizes=(7, 7, 7))
cost_regions = decompose_relu_network(cost_net, bounds=bounds)

# 2) Offline: build collision-free linear-cost GCS (with offline McCormick bounds) + SLP representative graph
roadmap = GCSGCRoadmap.build(collision_free_regions, cost_regions)
roadmap.compute_representative_graph()
roadmap.save("eggbox_roadmap.npz")

# 3) Online: prune cycles/high-cost paths + solve McCormick-relaxed GCS
params = GCSGCParams(alpha=1.02, k_paths=1000, rounding_strategy="random_forward")
planner = GCSGCPlanner(roadmap, params)
planner.add_start(np.array([-2.8, -2.8]))
planner.add_goal(np.array([2.5, 2.5]))
trajectory = planner.solve(true_cost_fn=eggbox_cost)

print(f"Waypoints: {trajectory.waypoints.shape}, Cost: {trajectory.cost:.4f}, Time: {trajectory.total_time:.3f}s")
```

## Running the 2-D Eggbox Example & Tests

```bash
python examples/eggbox_2d.py
pytest
```

## Citation

```bibtex
@article{clark2025gcsgc,
  author  = {Clark, Charles L. and Xie, Biyun},
  title   = {Plan Optimal Collision-Free Trajectories With Nonconvex Cost Functions Using Graphs of Convex Sets},
  journal = {IEEE Transactions on Robotics},
  volume  = {41},
  pages   = {5604--5623},
  year    = {2025},
  doi     = {10.1109/TRO.2025.3610175}
}
```
