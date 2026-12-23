"""Online GCSGC planner: Dijkstra/Boltzmann graph pruning + McCormick-relaxed GCS."""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Callable, Hashable

import cvxpy as cp
import networkx as nx
import numpy as np

from .polytope import Polytope, batch_aabbs, batch_linear_extrema
from .roadmap import GCSGCRoadmap, edge_cost

_START_NODE = "__start__"
_GOAL_NODE = "__goal__"

# 8-point Gauss-Legendre nodes and weights on [0, 1] for evaluating arbitrary true_cost_fn
_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)
_GL_T = 0.5 * (_GL_X + 1.0)
_GL_WEIGHTS = 0.5 * _GL_W


def integrate_cost_polyline(
    waypoints: np.ndarray,
    cost_fn: Callable[[np.ndarray], np.ndarray],
) -> float:
    """Integrate a general configuration cost c(q) along a piecewise-linear trajectory (Eq. 13)."""
    pts = np.asarray(waypoints, dtype=float)
    if pts.ndim != 2 or len(pts) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        length = float(np.linalg.norm(b - a))
        if length <= 1e-12:
            continue
        samples = (1.0 - _GL_T)[:, None] * a[None, :] + _GL_T[:, None] * b[None, :]
        vals = np.asarray(cost_fn(samples), dtype=float).reshape(-1)
        total += length * float(np.dot(_GL_WEIGHTS, vals))
    return total


@dataclass
class GCSGCParams:
    """Configuration parameters for `GCSGCPlanner` (mirroring `numbotics` GCS params)."""

    alpha: float = 1.02
    k_paths: int = 1000
    preprocess: bool = True
    solver: str | None = None
    rounding_strategy: str = "random_forward"
    num_rounding_paths: int = 20
    seed: int | None = 0


@dataclass
class GCSGCTrajectory:
    """Solved collision-free trajectory and solve diagnostics."""

    waypoints: np.ndarray  # (M, n)
    vertex_path: list[Hashable]
    cost: float  # true_cost_fn integral if provided, else linear-region integral
    linear_cost: float  # exact integral under piecewise-linear ReLU cost model
    relaxed_cost: float  # lower-bound objective of Eq. (27)
    length: float  # Euclidean arc length
    preprocess_time: float
    solve_time: float
    stats: dict = field(default_factory=dict)

    @property
    def total_time(self) -> float:
        return self.preprocess_time + self.solve_time

    def evaluate(self, s: float | np.ndarray) -> np.ndarray:
        """Evaluate trajectory by normalized arc-length parameter s in [0, 1]."""
        seg_lens = np.linalg.norm(np.diff(self.waypoints, axis=0), axis=1)
        cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
        total_len = cum[-1]
        s_arr = np.asarray(s, dtype=float)
        scalar = s_arr.ndim == 0
        s_vals = np.clip(s_arr.reshape(-1), 0.0, 1.0)
        if total_len <= 1e-12:
            out = np.repeat(self.waypoints[0:1], len(s_vals), axis=0)
            return out[0] if scalar else out

        targets = s_vals * total_len
        out = np.empty((len(s_vals), self.waypoints.shape[1]), dtype=float)
        for idx, dist in enumerate(targets):
            seg = int(np.searchsorted(cum, dist, side="right")) - 1
            seg = max(0, min(seg, len(seg_lens) - 1))
            if seg_lens[seg] <= 1e-12:
                out[idx] = self.waypoints[seg]
            else:
                frac = (dist - cum[seg]) / seg_lens[seg]
                out[idx] = (1.0 - frac) * self.waypoints[seg] + frac * self.waypoints[seg + 1]
        return out[0] if scalar else out


def _choose_solver(requested: str | None) -> str:
    installed = set(cp.installed_solvers())
    if requested is not None:
        name = requested.upper()
        if name not in installed:
            raise ValueError(f"Requested solver '{requested}' is not installed (available: {sorted(installed)})")
        return name
    if "MOSEK" in installed:
        try:
            x = cp.Variable()
            cp.Problem(cp.Minimize(x), [x >= 0]).solve(solver="MOSEK")
            return "MOSEK"
        except Exception:
            pass
    if "CLARABEL" in installed:
        return "CLARABEL"
    if "ECOS" in installed:
        return "ECOS"
    return "SCS"


class GCSGCPlanner:
    """Online Graph of Convex Sets with General Costs planner (Paper Sections III-E & IV-C)."""

    def __init__(self, roadmap: GCSGCRoadmap, params: GCSGCParams | None = None) -> None:
        self.roadmap = roadmap
        self.params = GCSGCParams() if params is None else params
        if self.params.alpha < 1.0:
            raise ValueError("params.alpha must be >= 1.0")
        if self.params.k_paths < 1:
            raise ValueError("params.k_paths must be >= 1")

        self._q_start: np.ndarray | None = None
        self._q_goal: np.ndarray | None = None
        self._start_regions: list[int] = []
        self._goal_regions: list[int] = []
        self._solver_name: str | None = None
        self._lin_bound_cache: dict[tuple[int, int], tuple[float, float]] = {}
        self._dist_bound_cache: dict[tuple[int, int], tuple[float, float]] = {}

    def _find_containing_regions(self, q: np.ndarray, tol: float = 1e-6) -> list[int]:
        exact = [idx for idx, r in enumerate(self.roadmap.regions) if r.polytope.contains(q, tol=tol)]
        if exact:
            return exact
        return [idx for idx, r in enumerate(self.roadmap.regions) if r.expanded_polytope.contains(q, tol=tol)]

    def add_start(self, q_start: np.ndarray) -> "GCSGCPlanner":
        q = np.asarray(q_start, dtype=float).reshape(-1)
        if len(q) != self.roadmap.dim:
            raise ValueError(f"q_start dim ({len(q)}) does not match roadmap dim ({self.roadmap.dim})")
        regs = self._find_containing_regions(q)
        if not regs:
            raise ValueError("q_start does not lie inside any collision-free linear-cost region")
        self._q_start = q.copy()
        self._start_regions = regs
        return self

    def add_goal(self, q_goal: np.ndarray) -> "GCSGCPlanner":
        q = np.asarray(q_goal, dtype=float).reshape(-1)
        if len(q) != self.roadmap.dim:
            raise ValueError(f"q_goal dim ({len(q)}) does not match roadmap dim ({self.roadmap.dim})")
        regs = self._find_containing_regions(q)
        if not regs:
            raise ValueError("q_goal does not lie inside any collision-free linear-cost region")
        self._q_goal = q.copy()
        self._goal_regions = regs
        return self

    def _vertex_lin_bounds(self, vertex_id: int, region_idx: int) -> tuple[float, float]:
        key = (vertex_id, region_idx)
        cached = self._lin_bound_cache.get(key)
        if cached is not None:
            return cached
        poly = self.roadmap.vertices[vertex_id].polytope
        p_vec = self.roadmap.regions[region_idx].p
        bounds = (poly.min_linear(p_vec), poly.max_linear(p_vec))
        self._lin_bound_cache[key] = bounds
        return bounds

    def _edge_mccormick_bounds(
        self,
        u: Hashable,
        v: Hashable,
        region_idx: int,
        q_start: np.ndarray,
        q_goal: np.ndarray,
    ) -> tuple[float, float, float, float]:
        """Compute (f_min, f_max, h_min, h_max) for edge e=(u, v) inside region_idx."""
        reg = self.roadmap.regions[region_idx]
        p_e, o_e = reg.p, reg.o

        if u == _START_NODE:
            pu_min = pu_max = float(p_e @ q_start)
        elif u == _GOAL_NODE:
            pu_min = pu_max = float(p_e @ q_goal)
        else:
            pu_min, pu_max = self._vertex_lin_bounds(int(u), region_idx)

        if v == _START_NODE:
            pv_min = pv_max = float(p_e @ q_start)
        elif v == _GOAL_NODE:
            pv_min = pv_max = float(p_e @ q_goal)
        else:
            pv_min, pv_max = self._vertex_lin_bounds(int(v), region_idx)

        f_min = 0.5 * (pu_min + pv_min) + o_e
        f_max = 0.5 * (pu_max + pv_max) + o_e
        # Clamp tiny numerical negatives to 0 so McCormick SOCP inequalities remain DCP-convex
        if f_min < 0.0:
            f_min = 0.0
        if f_max < f_min:
            f_max = f_min

        # Distance bounds h_min, h_max
        if u == _START_NODE and v == _GOAL_NODE:
            d = float(np.linalg.norm(q_start - q_goal))
            return f_min, f_max, d, d

        def _point_to_poly_dist(pt: np.ndarray, poly: Polytope) -> tuple[float, float]:
            if poly.contains(pt, tol=1e-7):
                h_lo = 0.0
            else:
                q_var = cp.Variable(poly.dim)
                prob = cp.Problem(cp.Minimize(cp.norm2(q_var - pt)), [poly.A @ q_var <= poly.b])
                prob.solve(solver=cp.CLARABEL)
                h_lo = max(0.0, float(prob.value)) if prob.value is not None else 0.0
            if poly.dim == 2:
                verts = poly.vertices_2d()
                if verts is not None and len(verts) > 0:
                    h_hi = float(np.max(np.linalg.norm(verts - pt[None, :], axis=1)))
                    return h_lo, max(h_lo, h_hi)
            lo, hi = poly.aabb()
            span = np.maximum(np.abs(hi - pt), np.abs(pt - lo))
            return h_lo, max(h_lo, float(np.linalg.norm(span)))

        if u == _START_NODE:
            h_min, h_max = _point_to_poly_dist(q_start, self.roadmap.vertices[int(v)].polytope)
        elif v == _GOAL_NODE:
            h_min, h_max = _point_to_poly_dist(q_goal, self.roadmap.vertices[int(u)].polytope)
        else:
            iu, iv = int(u), int(v)
            pair = (iu, iv) if iu < iv else (iv, iu)
            cached_d = self._dist_bound_cache.get(pair)
            if cached_d is not None:
                h_min, h_max = cached_d
            else:
                poly_u = self.roadmap.vertices[iu].polytope
                poly_v = self.roadmap.vertices[iv].polytope
                h_min = poly_u.min_distance_to(poly_v)
                h_max = max(h_min, poly_u.max_distance_to(poly_v))
                self._dist_bound_cache[pair] = (h_min, h_max)

        return f_min, f_max, h_min, h_max

    def _preprocess_graph(
        self,
        query_graph: nx.Graph,
        rng: np.random.Generator,
    ) -> list[tuple[Hashable, Hashable, dict]]:
        """Online directed graph simplification via Dijkstra + Boltzmann k-path sampling (Eqs. 30-31)."""
        # Reverse Dijkstra from goal gives exact minimum cost-to-go C_hat(v, g)
        try:
            c_hat = nx.single_source_dijkstra_path_length(query_graph, _GOAL_NODE, weight="rep_cost")
        except nx.NetworkXNoPath as exc:
            raise RuntimeError("No collision-free path connects q_start and q_goal in the roadmap") from exc

        if _START_NODE not in c_hat:
            raise RuntimeError("No collision-free path connects q_start and q_goal in the roadmap")

        c_min = float(c_hat[_START_NODE])
        max_allowed = self.params.alpha * c_min + 1e-9

        directed_edges: dict[tuple[Hashable, Hashable], dict] = {}

        # Always include the exact Dijkstra shortest path so feasibility is guaranteed even at alpha=1.0
        shortest = nx.shortest_path(query_graph, _START_NODE, _GOAL_NODE, weight="rep_cost")
        for a, b in zip(shortest[:-1], shortest[1:]):
            directed_edges[(a, b)] = query_graph[a][b]

        # Precompute adjacency lists once for fast inner-loop sampling
        adj: dict[Hashable, list[tuple[Hashable, float]]] = {}
        for node in query_graph.nodes:
            if node == _GOAL_NODE or node not in c_hat:
                continue
            nbrs = []
            for nbr, data in query_graph[node].items():
                if nbr == _START_NODE or nbr not in c_hat:
                    continue
                nbrs.append((nbr, float(data["rep_cost"])))
            adj[node] = nbrs

        for _ in range(self.params.k_paths):
            path: list[Hashable] = [_START_NODE]
            visited = {_START_NODE}
            cost_so_far = 0.0
            curr: Hashable = _START_NODE

            while curr != _GOAL_NODE:
                candidates: list[tuple[Hashable, float, float]] = []
                for nbr, w in adj.get(curr, ()):
                    if nbr in visited:
                        continue
                    est_total = cost_so_far + w + c_hat[nbr]
                    if est_total <= max_allowed:
                        candidates.append((nbr, w, -(w + c_hat[nbr])))
                if not candidates:
                    break
                if len(candidates) == 1:
                    nxt, w, _ = candidates[0]
                else:
                    logits = np.array([c[2] for c in candidates], dtype=float)
                    logits -= np.max(logits)
                    probs = np.exp(logits)
                    probs /= np.sum(probs)
                    pick = int(rng.choice(len(candidates), p=probs))
                    nxt, w, _ = candidates[pick]
                path.append(nxt)
                visited.add(nxt)
                cost_so_far += w
                curr = nxt

            if curr == _GOAL_NODE:
                for a, b in zip(path[:-1], path[1:]):
                    directed_edges[(a, b)] = query_graph[a][b]

        return [(u, v, data) for (u, v), data in directed_edges.items()]

    def _round_paths(
        self,
        directed_edges: list[tuple[Hashable, Hashable, dict]],
        phi_val: np.ndarray,
        rng: np.random.Generator,
    ) -> list[list[Hashable]]:
        """Extract candidate acyclic vertex paths from GCS flow variables phi_e."""
        out_adj: dict[Hashable, list[tuple[Hashable, float]]] = {}
        for (u, v, _), flow in zip(directed_edges, phi_val):
            f = float(flow)
            if f > 1e-6:
                out_adj.setdefault(u, []).append((v, f))

        seen: set[tuple[Hashable, ...]] = set()
        paths: list[list[Hashable]] = []

        # 1) Greedy highest-flow acyclic path
        curr: Hashable = _START_NODE
        visited = {_START_NODE}
        greedy: list[Hashable] = [_START_NODE]
        while curr != _GOAL_NODE:
            opts = [(v, f) for v, f in out_adj.get(curr, ()) if v not in visited]
            if not opts:
                break
            nxt = max(opts, key=lambda x: x[1])[0]
            greedy.append(nxt)
            visited.add(nxt)
            curr = nxt
        if curr == _GOAL_NODE:
            key = tuple(greedy)
            seen.add(key)
            paths.append(greedy)

        if self.params.rounding_strategy == "greedy":
            return paths

        # 2) Stochastic random_forward rounding (Paper Section III-C)
        max_attempts = max(self.params.num_rounding_paths * 3, 20)
        for _ in range(max_attempts):
            if len(paths) >= self.params.num_rounding_paths:
                break
            curr = _START_NODE
            visited = {_START_NODE}
            walk: list[Hashable] = [_START_NODE]
            while curr != _GOAL_NODE:
                opts = [(v, f) for v, f in out_adj.get(curr, ()) if v not in visited]
                if not opts:
                    break
                weights = np.array([f for _, f in opts], dtype=float)
                s = float(np.sum(weights))
                if s <= 0.0:
                    break
                pick = int(rng.choice(len(opts), p=weights / s))
                nxt = opts[pick][0]
                walk.append(nxt)
                visited.add(nxt)
                curr = nxt
            if curr == _GOAL_NODE:
                key = tuple(walk)
                if key not in seen:
                    seen.add(key)
                    paths.append(walk)

        return paths

    def _solve_path_refinement(
        self,
        path: list[Hashable],
        edge_lookup: dict[tuple[Hashable, Hashable], tuple[int, tuple[float, float, float, float]]],
        q_start: np.ndarray,
        q_goal: np.ndarray,
        solver: str,
    ) -> tuple[np.ndarray, float] | None:
        """Solve Paper Eq. (28) to optimize continuous waypoints along a fixed region path."""
        n = self.roadmap.dim
        m = len(path) - 1
        node_vars: dict[int, cp.Variable] = {}
        constraints: list = []

        for idx in range(1, m):
            vid = int(path[idx])
            q_var = cp.Variable(n)
            poly = self.roadmap.vertices[vid].polytope
            constraints.append(poly.A @ q_var <= poly.b)
            node_vars[idx] = q_var

        t_vars = cp.Variable(m)
        constraints.append(t_vars >= 0)

        for e_i in range(m):
            u, v = path[e_i], path[e_i + 1]
            region_idx, (f_min, f_max, h_min, h_max) = edge_lookup[(u, v)]
            reg = self.roadmap.regions[region_idx]
            p_e, o_e = reg.p, reg.o

            q_u = q_start if e_i == 0 else node_vars[e_i]
            q_v = q_goal if e_i + 1 == m else node_vars[e_i + 1]

            f_expr = 0.5 * (p_e @ (q_u + q_v)) + o_e
            h_expr = cp.norm2(q_u - q_v)

            # Paper Eqs. (28e-h)
            constraints.append(t_vars[e_i] <= f_expr * h_max)
            constraints.append(t_vars[e_i] <= f_expr * h_min + f_max * (h_max - h_min))
            constraints.append(t_vars[e_i] >= f_expr * h_min + h_expr * f_min - f_min * h_min)
            constraints.append(t_vars[e_i] >= f_expr * h_max + h_expr * f_max - f_max * h_max)

        prob = cp.Problem(cp.Minimize(cp.sum(t_vars)), constraints)
        try:
            prob.solve(solver=solver)
        except Exception:
            return None
        if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            return None

        waypoints = [q_start.copy()]
        for idx in range(1, m):
            val = node_vars[idx].value
            if val is None:
                return None
            waypoints.append(np.asarray(val, dtype=float).copy())
        waypoints.append(q_goal.copy())
        wp_arr = np.asarray(waypoints, dtype=float)

        lin_cost = 0.0
        for e_i in range(m):
            u, v = path[e_i], path[e_i + 1]
            region_idx, _ = edge_lookup[(u, v)]
            reg = self.roadmap.regions[region_idx]
            lin_cost += edge_cost(wp_arr[e_i], wp_arr[e_i + 1], reg.p, reg.o)
        return wp_arr, lin_cost

    def solve(
        self,
        *,
        true_cost_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> GCSGCTrajectory:
        """Plan an optimal collision-free trajectory between `q_start` and `q_goal`."""
        if self._q_start is None or self._q_goal is None:
            raise RuntimeError("Call add_start(q_start) and add_goal(q_goal) before solve()")

        q_start = self._q_start
        q_goal = self._q_goal
        rng = np.random.default_rng(self.params.seed)
        if self._solver_name is None:
            self._solver_name = _choose_solver(self.params.solver)
        solver = self._solver_name

        # Direct shortcut if start and goal already share a collision-free linear-cost region
        shared_regions = sorted(set(self._start_regions).intersection(self._goal_regions))
        if shared_regions:
            best_reg = min(
                shared_regions,
                key=lambda r: edge_cost(q_start, q_goal, self.roadmap.regions[r].p, self.roadmap.regions[r].o),
            )
            reg = self.roadmap.regions[best_reg]
            wp = np.vstack((q_start, q_goal))
            lin_c = edge_cost(q_start, q_goal, reg.p, reg.o)
            true_c = integrate_cost_polyline(wp, true_cost_fn) if true_cost_fn is not None else lin_c
            return GCSGCTrajectory(
                waypoints=wp,
                vertex_path=[_START_NODE, _GOAL_NODE],
                cost=true_c,
                linear_cost=lin_c,
                relaxed_cost=lin_c,
                length=float(np.linalg.norm(q_goal - q_start)),
                preprocess_time=0.0,
                solve_time=0.0,
                stats={"direct_segment": True, "pruned_vertices": 2, "pruned_edges": 1},
            )

        # Build query graph with start and goal attached to their regions' vertices
        t_pre_start = time.perf_counter()
        rep_pts = self.roadmap.rep_points
        if rep_pts is None:
            rep_pts = np.array([v.center for v in self.roadmap.vertices], dtype=float)

        query_graph = self.roadmap.graph.copy()
        query_graph.add_node(_START_NODE)
        query_graph.add_node(_GOAL_NODE)

        for r_idx in self._start_regions:
            reg = self.roadmap.regions[r_idx]
            for vid in self.roadmap.region_vertices.get(r_idx, ()):
                w = max(0.0, edge_cost(q_start, rep_pts[vid], reg.p, reg.o))
                if not query_graph.has_edge(_START_NODE, vid) or w < query_graph[_START_NODE][vid]["rep_cost"]:
                    query_graph.add_edge(_START_NODE, vid, region_idx=r_idx, p=reg.p, o=reg.o, rep_cost=w)

        for r_idx in self._goal_regions:
            reg = self.roadmap.regions[r_idx]
            for vid in self.roadmap.region_vertices.get(r_idx, ()):
                w = max(0.0, edge_cost(rep_pts[vid], q_goal, reg.p, reg.o))
                if not query_graph.has_edge(vid, _GOAL_NODE) or w < query_graph[vid][_GOAL_NODE]["rep_cost"]:
                    query_graph.add_edge(vid, _GOAL_NODE, region_idx=r_idx, p=reg.p, o=reg.o, rep_cost=w)

        if self.params.preprocess:
            directed_edges = self._preprocess_graph(query_graph, rng)
        else:
            directed_edges = []
            for u, v, data in query_graph.edges(data=True):
                if u == _START_NODE:
                    directed_edges.append((_START_NODE, v, data))
                elif v == _START_NODE:
                    directed_edges.append((_START_NODE, u, data))
                elif u == _GOAL_NODE:
                    directed_edges.append((v, _GOAL_NODE, data))
                elif v == _GOAL_NODE:
                    directed_edges.append((u, _GOAL_NODE, data))
                else:
                    directed_edges.append((u, v, data))
                    directed_edges.append((v, u, data))

        preprocess_time = time.perf_counter() - t_pre_start
        t_solve_start = time.perf_counter()

        if not directed_edges:
            raise RuntimeError("Pruned graph has no directed edges connecting q_start to q_goal")

        # Batch-warm caches for active vertices' linear extrema and AABBs via batch-lp
        uncached_lin_keys: list[tuple[int, int]] = []
        seen_lin_keys: set[tuple[int, int]] = set()
        active_vert_ids: set[int] = set()
        for u, v, data in directed_edges:
            r_idx = int(data["region_idx"])
            for node in (u, v):
                if node not in (_START_NODE, _GOAL_NODE):
                    vid = int(node)
                    active_vert_ids.add(vid)
                    key = (vid, r_idx)
                    if key not in self._lin_bound_cache and key not in seen_lin_keys:
                        seen_lin_keys.add(key)
                        uncached_lin_keys.append(key)
        if active_vert_ids:
            batch_aabbs([self.roadmap.vertices[vid].polytope for vid in active_vert_ids])
        if uncached_lin_keys:
            lin_queries = [
                (self.roadmap.vertices[vid].polytope, self.roadmap.regions[r_idx].p)
                for vid, r_idx in uncached_lin_keys
            ]
            for key, bounds_val in zip(uncached_lin_keys, batch_linear_extrema(lin_queries)):
                self._lin_bound_cache[key] = bounds_val

        # Build CVXPY perspective McCormick GCS problem (Paper Eq. 27)
        n = self.roadmap.dim
        num_e = len(directed_edges)
        phi = cp.Variable(num_e)
        z = cp.Variable((num_e, n))
        z_prime = cp.Variable((num_e, n))
        t_tilde = cp.Variable(num_e)

        constraints: list = [phi >= 0, phi <= 1, t_tilde >= 0]
        in_edges: dict[Hashable, list[int]] = {}
        out_edges: dict[Hashable, list[int]] = {}
        active_nodes: set[Hashable] = set()
        edge_lookup: dict[tuple[Hashable, Hashable], tuple[int, tuple[float, float, float, float]]] = {}

        p_mat = np.empty((num_e, n), dtype=float)
        o_vec = np.empty(num_e, dtype=float)
        f_min_v = np.empty(num_e, dtype=float)
        f_max_v = np.empty(num_e, dtype=float)
        h_min_v = np.empty(num_e, dtype=float)
        h_max_v = np.empty(num_e, dtype=float)

        for e_idx, (u, v, data) in enumerate(directed_edges):
            active_nodes.add(u)
            active_nodes.add(v)
            out_edges.setdefault(u, []).append(e_idx)
            in_edges.setdefault(v, []).append(e_idx)

            r_idx = int(data["region_idx"])
            reg = self.roadmap.regions[r_idx]
            bounds = self._edge_mccormick_bounds(u, v, r_idx, q_start, q_goal)
            edge_lookup[(u, v)] = (r_idx, bounds)
            p_mat[e_idx] = reg.p
            o_vec[e_idx] = reg.o
            f_min_v[e_idx], f_max_v[e_idx], h_min_v[e_idx], h_max_v[e_idx] = bounds

            # Eq. (27e): perspective set membership
            if u == _START_NODE:
                constraints.append(z[e_idx] == phi[e_idx] * q_start)
            else:
                poly_u = self.roadmap.vertices[int(u)].polytope
                constraints.append(poly_u.A @ z[e_idx] <= phi[e_idx] * poly_u.b)

            if v == _GOAL_NODE:
                constraints.append(z_prime[e_idx] == phi[e_idx] * q_goal)
            else:
                poly_v = self.roadmap.vertices[int(v)].polytope
                constraints.append(poly_v.A @ z_prime[e_idx] <= phi[e_idx] * poly_v.b)

        # Vectorized perspective McCormick envelopes (Paper Eqs. 27g-j)
        f_tilde = 0.5 * cp.sum(cp.multiply(p_mat, z + z_prime), axis=1) + cp.multiply(o_vec, phi)
        norm_dz = cp.norm(z - z_prime, axis=1)

        constraints.append(t_tilde <= cp.multiply(f_tilde, h_max_v))
        constraints.append(t_tilde <= cp.multiply(f_tilde, h_min_v) + cp.multiply(phi, f_max_v * (h_max_v - h_min_v)))
        constraints.append(t_tilde >= cp.multiply(f_tilde, h_min_v) + cp.multiply(norm_dz, f_min_v) - cp.multiply(phi, f_min_v * h_min_v))
        constraints.append(t_tilde >= cp.multiply(f_tilde, h_max_v) + cp.multiply(norm_dz, f_max_v) - cp.multiply(phi, f_max_v * h_max_v))

        # Eqs. (27b-d): unit flow from start to goal + perspective continuity
        constraints.append(cp.sum([phi[i] for i in out_edges[_START_NODE]]) == 1)
        constraints.append(cp.sum([phi[i] for i in in_edges[_GOAL_NODE]]) == 1)
        if _START_NODE in in_edges:
            constraints.append(cp.sum([phi[i] for i in in_edges[_START_NODE]]) == 0)
        if _GOAL_NODE in out_edges:
            constraints.append(cp.sum([phi[i] for i in out_edges[_GOAL_NODE]]) == 0)

        for node in active_nodes:
            if node in (_START_NODE, _GOAL_NODE):
                continue
            ins = in_edges.get(node, [])
            outs = out_edges.get(node, [])
            if not ins and not outs:
                continue
            if not ins:
                constraints.append(cp.sum([phi[i] for i in outs]) == 0)
                continue
            if not outs:
                constraints.append(cp.sum([phi[i] for i in ins]) == 0)
                continue
            phi_in = cp.sum([phi[i] for i in ins])
            phi_out = cp.sum([phi[i] for i in outs])
            constraints.append(phi_in == phi_out)
            constraints.append(phi_out <= 1)
            constraints.append(cp.sum([z_prime[i] for i in ins]) == cp.sum([z[i] for i in outs]))

        relaxed_prob = cp.Problem(cp.Minimize(cp.sum(t_tilde)), constraints)
        relaxed_prob.solve(solver=solver)
        if relaxed_prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or phi.value is None:
            raise RuntimeError(f"Relaxed GCSGC optimization failed with status: {relaxed_prob.status}")

        relaxed_cost = float(relaxed_prob.value)
        candidate_paths = self._round_paths(directed_edges, np.asarray(phi.value, dtype=float), rng)
        if not candidate_paths:
            # Guaranteed fallback to Dijkstra path on pruned subgraph
            dg = nx.DiGraph()
            for u, v, data in directed_edges:
                dg.add_edge(u, v, weight=float(data["rep_cost"]))
            candidate_paths = [nx.shortest_path(dg, _START_NODE, _GOAL_NODE, weight="weight")]

        best_wp: np.ndarray | None = None
        best_path: list[Hashable] = []
        best_lin_cost = float("inf")
        best_eval_cost = float("inf")

        for path in candidate_paths:
            res = self._solve_path_refinement(path, edge_lookup, q_start, q_goal, solver)
            if res is None:
                continue
            wp, lin_c = res
            eval_c = integrate_cost_polyline(wp, true_cost_fn) if true_cost_fn is not None else lin_c
            if eval_c < best_eval_cost:
                best_eval_cost = eval_c
                best_lin_cost = lin_c
                best_wp = wp
                best_path = path

        solve_time = time.perf_counter() - t_solve_start
        if best_wp is None:
            raise RuntimeError("Failed to refine any rounded candidate region path")

        arc_length = float(np.sum(np.linalg.norm(np.diff(best_wp, axis=0), axis=1)))
        return GCSGCTrajectory(
            waypoints=best_wp,
            vertex_path=best_path,
            cost=best_eval_cost,
            linear_cost=best_lin_cost,
            relaxed_cost=relaxed_cost,
            length=arc_length,
            preprocess_time=preprocess_time,
            solve_time=solve_time,
            stats={
                "solver": solver,
                "pruned_vertices": len(active_nodes),
                "pruned_edges": num_e,
                "candidate_paths": len(candidate_paths),
                "direct_segment": False,
            },
        )
