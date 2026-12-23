"""GCSGC roadmap construction, offline SLP representative graph, and persistence."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Sequence

from batch_lp import Problem as BatchLPProblem, solve_batch_lp
import networkx as nx
import numpy as np

from .decomposition import LinearCostDecomposition, LinearCostRegion
from .polytope import (
    Polytope,
    aabbs_overlap,
    batch_aabbs,
    batch_chebyshev_centers,
    batch_linear_extrema,
    batch_shared_facet_centers,
)


def edge_cost(q_start: np.ndarray, q_end: np.ndarray, p: np.ndarray, o: float) -> float:
    """Exact closed-form integrated linear edge cost (Paper Eq. 15).

    l_e(q_e, q'_e) = (0.5 * p^T (q_e + q'_e) + o) * ||q_e - q'_e||_2
    """
    qa = np.asarray(q_start, dtype=float)
    qb = np.asarray(q_end, dtype=float)
    p_arr = np.asarray(p, dtype=float)
    dist = float(np.linalg.norm(qa - qb))
    if dist == 0.0:
        return 0.0
    lin = 0.5 * float(p_arr @ (qa + qb)) + float(o)
    return lin * dist


@dataclass
class CollisionFreeCostRegion:
    """Intersection of a collision-free polytope Q_j and a linear-cost region H_i."""

    polytope: Polytope  # exact Q_j ∩ H_i (strictly collision-free)
    expanded_polytope: Polytope  # Q_j ∩ expand(H_i, eps) for non-degenerate vertex overlaps
    p: np.ndarray  # (n,) linear cost gradient
    o: float  # scalar cost offset
    collision_region_idx: int
    cost_region_idx: int

    def cost(self, q: np.ndarray) -> float:
        return float(self.p @ np.asarray(q, dtype=float) + self.o)


@dataclass
class GraphVertex:
    """Vertex V_u formed by the intersection of two collision-free linear-cost regions."""

    vertex_id: int
    polytope: Polytope
    center: np.ndarray
    parent_regions: tuple[int, int]


@dataclass
class GCSGCRoadmap:
    """Offline Graph of Convex Sets with General Costs roadmap + representative graph."""

    dim: int
    regions: list[CollisionFreeCostRegion]
    vertices: list[GraphVertex]
    graph: nx.Graph
    region_vertices: dict[int, list[int]]
    rep_points: np.ndarray | None = None
    stats: dict = field(default_factory=dict)

    @property
    def num_regions(self) -> int:
        return len(self.regions)

    @property
    def num_vertices(self) -> int:
        return len(self.vertices)

    @property
    def num_edges(self) -> int:
        return int(self.graph.number_of_edges())

    @classmethod
    def build(
        cls,
        collision_free_regions: Sequence[Polytope],
        cost_regions: LinearCostDecomposition | Sequence[LinearCostRegion],
        *,
        facet_expansion: float = 1e-4,
        interior_tolerance: float = 1e-9,
        prune_redundant: bool = False,
    ) -> "GCSGCRoadmap":
        """Build the collision-free linear-cost GCS graph (Paper Section III-C).

        Only linear-cost hyperplanes are expanded by `facet_expansion`; collision-free
        constraints remain unexpanded so every vertex is strictly collision-free.
        """
        started = time.perf_counter()
        cf_list = list(collision_free_regions)
        cost_list = list(cost_regions.regions if isinstance(cost_regions, LinearCostDecomposition) else cost_regions)
        if not cf_list:
            raise ValueError("collision_free_regions must be non-empty")
        if not cost_list:
            raise ValueError("cost_regions must be non-empty")

        dim = cf_list[0].dim
        for poly in cf_list:
            if poly.dim != dim:
                raise ValueError("All collision-free polytopes must share the same dimension")
        for cr in cost_list:
            if cr.polytope.dim != dim:
                raise ValueError("All linear-cost regions must match collision-free dimension")
        if facet_expansion < 0.0:
            raise ValueError("facet_expansion must be non-negative")

        # Precompute AABBs and pairwise collision-free overlaps in parallel via batch-lp
        cf_aabbs = batch_aabbs(cf_list)
        cost_aabbs = batch_aabbs([cr.polytope for cr in cost_list])
        cf_overlaps: set[tuple[int, int]] = {(j, j) for j in range(len(cf_list))}
        cf_pair_ids: list[tuple[int, int]] = []
        cf_pair_polys: list[Polytope] = []
        for ja in range(len(cf_list)):
            for jb in range(ja + 1, len(cf_list)):
                if aabbs_overlap(cf_aabbs[ja], cf_aabbs[jb], tol=1e-7):
                    cf_pair_ids.append((ja, jb))
                    cf_pair_polys.append(cf_list[ja].intersect(cf_list[jb]))
        if cf_pair_polys:
            for (ja, jb), (c, _) in zip(cf_pair_ids, batch_chebyshev_centers(cf_pair_polys)):
                if c is not None:
                    cf_overlaps.add((ja, jb))
                    cf_overlaps.add((jb, ja))

        # Step 1: Collision-free linear-cost regions R_m = Q_j ∩ H_i (parallel feasibility via batch-lp)
        # Index internal activation hyperplanes into canonical opposite-side buckets
        # (matching pwl-man-traj/graph.py) so neighbor discovery avoids O(M^2) checks
        # and spurious corner-only touches under facet expansion.
        cand_region_pairs: list[tuple[int, int]] = []
        cand_exact_polys: list[Polytope] = []
        for j, q_poly in enumerate(cf_list):
            for i, cr in enumerate(cost_list):
                if aabbs_overlap(cf_aabbs[j], cost_aabbs[i]):
                    cand_region_pairs.append((j, i))
                    cand_exact_polys.append(q_poly.intersect(cr.polytope))

        cand_centers = batch_chebyshev_centers(cand_exact_polys)
        regions: list[CollisionFreeCostRegion] = []
        planes: dict[tuple[int, ...], tuple[set[int], set[int], np.ndarray, float]] = {}
        by_cost_region: dict[int, list[int]] = defaultdict(list)

        plane_quant = 1e7
        for (j, i), exact_poly, (center, radius) in zip(cand_region_pairs, cand_exact_polys, cand_centers):
            if center is None or radius <= interior_tolerance:
                continue
            q_poly = cf_list[j]
            cr = cost_list[i]
            if prune_redundant:
                exact_poly = exact_poly.prune_redundant()
            if facet_expansion > 0.0:
                exp_poly = q_poly.intersect(cr.polytope.expand(facet_expansion))
                if prune_redundant:
                    exp_poly = exp_poly.prune_redundant()
            else:
                exp_poly = exact_poly

            r_idx = len(regions)
            regions.append(
                CollisionFreeCostRegion(
                    polytope=exact_poly,
                    expanded_polytope=exp_poly,
                    p=cr.p.copy(),
                    o=float(cr.o),
                    collision_region_idx=j,
                    cost_region_idx=i,
                )
            )
            by_cost_region[i].append(r_idx)

            act_A = cr.activation_A if cr.activation_A is not None else cr.polytope.A
            act_b = cr.activation_b if cr.activation_b is not None else cr.polytope.b
            for a_row, b_val in zip(act_A, act_b):
                norm = float(np.linalg.norm(a_row))
                if norm < 1e-14:
                    continue
                plane = np.r_[a_row, float(b_val)] / norm
                nz = np.flatnonzero(np.abs(plane[:-1]) > 1e-12)
                if len(nz) == 0:
                    continue
                sign = int(plane[nz[0]] < 0.0)
                if sign:
                    plane = -plane
                key = tuple(np.round(plane * plane_quant).astype(np.int64).tolist())
                entry = planes.get(key)
                if entry is None:
                    entry = (set(), set(), plane[:-1].copy(), float(plane[-1]))
                    planes[key] = entry
                entry[sign].add(r_idx)

        if not regions:
            raise ValueError("No non-empty intersections between collision-free and linear-cost regions")

        region_exact_aabbs = batch_aabbs([r.polytope for r in regions])

        # Step 2: Discover true adjacent pairs via canonical hyperplane buckets + same-cost CF overlaps
        vertices: list[GraphVertex] = []
        region_vertices: dict[int, list[int]] = {r: [] for r in range(len(regions))}
        checked_pairs: set[tuple[int, int]] = set()
        facet_tol = max(interior_tolerance, 1e-9)
        vertex_radius_tol = 1e-11 if facet_expansion > 0.0 else 0.0

        def _register_vertex(a: int, b: int, v_poly: Polytope, center: np.ndarray) -> None:
            if prune_redundant:
                v_poly = v_poly.prune_redundant()
                c_pruned, _ = v_poly.chebyshev_center()
                if c_pruned is not None:
                    center = c_pruned
            vid = len(vertices)
            vertices.append(GraphVertex(vid, v_poly, center, (a, b)))
            region_vertices[a].append(vid)
            region_vertices[b].append(vid)

        # 2a) Collect all opposite-side hyperplane candidates and batch-verify (n-1)-D shared facets
        facet_pairs: list[tuple[int, int]] = []
        facet_specs: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
        for pos_set, neg_set, u_norm, d_off in planes.values():
            if not pos_set or not neg_set:
                continue
            for a in sorted(pos_set):
                reg_a = regions[a]
                for b in sorted(neg_set):
                    if a == b:
                        continue
                    pair = (a, b) if a < b else (b, a)
                    if pair in checked_pairs:
                        continue
                    reg_b = regions[b]
                    if (reg_a.collision_region_idx, reg_b.collision_region_idx) not in cf_overlaps:
                        continue
                    if not aabbs_overlap(region_exact_aabbs[a], region_exact_aabbs[b], tol=1e-7):
                        continue
                    checked_pairs.add(pair)
                    facet_pairs.append(pair)
                    facet_specs.append(
                        (
                            np.vstack((reg_a.polytope.A, reg_b.polytope.A)),
                            np.concatenate((reg_a.polytope.b, reg_b.polytope.b)),
                            u_norm,
                            d_off,
                        )
                    )

        facet_results = batch_shared_facet_centers(facet_specs)
        verified_facet_pairs: list[tuple[int, int]] = []
        verified_facet_polys: list[Polytope] = []
        for (a, b), (f_center, f_radius) in zip(facet_pairs, facet_results):
            if f_center is None or f_radius <= facet_tol:
                continue
            verified_facet_pairs.append((a, b))
            verified_facet_polys.append(regions[a].expanded_polytope.intersect(regions[b].expanded_polytope))

        for (a, b), v_poly, (center, radius) in zip(
            verified_facet_pairs, verified_facet_polys, batch_chebyshev_centers(verified_facet_polys)
        ):
            if center is None:
                continue
            if vertex_radius_tol > 0.0 and radius <= vertex_radius_tol:
                continue
            _register_vertex(a, b, v_poly, center)

        # 2b) Pairs sharing the same linear-cost region across distinct overlapping collision-free regions
        same_cost_pairs: list[tuple[int, int]] = []
        same_cost_polys: list[Polytope] = []
        for r_list in by_cost_region.values():
            if len(r_list) < 2:
                continue
            for idx_a in range(len(r_list)):
                a = r_list[idx_a]
                reg_a = regions[a]
                for idx_b in range(idx_a + 1, len(r_list)):
                    b = r_list[idx_b]
                    pair = (a, b) if a < b else (b, a)
                    if pair in checked_pairs:
                        continue
                    reg_b = regions[b]
                    if (reg_a.collision_region_idx, reg_b.collision_region_idx) not in cf_overlaps:
                        continue
                    if not aabbs_overlap(region_exact_aabbs[a], region_exact_aabbs[b], tol=1e-7):
                        continue
                    checked_pairs.add(pair)
                    same_cost_pairs.append(pair)
                    same_cost_polys.append(reg_a.polytope.intersect(reg_b.polytope))

        for (a, b), v_poly, (center, _) in zip(
            same_cost_pairs, same_cost_polys, batch_chebyshev_centers(same_cost_polys)
        ):
            if center is None:
                continue
            _register_vertex(a, b, v_poly, center)

        candidate_checks = len(facet_pairs) + len(same_cost_pairs)

        # Step 3: Edges connect vertices belonging to the same collision-free linear-cost region
        graph = nx.Graph()
        for v in vertices:
            graph.add_node(v.vertex_id)

        for r_idx, v_list in region_vertices.items():
            reg = regions[r_idx]
            for idx_a in range(len(v_list)):
                u = v_list[idx_a]
                for idx_b in range(idx_a + 1, len(v_list)):
                    v = v_list[idx_b]
                    w = max(0.0, edge_cost(vertices[u].center, vertices[v].center, reg.p, reg.o))
                    if graph.has_edge(u, v):
                        if w < graph[u][v]["rep_cost"]:
                            graph[u][v].update(region_idx=r_idx, p=reg.p.copy(), o=float(reg.o), rep_cost=w)
                    else:
                        graph.add_edge(u, v, region_idx=r_idx, p=reg.p.copy(), o=float(reg.o), rep_cost=w)

        # Step 4: Precompute offline McCormick bounds (f_min, f_max, h_min, h_max) for every roadmap edge
        t_mc_start = time.perf_counter()
        if vertices and graph.number_of_edges() > 0:
            vert_polys = [v.polytope for v in vertices]
            vert_aabbs = batch_aabbs(vert_polys)

            # 4a) Linear cost extrema (min/max p_r @ q) per incident (vertex, region) pair via batch-lp
            lin_keys: list[tuple[int, int]] = []
            lin_queries: list[tuple[Polytope, np.ndarray]] = []
            seen_lk: set[tuple[int, int]] = set()
            for u, v, data in graph.edges(data=True):
                r_idx = int(data["region_idx"])
                p_vec = regions[r_idx].p
                for vid in (u, v):
                    key = (vid, r_idx)
                    if key not in seen_lk:
                        seen_lk.add(key)
                        lin_keys.append(key)
                        lin_queries.append((vert_polys[vid], p_vec))
            lin_bounds: dict[tuple[int, int], tuple[float, float]] = dict(
                zip(lin_keys, batch_linear_extrema(lin_queries))
            )

            # 4b) Identify overlapping vertex pairs in batch via batch-lp (their h_min is exactly 0)
            edges_list = list(graph.edges(data=True))
            overlap_edge_indices: list[int] = []
            overlap_polys: list[Polytope] = []
            for e_i, (u, v, _) in enumerate(edges_list):
                if aabbs_overlap(vert_aabbs[u], vert_aabbs[v], tol=1e-7):
                    overlap_edge_indices.append(e_i)
                    overlap_polys.append(vert_polys[u].intersect(vert_polys[v], deduplicate=False))

            zero_dist_edges: set[int] = set()
            if overlap_polys:
                for e_i, (c, _) in zip(overlap_edge_indices, batch_chebyshev_centers(overlap_polys)):
                    if c is not None:
                        zero_dist_edges.add(e_i)

            # 4c) Exact h_min (direct Clarabel QP for disjoint edges) & h_max
            for e_i, (u, v, data) in enumerate(edges_list):
                r_idx = int(data["region_idx"])
                o_e = float(data["o"])
                pu_min, pu_max = lin_bounds[(u, r_idx)]
                pv_min, pv_max = lin_bounds[(v, r_idx)]
                f_min = max(0.0, 0.5 * (pu_min + pv_min) + o_e)
                f_max = max(f_min, 0.5 * (pu_max + pv_max) + o_e)

                if e_i in zero_dist_edges:
                    h_min = 0.0
                else:
                    h_min = vert_polys[u].min_distance_to(vert_polys[v], check_intersection=False)
                h_max = max(h_min, vert_polys[u].max_distance_to(vert_polys[v]))
                data["mccormick_bounds"] = (f_min, f_max, h_min, h_max)
        mccormick_seconds = time.perf_counter() - t_mc_start

        rep_points = np.array([v.center for v in vertices], dtype=float) if vertices else np.empty((0, dim), dtype=float)
        stats = {
            "build_seconds": time.perf_counter() - started,
            "mccormick_bounds_seconds": mccormick_seconds,
            "num_collision_free_regions": len(cf_list),
            "num_cost_regions": len(cost_list),
            "num_cf_cost_regions": len(regions),
            "num_vertices": len(vertices),
            "num_edges": graph.number_of_edges(),
            "facet_expansion": facet_expansion,
            "hyperplane_buckets": len(planes),
            "candidate_pair_checks": candidate_checks,
            "rep_graph_optimized": False,
        }
        return cls(dim, regions, vertices, graph, region_vertices, rep_points=rep_points, stats=stats)

    def compute_representative_graph(
        self,
        *,
        max_iters: int = 40,
        initial_step: float = 0.5,
        tol: float = 1e-4,
        eps_norm: float = 1e-9,
    ) -> np.ndarray:
        """Optimize vertex representative points via trust-region SLP (Paper Section IV-B, Eq. 29).

        Minimizes sum_{(u,v) in E} l_e(q_u, q_v) subject to q_u in V_u. Because the
        linearized SLP subproblem separates across vertices, each iteration solves
        independent n-D HiGHS LPs with trust-region box bounds and backtracking line search.
        """
        started = time.perf_counter()
        n_v = self.num_vertices
        if n_v == 0 or self.num_edges == 0:
            self.stats["rep_graph_seconds"] = 0.0
            self.stats["rep_graph_optimized"] = True
            return np.empty((0, self.dim), dtype=float)

        pts = np.array([v.center for v in self.vertices], dtype=float)
        edges = list(self.graph.edges(data=True))
        u_idx = np.array([e[0] for e in edges], dtype=np.int64)
        v_idx = np.array([e[1] for e in edges], dtype=np.int64)
        p_mat = np.array([e[2]["p"] for e in edges], dtype=float)
        o_vec = np.array([e[2]["o"] for e in edges], dtype=float)

        vert_Ab = [(v.polytope.A, v.polytope.b) for v in self.vertices]

        def total_cost_and_grad(Q: np.ndarray) -> tuple[float, np.ndarray]:
            qa = Q[u_idx]
            qb = Q[v_idx]
            diff = qa - qb
            dist = np.linalg.norm(diff, axis=1)
            f_val = 0.5 * np.einsum("ij,ij->i", p_mat, qa + qb) + o_vec
            total = float(np.sum(f_val * dist))

            unit_dir = diff / np.maximum(dist[:, None], eps_norm)
            term_lin = 0.5 * dist[:, None] * p_mat
            term_dir = f_val[:, None] * unit_dir
            g_u = term_lin + term_dir
            g_v = term_lin - term_dir

            grad = np.zeros_like(Q)
            np.add.at(grad, u_idx, g_u)
            np.add.at(grad, v_idx, g_v)
            return total, grad

        def total_cost_only(Q: np.ndarray) -> float:
            qa = Q[u_idx]
            qb = Q[v_idx]
            dist = np.linalg.norm(qa - qb, axis=1)
            f_val = 0.5 * np.einsum("ij,ij->i", p_mat, qa + qb) + o_vec
            return float(np.sum(f_val * dist))

        curr_obj, grad = total_cost_and_grad(pts)
        init_obj = curr_obj
        step = float(initial_step)
        iters_run = 0

        for it in range(max_iters):
            iters_run = it + 1
            cand = pts.copy()
            active_idx: list[int] = []
            lp_problems: list[BatchLPProblem] = []
            for idx, (A_v, b_v) in enumerate(vert_Ab):
                g_i = grad[idx]
                if not np.any(g_i):
                    continue
                active_idx.append(idx)
                lp_problems.append(
                    BatchLPProblem(
                        c=g_i,
                        A=A_v,
                        b=b_v,
                        bounds=(pts[idx] - step, pts[idx] + step),
                    )
                )

            if lp_problems:
                sols = solve_batch_lp(lp_problems)
                for idx, sol in zip(active_idx, sols):
                    if sol.status == "Optimal" and sol.x is not None:
                        cand[idx] = np.asarray(sol.x, dtype=float)

            # Backtracking line search along the feasible SLP direction (convexity preserves feasibility)
            accepted = False
            best_obj = curr_obj
            best_pts = pts
            for frac in (1.0, 0.5, 0.25, 0.1):
                trial = pts + frac * (cand - pts)
                trial_obj = total_cost_only(trial)
                if trial_obj < best_obj - 1e-12:
                    best_obj = trial_obj
                    best_pts = trial
                    accepted = True
                    break

            if accepted:
                rel_improv = (curr_obj - best_obj) / max(abs(curr_obj), 1e-9)
                pts = best_pts
                curr_obj, grad = total_cost_and_grad(pts)
                step = min(initial_step * 2.0, step * 1.2)
                if rel_improv < tol:
                    break
            else:
                step *= 0.5
                if step < 1e-6:
                    break

        self.rep_points = pts
        for u, v, data in self.graph.edges(data=True):
            data["rep_cost"] = max(0.0, edge_cost(pts[u], pts[v], data["p"], data["o"]))

        self.stats.update(
            rep_graph_seconds=time.perf_counter() - started,
            rep_graph_optimized=True,
            rep_graph_iters=iters_run,
            rep_graph_initial_obj=init_obj,
            rep_graph_final_obj=curr_obj,
        )
        return pts.copy()

    def save(self, path: str | Path) -> None:
        """Persist roadmap regions, vertices, edges, and representative points to a compressed .npz file."""
        arrays: dict[str, np.ndarray] = {}
        reg_meta = []
        for idx, r in enumerate(self.regions):
            arrays[f"reg_A_{idx}"] = r.polytope.A
            arrays[f"reg_b_{idx}"] = r.polytope.b
            arrays[f"reg_eA_{idx}"] = r.expanded_polytope.A
            arrays[f"reg_eb_{idx}"] = r.expanded_polytope.b
            arrays[f"reg_p_{idx}"] = r.p
            reg_meta.append(
                {
                    "o": float(r.o),
                    "collision_region_idx": int(r.collision_region_idx),
                    "cost_region_idx": int(r.cost_region_idx),
                }
            )

        vert_meta = []
        for idx, v in enumerate(self.vertices):
            arrays[f"vert_A_{idx}"] = v.polytope.A
            arrays[f"vert_b_{idx}"] = v.polytope.b
            arrays[f"vert_c_{idx}"] = v.center
            vert_meta.append({"parent_regions": [int(v.parent_regions[0]), int(v.parent_regions[1])]})

        edges_meta = [
            {
                "u": int(u),
                "v": int(v),
                "region_idx": int(d["region_idx"]),
                "rep_cost": float(d["rep_cost"]),
                "mccormick_bounds": [float(x) for x in d["mccormick_bounds"]] if "mccormick_bounds" in d else None,
            }
            for u, v, d in self.graph.edges(data=True)
        ]

        if self.rep_points is not None:
            arrays["rep_points"] = self.rep_points

        meta = {
            "version": 1,
            "dim": int(self.dim),
            "regions": reg_meta,
            "vertices": vert_meta,
            "edges": edges_meta,
            "region_vertices": {str(k): [int(x) for x in v] for k, v in self.region_vertices.items()},
            "stats": self.stats,
        }
        arrays["metadata_json"] = np.array(json.dumps(meta))
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "GCSGCRoadmap":
        """Load a roadmap previously saved with `GCSGCRoadmap.save()`."""
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata_json"].item()))
            if meta.get("version") != 1:
                raise ValueError(f"Unsupported roadmap version: {meta.get('version')}")
            dim = int(meta["dim"])

            regions: list[CollisionFreeCostRegion] = []
            for idx, rm in enumerate(meta["regions"]):
                regions.append(
                    CollisionFreeCostRegion(
                        polytope=Polytope(data[f"reg_A_{idx}"], data[f"reg_b_{idx}"]),
                        expanded_polytope=Polytope(data[f"reg_eA_{idx}"], data[f"reg_eb_{idx}"]),
                        p=data[f"reg_p_{idx}"],
                        o=float(rm["o"]),
                        collision_region_idx=int(rm["collision_region_idx"]),
                        cost_region_idx=int(rm["cost_region_idx"]),
                    )
                )

            vertices: list[GraphVertex] = []
            for idx, vm in enumerate(meta["vertices"]):
                pr = vm["parent_regions"]
                vertices.append(
                    GraphVertex(
                        vertex_id=idx,
                        polytope=Polytope(data[f"vert_A_{idx}"], data[f"vert_b_{idx}"]),
                        center=data[f"vert_c_{idx}"],
                        parent_regions=(int(pr[0]), int(pr[1])),
                    )
                )

            graph = nx.Graph()
            for v in vertices:
                graph.add_node(v.vertex_id)
            for em in meta["edges"]:
                r_idx = int(em["region_idx"])
                reg = regions[r_idx]
                edge_kwargs = dict(
                    region_idx=r_idx,
                    p=reg.p.copy(),
                    o=float(reg.o),
                    rep_cost=float(em["rep_cost"]),
                )
                if em.get("mccormick_bounds") is not None:
                    edge_kwargs["mccormick_bounds"] = tuple(float(x) for x in em["mccormick_bounds"])
                graph.add_edge(int(em["u"]), int(em["v"]), **edge_kwargs)

            region_vertices = {int(k): [int(x) for x in v] for k, v in meta["region_vertices"].items()}
            rep_points = data["rep_points"].copy() if "rep_points" in data else None
            return cls(dim, regions, vertices, graph, region_vertices, rep_points=rep_points, stats=meta.get("stats", {}))
