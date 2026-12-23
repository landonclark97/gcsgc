"""Convex H-representation polytopes and HiGHS LP geometry primitives."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from batch_lp import Problem as BatchLPProblem, solve_batch_lp
import clarabel
import highspy
import numpy as np
from scipy import sparse
from scipy.spatial import HalfspaceIntersection

_CLARABEL_SETTINGS = clarabel.DefaultSettings()
_CLARABEL_SETTINGS.verbose = False


def quiet_highs() -> highspy.Highs:
    """Create a quiet, single-threaded simplex HiGHS instance."""
    solver = highspy.Highs()
    for key, value in (
        ("output_flag", False),
        ("threads", 1),
        ("solver", "simplex"),
        ("presolve", "off"),
        ("primal_feasibility_tolerance", 1e-9),
    ):
        solver.setOptionValue(key, value)
    return solver


def checked_bounds(bounds: np.ndarray | Sequence[Sequence[float]]) -> tuple[np.ndarray, np.ndarray]:
    """Validate and split (n, 2) box bounds into (lower, upper)."""
    arr = np.asarray(bounds, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 1:
        raise ValueError("bounds must have shape (n, 2) with n >= 1")
    lower, upper = arr[:, 0].copy(), arr[:, 1].copy()
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError("bounds must be finite")
    if np.any(upper <= lower):
        raise ValueError("each upper bound must be strictly greater than its lower bound")
    return lower, upper


class LinearOracle:
    """Persistent HiGHS LP solver for repeated linear objectives over {q : A q <= b}."""

    def __init__(self, A: np.ndarray, b: np.ndarray):
        self.A = np.asarray(A, dtype=float)
        self.b = np.asarray(b, dtype=float)
        self.n = self.A.shape[1]
        self.solver = quiet_highs()
        inf = highspy.kHighsInf
        self.solver.addVars(self.n, np.full(self.n, -inf), np.full(self.n, inf))
        if len(self.b) > 0:
            mat = sparse.csr_matrix(self.A)
            status = self.solver.addRows(
                len(self.b),
                np.full(len(self.b), -inf),
                self.b,
                mat.nnz,
                mat.indptr.astype(np.int32),
                mat.indices.astype(np.int32),
                mat.data,
            )
            if status == highspy.HighsStatus.kError:
                raise RuntimeError("HiGHS LP setup failed")
        self._indices = np.arange(self.n, dtype=np.int32)

    def solve(self, cost: np.ndarray | None = None) -> np.ndarray | None:
        c = np.zeros(self.n, dtype=float) if cost is None else np.asarray(cost, dtype=float)
        self.solver.changeColsCost(self.n, self._indices, c)
        if self.solver.run() == highspy.HighsStatus.kError:
            self.solver.clearSolver()
            if self.solver.run() == highspy.HighsStatus.kError:
                raise RuntimeError("HiGHS LP failed after cold retry")
        status = self.solver.getModelStatus()
        if status == highspy.HighsModelStatus.kInfeasible:
            return None
        if status != highspy.HighsModelStatus.kOptimal:
            return None
        return np.asarray(self.solver.getSolution().col_value, dtype=float)

    def set_box_bounds(self, lower: np.ndarray, upper: np.ndarray) -> None:
        self.solver.changeColsBounds(
            self.n,
            self._indices,
            np.asarray(lower, dtype=float),
            np.asarray(upper, dtype=float),
        )


def _dedup_halfspaces(A: np.ndarray, b: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """Normalize halfspaces and keep only the tightest RHS for duplicate unit normals."""
    norms = np.linalg.norm(A, axis=1)
    keep_rows: list[np.ndarray] = []
    keep_rhs: list[float] = []
    seen: dict[tuple[int, ...], int] = {}
    scale = 1e7

    for row, rhs, norm in zip(A, b, norms):
        if norm < tol:
            if rhs < -tol:
                # Explicitly infeasible 0 <= negative
                return np.zeros((1, A.shape[1]), dtype=float), np.array([-1.0], dtype=float)
            continue
        u = row / norm
        val = float(rhs / norm)
        key = tuple(np.round(u * scale).astype(np.int64).tolist())
        prev = seen.get(key)
        if prev is None:
            seen[key] = len(keep_rows)
            keep_rows.append(u)
            keep_rhs.append(val)
        elif val < keep_rhs[prev]:
            keep_rhs[prev] = val

    if not keep_rows:
        return np.empty((0, A.shape[1]), dtype=float), np.empty((0,), dtype=float)
    return np.asarray(keep_rows, dtype=float), np.asarray(keep_rhs, dtype=float)


@dataclass
class Polytope:
    """Convex polytope in H-representation: {q in R^n : A @ q <= b}."""

    A: np.ndarray
    b: np.ndarray
    _aabb: tuple[np.ndarray, np.ndarray] | None = field(default=None, init=False, repr=False, compare=False)
    _chebyshev: tuple[np.ndarray | None, float] | None = field(default=None, init=False, repr=False, compare=False)
    _vertices_2d: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.A = np.ascontiguousarray(self.A, dtype=float)
        self.b = np.ascontiguousarray(self.b, dtype=float).reshape(-1)
        if self.A.ndim != 2:
            raise ValueError(f"A must be 2-D, got shape {self.A.shape}")
        if self.A.shape[0] != self.b.shape[0]:
            raise ValueError(f"A rows ({self.A.shape[0]}) must match b length ({self.b.shape[0]})")

    @property
    def dim(self) -> int:
        return int(self.A.shape[1])

    @property
    def num_constraints(self) -> int:
        return int(self.A.shape[0])

    @classmethod
    def from_aabb(cls, bounds: np.ndarray | Sequence[Sequence[float]]) -> "Polytope":
        """Construct an axis-aligned box polytope from (n, 2) lower/upper bounds."""
        lower, upper = checked_bounds(bounds)
        n = len(lower)
        A = np.vstack((np.eye(n, dtype=float), -np.eye(n, dtype=float)))
        b = np.concatenate((upper, -lower))
        poly = cls(A, b)
        poly._aabb = (lower, upper)
        return poly

    @classmethod
    def from_halfspaces(cls, A: np.ndarray, b: np.ndarray, *, deduplicate: bool = True) -> "Polytope":
        A_arr = np.asarray(A, dtype=float)
        b_arr = np.asarray(b, dtype=float).reshape(-1)
        if deduplicate and len(b_arr) > 0:
            A_arr, b_arr = _dedup_halfspaces(A_arr, b_arr)
        return cls(A_arr, b_arr)

    def contains(self, q: np.ndarray, tol: float = 1e-7) -> bool:
        q_arr = np.asarray(q, dtype=float).reshape(-1)
        if len(q_arr) != self.dim:
            raise ValueError(f"Expected point of dim {self.dim}, got {len(q_arr)}")
        if self.num_constraints == 0:
            return True
        return bool(np.all(self.A @ q_arr <= self.b + tol))

    def expand(self, eps: float) -> "Polytope":
        """Outwardly offset every facet by Euclidean distance `eps`."""
        if eps < 0:
            raise ValueError("eps must be non-negative")
        if eps == 0.0:
            return Polytope(self.A.copy(), self.b.copy())
        norms = np.linalg.norm(self.A, axis=1)
        return Polytope(self.A.copy(), self.b + eps * norms)

    def intersect(self, other: "Polytope", *, deduplicate: bool = True) -> "Polytope":
        if self.dim != other.dim:
            raise ValueError(f"Dimension mismatch: {self.dim} vs {other.dim}")
        A = np.vstack((self.A, other.A))
        b = np.concatenate((self.b, other.b))
        if deduplicate:
            A, b = _dedup_halfspaces(A, b)
        return Polytope(A, b)

    def chebyshev_center(self) -> tuple[np.ndarray | None, float]:
        """Compute the largest inscribed Euclidean ball (center, radius)."""
        if self._chebyshev is not None:
            c, r = self._chebyshev
            return (None if c is None else c.copy()), r

        n = self.dim
        norms = np.linalg.norm(self.A, axis=1)
        solver = quiet_highs()
        inf = highspy.kHighsInf
        # Variables: [q_0, ..., q_{n-1}, r] with r >= 0
        lower = np.r_[np.full(n, -inf), 0.0]
        upper = np.full(n + 1, inf)
        solver.addVars(n + 1, lower, upper)
        solver.changeColCost(n, -1.0)
        if self.num_constraints > 0:
            aug = np.column_stack((self.A, norms))
            mat = sparse.csr_matrix(aug)
            solver.addRows(
                self.num_constraints,
                np.full(self.num_constraints, -inf),
                self.b,
                mat.nnz,
                mat.indptr.astype(np.int32),
                mat.indices.astype(np.int32),
                mat.data,
            )
        if solver.run() == highspy.HighsStatus.kError:
            solver.clearSolver()
            solver.run()
        status = solver.getModelStatus()
        if status == highspy.HighsModelStatus.kOptimal:
            sol = np.asarray(solver.getSolution().col_value, dtype=float)
            self._chebyshev = (sol[:n].copy(), float(sol[n]))
        elif status == highspy.HighsModelStatus.kUnbounded:
            # Polytope is unbounded; fall back to any feasible point
            pt = LinearOracle(self.A, self.b).solve()
            self._chebyshev = (pt, float("inf") if pt is not None else -1.0)
        else:
            self._chebyshev = (None, -1.0)
        c, r = self._chebyshev
        return (None if c is None else c.copy()), r

    def is_empty(self, tol: float = 0.0) -> bool:
        """Return True if the polytope has no feasible point (or radius <= tol if tol > 0)."""
        center, radius = self.chebyshev_center()
        if center is None:
            return True
        if tol > 0.0:
            return radius <= tol
        return False

    def aabb(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute tight axis-aligned bounding box (lower, upper) via HiGHS LPs."""
        if self._aabb is not None:
            return self._aabb[0].copy(), self._aabb[1].copy()

        oracle = LinearOracle(self.A, self.b)
        n = self.dim
        lo = np.empty(n, dtype=float)
        hi = np.empty(n, dtype=float)
        e = np.zeros(n, dtype=float)
        for i in range(n):
            e.fill(0.0)
            e[i] = 1.0
            q_min = oracle.solve(e)
            if q_min is None:
                raise ValueError("Cannot compute AABB of an empty or unbounded polytope")
            lo[i] = q_min[i]
            e[i] = -1.0
            q_max = oracle.solve(e)
            if q_max is None:
                raise ValueError("Cannot compute AABB of an empty or unbounded polytope")
            hi[i] = q_max[i]
        self._aabb = (lo, hi)
        return lo.copy(), hi.copy()

    def min_linear(self, c: np.ndarray) -> float:
        """Exact minimum of c @ q over q in this polytope."""
        c_arr = np.asarray(c, dtype=float).reshape(-1)
        q = LinearOracle(self.A, self.b).solve(c_arr)
        if q is None:
            raise ValueError("Polytope is empty or unbounded for linear minimization")
        return float(c_arr @ q)

    def max_linear(self, c: np.ndarray) -> float:
        """Exact maximum of c @ q over q in this polytope."""
        return -self.min_linear(-np.asarray(c, dtype=float))

    def prune_redundant(self, tol: float = 1e-8) -> "Polytope":
        """Remove strictly redundant halfspaces via LP tests."""
        A, b = _dedup_halfspaces(self.A, self.b)
        m = len(b)
        if m <= self.dim + 1:
            return Polytope(A, b)

        keep = np.ones(m, dtype=bool)
        for i in range(m):
            mask = keep.copy()
            mask[i] = False
            if not np.any(mask):
                continue
            oracle = LinearOracle(A[mask], b[mask])
            q_max = oracle.solve(-A[i])
            if q_max is not None and float(A[i] @ q_max) <= b[i] + tol:
                keep[i] = False
        return Polytope(A[keep], b[keep])

    def vertices_2d(self) -> np.ndarray | None:
        """Return extreme vertices of a bounded 2-D polytope (or None if not 2-D / empty)."""
        if self.dim != 2:
            return None
        if self._vertices_2d is not None:
            return self._vertices_2d.copy()
        center, radius = self.chebyshev_center()
        if center is None or radius <= 1e-11:
            return None
        halfspaces = np.column_stack((self.A, -self.b))
        try:
            hs = HalfspaceIntersection(halfspaces, center)
            verts = np.asarray(hs.intersections, dtype=float)
            # Sort counter-clockwise around centroid for convenience
            angles = np.arctan2(verts[:, 1] - center[1], verts[:, 0] - center[0])
            self._vertices_2d = verts[np.argsort(angles)]
            return self._vertices_2d.copy()
        except Exception:
            return None

    def min_distance_to_point(self, point: np.ndarray) -> float:
        """Exact minimum Euclidean distance from a point to this polytope via direct Clarabel QP."""
        pt = np.asarray(point, dtype=float).reshape(-1)
        if self.contains(pt, tol=1e-8):
            return 0.0
        n = self.dim
        P = sparse.eye(n, format="csc", dtype=float)
        q_vec = -pt
        A_csc = sparse.csc_matrix(self.A)
        cones = [clarabel.NonnegativeConeT(self.num_constraints)]
        solver = clarabel.DefaultSolver(P, q_vec, A_csc, self.b, cones, _CLARABEL_SETTINGS)
        sol = solver.solve()
        if sol.x is None:
            return 0.0
        return float(np.linalg.norm(np.asarray(sol.x, dtype=float) - pt))

    def max_distance_to_point(self, point: np.ndarray) -> float:
        """Upper bound (exact in 2-D) on maximum Euclidean distance from a point to this polytope."""
        pt = np.asarray(point, dtype=float).reshape(-1)
        if self.dim == 2:
            verts = self.vertices_2d()
            if verts is not None and len(verts) > 0:
                return float(np.max(np.linalg.norm(verts - pt[None, :], axis=1)))
        lo, hi = self.aabb()
        span = np.maximum(np.abs(hi - pt), np.abs(pt - lo))
        return float(np.linalg.norm(span))

    def min_distance_to(self, other: "Polytope", *, check_intersection: bool = True) -> float:
        """Exact minimum Euclidean distance between two polytopes via direct Clarabel QP."""
        if check_intersection and not self.intersect(other, deduplicate=False).is_empty():
            return 0.0
        n = self.dim
        eye = sparse.eye(n, format="csc", dtype=float)
        P = sparse.bmat([[eye, -eye], [-eye, eye]], format="csc")
        q_vec = np.zeros(2 * n, dtype=float)
        A1 = sparse.csc_matrix(self.A)
        A2 = sparse.csc_matrix(other.A)
        A_blk = sparse.bmat([[A1, None], [None, A2]], format="csc")
        b_blk = np.concatenate((self.b, other.b))
        cones = [clarabel.NonnegativeConeT(len(b_blk))]
        solver = clarabel.DefaultSolver(P, q_vec, A_blk, b_blk, cones, _CLARABEL_SETTINGS)
        sol = solver.solve()
        if sol.x is None:
            return 0.0
        x = np.asarray(sol.x, dtype=float)
        return float(np.linalg.norm(x[:n] - x[n:]))

    def max_distance_to(self, other: "Polytope") -> float:
        """Upper bound (exact in 2-D) on maximum Euclidean distance between two polytopes."""
        if self.dim == 2:
            v1 = self.vertices_2d()
            v2 = other.vertices_2d()
            if v1 is not None and v2 is not None and len(v1) > 0 and len(v2) > 0:
                diff = v1[:, None, :] - v2[None, :, :]
                return float(np.sqrt(np.max(np.sum(diff * diff, axis=-1))))

        lo1, hi1 = self.aabb()
        lo2, hi2 = other.aabb()
        span = np.maximum(np.abs(hi1 - lo2), np.abs(hi2 - lo1))
        return float(np.linalg.norm(span))


def aabbs_overlap(
    box1: tuple[np.ndarray, np.ndarray],
    box2: tuple[np.ndarray, np.ndarray],
    tol: float = 0.0,
) -> bool:
    """Fast O(n) check whether two axis-aligned bounding boxes intersect."""
    lo1, hi1 = box1
    lo2, hi2 = box2
    return bool(np.all(lo1 <= hi2 + tol) and np.all(lo2 <= hi1 + tol))


def shared_facet_center(
    A: np.ndarray,
    b: np.ndarray,
    normal: np.ndarray,
    offset: float,
) -> tuple[np.ndarray | None, float]:
    """Compute the largest (n-1)-D Euclidean ball inside {A q <= b, normal @ q == offset}.

    Returns `(center, radius)`. A positive radius certifies that the two polytopes
    share a genuine (n-1)-dimensional facet rather than touching only at a lower-dimensional
    corner or ridge.
    """
    A_arr = np.asarray(A, dtype=float)
    b_arr = np.asarray(b, dtype=float).reshape(-1)
    u = np.asarray(normal, dtype=float).reshape(-1)
    u_norm = float(np.linalg.norm(u))
    if u_norm < 1e-14:
        return None, -1.0
    u = u / u_norm
    d = float(offset) / u_norm
    n = A_arr.shape[1]

    # Tangent norm of each halfspace normal projected onto u^perp: ||a_k - (a_k . u) u||_2
    proj = A_arr - np.outer(A_arr @ u, u)
    tangent_norms = np.linalg.norm(proj, axis=1)

    solver = quiet_highs()
    inf = highspy.kHighsInf
    solver.addVars(n + 1, np.r_[np.full(n, -inf), 0.0], np.full(n + 1, inf))
    solver.changeColCost(n, -1.0)

    # Inequality rows: A q + tangent_norms * r <= b
    # Equality row:    u^T q + 0 * r == d
    aug = np.vstack((np.column_stack((A_arr, tangent_norms)), np.r_[u, 0.0]))
    lower = np.r_[np.full(len(b_arr), -inf), d]
    upper = np.r_[b_arr, d]
    mat = sparse.csr_matrix(aug)
    solver.addRows(
        len(upper),
        lower,
        upper,
        mat.nnz,
        mat.indptr.astype(np.int32),
        mat.indices.astype(np.int32),
        mat.data,
    )
    if solver.run() == highspy.HighsStatus.kError:
        solver.clearSolver()
        solver.run()
    status = solver.getModelStatus()
    if status == highspy.HighsModelStatus.kOptimal:
        sol = np.asarray(solver.getSolution().col_value, dtype=float)
        return sol[:n].copy(), float(sol[n])
    return None, -1.0


def batch_chebyshev_centers(
    polytopes: Sequence[Polytope],
    *,
    num_threads: int | None = None,
) -> list[tuple[np.ndarray | None, float]]:
    """Compute Chebyshev (center, radius) for many polytopes in parallel via `batch-lp`."""
    results: list[tuple[np.ndarray | None, float] | None] = [None] * len(polytopes)
    pending_indices: list[int] = []
    problems: list[BatchLPProblem] = []

    for idx, poly in enumerate(polytopes):
        if poly._chebyshev is not None:
            c, r = poly._chebyshev
            results[idx] = (None if c is None else c.copy(), r)
            continue
        n = poly.dim
        norms = np.linalg.norm(poly.A, axis=1)
        c_vec = np.zeros(n + 1, dtype=float)
        c_vec[n] = -1.0
        lb = np.r_[np.full(n, -np.inf), 0.0]
        ub = np.full(n + 1, np.inf)
        A_aug = np.column_stack((poly.A, norms)) if poly.num_constraints > 0 else np.zeros((0, n + 1), dtype=float)
        problems.append(BatchLPProblem(c=c_vec, A=A_aug, b=poly.b, bounds=(lb, ub)))
        pending_indices.append(idx)

    if problems:
        sols = solve_batch_lp(problems, num_threads=num_threads)
        for idx, sol in zip(pending_indices, sols):
            poly = polytopes[idx]
            n = poly.dim
            if sol.status == "Optimal" and sol.x is not None:
                x = np.asarray(sol.x, dtype=float)
                poly._chebyshev = (x[:n].copy(), float(x[n]))
            elif sol.status == "Unbounded":
                pt = LinearOracle(poly.A, poly.b).solve()
                poly._chebyshev = (pt, float("inf") if pt is not None else -1.0)
            else:
                poly._chebyshev = (None, -1.0)
            c, r = poly._chebyshev
            results[idx] = (None if c is None else c.copy(), r)

    return [r if r is not None else (None, -1.0) for r in results]


def batch_aabbs(
    polytopes: Sequence[Polytope],
    *,
    num_threads: int | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Compute tight axis-aligned bounding boxes for many polytopes in parallel via `batch-lp`."""
    results: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(polytopes)
    pending: list[int] = []
    problems: list[BatchLPProblem] = []

    for idx, poly in enumerate(polytopes):
        if poly._aabb is not None:
            results[idx] = (poly._aabb[0].copy(), poly._aabb[1].copy())
            continue
        n = poly.dim
        lb = np.full(n, -np.inf)
        ub = np.full(n, np.inf)
        pending.append(idx)
        for axis in range(n):
            c_min = np.zeros(n, dtype=float)
            c_min[axis] = 1.0
            c_max = np.zeros(n, dtype=float)
            c_max[axis] = -1.0
            problems.append(BatchLPProblem(c=c_min, A=poly.A, b=poly.b, bounds=(lb, ub)))
            problems.append(BatchLPProblem(c=c_max, A=poly.A, b=poly.b, bounds=(lb, ub)))

    if problems:
        sols = solve_batch_lp(problems, num_threads=num_threads)
        cursor = 0
        for idx in pending:
            poly = polytopes[idx]
            n = poly.dim
            lo = np.empty(n, dtype=float)
            hi = np.empty(n, dtype=float)
            for axis in range(n):
                r_min = sols[cursor]
                r_max = sols[cursor + 1]
                cursor += 2
                if r_min.status != "Optimal" or r_min.x is None or r_max.status != "Optimal" or r_max.x is None:
                    raise ValueError("Cannot compute AABB of an empty or unbounded polytope")
                lo[axis] = float(r_min.x[axis])
                hi[axis] = float(r_max.x[axis])
            poly._aabb = (lo, hi)
            results[idx] = (lo.copy(), hi.copy())

    return [r for r in results if r is not None]


def batch_shared_facet_centers(
    specs: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    *,
    num_threads: int | None = None,
) -> list[tuple[np.ndarray | None, float]]:
    """Compute (n-1)-D shared-facet Chebyshev balls in parallel via `batch-lp`.

    Each entry in `specs` is `(A, b, unit_normal, offset)`.
    """
    if not specs:
        return []
    problems: list[BatchLPProblem] = []
    valid_indices: list[int] = []
    out: list[tuple[np.ndarray | None, float]] = [(None, -1.0)] * len(specs)

    for idx, (A_arr, b_arr, u_raw, offset) in enumerate(specs):
        u = np.asarray(u_raw, dtype=float).reshape(-1)
        u_norm = float(np.linalg.norm(u))
        if u_norm < 1e-14:
            continue
        u = u / u_norm
        d = float(offset) / u_norm
        n = A_arr.shape[1]
        proj = A_arr - np.outer(A_arr @ u, u)
        tangent_norms = np.linalg.norm(proj, axis=1)

        c_vec = np.zeros(n + 1, dtype=float)
        c_vec[n] = -1.0
        lb = np.r_[np.full(n, -np.inf), 0.0]
        ub = np.full(n + 1, np.inf)
        A_aug = np.column_stack((A_arr, tangent_norms))
        A_eq = np.r_[u, 0.0][None, :]
        b_eq = np.array([d], dtype=float)
        problems.append(BatchLPProblem(c=c_vec, A=A_aug, b=b_arr, A_eq=A_eq, b_eq=b_eq, bounds=(lb, ub)))
        valid_indices.append(idx)

    if problems:
        sols = solve_batch_lp(problems, num_threads=num_threads)
        for idx, sol in zip(valid_indices, sols):
            if sol.status == "Optimal" and sol.x is not None:
                x = np.asarray(sol.x, dtype=float)
                out[idx] = (x[:-1].copy(), float(x[-1]))
    return out


def batch_linear_extrema(
    queries: Sequence[tuple[Polytope, np.ndarray]],
    *,
    num_threads: int | None = None,
) -> list[tuple[float, float]]:
    """Compute exact (min c@q, max c@q) over many (Polytope, c) pairs in parallel via `batch-lp`."""
    if not queries:
        return []
    problems: list[BatchLPProblem] = []
    for poly, c in queries:
        n = poly.dim
        c_arr = np.asarray(c, dtype=float).reshape(-1)
        lb = np.full(n, -np.inf)
        ub = np.full(n, np.inf)
        problems.append(BatchLPProblem(c=c_arr, A=poly.A, b=poly.b, bounds=(lb, ub)))
        problems.append(BatchLPProblem(c=-c_arr, A=poly.A, b=poly.b, bounds=(lb, ub)))

    sols = solve_batch_lp(problems, num_threads=num_threads)
    out: list[tuple[float, float]] = []
    for i in range(len(queries)):
        r_min = sols[2 * i]
        r_max = sols[2 * i + 1]
        if r_min.status != "Optimal" or r_min.objective is None or r_max.status != "Optimal" or r_max.objective is None:
            raise ValueError("Polytope is empty or unbounded for linear extrema")
        out.append((float(r_min.objective), float(-r_max.objective)))
    return out


