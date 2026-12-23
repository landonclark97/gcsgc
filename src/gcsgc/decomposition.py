"""Exact affine linear-cost region enumeration for ReLU MLPs via persistent HiGHS DFS.

Adapted from the incremental simplex DFS + interior-ball witness-reuse strategy:
instead of flipping neuron signs one bit at a time on a fixed region, we traverse
neurons layer-by-layer while maintaining a single persistent HiGHS LP solver with
an interior Chebyshev ball radius variable and skip LP solves whenever the parent
witness already lies strictly inside the new activation halfspace.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Callable, Sequence

import highspy
import numpy as np
from torch import nn

from .network import extract_relu_layers
from .polytope import Polytope, checked_bounds, quiet_highs


@dataclass
class LinearCostRegion:
    """Convex polytope H where the ReLU cost network is affine: c(q) = p @ q + o."""

    polytope: Polytope
    p: np.ndarray  # (n,) linear cost gradient
    o: float  # scalar affine cost offset
    witness: np.ndarray  # strictly interior configuration inside H
    pattern: tuple[int, ...] = ()
    activation_A: np.ndarray | None = None  # internal ReLU activation halfspace normals
    activation_b: np.ndarray | None = None  # internal ReLU activation halfspace offsets

    def cost(self, q: np.ndarray) -> float:
        q_arr = np.asarray(q, dtype=float).reshape(-1)
        return float(self.p @ q_arr + self.o)


@dataclass
class LinearCostDecomposition:
    """Collection of exact affine linear-cost regions covering a bounded domain."""

    regions: list[LinearCostRegion]
    lower: np.ndarray
    upper: np.ndarray
    complete: bool
    stats: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.regions)

    def __iter__(self):
        return iter(self.regions)

    def find_region(self, q: np.ndarray, tol: float = 1e-7) -> LinearCostRegion | None:
        q_arr = np.asarray(q, dtype=float).reshape(-1)
        for region in self.regions:
            if region.polytope.contains(q_arr, tol=tol):
                return region
        return None

    def evaluate(self, q: np.ndarray, tol: float = 1e-7) -> float:
        region = self.find_region(q, tol=tol)
        if region is None:
            raise ValueError("Configuration does not fall inside any decomposed linear-cost region")
        return region.cost(q)

    def max_reconstruction_error(self, model: nn.Module, samples: np.ndarray, tol: float = 1e-6) -> float:
        """Verify exactness of the piecewise-linear decomposition against the PyTorch model."""
        import torch

        pts = np.asarray(samples, dtype=float)
        with torch.no_grad():
            preds = model(torch.from_numpy(pts.astype(np.float32))).cpu().numpy().reshape(-1).astype(float)
        max_err = 0.0
        for q, y_hat in zip(pts, preds):
            region = self.find_region(q, tol=tol)
            if region is None:
                raise RuntimeError(f"Sample {q} not covered by any decomposed region")
            max_err = max(max_err, abs(region.cost(q) - float(y_hat)))
        return float(max_err)


def decompose_relu_network(
    model: nn.Module,
    bounds: np.ndarray | Sequence[Sequence[float]],
    *,
    max_regions: int | None = 100_000,
    interior_tolerance: float = 1e-9,
    time_limit_seconds: float | None = None,
    progress: Callable[[dict], None] | None = None,
) -> LinearCostDecomposition:
    """Decompose a scalar-output ReLU MLP into exact affine-cost convex polytopes.

    Parameters
    ----------
    model:
        A `CostNetwork` or `torch.nn.Sequential` of `nn.Linear` + `nn.ReLU`/`nn.LeakyReLU`.
    bounds:
        Array of shape `(n, 2)` giving `[lower, upper]` configuration bounds.
    max_regions:
        Optional hard cap on enumerated regions (`None` disables the cap).
    interior_tolerance:
        Minimum Chebyshev ball radius required to accept a region as full-dimensional.
    time_limit_seconds:
        Optional wall-clock budget in seconds.
    progress:
        Optional callback invoked every 500 discovered regions and at completion.
    """
    lower, upper = checked_bounds(bounds)
    n = len(lower)
    net = extract_relu_layers(model)

    if net.input_dim != n:
        raise ValueError(f"Model input_dim ({net.input_dim}) does not match bounds dim ({n})")
    if interior_tolerance <= 0:
        raise ValueError("interior_tolerance must be positive")
    if max_regions is not None and max_regions < 1:
        raise ValueError("max_regions must be >= 1 or None")
    if time_limit_seconds is not None and (not np.isfinite(time_limit_seconds) or time_limit_seconds <= 0):
        raise ValueError("time_limit_seconds must be positive and finite, or None")

    for layer in net.hidden_layers:
        if not np.isfinite(layer.weight).all() or not np.isfinite(layer.bias).all():
            raise ValueError("Model contains non-finite weights or biases")
    if not np.isfinite(net.output_weight).all() or not np.isfinite(net.output_bias).all():
        raise ValueError("Model output layer contains non-finite parameters")

    solver = quiet_highs()
    max_radius = float(np.min((upper - lower) / 2.0))
    # Variable n is the radius r of an inscribed Euclidean ball.
    solver.addVars(n + 1, np.r_[lower, 0.0], np.r_[upper, max_radius])
    solver.changeColCost(n, -1.0)
    indices = np.arange(n + 1, dtype=np.int32)

    rows = [row for row in np.vstack((np.eye(n, dtype=float), -np.eye(n, dtype=float)))]
    rhs = list(np.r_[upper, -lower])
    for row, bound in zip(rows, rhs):
        solver.addRow(-highspy.kHighsInf, float(bound), n + 1, indices, np.r_[row, 1.0])

    regions: list[LinearCostRegion] = []
    pattern: list[int] = []
    stats = dict(lp_solves=0, witness_reuses=0, zero_volume_branches=0)
    started = time.perf_counter()
    deadline = None if time_limit_seconds is None else started + time_limit_seconds

    class _BudgetReached(Exception):
        pass

    def check_deadline() -> None:
        if deadline is not None and time.perf_counter() >= deadline:
            raise _BudgetReached("time_budget")

    def solve_interior() -> np.ndarray | None:
        check_deadline()
        stats["lp_solves"] += 1
        status = solver.run()
        check_deadline()
        if status == highspy.HighsStatus.kError:
            solver.clearSolver()
            if solver.run() == highspy.HighsStatus.kError:
                raise RuntimeError("Persistent HiGHS failed after cold retry")
        mstatus = solver.getModelStatus()
        if mstatus == highspy.HighsModelStatus.kInfeasible:
            return None
        if mstatus != highspy.HighsModelStatus.kOptimal:
            raise RuntimeError(f"Unexpected decomposition LP status: {mstatus}")
        sol = np.asarray(solver.getSolution().col_value, dtype=float)
        if sol[-1] <= interior_tolerance:
            stats["zero_volume_branches"] += 1
            return None
        return sol

    def visit_layer(layer_idx: int, W: np.ndarray, bias: np.ndarray, witness: np.ndarray) -> None:
        check_deadline()
        if layer_idx == len(net.hidden_layers):
            if max_regions is not None and len(regions) >= max_regions:
                raise _BudgetReached("region_budget")
            # Scalar output: c(q) = output_scale * (output_W @ (W q + bias) + output_b) + output_center
            p_vec = (net.output_scale * (net.output_weight @ W)).reshape(-1)
            o_val = float(net.output_scale * ((net.output_weight @ bias + net.output_bias).item()) + net.output_center)
            rows_arr = np.asarray(rows, dtype=float)
            rhs_arr = np.asarray(rhs, dtype=float)
            poly = Polytope.from_halfspaces(rows_arr, rhs_arr)
            # First 2*n rows are domain box bounds; remaining rows are internal activation hyperplanes
            act_A = rows_arr[2 * n :].copy()
            act_b = rhs_arr[2 * n :].copy()
            regions.append(LinearCostRegion(poly, p_vec, o_val, witness[:n].copy(), tuple(pattern), act_A, act_b))
            if progress is not None and len(regions) % 500 == 0:
                progress(dict(stage="decomposition", regions=len(regions), **stats, seconds=time.perf_counter() - started))
            return

        layer = net.hidden_layers[layer_idx]
        pre_W = layer.weight @ W
        pre_b = layer.weight @ bias + layer.bias
        alpha = layer.negative_slope
        signs = np.ones(len(pre_b), dtype=float)

        def visit_neuron(k: int, point: np.ndarray) -> None:
            check_deadline()
            if k == len(pre_b):
                scale = np.where(signs > 0.0, 1.0, alpha)
                visit_layer(layer_idx + 1, scale[:, None] * pre_W, scale * pre_b, point)
                return

            a = pre_W[k]
            b = float(pre_b[k])
            norm = float(np.linalg.norm(a))
            if alpha[k] == 1.0 or norm < 1e-14:
                signs[k] = 1.0 if (alpha[k] == 1.0 or b >= 0.0) else -1.0
                pattern.append(int(signs[k] > 0.0))
                try:
                    visit_neuron(k + 1, point)
                finally:
                    pattern.pop()
                return

            a_unit = a / norm
            b_unit = b / norm
            first = 1 if float(a_unit @ point[:n]) + b_unit >= 0.0 else -1
            for sign in (first, -first):
                # sign = +1 => a_unit @ q + b_unit >= 0 => -a_unit @ q <= b_unit
                # sign = -1 => a_unit @ q + b_unit <= 0 =>  a_unit @ q <= -b_unit
                row = -sign * a_unit
                bound = sign * b_unit
                solver.addRow(-highspy.kHighsInf, float(bound), n + 1, indices, np.r_[row, 1.0])
                rows.append(row)
                rhs.append(bound)
                signs[k] = float(sign)
                pattern.append(int(sign > 0))
                try:
                    slack = bound - float(row @ point[:n])
                    if slack > interior_tolerance:
                        child = point.copy()
                        child[-1] = min(point[-1], slack)
                        stats["witness_reuses"] += 1
                    else:
                        child = solve_interior()
                    if child is not None:
                        visit_neuron(k + 1, child)
                finally:
                    rows.pop()
                    rhs.pop()
                    pattern.pop()
                    solver.deleteRows(1, np.array([solver.getNumRow() - 1], dtype=np.int32))

        visit_neuron(0, witness)

    complete = True
    stop_reason = "complete"
    init_W = np.diag(1.0 / net.input_scale)
    init_b = -net.input_center / net.input_scale
    init_witness = np.r_[0.5 * (lower + upper), max_radius]
    try:
        visit_layer(0, init_W, init_b, init_witness)
    except _BudgetReached as exc:
        complete = False
        stop_reason = str(exc)

    stats.update(
        seconds=time.perf_counter() - started,
        regions=len(regions),
        status=stop_reason,
        max_regions=max_regions,
        time_limit_seconds=time_limit_seconds,
        interior_tolerance=interior_tolerance,
    )
    if progress is not None:
        progress(dict(stage="decomposition", **stats))
    return LinearCostDecomposition(regions, lower, upper, complete, stats)
