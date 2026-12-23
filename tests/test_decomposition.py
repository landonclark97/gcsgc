"""Unit tests for ReLU network extraction and exact affine decomposition."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from gcsgc import CostNetwork, decompose_relu_network


def test_decompose_cost_network_2d_exact() -> None:
    bounds = np.array([[-2.0, 2.0], [-2.0, 2.0]])
    cost_fn = lambda q: np.sin(q[..., 0]) * np.sin(q[..., 1]) + 1.5
    net = CostNetwork.fit(cost_fn, bounds=bounds, hidden_sizes=(6, 6), n_samples=1500, steps=60, seed=42)
    decomp = decompose_relu_network(net, bounds=bounds)

    assert decomp.complete
    assert len(decomp) >= 4
    rng = np.random.default_rng(7)
    samples = rng.uniform(bounds[:, 0], bounds[:, 1], size=(300, 2))
    max_err = decomp.max_reconstruction_error(net, samples)
    assert max_err < 1e-5


def test_decompose_plain_sequential_3d_exact() -> None:
    torch.manual_seed(3)
    mlp = nn.Sequential(
        nn.Linear(3, 5),
        nn.ReLU(),
        nn.Linear(5, 4),
        nn.ReLU(),
        nn.Linear(4, 1),
    )
    mlp.eval()
    bounds = np.array([[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]])
    decomp = decompose_relu_network(mlp, bounds=bounds)

    assert decomp.complete
    assert len(decomp) >= 2
    rng = np.random.default_rng(11)
    samples = rng.uniform(bounds[:, 0], bounds[:, 1], size=(200, 3))
    max_err = decomp.max_reconstruction_error(mlp, samples)
    assert max_err < 1e-5
