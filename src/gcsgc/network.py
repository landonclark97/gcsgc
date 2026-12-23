"""ReLU cost-function neural networks and affine layer extraction."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn

from .polytope import checked_bounds


@dataclass(frozen=True)
class ReLULayer:
    """Extracted affine parameters for a single hidden (Leaky)ReLU layer."""

    weight: np.ndarray  # (out_dim, in_dim)
    bias: np.ndarray  # (out_dim,)
    negative_slope: np.ndarray  # (out_dim,), 0.0 for standard ReLU


@dataclass(frozen=True)
class ExtractedNetwork:
    """Normalized representation of a scalar-output ReLU MLP for exact decomposition."""

    input_dim: int
    hidden_layers: tuple[ReLULayer, ...]
    output_weight: np.ndarray  # (1, last_hidden)
    output_bias: np.ndarray  # (1,)
    input_center: np.ndarray  # (input_dim,)
    input_scale: np.ndarray  # (input_dim,)
    output_center: float
    output_scale: float


class CostNetwork(nn.Module):
    """Feedforward ReLU MLP with built-in input/output normalization and L-BFGS/AdamW fitting."""

    def __init__(
        self,
        input_dim: int,
        hidden_sizes: Sequence[int] = (7, 7, 7),
        *,
        input_center: np.ndarray | None = None,
        input_scale: np.ndarray | None = None,
        output_center: float = 0.0,
        output_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if input_dim < 1 or len(hidden_sizes) < 1:
            raise ValueError("CostNetwork requires input_dim >= 1 and at least one hidden layer")
        self.input_dim = int(input_dim)
        self.hidden_sizes = tuple(int(h) for h in hidden_sizes)

        layers: list[nn.Linear] = []
        prev = self.input_dim
        for width in self.hidden_sizes:
            layers.append(nn.Linear(prev, width))
            prev = width
        self.hidden = nn.ModuleList(layers)
        self.output = nn.Linear(prev, 1)

        ic = np.zeros(self.input_dim, dtype=np.float32) if input_center is None else np.asarray(input_center, dtype=np.float32)
        isc = np.ones(self.input_dim, dtype=np.float32) if input_scale is None else np.asarray(input_scale, dtype=np.float32)
        self.register_buffer("input_center", torch.from_numpy(ic.copy()))
        self.register_buffer("input_scale", torch.from_numpy(isc.copy()))
        self.register_buffer("output_center", torch.tensor(float(output_center), dtype=torch.float32))
        self.register_buffer("output_scale", torch.tensor(float(output_scale), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = (x - self.input_center) / self.input_scale
        for layer in self.hidden:
            z = torch.relu(layer(z))
        y = self.output(z).squeeze(-1)
        return y * self.output_scale + self.output_center

    @torch.no_grad()
    def predict(self, q: np.ndarray) -> np.ndarray:
        """Evaluate the network on a single point (n,) or batch (N, n) of NumPy configurations."""
        arr = np.asarray(q, dtype=np.float32)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        device = self.output.weight.device
        out = self.forward(torch.from_numpy(arr).to(device)).cpu().numpy().astype(float)
        return float(out[0]) if single else out

    @classmethod
    def fit(
        cls,
        cost_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        bounds: np.ndarray | Sequence[Sequence[float]] | None = None,
        *,
        samples: tuple[np.ndarray, np.ndarray] | None = None,
        hidden_sizes: Sequence[int] = (7, 7, 7),
        n_samples: int = 4000,
        optimizer: str = "lbfgs",
        steps: int = 120,
        lr: float | None = None,
        seed: int = 0,
        device: str = "cpu",
    ) -> "CostNetwork":
        """Fit a ReLU CostNetwork to either `cost_fn` sampled over `bounds` or precomputed `(X, y)`."""
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        if samples is not None:
            X, y = np.asarray(samples[0], dtype=float), np.asarray(samples[1], dtype=float).reshape(-1)
            if X.ndim != 2 or len(X) != len(y):
                raise ValueError("samples must be (X, y) with X of shape (N, n) and y of shape (N,)")
            if bounds is not None:
                lo, hi = checked_bounds(bounds)
            else:
                lo, hi = X.min(axis=0), X.max(axis=0)
        else:
            if cost_fn is None or bounds is None:
                raise ValueError("Provide either (cost_fn, bounds) or samples=(X, y)")
            lo, hi = checked_bounds(bounds)
            X = rng.uniform(lo, hi, size=(n_samples, len(lo)))
            y = np.asarray(cost_fn(X), dtype=float).reshape(-1)
            if len(y) != len(X):
                raise ValueError("cost_fn must return one scalar cost per configuration")

        input_center = 0.5 * (lo + hi)
        input_scale = np.maximum(0.5 * (hi - lo), 1e-6)
        output_center = float(np.mean(y))
        output_scale = float(max(np.std(y), 1e-6))

        model = cls(
            len(lo),
            hidden_sizes=hidden_sizes,
            input_center=input_center,
            input_scale=input_scale,
            output_center=output_center,
            output_scale=output_scale,
        ).to(device)

        X_t = torch.from_numpy(X.astype(np.float32)).to(device)
        y_t = torch.from_numpy(y.astype(np.float32)).to(device)
        loss_fn = nn.MSELoss()

        opt_name = optimizer.lower()
        if opt_name == "lbfgs":
            opt = torch.optim.LBFGS(
                model.parameters(),
                lr=1.0 if lr is None else lr,
                max_iter=steps,
                history_size=50,
                line_search_fn="strong_wolfe",
            )

            def closure() -> torch.Tensor:
                opt.zero_grad()
                loss = loss_fn(model(X_t), y_t)
                loss.backward()
                return loss

            opt.step(closure)
        elif opt_name == "adamw":
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3 if lr is None else lr)
            for _ in range(steps):
                opt.zero_grad()
                loss = loss_fn(model(X_t), y_t)
                loss.backward()
                opt.step()
        else:
            raise ValueError(f"Unsupported optimizer '{optimizer}'; choose 'lbfgs' or 'adamw'")

        model.eval()
        return model


def extract_relu_layers(model: nn.Module) -> ExtractedNetwork:
    """Extract exact affine weights from a CostNetwork or nn.Sequential ReLU/LeakyReLU MLP."""
    to_np = lambda t: t.detach().cpu().numpy().astype(float, copy=True)

    if isinstance(model, CostNetwork):
        hidden = tuple(
            ReLULayer(
                weight=to_np(layer.weight),
                bias=to_np(layer.bias),
                negative_slope=np.zeros(layer.out_features, dtype=float),
            )
            for layer in model.hidden
        )
        return ExtractedNetwork(
            input_dim=model.input_dim,
            hidden_layers=hidden,
            output_weight=to_np(model.output.weight),
            output_bias=to_np(model.output.bias),
            input_center=to_np(model.input_center),
            input_scale=to_np(model.input_scale),
            output_center=float(model.output_center.item()),
            output_scale=float(model.output_scale.item()),
        )

    if isinstance(model, nn.Sequential):
        modules = list(model.children())
        hidden_layers: list[ReLULayer] = []
        pending_linear: nn.Linear | None = None
        for mod in modules:
            if isinstance(mod, nn.Linear):
                if pending_linear is not None:
                    raise ValueError("Two consecutive nn.Linear layers without an activation are not supported")
                pending_linear = mod
            elif isinstance(mod, nn.ReLU):
                if pending_linear is None:
                    raise ValueError("Activation without preceding nn.Linear")
                hidden_layers.append(
                    ReLULayer(
                        weight=to_np(pending_linear.weight),
                        bias=to_np(pending_linear.bias),
                        negative_slope=np.zeros(pending_linear.out_features, dtype=float),
                    )
                )
                pending_linear = None
            elif isinstance(mod, nn.LeakyReLU):
                if pending_linear is None:
                    raise ValueError("Activation without preceding nn.Linear")
                hidden_layers.append(
                    ReLULayer(
                        weight=to_np(pending_linear.weight),
                        bias=to_np(pending_linear.bias),
                        negative_slope=np.full(pending_linear.out_features, float(mod.negative_slope), dtype=float),
                    )
                )
                pending_linear = None
            else:
                raise ValueError(f"Unsupported layer type in nn.Sequential: {type(mod).__name__}")

        if pending_linear is None or pending_linear.out_features != 1:
            raise ValueError("Model must end with a scalar nn.Linear(..., 1) output layer")
        if not hidden_layers:
            raise ValueError("Model must contain at least one hidden ReLU/LeakyReLU layer")

        in_dim = hidden_layers[0].weight.shape[1]
        return ExtractedNetwork(
            input_dim=in_dim,
            hidden_layers=tuple(hidden_layers),
            output_weight=to_np(pending_linear.weight),
            output_bias=to_np(pending_linear.bias),
            input_center=np.zeros(in_dim, dtype=float),
            input_scale=np.ones(in_dim, dtype=float),
            output_center=0.0,
            output_scale=1.0,
        )

    raise TypeError("Expected a CostNetwork or nn.Sequential of nn.Linear + nn.ReLU/nn.LeakyReLU layers")
