"""
Architecture of the base MLP (Primary).

Identical to tests/assisted_nn/core/models.py Primary so the copied
model/primary.pt weights load directly. Kept local so this experiment
depends only on frozen assisted_nn artifacts (CSVs + weights), not on
assisted_nn package code.
"""
import torch.nn as nn
from typing import List


class Primary(nn.Module):
    """Single vanilla NN for the main predictor (4 -> 32 -> 32 -> 6)."""

    def __init__(self, input_dim: int = 4, hidden_dim: List[int] | None = None, output_dim: int = 6):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = [32, 32]
        layers = []
        previous_dim = input_dim
        for dimension in hidden_dim:
            layers.append(nn.Linear(previous_dim, dimension))
            layers.append(nn.ReLU())
            previous_dim = dimension
        # Output layer: no activation
        layers.append(nn.Linear(previous_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


if __name__ == "__main__":
    import torch
    from gaussian_process.utils.paths import PRIMARY_WEIGHTS_PATH

    model = Primary()
    model.load_state_dict(torch.load(PRIMARY_WEIGHTS_PATH, map_location="cpu"))
    model.eval()
    x = torch.rand(2, 4)
    with torch.no_grad():
        y = model(x)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Primary loaded from {PRIMARY_WEIGHTS_PATH}")
    print(f"params: {n_params}, forward output shape: {tuple(y.shape)}")
