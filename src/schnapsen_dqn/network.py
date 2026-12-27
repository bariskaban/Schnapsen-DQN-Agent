"""The Q-network and masked action selection."""

from typing import Sequence

import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, state_size: int, action_size: int, hidden_sizes: Sequence[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = state_size
        for hidden in hidden_sizes:
            layers += [nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        layers.append(nn.Linear(width, action_size))
        self.layers = nn.Sequential(*layers)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.layers(states)


def mask_illegal(q_values: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    """Set illegal actions to minus infinity so that max and argmax skip them."""
    return q_values.masked_fill(~legal, float("-inf"))
