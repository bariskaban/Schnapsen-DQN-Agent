"""The Q-learning update."""

import copy

import torch
from torch import nn

from .network import QNetwork, mask_illegal
from .replay import Batch


class Learner:
    def __init__(
        self,
        network: QNetwork,
        learning_rate: float,
        gamma: float,
        max_grad_norm: float,
        target_update_every: int,
        double_dqn: bool,
    ) -> None:
        self.network = network
        self.target_network = copy.deepcopy(network).requires_grad_(False)
        self.optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
        self.gamma = gamma
        self.max_grad_norm = max_grad_norm
        self.target_update_every = target_update_every
        self.double_dqn = double_dqn
        self.loss_function = nn.SmoothL1Loss()  # Huber loss
        self.updates = 0

    @torch.no_grad()
    def targets(self, batch: Batch) -> torch.Tensor:
        """Reward plus the value of the best *legal* next action, or just the reward at the end."""
        target_q = self.target_network(batch.next_states)
        chooser_q = self.network(batch.next_states) if self.double_dqn else target_q
        best = mask_illegal(chooser_q, batch.next_legal).argmax(dim=1, keepdim=True)
        next_values = target_q.gather(1, best).squeeze(1)
        # Terminal rows have an empty mask, so their next value is meaningless.
        next_values = next_values.masked_fill(batch.done, 0.0)
        return batch.rewards + self.gamma * next_values

    def update(self, batch: Batch) -> tuple[float, float]:
        """Do one gradient step. Returns the loss and the mean predicted Q-value."""
        predicted = self.network(batch.states).gather(1, batch.actions.unsqueeze(1)).squeeze(1)
        loss = self.loss_function(predicted, self.targets(batch))
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_update_every == 0:
            self.target_network.load_state_dict(self.network.state_dict())
        return loss.item(), predicted.mean().item()

    def set_learning_rate(self, learning_rate: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate
