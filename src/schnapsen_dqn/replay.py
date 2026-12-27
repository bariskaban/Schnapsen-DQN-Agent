"""A fixed-size uniform replay buffer."""

from typing import NamedTuple, Optional

import numpy as np
import torch


class Batch(NamedTuple):
    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_states: torch.Tensor
    next_legal: torch.Tensor
    done: torch.Tensor


class ReplayBuffer:
    def __init__(self, capacity: int, state_size: int, action_size: int, seed: int) -> None:
        self.capacity = capacity
        self._states = np.zeros((capacity, state_size), dtype=np.float32)
        self._actions = np.zeros(capacity, dtype=np.int64)
        self._rewards = np.zeros(capacity, dtype=np.float32)
        self._next_states = np.zeros((capacity, state_size), dtype=np.float32)
        self._next_legal = np.zeros((capacity, action_size), dtype=bool)
        self._done = np.zeros(capacity, dtype=bool)
        self._rng = np.random.default_rng(seed)
        self._size = 0
        self.total_added = 0

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: Optional[np.ndarray],
        next_legal: Optional[np.ndarray],
    ) -> None:
        """Store a transition. A terminal one has no next state and no mask."""
        i = self.total_added % self.capacity
        done = next_state is None
        if not done and (next_legal is None or not next_legal.any()):
            raise ValueError("A non-terminal transition needs at least one legal next action")
        self._states[i] = state
        self._actions[i] = action
        self._rewards[i] = reward
        self._next_states[i] = 0.0 if done else next_state
        self._next_legal[i] = False if done else next_legal
        self._done[i] = done
        self.total_added += 1
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> Batch:
        if self._size < batch_size:
            raise ValueError(f"Cannot sample {batch_size} transitions from {self._size}")
        i = self._rng.integers(self._size, size=batch_size)
        return Batch(
            torch.from_numpy(self._states[i]),
            torch.from_numpy(self._actions[i]),
            torch.from_numpy(self._rewards[i]),
            torch.from_numpy(self._next_states[i]),
            torch.from_numpy(self._next_legal[i]),
            torch.from_numpy(self._done[i]),
        )
