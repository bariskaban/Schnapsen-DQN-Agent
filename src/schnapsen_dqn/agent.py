"""Bots that play with a Q-network."""

import random
from typing import Optional

import numpy as np
import torch
from schnapsen.game import Bot, Move, PlayerPerspective

from .encoding import Encoder
from .network import QNetwork, mask_illegal
from .replay import ReplayBuffer


class QBot(Bot):
    """Plays epsilon-greedily among the legal moves. It never learns.

    With the default epsilon of 0 it is deterministic, which is how it is
    evaluated.
    """

    def __init__(
        self,
        network: QNetwork,
        encoder: Encoder,
        epsilon: float = 0.0,
        rng: Optional[random.Random] = None,
        name: str = "dqn",
    ) -> None:
        super().__init__(name)
        if epsilon > 0 and rng is None:
            raise ValueError("Exploration needs a random generator")
        self.network = network
        self.encoder = encoder
        self.epsilon = epsilon
        self.rng = rng

    def get_move(self, perspective: PlayerPerspective, leader_move: Optional[Move]) -> Move:
        state = self.encoder.encode_state(perspective, leader_move)
        moves = self.encoder.legal_actions(perspective)
        legal = self.encoder.mask(moves)
        action = self.choose_action(state, legal)
        self.on_decision(state, legal, action)
        return moves[action]

    def choose_action(self, state: np.ndarray, legal: np.ndarray) -> int:
        if self.epsilon > 0 and self.rng.random() < self.epsilon:
            return self.rng.choice(np.flatnonzero(legal).tolist())
        with torch.no_grad():
            q_values = self.network(torch.from_numpy(state))
            return int(mask_illegal(q_values, torch.from_numpy(legal)).argmax())

    def on_decision(self, state: np.ndarray, legal: np.ndarray, action: int) -> None:
        """Hook for subclasses that record experience."""


class CollectingQBot(QBot):
    """A QBot that stores its own experience in a replay buffer.

    A transition runs from one decision of this bot to its next decision.
    Whatever the opponent does in between counts as part of the environment.
    The last transition is closed by the engine's end-of-game notification.
    """

    def __init__(self, buffer: ReplayBuffer, win_reward: float, loss_reward: float, **kwargs) -> None:
        super().__init__(**kwargs)
        self.buffer = buffer
        self.win_reward = win_reward
        self.loss_reward = loss_reward
        self._pending: Optional[tuple[np.ndarray, int]] = None

    def on_decision(self, state: np.ndarray, legal: np.ndarray, action: int) -> None:
        if self._pending is not None:
            self.buffer.add(*self._pending, 0.0, state, legal)
        self._pending = (state, action)

    def notify_game_end(self, won: bool, perspective: PlayerPerspective) -> None:
        if self._pending is not None:
            reward = self.win_reward if won else self.loss_reward
            self.buffer.add(*self._pending, reward, None, None)
        self._pending = None
