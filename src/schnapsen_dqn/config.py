"""Typed configuration loaded from TOML. Unknown or missing keys are errors."""

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

from .opponents import OPPONENTS

SELF_PLAY = "self"


@dataclass(frozen=True)
class NetworkConfig:
    hidden_sizes: list[int]


@dataclass(frozen=True)
class TrainingConfig:
    games: int
    buffer_capacity: int
    warmup_transitions: int
    batch_size: int
    transitions_per_update: int
    learning_rate: float
    final_learning_rate: float
    gamma: float
    max_grad_norm: float
    target_update_every: int
    double_dqn: bool
    epsilon_start: float
    epsilon_end: float
    epsilon_decay_fraction: float
    win_reward: float
    loss_reward: float
    self_play_update_every: int
    checkpoint_every: int
    validate_every: int
    validation_games: int
    validation_opponents: list[str]


@dataclass(frozen=True)
class Config:
    name: str
    deck_size: int
    network: NetworkConfig
    training: TrainingConfig
    opponents: dict[str, float]

    def __post_init__(self) -> None:
        named = set(self.opponents) | set(self.training.validation_opponents)
        unknown = named - set(OPPONENTS) - {SELF_PLAY}
        if unknown:
            raise ValueError(f"Unknown opponents: {sorted(unknown)}")
        if SELF_PLAY in self.training.validation_opponents:
            raise ValueError("Self-play has no meaning as a validation opponent")
        if self.training.validation_games % 2:
            raise ValueError("validation_games must be even: each deal is played twice")
        if self.training.warmup_transitions < self.training.batch_size:
            raise ValueError("warmup_transitions must be at least batch_size")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        data = dict(data)
        return cls(
            network=NetworkConfig(**data.pop("network")),
            training=TrainingConfig(**data.pop("training")),
            **data,
        )


def load_config(path: str | Path) -> Config:
    with open(path, "rb") as file:
        return Config.from_dict(tomllib.load(file))
