import random
from pathlib import Path

import pytest
from schnapsen.game import Bot

from schnapsen_dqn.config import Config, load_config
from schnapsen_dqn.encoding import Encoder
from schnapsen_dqn.engines import make_engine

CONFIGS = Path(__file__).parent.parent / "configs"


class SpyBot(Bot):
    """Plays random moves and passes every decision to a callback."""

    def __init__(self, seed, callback):
        super().__init__("spy")
        self.rng = random.Random(seed)
        self.callback = callback

    def get_move(self, perspective, leader_move):
        move = self.rng.choice(perspective.valid_moves())
        self.callback(perspective, leader_move, move)
        return move


@pytest.fixture(params=[20, 24])
def engine(request):
    return make_engine(request.param)


@pytest.fixture
def encoder(engine):
    return Encoder(engine)


@pytest.fixture
def tiny_config():
    """A config that trains in about a second."""
    data = load_config(CONFIGS / "schnapsen20.toml").to_dict()
    data["network"]["hidden_sizes"] = [32]
    data["training"].update(
        games=120, buffer_capacity=2_000, warmup_transitions=64, batch_size=32, target_update_every=20,
        self_play_update_every=40, checkpoint_every=60, validate_every=60, validation_games=2,
    )  # fmt: skip
    return Config.from_dict(data)
