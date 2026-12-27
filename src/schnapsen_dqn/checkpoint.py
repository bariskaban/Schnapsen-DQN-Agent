"""Saving and loading networks together with the config that produced them."""

from pathlib import Path

import torch

from .config import Config
from .encoding import Encoder
from .engines import make_engine
from .network import QNetwork


def build_network(config: Config, encoder: Encoder, seed: int) -> QNetwork:
    """Create the network a training run with this seed starts from."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return QNetwork(encoder.state_size, encoder.action_size, config.network.hidden_sizes)


def save_checkpoint(path: Path, network: QNetwork, config: Config, seed: int, games: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"weights": network.state_dict(), "config": config.to_dict(), "seed": seed, "games": games},
        path,
    )


def load_checkpoint(path: Path) -> tuple[QNetwork, Config, int]:
    data = torch.load(path, map_location="cpu", weights_only=True)
    config = Config.from_dict(data["config"])
    network = build_network(config, Encoder(make_engine(config.deck_size)), data["seed"])
    network.load_state_dict(data["weights"])
    return network, config, data["seed"]
