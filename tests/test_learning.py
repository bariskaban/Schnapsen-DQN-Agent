import csv

import numpy as np
import pytest
import torch

from schnapsen_dqn.checkpoint import build_network, load_checkpoint
from schnapsen_dqn.encoding import Encoder
from schnapsen_dqn.engines import make_engine
from schnapsen_dqn.evaluate import evaluate
from schnapsen_dqn.learner import Learner
from schnapsen_dqn.network import QNetwork
from schnapsen_dqn.replay import Batch, ReplayBuffer
from schnapsen_dqn.report import insert_table, make_table, mean_and_margin
from schnapsen_dqn.seeding import derive_seed
from schnapsen_dqn.train import train


def same_weights(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_buffer_wraps_and_validates():
    buffer = ReplayBuffer(3, 2, 2, seed=0)
    for i in range(5):
        buffer.add(np.full(2, i), 0, 0.0, np.zeros(2), np.array([True, False]))
    assert len(buffer) == 3 and buffer.total_added == 5
    assert set(buffer._states[:, 0]) == {2, 3, 4}
    with pytest.raises(ValueError):
        buffer.add(np.zeros(2), 0, 0.0, np.zeros(2), np.zeros(2, dtype=bool))
    with pytest.raises(ValueError):
        buffer.sample(4)


@pytest.mark.parametrize("double_dqn", [True, False])
def test_targets_ignore_illegal_actions_and_stop_at_the_end(double_dqn):
    network = QNetwork(1, 3, [])
    with torch.no_grad():
        network.layers[0].weight.zero_()
        network.layers[0].bias.copy_(torch.tensor([0.1, 0.5, 9.0]))  # action 2 looks best but is illegal
    learner = Learner(network, 1e-3, 0.9, 10.0, 100, double_dqn)
    batch = Batch(
        states=torch.zeros(2, 1),
        actions=torch.tensor([0, 0]),
        rewards=torch.tensor([0.0, -1.0]),
        next_states=torch.zeros(2, 1),
        next_legal=torch.tensor([[True, True, False], [False, False, False]]),
        done=torch.tensor([False, True]),
    )
    torch.testing.assert_close(learner.targets(batch), torch.tensor([0.45, -1.0]))


def test_target_network_only_changes_on_schedule():
    network = QNetwork(2, 2, [4])
    learner = Learner(network, 1e-2, 1.0, 10.0, 2, True)
    batch = Batch(
        torch.ones(4, 2), torch.zeros(4, dtype=torch.long), torch.ones(4), torch.zeros(4, 2),
        torch.zeros(4, 2, dtype=torch.bool), torch.ones(4, dtype=torch.bool),
    )  # fmt: skip
    learner.update(batch)
    assert not same_weights(network, learner.target_network)
    learner.update(batch)
    assert same_weights(network, learner.target_network)


def test_training_fills_buffer_changes_weights_and_is_reproducible(tiny_config, tmp_path):
    initial = build_network(tiny_config, Encoder(make_engine(20)), seed=3)
    first = train(tiny_config, 3, tmp_path / "a")
    second = train(tiny_config, 3, tmp_path / "b")
    other = train(tiny_config, 4, tmp_path / "c")
    assert not same_weights(initial, first)
    assert same_weights(first, second)
    assert not same_weights(first, other)
    assert all(torch.isfinite(p).all() for p in first.parameters())

    with open(tmp_path / "a" / "train_log.csv") as file:
        last = list(csv.DictReader(file))[-1]
    assert int(last["transitions"]) > 120 and int(last["updates"]) > 50 and float(last["mean_loss"]) > 0
    assert (tmp_path / "a" / "checkpoints" / "games_60.pt").exists()
    loaded, config, seed = load_checkpoint(tmp_path / "a" / "final.pt")
    assert same_weights(loaded, first) and config == tiny_config and seed == 3


def test_evaluation_to_table(tiny_config, tmp_path):
    for seed in (1, 2):
        train(tiny_config, seed, tmp_path / f"seed_{seed}")
    weights = (tmp_path / "seed_1" / "final.pt").read_bytes()
    rows = evaluate(tmp_path, games=4, jobs=2)
    assert rows == evaluate(tmp_path, games=4, jobs=1)
    assert (tmp_path / "seed_1" / "final.pt").read_bytes() == weights
    assert len(rows) == 2 * 2 * 5 * 2 and all(row["games"] == 2 for row in rows)
    path = tmp_path / "results.csv"
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    table = make_table({20: path, 24: path})
    header, _, *body = table.splitlines()
    assert header == "| Opponent | 20 cards, trained | 20 cards, untrained | 24 cards, trained | 24 cards, untrained |"
    assert len(body) == 5 and all(line.count("±") == 4 for line in body)
    readme = "a\n<!-- results:start -->\nold\n<!-- results:end -->\nb"
    assert insert_table(readme, table).replace(table, "T") == readme.replace("old", "T")


def test_confidence_interval():
    mean, margin = mean_and_margin([0.5, 0.6, 0.7, 0.6, 0.6])
    assert mean == pytest.approx(0.6)
    assert margin == pytest.approx(2.776 * 0.0707107 / 5**0.5, rel=1e-3)


def test_random_streams_differ_by_purpose():
    assert len({derive_seed(purpose, 1) for purpose in ("train", "validation", "evaluation")}) == 3
