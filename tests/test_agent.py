import random

import numpy as np
import pytest
import torch
from schnapsen.bots import RandBot
from schnapsen.game import SimpleMoveRequester

from schnapsen_dqn.agent import CollectingQBot, QBot
from schnapsen_dqn.network import QNetwork
from schnapsen_dqn.opponents import OPPONENTS
from schnapsen_dqn.play import play_match
from schnapsen_dqn.replay import ReplayBuffer


def make_network(encoder):
    torch.manual_seed(0)
    return QNetwork(encoder.state_size, encoder.action_size, [32])


class CheckingRequester(SimpleMoveRequester):
    """Checks each move against the engine's list, independently of the agent."""

    checked = 0

    def get_move(self, bot, perspective, leader_move):
        move = super().get_move(bot, perspective, leader_move)
        assert move in perspective.valid_moves()
        self.checked += 1
        return move


@pytest.mark.parametrize("epsilon", [0.0, 0.5, 1.0])
def test_illegal_moves_are_never_chosen_in_games(engine, encoder, epsilon):
    engine.move_requester = CheckingRequester()
    bot = QBot(make_network(encoder), encoder, epsilon, random.Random(0))
    rng = random.Random(1)
    for _ in range(100):
        engine.play_game(bot, RandBot(random.Random(2)), rng)
    assert engine.move_requester.checked > 500


def test_illegal_action_is_skipped_even_with_the_highest_value(encoder):
    network = make_network(encoder)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()
        network.layers[-1].bias.copy_(torch.arange(encoder.action_size, dtype=torch.float32))
    legal = encoder.mask([2, 5])
    assert QBot(network, encoder).choose_action(np.zeros(encoder.state_size, dtype=np.float32), legal) == 5


def test_transitions_link_consecutive_decisions(engine, encoder):
    decisions = []

    class Recorder(CollectingQBot):
        def on_decision(self, state, legal, action):
            decisions.append((state, legal, action))
            super().on_decision(state, legal, action)

    buffer = ReplayBuffer(1_000, encoder.state_size, encoder.action_size, seed=0)
    bot = Recorder(
        buffer, win_reward=1.0, loss_reward=-1.0,
        network=make_network(encoder), encoder=encoder, epsilon=1.0, rng=random.Random(0),
    )  # fmt: skip
    start = 0
    for game in range(40):
        other = RandBot(random.Random(game))
        players = (bot, other) if game % 2 else (other, bot)
        won = engine.play_game(*players, random.Random(game))[0] is bot
        count = len(decisions) - start
        assert len(buffer) == start + count  # one transition per decision
        for i in range(start, start + count):
            state, _, action = decisions[i]
            np.testing.assert_array_equal(buffer._states[i], state)
            assert buffer._actions[i] == action
            if i == start + count - 1:
                assert buffer._done[i] and not buffer._next_legal[i].any()
                assert buffer._rewards[i] == (1.0 if won else -1.0)
            else:
                assert not buffer._done[i] and buffer._rewards[i] == 0.0
                np.testing.assert_array_equal(buffer._next_states[i], decisions[i + 1][0])
                np.testing.assert_array_equal(buffer._next_legal[i], decisions[i + 1][1])
        start += count


@pytest.mark.parametrize("opponent", list(OPPONENTS))
def test_match_is_reproducible_balanced_and_splittable(engine, encoder, opponent):
    bot = QBot(make_network(encoder), encoder)
    whole = play_match(bot, opponent, engine, "test", 0, range(6))
    parts = play_match(bot, opponent, engine, "test", 0, range(2)) + play_match(
        bot, opponent, engine, "test", 0, range(2, 6)
    )
    assert whole == parts
    assert whole.games_leading == whole.games_following == 6


def test_evaluation_refuses_exploration(engine, encoder):
    bot = QBot(make_network(encoder), encoder, 0.1, random.Random(0))
    with pytest.raises(ValueError):
        play_match(bot, "RandBot", engine, "test", 0, range(1))
