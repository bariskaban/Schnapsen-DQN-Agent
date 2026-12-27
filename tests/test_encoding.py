import random

import numpy as np
import pytest
from schnapsen.deck import Card, Suit
from schnapsen.game import FollowerPerspective, GamePhase, LeaderPerspective, Marriage, RegularMove, TrumpExchange

from conftest import SpyBot
from schnapsen_dqn.encoding import CARD_PLANES, SCALARS


def play(engine, callback, games=100):
    for seed in range(games):
        engine.play_game(SpyBot(seed, callback), SpyBot(seed + 10_000, callback), random.Random(seed))


def planes_of(encoder, state):
    values = state[: -len(SCALARS)].reshape(len(CARD_PLANES), encoder.deck_size)
    return dict(zip(CARD_PLANES, values))


def test_sizes_follow_from_the_deck(engine, encoder):
    deck = len(engine.deck_generator.get_initial_deck())
    assert encoder.state_size == 7 * deck + 8
    assert encoder.action_size == deck + 4 + 1


def test_state_has_expected_shape_and_range(engine, encoder):
    def check(perspective, leader_move, move):
        state = encoder.encode_state(perspective, leader_move)
        assert state.shape == (encoder.state_size,) and state.dtype == np.float32
        assert np.isfinite(state).all() and state.min() >= 0 and state.max() <= 2

    play(engine, check)


def test_state_does_not_depend_on_hidden_cards(engine, encoder):
    """Redistribute all cards the player cannot know. The encoding must not change."""
    rng = random.Random(0)
    redistributed = [0]

    def opponent_hand(perspective, state):
        return (state.follower if perspective.am_i_leader() else state.leader).hand.cards

    def check(perspective, leader_move, move):
        if perspective.get_phase() is GamePhase.TWO:
            return
        expected = encoder.encode_state(perspective, leader_move)
        hands = set()
        for _ in range(3):
            state = perspective.make_assumption(leader_move, rng)
            hands.add(frozenset(opponent_hand(perspective, state)))
            if perspective.am_i_leader():
                other = LeaderPerspective(state, engine)
            else:
                other = FollowerPerspective(state, engine, leader_move)
            np.testing.assert_array_equal(encoder.encode_state(other, leader_move), expected)
        redistributed[0] += len(hands) > 1

    play(engine, check)
    assert redistributed[0] > 100  # the check above really did vary the hidden cards


def test_every_card_is_accounted_for(engine, encoder):
    def check(perspective, leader_move, move):
        planes = planes_of(encoder, encoder.encode_state(perspective, leader_move))
        location = sum(planes[name] for name in CARD_PLANES)
        np.testing.assert_array_equal(location, 1)
        assert planes["in_my_hand"].sum() == len(perspective.get_hand())
        hidden = planes["unseen"].sum()
        if perspective.get_phase() is GamePhase.TWO:
            assert hidden == 0
        else:
            opponent_unknown = 5 - planes["known_in_opponent_hand"].sum() - planes["led_this_trick"].sum()
            assert hidden == perspective.get_talon_size() - 1 + opponent_unknown

    play(engine, check)


def test_opponent_marriage_reveals_both_cards(engine, encoder):
    seen = [0]

    def check(perspective, leader_move, move):
        if leader_move is not None and leader_move.is_marriage():
            seen[0] += 1
            state = encoder.encode_state(perspective, leader_move)
            planes, trump = planes_of(encoder, state), perspective.get_trump_suit()
            king = encoder.action_index(RegularMove(leader_move.king_card), trump)
            queen = encoder.action_index(RegularMove(leader_move.queen_card), trump)
            # The engine plays the king, so the queen is still in the opponent's hand.
            assert planes["led_this_trick"][king] == 1 and planes["known_in_opponent_hand"][king] == 0
            assert planes["known_in_opponent_hand"][queen] == 1 and planes["led_this_trick"][queen] == 0
            assert state[-1] == 1

    play(engine, check)
    assert seen[0] > 0


@pytest.mark.parametrize("trump", list(Suit))
def test_actions_are_distinct_and_trump_comes_first(encoder, engine, trump):
    deck = engine.deck_generator.get_initial_deck().get_cards()
    moves = [RegularMove(card) for card in deck]
    moves += [Marriage(Card[f"QUEEN_{suit.name}"], Card[f"KING_{suit.name}"]) for suit in Suit]
    moves.append(TrumpExchange(Card[f"JACK_{trump.name}"]))
    indices = [encoder.action_index(move, trump) for move in moves]
    assert sorted(indices) == list(range(encoder.action_size))
    trump_indices = {i for i, card in zip(indices, deck) if card.suit is trump}
    assert trump_indices == set(range(len(deck) // 4))


def test_legal_actions_match_the_engine(engine, encoder):
    def check(perspective, leader_move, move):
        actions = encoder.legal_actions(perspective)
        assert len(actions) == len(perspective.valid_moves())
        assert set(actions.values()) == set(perspective.valid_moves())
        assert encoder.mask(actions).sum() == len(actions)

    play(engine, check)


def test_24_card_deck_scores_nines():
    from schnapsen.deck import Rank

    from schnapsen_dqn.engines import make_engine

    engine = make_engine(24)
    deck = engine.deck_generator.get_initial_deck().get_cards()
    assert len(set(deck)) == 24
    assert sum(engine.trick_scorer.rank_to_points(card.rank) for card in deck) == 124
    assert engine.trick_scorer.rank_to_points(Rank.ACE) == 11
