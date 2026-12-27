"""Translate between engine objects and the network's inputs and outputs.

Suits are relabelled so that trump always comes first. Two positions that
differ only in which suit is trump look the same to the network, so it does
not have to learn the game once per trump suit.
"""

from typing import Optional

import numpy as np
from schnapsen.deck import Card, Rank, Suit
from schnapsen.game import GamePhase, GamePlayEngine, Move, PlayerPerspective

# One block of deck_size binary features per entry.
CARD_PLANES = (
    "in_my_hand",
    "won_by_me",
    "won_by_opponent",
    "known_in_opponent_hand",
    "face_up_trump",
    "led_this_trick",
    "unseen",
)
SCALARS = (
    "my_points",
    "my_pending_points",
    "opponent_points",
    "opponent_pending_points",
    "talon_size",
    "is_phase_two",
    "am_leader",
    "opponent_led_marriage",
)


class Encoder:
    """State and action encoding for one deck. All sizes follow from the deck."""

    def __init__(self, engine: GamePlayEngine) -> None:
        deck = engine.deck_generator.get_initial_deck().get_cards()
        ranks = [rank for rank in Rank if any(card.rank is rank for card in deck)]
        self.deck_size = len(deck)
        self.initial_talon_size = self.deck_size - 10
        self.state_size = len(CARD_PLANES) * self.deck_size + len(SCALARS)

        # Actions: one per card, one marriage per suit, one trump exchange.
        self.exchange_action = self.deck_size + len(Suit)
        self.action_size = self.exchange_action + 1

        self._suit_index: dict[Suit, dict[Suit, int]] = {}
        self._card_index: dict[Suit, dict[Card, int]] = {}
        for trump in Suit:
            ordered = [trump] + [suit for suit in Suit if suit is not trump]
            suit_index = {suit: i for i, suit in enumerate(ordered)}
            self._suit_index[trump] = suit_index
            self._card_index[trump] = {
                card: suit_index[card.suit] * len(ranks) + ranks.index(card.rank) for card in deck
            }

    def encode_state(self, perspective: PlayerPerspective, leader_move: Optional[Move]) -> np.ndarray:
        """Encode only what the player may legally know at this decision."""
        card_index = self._card_index[perspective.get_trump_suit()]
        planes = np.zeros((len(CARD_PLANES), self.deck_size), dtype=np.float32)

        def mark(plane: int, cards) -> None:
            for card in cards:
                planes[plane, card_index[card]] = 1.0

        mark(0, perspective.get_hand())
        mark(1, perspective.get_won_cards())
        mark(2, perspective.get_opponent_won_cards())
        mark(3, perspective.get_known_cards_of_opponent_hand())
        trump_card = perspective.get_trump_card()
        if trump_card is not None:
            mark(4, [trump_card])
        if leader_move is not None:
            # A marriage reveals both cards, but only one of them is played.
            mark(3, leader_move.cards)
            led = led_card(leader_move)
            planes[3, card_index[led]] = 0.0
            mark(5, [led])
        planes[6] = planes[:6].sum(axis=0) == 0

        mine, theirs = perspective.get_my_score(), perspective.get_opponent_score()
        scalars = np.array(
            [
                mine.direct_points / 66,
                mine.pending_points / 66,
                theirs.direct_points / 66,
                theirs.pending_points / 66,
                perspective.get_talon_size() / self.initial_talon_size,
                perspective.get_phase() is GamePhase.TWO,
                perspective.am_i_leader(),
                leader_move is not None and leader_move.is_marriage(),
            ],
            dtype=np.float32,
        )
        return np.concatenate([planes.ravel(), scalars])

    def action_index(self, move: Move, trump: Suit) -> int:
        if move.is_trump_exchange():
            return self.exchange_action
        if move.is_marriage():
            return self.deck_size + self._suit_index[trump][move.suit]
        return self._card_index[trump][move.as_regular_move().card]

    def legal_actions(self, perspective: PlayerPerspective) -> dict[int, Move]:
        """Map each legal action index to the engine move it stands for."""
        trump = perspective.get_trump_suit()
        return {self.action_index(move, trump): move for move in perspective.valid_moves()}

    def mask(self, actions) -> np.ndarray:
        mask = np.zeros(self.action_size, dtype=bool)
        mask[list(actions)] = True
        return mask


def led_card(leader_move: Move) -> Card:
    if leader_move.is_marriage():
        return leader_move.underlying_regular_move().card
    return leader_move.as_regular_move().card
