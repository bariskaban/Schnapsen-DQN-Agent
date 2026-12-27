"""Game engines for the two supported deck sizes."""

from schnapsen.deck import Card, OrderedCardCollection, Rank, Suit
from schnapsen.game import (
    DeckGenerator,
    GamePlayEngine,
    SchnapsenDeckGenerator,
    SchnapsenGamePlayEngine,
    SchnapsenHandGenerator,
    SchnapsenMoveValidator,
    SchnapsenTrickImplementer,
    SchnapsenTrickScorer,
    SimpleMoveRequester,
)


class _DeckWithNines(DeckGenerator):
    def get_initial_deck(self) -> OrderedCardCollection:
        regular = SchnapsenDeckGenerator().get_initial_deck().get_cards()
        return OrderedCardCollection(regular + [Card.get_card(Rank.NINE, suit) for suit in Suit])


class _ScorerWithNines(SchnapsenTrickScorer):
    def rank_to_points(self, rank: Rank) -> int:
        return 1 if rank is Rank.NINE else super().rank_to_points(rank)


def make_engine(deck_size: int) -> GamePlayEngine:
    """Return the engine for a 20-card or 24-card game.

    The 24-card variant follows the rules of the upstream module
    ``schnapsen.alternative_engines.twenty_four_card_schnapsen`` (nines are
    worth one point). That module is missing from the installed upstream
    package, so the variant is assembled here from upstream's own components.
    """
    if deck_size == 20:
        return SchnapsenGamePlayEngine()
    if deck_size == 24:
        return GamePlayEngine(
            deck_generator=_DeckWithNines(),
            hand_generator=SchnapsenHandGenerator(),
            trick_implementer=SchnapsenTrickImplementer(),
            move_requester=SimpleMoveRequester(),
            move_validator=SchnapsenMoveValidator(),
            trick_scorer=_ScorerWithNines(),
        )
    raise ValueError(f"deck_size must be 20 or 24, got {deck_size}")
