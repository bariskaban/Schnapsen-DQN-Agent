"""Playing evaluation matches without learning."""

from dataclasses import dataclass

from schnapsen.game import GamePlayEngine

from .agent import QBot
from .opponents import make_opponent
from .seeding import make_rng


@dataclass
class MatchResult:
    games_leading: int = 0
    wins_leading: int = 0
    games_following: int = 0
    wins_following: int = 0

    @property
    def win_rate(self) -> float:
        return (self.wins_leading + self.wins_following) / (self.games_leading + self.games_following)

    def __add__(self, other: "MatchResult") -> "MatchResult":
        return MatchResult(*(a + b for a, b in zip(vars(self).values(), vars(other).values())))


def play_match(
    bot: QBot, opponent_name: str, engine: GamePlayEngine, purpose: str, stream: object, deals: range
) -> MatchResult:
    """Play every deal twice, once with each side leading the first trick.

    The leader always receives the first hand, so the two sides also swap
    cards. All randomness depends only on the arguments, which means results
    do not depend on how the deals are divided over processes.
    """
    if bot.epsilon != 0:
        raise ValueError("Evaluation must use epsilon 0")
    result = MatchResult()
    for deal in deals:
        for leads in (True, False):
            opponent = make_opponent(opponent_name, make_rng(purpose, stream, opponent_name, deal, leads, "moves"))
            deal_rng = make_rng(purpose, stream, opponent_name, deal, "deal")
            players = (bot, opponent) if leads else (opponent, bot)
            won = engine.play_game(*players, deal_rng)[0] is bot
            if leads:
                result.games_leading += 1
                result.wins_leading += won
            else:
                result.games_following += 1
                result.wins_following += won
    return result
