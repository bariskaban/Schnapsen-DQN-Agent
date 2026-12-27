"""The opponents used for training and evaluation."""

import random
from typing import Optional

from schnapsen.bots import AlphaBetaBot, BullyBot, MiniMaxBot, RandBot, RdeepBot
from schnapsen.game import Bot, GamePhase, Move, PlayerPerspective

RDEEP_SAMPLES = 10
RDEEP_DEPTH = 5


class RandomThenSearchBot(Bot):
    """Plays random moves in phase one and searches exactly in phase two.

    The engine's search bots only work once the talon is empty and both hands
    are known. Many games are decided before that, so this is not a strong
    opponent.
    """

    def __init__(self, search_bot: Bot, rng: random.Random, name: str) -> None:
        super().__init__(name)
        self.search_bot = search_bot
        self.rng = rng

    def get_move(self, perspective: PlayerPerspective, leader_move: Optional[Move]) -> Move:
        if perspective.get_phase() is GamePhase.TWO:
            return self.search_bot.get_move(perspective, leader_move)
        return self.rng.choice(perspective.valid_moves())


OPPONENTS = {
    "RandBot": lambda rng: RandBot(rng, name="RandBot"),
    "BullyBot": lambda rng: BullyBot(rng, name="BullyBot"),
    "RdeepBot": lambda rng: RdeepBot(RDEEP_SAMPLES, RDEEP_DEPTH, rng, name="RdeepBot"),
    "Random+Minimax": lambda rng: RandomThenSearchBot(MiniMaxBot(), rng, "Random+Minimax"),
    "Random+AlphaBeta": lambda rng: RandomThenSearchBot(AlphaBetaBot(), rng, "Random+AlphaBeta"),
}


def make_opponent(name: str, rng: random.Random) -> Bot:
    return OPPONENTS[name](rng)
