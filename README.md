# Deep Q-Learning for Schnapsen

A Double DQN agent, written in PyTorch, that learns to play the two player card game Schnapsen. It is trained and tested on the standard 20 card game and on a larger 24 card variant.

> Rewritten from scratch in 2026 after I found that the first version never trained: its replay buffer stayed empty, so the network weights never changed. None of the results from that version are used here.

## Results

Win rates are means over 5 training seeds with 95% confidence intervals. Each seed played 10,000 games per opponent, on deals that were not used in training or tuning. "Untrained" is the same network before any training.

<!-- results:start -->
| Opponent | 20 cards, trained | 20 cards, untrained | 24 cards, trained | 24 cards, untrained |
|:-|:-|:-|:-|:-|
| RandBot | **89.3% ± 0.3** | 50.2% ± 1.3 | **90.7% ± 0.4** | 49.4% ± 2.7 |
| BullyBot | **94.7% ± 0.1** | 46.1% ± 9.8 | **94.2% ± 0.5** | 46.4% ± 6.1 |
| RdeepBot (never trained against) | **61.7% ± 0.5** | 14.4% ± 1.6 | **64.7% ± 0.7** | 13.4% ± 1.2 |
| Random, then minimax | **82.9% ± 0.4** | 41.4% ± 1.0 | **85.4% ± 0.4** | 41.9% ± 2.2 |
| Random, then alpha-beta | **82.8% ± 0.4** | 41.1% ± 1.2 | **85.5% ± 0.8** | 41.6% ± 2.2 |
<!-- results:end -->

The most informative row is RdeepBot. It plans during the whole game, and the agent never saw it during training.

The raw win counts are in `results/`.

## The game

Schnapsen is a trick taking game with hidden information. In phase one, players draw from a face down stock and cannot see the opponent's hand. In phase two, the stock is empty, so both hands can be worked out.

## Opponents

- **RandBot** plays a random legal move.
- **BullyBot** follows simple fixed rules.
- **RdeepBot** samples possible deals and plays them out with random moves before it chooses a move. Here it uses 10 samples per move and looks up to 5 tricks ahead.
- **Random, then minimax** and **Random, then alpha-beta** play randomly in phase one and only search in phase two. They are weaker than bots that plan during the whole game.

## Method

- **Double DQN with a target network.** One network picks the next move and the other scores it, which reduces overestimated values.
- **Only legal information.** The input contains only what the player is allowed to know. A test reshuffles the hidden cards and checks that the input does not change.
- **Trump suit first.** Suits are relabelled so that trump is always in the same position. The network does not have to learn the game once for each trump suit.
- **Legal move masking.** Illegal moves are excluded when the agent chooses a move and when the learning target is computed.
- **Transitions between the agent's own decisions.** The opponent's reply is treated as part of the environment.
- **Simple reward.** The agent gets +1 for a win and -1 for a loss, only at the end of the game.
- **Mixed training opponents.** The agent trains against RandBot, BullyBot, the alpha-beta bot and frozen copies of itself.

## Getting started

You need Git and Python 3.11, 3.12 or 3.13. Install the project and the pinned game engine:

```sh
git clone https://github.com/bariskaban/Schnapsen-QLearning-Agent.git
cd Schnapsen-QLearning-Agent
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
```

Run the tests, train an agent and evaluate it:

```sh
pytest
python -m schnapsen_dqn.train --config configs/schnapsen20.toml --seeds 1 2 3 4 5
python -m schnapsen_dqn.evaluate --runs runs/schnapsen20 --output results/schnapsen20.csv
python -m schnapsen_dqn.report --readme README.md
```

The last command rebuilds the results table above from the files in `results/`. For the 24 card game, replace `schnapsen20` with `schnapsen24`. To try training quickly, use `--seeds 1 --games 5000 --output runs/dev`.

Seeds are fixed. Retraining the first 20 card seed from scratch on the same machine gave identical weights.

## Limitations

- Most of the opponents are weak. RdeepBot is the only one that plans during the whole game, so these results say nothing about strong human players.
- Only RdeepBot tests generalisation. The minimax and alpha-beta bots play almost the same way, so they count as one opponent.
- The game engine does not support closing the stock, and the agent ignores whether a win is worth 1, 2 or 3 points.
- The agent does not search ahead in phase two, even though all cards are known by then. This is the next improvement to make.
- The 24 card agent uses the settings tuned for 20 cards.
- An early pilot run displayed RdeepBot scores. RdeepBot was then removed from validation, and those scores were not used to choose settings.

## Credits

- **Cem Saygivar** made the first version of this project with me. Thank you, Cem, for the ideas and the work that this version grew out of.
- **Game engine:** the Schnapsen platform by the [Intelligent Systems course](https://github.com/intelligent-systems-course), maintained by Michael Cochez and licensed under GPLv3 or later. The engine, RandBot, BullyBot, RdeepBot and the minimax and alpha-beta searches are their work. The 24 card variant is based on their implementation.

## License

GPLv3 or later. See [LICENSE](LICENSE).

## Author

Baris Kaban
