"""Train one agent per seed.

    python -m schnapsen_dqn.train --config configs/schnapsen20.toml --seeds 1 2 3 4 5
"""

import argparse
import copy
import csv
import json
import multiprocessing
import time
from pathlib import Path

import torch

from .agent import CollectingQBot, QBot
from .checkpoint import build_network, save_checkpoint
from .config import SELF_PLAY, Config, load_config
from .encoding import Encoder
from .engines import make_engine
from .learner import Learner
from .network import QNetwork
from .opponents import make_opponent
from .play import play_match
from .replay import ReplayBuffer
from .seeding import derive_seed, make_rng

LOG_FIELDS = ["games", "transitions", "updates", "epsilon", "learning_rate", "mean_loss", "mean_q", "seconds"]


def linear(start: float, end: float, fraction: float) -> float:
    return start + (end - start) * min(max(fraction, 0.0), 1.0)


def train(config: Config, seed: int, run_dir: Path) -> QNetwork:
    """Train from scratch, writing config, log and checkpoints to run_dir."""
    torch.set_num_threads(1)
    settings = config.training
    engine = make_engine(config.deck_size)
    encoder = Encoder(engine)
    network = build_network(config, encoder, seed)
    buffer = ReplayBuffer(
        settings.buffer_capacity, encoder.state_size, encoder.action_size, derive_seed("train", seed, "replay")
    )
    learner = Learner(
        network,
        settings.learning_rate,
        settings.gamma,
        settings.max_grad_norm,
        settings.target_update_every,
        settings.double_dqn,
    )
    agent = CollectingQBot(
        buffer,
        settings.win_reward,
        settings.loss_reward,
        network=network,
        encoder=encoder,
        epsilon=settings.epsilon_start,
        rng=make_rng("train", seed, "exploration"),
    )

    # The frozen copy keeps a little exploration so that self-play games vary.
    frozen = QBot(
        copy.deepcopy(network), encoder, max(settings.epsilon_end, 0.01), make_rng("train", seed, SELF_PLAY), "frozen"
    )
    pool = {
        name: frozen if name == SELF_PLAY else make_opponent(name, make_rng("train", seed, name))
        for name in config.opponents
    }
    deal_rng = make_rng("train", seed, "deals")
    matchmaking_rng = make_rng("train", seed, "matchmaking")

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({"seed": seed, **config.to_dict()}, indent=2) + "\n")
    losses: list[float] = []
    q_values: list[float] = []
    transitions_used = 0
    started = time.perf_counter()
    fields = LOG_FIELDS + [f"validation_{name}" for name in settings.validation_opponents]

    with open(run_dir / "train_log.csv", "w", newline="") as file:
        log = csv.DictWriter(file, fields, lineterminator="\n")
        log.writeheader()

        for game in range(1, settings.games + 1):
            progress = (game - 1) / settings.games
            agent.epsilon = linear(
                settings.epsilon_start, settings.epsilon_end, progress / settings.epsilon_decay_fraction
            )
            learning_rate = linear(settings.learning_rate, settings.final_learning_rate, progress)
            learner.set_learning_rate(learning_rate)

            opponent = pool[matchmaking_rng.choices(list(pool), list(config.opponents.values()))[0]]
            players = (agent, opponent) if game % 2 else (opponent, agent)
            engine.play_game(*players, deal_rng)

            if len(buffer) < settings.warmup_transitions:
                transitions_used = buffer.total_added
            while buffer.total_added - transitions_used >= settings.transitions_per_update:
                transitions_used += settings.transitions_per_update
                loss, mean_q = learner.update(buffer.sample(settings.batch_size))
                losses.append(loss)
                q_values.append(mean_q)

            if game % settings.self_play_update_every == 0:
                frozen.network.load_state_dict(network.state_dict())
            if game % settings.checkpoint_every == 0:
                save_checkpoint(run_dir / "checkpoints" / f"games_{game}.pt", network, config, seed, game)
            if game % settings.validate_every == 0 or game == settings.games:
                row = {
                    "games": game,
                    "transitions": buffer.total_added,
                    "updates": learner.updates,
                    "epsilon": round(agent.epsilon, 4),
                    "learning_rate": f"{learning_rate:.2e}",
                    "mean_loss": round(sum(losses) / len(losses), 5) if losses else "",
                    "mean_q": round(sum(q_values) / len(q_values), 4) if q_values else "",
                    "seconds": round(time.perf_counter() - started, 1),
                }
                greedy = QBot(network, encoder)
                deals = range(settings.validation_games // 2)
                for name in settings.validation_opponents:
                    result = play_match(greedy, name, engine, "validation", 0, deals)
                    row[f"validation_{name}"] = round(result.win_rate, 4)
                log.writerow(row)
                file.flush()
                losses.clear()
                q_values.clear()
                scores = "  ".join(
                    f"{name} {row[f'validation_{name}']:.3f}" for name in settings.validation_opponents
                )
                print(f"[seed {seed}] {game}/{settings.games} games  {scores}", flush=True)

    save_checkpoint(run_dir / "final.pt", network, config, seed, settings.games)
    return network


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one agent per seed.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--games", type=int, help="override the number of training games, e.g. for a quick check")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--jobs", type=int, default=5, help="number of seeds to train in parallel")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.games is not None:
        data = config.to_dict()
        data["training"]["games"] = args.games
        config = Config.from_dict(data)
    tasks = [(config, seed, args.output / config.name / f"seed_{seed}") for seed in args.seeds]
    with multiprocessing.get_context("spawn").Pool(min(args.jobs, len(tasks))) as pool:
        for result in [pool.apply_async(_train_task, task) for task in tasks]:
            result.get()


def _train_task(config: Config, seed: int, run_dir: Path) -> None:
    train(config, seed, run_dir)


if __name__ == "__main__":
    main()
