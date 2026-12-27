"""Evaluate trained agents and untrained baselines, and write raw counts to CSV.

    python -m schnapsen_dqn.evaluate --runs runs/schnapsen20 --output results/schnapsen20.csv
"""

import argparse
import csv
import hashlib
import multiprocessing
from pathlib import Path

import torch

from .agent import QBot
from .checkpoint import build_network, load_checkpoint
from .encoding import Encoder
from .engines import make_engine
from .opponents import OPPONENTS
from .play import MatchResult, play_match

FIELDS = ["agent", "training_seed", "opponent", "agent_leads", "games", "wins", "checkpoint_sha256"]
DEALS_PER_TASK = 250


def _play(task: tuple[str, str, str, range]) -> MatchResult:
    checkpoint, agent, opponent, deals = task
    torch.set_num_threads(1)
    network, config, seed = load_checkpoint(Path(checkpoint))
    engine = make_engine(config.deck_size)
    encoder = Encoder(engine)
    if agent == "untrained":
        network = build_network(config, encoder, seed)
    # Both agents of one seed play the same deals. Different seeds play different deals.
    return play_match(QBot(network, encoder), opponent, engine, "evaluation", seed, deals)


def evaluate(run_dir: Path, games: int, jobs: int) -> list[dict]:
    if games <= 0 or games % 2:
        raise ValueError("The number of games must be positive and even: each deal is played twice")
    checkpoints = sorted(run_dir.glob("seed_*/final.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No seed_*/final.pt found in {run_dir}")

    deals = [range(i, min(i + DEALS_PER_TASK, games // 2)) for i in range(0, games // 2, DEALS_PER_TASK)]
    keys = [(path, agent, name) for path in checkpoints for name in OPPONENTS for agent in ("trained", "untrained")]
    tasks = [(str(path), agent, name, chunk) for path, agent, name in keys for chunk in deals]
    totals = {key: MatchResult() for key in keys}
    with multiprocessing.get_context("spawn").Pool(jobs) as pool:
        for i, (task, result) in enumerate(zip(tasks, pool.imap(_play, tasks)), 1):
            totals[Path(task[0]), task[1], task[2]] += result
            if i % len(deals) == 0:
                print(f"{i // len(deals)}/{len(keys)} matches done", flush=True)

    rows = []
    for (path, agent, name), result in totals.items():
        common = {
            "agent": agent,
            "training_seed": load_checkpoint(path)[2],
            "opponent": name,
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16] if agent == "trained" else "",
        }
        rows.append({**common, "agent_leads": 1, "games": result.games_leading, "wins": result.wins_leading})
        rows.append({**common, "agent_leads": 0, "games": result.games_following, "wins": result.wins_following})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained agents and untrained baselines.")
    parser.add_argument("--runs", type=Path, required=True, help="directory containing seed_*/final.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=10_000, help="games per training seed and opponent")
    parser.add_argument("--jobs", type=int, default=max(1, multiprocessing.cpu_count() - 2))
    args = parser.parse_args()

    rows = evaluate(args.runs, args.games, args.jobs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as file:
        writer = csv.DictWriter(file, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
