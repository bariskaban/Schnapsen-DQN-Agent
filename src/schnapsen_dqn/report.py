"""Turn the results CSVs into a Markdown table and write it into the README.

    python -m schnapsen_dqn.report --readme README.md
"""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

from scipy.stats import t

AGENTS = ("trained", "untrained")
LABELS = {
    "RdeepBot": "RdeepBot (never trained against)",
    "Random+Minimax": "Random, then minimax",
    "Random+AlphaBeta": "Random, then alpha-beta",
}
START, END = "<!-- results:start -->", "<!-- results:end -->"


def mean_and_margin(values: list[float]) -> tuple[float, float]:
    """Mean and half-width of the 95% Student t interval over training seeds."""
    if len(values) < 2:
        raise ValueError("A confidence interval needs at least two training seeds")
    margin = t.ppf(0.975, len(values) - 1) * statistics.stdev(values) / math.sqrt(len(values))
    return statistics.mean(values), float(margin)


def read_win_rates(path: Path) -> dict[str, dict[str, list[float]]]:
    """Return win rates per training seed as {opponent: {agent: [rate, ...]}}."""
    counts: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            count = counts[row["opponent"], row["agent"]][row["training_seed"]]
            count[0] += int(row["wins"])
            count[1] += int(row["games"])

    rates: dict[str, dict[str, list[float]]] = {}
    for opponent in dict.fromkeys(name for name, _ in counts):
        trained, untrained = (counts[opponent, agent] for agent in AGENTS)
        if trained.keys() != untrained.keys():
            raise ValueError(f"Trained and untrained seeds differ for {opponent} in {path}")
        if len({games for seeds in (trained, untrained) for _, games in seeds.values()}) != 1:
            raise ValueError(f"Unequal numbers of games for {opponent} in {path}")
        rates[opponent] = {
            agent: [wins / games for wins, games in seeds.values()] for agent, seeds in zip(AGENTS, (trained, untrained))
        }
    return rates


def make_table(paths: dict[int, Path]) -> str:
    """Build one table with two columns per deck size, from {deck size: CSV}."""
    results = {deck_size: read_win_rates(path) for deck_size, path in paths.items()}
    opponents = list(next(iter(results.values())))
    if any(list(rates) != opponents for rates in results.values()):
        raise ValueError("The results files do not cover the same opponents")

    headers = ["Opponent", *(f"{size} cards, {agent}" for size in results for agent in AGENTS)]
    lines = [f"| {' | '.join(headers)} |", "|:-" * len(headers) + "|"]
    for opponent in opponents:
        cells = [LABELS.get(opponent, opponent)]
        for rates in results.values():
            for agent in AGENTS:
                mean, margin = mean_and_margin(rates[opponent][agent])
                cell = f"{100 * mean:.1f}% ± {100 * margin:.1f}"
                cells.append(f"**{cell}**" if agent == "trained" else cell)
        lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines)


def insert_table(readme: str, table: str) -> str:
    if readme.count(START) != 1 or readme.count(END) != 1:
        raise ValueError(f"README needs exactly one pair of markers {START} ... {END}")
    before, rest = readme.split(START)
    after = rest.split(END)[1]
    return f"{before}{START}\n{table}\n{END}{after}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the results table.")
    parser.add_argument("--results20", type=Path, default=Path("results/schnapsen20.csv"))
    parser.add_argument("--results24", type=Path, default=Path("results/schnapsen24.csv"))
    parser.add_argument("--readme", type=Path, help="write the table between this file's markers")
    args = parser.parse_args()

    table = make_table({20: args.results20, 24: args.results24})
    print(table)
    if args.readme:
        text = args.readme.read_text(encoding="utf-8")
        args.readme.write_text(insert_table(text, table), encoding="utf-8")


if __name__ == "__main__":
    main()
