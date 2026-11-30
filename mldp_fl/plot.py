"""Compare runs: accuracy by round, and the privacy-utility trade-off.

    python -m mldp_fl.plot results/run_a results/run_b --out results/comparison.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(run: Path) -> list[dict]:
    return [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line]


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--metric", default="accuracy")
    p.add_argument("--out", type=Path, default=Path("results/comparison.png"))
    args = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for run in args.runs:
        rows = load(run)
        ax.plot([r["round"] for r in rows], [r[args.metric] for r in rows], label=run.name, lw=2)
    ax.set_xlabel("Round")
    ax.set_ylabel(args.metric.replace("_", " ").capitalize())
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
