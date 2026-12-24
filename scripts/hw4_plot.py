"""Доля отправленных пакетов, полностью обработанных к указанной секунде."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


def draw(report, output):
    scenarios = report["scenarios"]
    right = max(r["seconds"] for s in scenarios for r in s["samples"]) + 0.5
    fig, ax = plt.subplots(figsize=(8, 4))
    for scenario, color in zip(scenarios, ["#15616d", "#344e9b", "#9c4216"], strict=True):
        ok = sorted(
            r["seconds"] for r in scenario["samples"] if r["scored"] == report["batch_size"]
        )
        fractions = [(i + 1) / scenario["requests"] for i in range(len(ok))]
        ax.step(
            [0, *ok, right],
            [0, *fractions, fractions[-1] if fractions else 0],
            where="post",
            lw=2,
            color=color,
            label=f"Одновременных запросов: {scenario['clients']}",
        )
    ax.set(
        xlabel="Время от отправки HTTP-запроса, с",
        ylabel="Доля полных пакетов",
        xlim=(0, right),
        ylim=(0, 1.04),
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", color="#dedede", lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    draw(json.loads(args.report.read_text()), args.output)
