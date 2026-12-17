"""Reproduce the point 4 statistics and figure from results/instances.csv."""

import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter, StrMethodFormatter


RESULTS = Path(__file__).resolve().parent / "results"
STYLES = {
    "E": ("#285d83", "o", False),
    "F": ("#a2502b", "D", True),
    "M": ("#694679", "s", False),
    "P": ("#2c6e57", "^", True),
}
SIZE_BANDS = ((12, 29), (30, 59), (60, 99), (100, 199))


@dataclass(frozen=True)
class Observation:
    name: str
    dataset: str
    clients: int
    gap_pct: float
    seconds: float


def read_observations():
    with (RESULTS / "instances.csv").open(newline="", encoding="utf-8") as file:
        return [
            Observation(row["instance"], row["set"], int(row["customers"]),
                        float(row["mean_gap_pct"]), float(row["mean_seconds"]))
            for row in csv.DictReader(file)
        ]


def ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def describe(label, observations):
    clients = [item.clients for item in observations]
    gap = [item.gap_pct for item in observations]
    seconds = [item.seconds for item in observations]
    rho_time = np.corrcoef(ranks(clients), ranks(seconds))[0, 1]
    rho_gap = np.corrcoef(ranks(clients), ranks(gap))[0, 1]
    print(f"{label}\t{len(observations)}\t{min(clients)}–{max(clients)}\t"
          f"{mean(gap):.5f}\t{median(seconds):.5f}\t{rho_time:.5f}\t{rho_gap:.5f}")


def time_multiplier(groups):
    # Centering the logs within each set fits a common slope and a separate intercept per set.
    cross_product = 0.0
    squared_size = 0.0
    for observations in groups.values():
        log_size = np.log2([item.clients for item in observations])
        log_time = np.log2([item.seconds for item in observations])
        log_size -= log_size.mean()
        log_time -= log_time.mean()
        cross_product += log_size @ log_time
        squared_size += log_size @ log_size
    return 2 ** (cross_product / squared_size)


def draw(groups):
    style = {
        "font.family": "DejaVu Serif",
        "font.size": 10,
        "axes.labelcolor": "#252525",
        "text.color": "#252525",
        "axes.linewidth": 0.65,
    }
    with plt.rc_context(style):
        fig, (time_ax, gap_ax) = plt.subplots(1, 2, figsize=(10.2, 4.0), sharex=True)
        fig.subplots_adjust(left=0.087, right=0.978, bottom=0.22, top=0.86, wspace=0.25)

        for dataset, (color, marker, filled) in STYLES.items():
            cases = groups[dataset]
            clients = [case.clients for case in cases]
            for axis, values in ((time_ax, [case.seconds * 1000 for case in cases]),
                                 (gap_ax, [case.gap_pct for case in cases])):
                axis.scatter(clients, values, s=29, marker=marker,
                             facecolors=color if filled else "none", edgecolors=color,
                             linewidths=0.85, zorder=3, label=f"{dataset} ({len(cases)})")

        time_ax.set(yscale="log", ylim=(1, 2400), ylabel="Время запуска, мс")
        time_ax.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
        time_ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        time_ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5)))
        time_ax.yaxis.set_minor_formatter(NullFormatter())
        time_ax.tick_params(axis="y", which="minor", length=2, width=0.55, color="#666666")

        gap_ax.set(ylim=(-0.16, 5), ylabel="Отклонение от оптимума, %")
        gap_ax.set_yticks(range(6))

        for axis in (time_ax, gap_ax):
            axis.set_xlim(6, 208)
            axis.set_xticks(range(25, 201, 25))
            axis.tick_params(axis="both", length=3, width=0.65, labelsize=9, colors="#333333")
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["left", "bottom"]].set_color("#4a4a4a")
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#dedede", linewidth=0.55)

        for case in groups["M"]:
            if case.name in {"M-n200-k16", "M-n200-k17"}:
                gap_ax.annotate(case.name, (case.clients, case.gap_pct),
                                xytext=(-11, 0), textcoords="offset points",
                                ha="right", va="center", fontsize=8,
                                arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.5,
                                            "shrinkA": 2, "shrinkB": 4})

        handles, labels = time_ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.533, 0.982),
                   title="Набор (число задач)", title_fontsize=9, fontsize=9,
                   ncols=4, frameon=False, handletextpad=0.4, columnspacing=1.6)
        fig.supxlabel("Число клиентов", x=0.533, y=0.112, fontsize=10)
        fig.text(0.087, 0.042, "Точка — среднее по пяти запускам одной задачи. "
                 "Шкала времени логарифмическая.", fontsize=8.5, color="#4d4d4d")

        destination = RESULTS / "size_and_set.png"
        fig.savefig(destination, dpi=260, facecolor="white")
        plt.close(fig)
        print(destination)


def main():
    observations = read_observations()
    groups = {dataset: [item for item in observations if item.dataset == dataset] for dataset in STYLES}
    print("Set\tTasks\tClients\tMean Gap, %\tMedian time, s\tSpearman time\tSpearman Gap")
    for dataset, items in groups.items():
        describe(dataset, items)
    describe("All", observations)

    print("\nClients\tTasks\tMedian time, s\tMean Gap, %\tMedian Gap, %")
    for lower, upper in SIZE_BANDS:
        items = [item for item in observations if lower <= item.clients <= upper]
        print(f"{lower}–{upper}\t{len(items)}\t{median(x.seconds for x in items):.5f}\t"
              f"{mean(x.gap_pct for x in items):.5f}\t{median(x.gap_pct for x in items):.5f}")
    print(f"Time multiplier per doubling of clients, with set intercepts: {time_multiplier(groups):.5f}")
    draw(groups)


if __name__ == "__main__":
    main()
