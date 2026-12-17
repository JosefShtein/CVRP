"""Compare the E-n23-k3 outlier with an optimal routing plan."""

from itertools import permutations

import matplotlib

from experiment import RESULTS, build, catalogue, run_solver, selected_parameters, validate

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


NAME = "E-n23-k3"
SEED = 404
COLORS = ("#1c5d91", "#a14e38", "#367767")


def read_routes(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return [list(map(int, line.split(":", 1)[1].split()))
            for line in lines if line.startswith("Route #")]


def align_colors(best_routes, other_routes):
    best_customers = [set(route) for route in best_routes]
    return max(permutations(other_routes), key=lambda order: sum(
        len(customers.intersection(route)) for customers, route in zip(best_customers, order)))


def draw_routes(axis, plan, coordinates, title):
    for route, color in zip(plan, COLORS):
        x, y = zip(*(coordinates[client] for client in [0, *route, 0]))
        axis.plot(x, y, color=color, linewidth=1.6, marker="o", markersize=4.0,
                  markeredgecolor="white", markeredgewidth=0.35)
    axis.scatter(*coordinates[0], marker="D", s=38, color="#1f2631", zorder=5)
    axis.set_title(title, fontsize=11, loc="left")
    axis.set_aspect("equal", adjustable="box")
    axis.margins(0.09)
    axis.set_axis_off()


def main():
    instance = catalogue()[NAME]
    best = read_routes(RESULTS / "solutions" / f"{NAME}.sol")
    best_cost = validate(instance, best)
    if best_cost != instance.optimum:
        raise ValueError(f"{NAME}: an optimal plan is needed for this comparison")
    cost, _, routes = run_solver(build(), instance, selected_parameters(), SEED)
    if cost is None:
        raise RuntimeError(f"No feasible plan for {NAME}, seed {SEED}")

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.4), sharex=True, sharey=True)
    draw_routes(axes[0], best, instance.coordinates, f"Оптимум, длина {best_cost}")
    draw_routes(axes[1], align_colors(best, routes), instance.coordinates,
                f"Запуск {SEED}, длина {cost}")
    depot = Line2D([], [], linestyle="none", marker="D", color="#1f2631", markersize=5)
    fig.legend([depot], ["Депо"], loc="lower center", fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, 0.015))
    fig.subplots_adjust(left=0.04, right=0.96, top=0.88, bottom=0.14, wspace=0.18)
    destination = RESULTS / "e_n23_routes.png"
    fig.savefig(destination, dpi=260, facecolor="white")
    plt.close(fig)
    print(destination)


if __name__ == "__main__":
    main()
