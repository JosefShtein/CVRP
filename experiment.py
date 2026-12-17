"""Reproduce the CVRPLib parameter sweep and experiments with Python 3.9+ and g++."""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import os
import statistics
import subprocess
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
COMPILER = os.environ.get("CXX", "g++")
PILOT = (
    "E-n13-k4", "E-n76-k8", "F-n45-k4", "F-n135-k7",
    "M-n101-k10", "M-n200-k16", "P-n23-k8", "P-n70-k10",
)
PILOT_SEEDS = (11, 23, 37)
FINAL_SEEDS = (101, 202, 303, 404, 505)
ITERATION_BUDGETS = (80, 240, 720)
REMOVAL_FRACTIONS = (0.12, 0.25)
TEMPERATURE_FACTORS = (0.5, 2.0)
GAP_TOLERANCE = 0.15  # percentage points


@dataclass(frozen=True)
class Parameters:
    iterations: int
    removal_fraction: float
    temperature_factor: float


@dataclass(frozen=True)
class Instance:
    name: str
    group: str
    vehicles: int
    capacity: int
    optimum: int
    demand: list
    distance: list
    coordinates: list | None

    @property
    def customers(self):
        return len(self.demand) - 1


def read_sections(text):
    headers, sections = {}, {}
    section = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line == "EOF":
            break
        if line.endswith("_SECTION"):
            section = sections.setdefault(line, [])
        elif section is not None:
            section.append(line.split())
        else:
            key, value = line.split(":", 1)
            headers[key.strip()] = value.strip()
    return headers, sections


def euclidean_distances(points):
    ratios = [tuple(value.as_integer_ratio() for value in point) for point in points]
    scale = math.lcm(*(denominator for point in ratios for _, denominator in point))
    grid = [tuple(numerator * (scale // denominator) for numerator, denominator in point)
            for point in ratios]

    def rounded_distance(first, second):
        dx = first[0] - second[0]
        dy = first[1] - second[1]
        # Floor the doubled distance in grid units before applying the half-up rule.
        doubled = math.isqrt(4 * (dx * dx + dy * dy))
        return (doubled + scale) // (2 * scale)

    return [[rounded_distance(a, b) for b in grid] for a in grid]


def read_instance(row):
    name = row["instance"]
    text = (DATA / f"{name}.vrp").read_text(encoding="utf-8-sig")
    headers, sections = read_sections(text)
    size = int(headers["DIMENSION"])
    capacity = int(headers["CAPACITY"])
    demands = {int(node): int(quantity) for node, quantity in sections["DEMAND_SECTION"]}
    depot, end = [int(token) for line in sections["DEPOT_SECTION"] for token in line]
    if (end != -1 or len(demands) != size or len(sections["DEMAND_SECTION"]) != size
            or demands[depot] != 0 or any(not 0 <= load <= capacity for load in demands.values())
            or size != int(row["customers"]) + 1 or capacity != int(row["capacity"])
            or headers["TYPE"] != "CVRP" or headers["NAME"] != name):
        raise ValueError(f"{name}: invalid VRP sections or mismatch with the catalogue")

    original_order = sorted(demands)
    node_ids = [depot, *(node for node in original_order if node != depot)]
    coordinates = None
    if headers["EDGE_WEIGHT_TYPE"] == "EUC_2D":
        coords = {int(node): (Decimal(x), Decimal(y)) for node, x, y in sections["NODE_COORD_SECTION"]}
        points = [coords[node] for node in node_ids]
        coordinates = [(float(x), float(y)) for x, y in points]
        distance = euclidean_distances(points)
    elif headers["EDGE_WEIGHT_TYPE"] == "EXPLICIT" and headers["EDGE_WEIGHT_FORMAT"] == "LOWER_ROW":
        weights = [int(value) for line in sections["EDGE_WEIGHT_SECTION"] for value in line]
        if len(weights) != size * (size - 1) // 2:
            raise ValueError(f"{name}: incorrect size of the triangular distance matrix")
        original_matrix = [[0] * size for _ in range(size)]
        for i in range(1, size):
            for j in range(i):
                original_matrix[i][j] = original_matrix[j][i] = weights[i * (i - 1) // 2 + j]
        index = {node: i for i, node in enumerate(original_order)}
        distance = [[original_matrix[index[a]][index[b]] for b in node_ids] for a in node_ids]
    else:
        raise ValueError(f"{name}: unsupported distance convention")

    return Instance(name, row["set"], int(row["vehicles"]), capacity, int(row["optimum"]),
                    [demands[node] for node in node_ids], distance, coordinates)


def instance_rows():
    with (DATA / "instances.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def catalogue():
    return {row["instance"]: read_instance(row) for row in instance_rows()}


def fetch_instances():
    for row in instance_rows():
        name = row["instance"]
        path = DATA / f"{name}.vrp"
        if path.exists():
            continue
        with urlopen(row["instance_url"], timeout=30) as response:
            data = response.read()
        headers, _ = read_sections(data.decode("utf-8-sig"))
        if headers.get("NAME") != name or headers.get("TYPE") != "CVRP":
            raise ValueError(f"{name}: unexpected file from CVRPLib")
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(data)
        temporary.replace(path)
        print(f"Downloaded {path.name}", flush=True)


def build():
    source = ROOT / "annealing.cpp"
    executable = ROOT / ".build" / ("annealing.exe" if os.name == "nt" else "annealing")
    if not executable.exists() or source.stat().st_mtime > executable.stat().st_mtime:
        executable.parent.mkdir(exist_ok=True)
        subprocess.run([COMPILER, "-std=c++17", "-O3", "-Wall", "-Wextra", "-Wpedantic",
                        str(source), "-o", str(executable)], check=True)
    return executable


def validate(instance, routes):
    if len(routes) != instance.vehicles or any(not route for route in routes):
        raise ValueError(f"{instance.name}: expected exactly {instance.vehicles} nonempty routes")
    if sorted(itertools.chain.from_iterable(routes)) != list(range(1, instance.customers + 1)):
        raise ValueError(f"{instance.name}: customers are missing, repeated or unknown")
    if any(sum(instance.demand[i] for i in route) > instance.capacity for route in routes):
        raise ValueError(f"{instance.name}: a route exceeds vehicle capacity")
    return sum(instance.distance[a][b]
               for route in routes
               for a, b in zip([0, *route], [*route, 0]))


def run_solver(executable, instance, parameters, seed):
    header = (len(instance.demand), instance.vehicles, instance.capacity, seed,
              parameters.iterations, parameters.removal_fraction, parameters.temperature_factor)
    rows = (header, instance.demand, *instance.distance)
    payload = "\n".join(" ".join(map(str, row)) for row in rows) + "\n"
    run = subprocess.run([str(executable)], input=payload, text=True, capture_output=True)
    if run.returncode not in (0, 2):
        raise RuntimeError(f"{instance.name}, seed {seed}: {run.stderr.strip()}")
    first, *lines = run.stdout.splitlines()
    cost_text, seconds_text = first.split()
    seconds = float(seconds_text)
    if run.returncode == 2:
        return None, seconds, []
    routes = [list(map(int, line.split())) for line in lines]
    cost = int(cost_text)
    if validate(instance, routes) != cost or cost < instance.optimum:
        raise ValueError(f"{instance.name}, seed {seed}: unexpected cost {cost}")
    return cost, seconds, routes


def result_row(instance, parameters, seed, cost, seconds):
    return {
        "set": instance.group, "instance": instance.name, "customers": instance.customers,
        "vehicles": instance.vehicles, "capacity": instance.capacity, "optimum": instance.optimum,
        "iterations": parameters.iterations, "removal_fraction": parameters.removal_fraction,
        "temperature_factor": parameters.temperature_factor, "seed": seed,
        "feasible": int(cost is not None), "cost": cost,
        "gap_pct": None if cost is None else 100 * (cost - instance.optimum) / instance.optimum,
        "seconds": seconds,
    }


def save_table(name, rows):
    RESULTS.mkdir(exist_ok=True)
    destination = RESULTS / name
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        table = csv.DictWriter(file, fieldnames=list(rows[0]))
        table.writeheader()
        for row in rows:
            table.writerow({key: format(value, ".9g") if isinstance(value, float) else value
                            for key, value in row.items()})
    temporary.replace(destination)


def tune(executable, instances):
    all_runs, summary = [], []
    configurations = itertools.product(ITERATION_BUDGETS, REMOVAL_FRACTIONS, TEMPERATURE_FACTORS)
    for values in configurations:
        parameters = Parameters(*values)
        batch = []
        for name, seed in itertools.product(PILOT, PILOT_SEEDS):
            instance = instances[name]
            cost, seconds, _ = run_solver(executable, instance, parameters, seed)
            batch.append(result_row(instance, parameters, seed, cost, seconds))
        all_runs.extend(batch)
        gaps = [row["gap_pct"] for row in batch if row["feasible"]]
        summary.append({
            "iterations": parameters.iterations, "removal_fraction": parameters.removal_fraction,
            "temperature_factor": parameters.temperature_factor, "runs": len(batch),
            "feasible_runs": len(gaps), "mean_gap_pct": statistics.mean(gaps) if gaps else None,
            "mean_seconds": statistics.mean(row["seconds"] for row in batch), "selected": 0,
        })
        print(parameters, f"{len(gaps)}/{len(batch)} feasible, mean gap {summary[-1]['mean_gap_pct']}",
              flush=True)

    eligible = [row for row in summary if row["feasible_runs"] == row["runs"]]
    if not eligible:
        raise RuntimeError("No tuning configuration found feasible routes in every pilot run")
    best_gap = min(row["mean_gap_pct"] for row in eligible)
    near_best = [row for row in eligible if row["mean_gap_pct"] <= best_gap + GAP_TOLERANCE]
    selected = min(near_best, key=lambda row: (row["iterations"], row["mean_gap_pct"]))
    selected["selected"] = 1
    save_table("tuning_runs.csv", all_runs)
    save_table("tuning_summary.csv", summary)


def selected_parameters():
    with (RESULTS / "tuning_summary.csv").open(newline="", encoding="utf-8") as file:
        selected, = (row for row in csv.DictReader(file) if row["selected"] == "1")
    return Parameters(int(selected["iterations"]), float(selected["removal_fraction"]),
                      float(selected["temperature_factor"]))


def write_solution(cost, routes, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # CVRPLib uses depot 0 and client indices 1..n in solution files.
    lines = [f"Route #{i}: " + " ".join(map(str, route))
             for i, route in enumerate(routes, 1)]
    path.write_text("\n".join([*lines, f"Cost {cost}", ""]), encoding="utf-8")


def benchmark(executable, instances, parameters):
    all_runs, per_instance = [], []
    for instance in instances.values():
        batch = []
        best_cost = math.inf
        best_routes = []
        best_seed = 0
        for seed in FINAL_SEEDS:
            cost, seconds, routes = run_solver(executable, instance, parameters, seed)
            if cost is None:
                raise RuntimeError(f"{instance.name}, seed {seed}: no feasible final solution")
            batch.append(result_row(instance, parameters, seed, cost, seconds))
            if cost < best_cost:
                best_cost, best_routes, best_seed = cost, routes, seed
        write_solution(best_cost, best_routes, RESULTS / "solutions" / f"{instance.name}.sol")
        all_runs.extend(batch)
        per_instance.append({
            "set": instance.group, "instance": instance.name, "customers": instance.customers,
            "vehicles": instance.vehicles, "capacity": instance.capacity, "optimum": instance.optimum,
            "runs": len(batch), "best_seed": best_seed, "best_cost": best_cost,
            "mean_cost": statistics.mean(row["cost"] for row in batch),
            "best_gap_pct": min(row["gap_pct"] for row in batch),
            "mean_gap_pct": statistics.mean(row["gap_pct"] for row in batch),
            "worst_gap_pct": max(row["gap_pct"] for row in batch),
            "mean_seconds": statistics.mean(row["seconds"] for row in batch),
        })
        print(f"{instance.name}: {best_cost}/{instance.optimum}, "
              f"mean gap {per_instance[-1]['mean_gap_pct']:.2f}%", flush=True)
    save_table("runs.csv", all_runs)
    save_table("instances.csv", per_instance)


def compare_settings(executable, instances, chosen):
    base_fraction = REMOVAL_FRACTIONS[0]
    base_temperature = TEMPERATURE_FACTORS[0]
    settings = (
        ("base", Parameters(chosen.iterations, base_fraction, base_temperature)),
        ("removal", Parameters(chosen.iterations, chosen.removal_fraction, base_temperature)),
        ("selected", chosen),
    )
    all_runs, summary = [], []
    for label, parameters in settings:
        batch = []
        for instance, seed in itertools.product(instances.values(), FINAL_SEEDS):
            cost, seconds, _ = run_solver(executable, instance, parameters, seed)
            batch.append({"setting": label, **result_row(instance, parameters, seed, cost, seconds)})
        all_runs.extend(batch)

        first_group = len(summary)
        for group in ("all", "E", "F", "M", "P"):
            runs = [row for row in batch if group == "all" or row["set"] == group]
            gaps = [row["gap_pct"] for row in runs if row["feasible"]]
            summary.append({
                "setting": label, "set": group, "iterations": parameters.iterations,
                "removal_fraction": parameters.removal_fraction,
                "temperature_factor": parameters.temperature_factor,
                "runs": len(runs), "feasible_runs": len(gaps),
                "mean_gap_pct": statistics.mean(gaps) if gaps else None,
                "optimum_instances": len({row["instance"] for row in runs if row["gap_pct"] == 0}),
            })
        overall = summary[first_group]
        print(f"{label}: {overall['feasible_runs']}/{overall['runs']} feasible, "
              f"mean gap {overall['mean_gap_pct']}", flush=True)

    save_table("comparison_runs.csv", all_runs)
    save_table("comparison_summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="download missing instances from CVRPLib")
    commands.add_parser("tune", help="run the parameter grid on the fixed pilot sample")
    commands.add_parser("benchmark", help="run the selected configuration on all 45 instances")
    commands.add_parser("compare", help="compare parameter settings at the same iteration limit")
    solve = commands.add_parser("solve", help="solve one instance and save a CVRPLib .sol file")
    solve.add_argument("instance")
    solve.add_argument("--seed", type=int, default=FINAL_SEEDS[0])
    solve.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.command == "fetch":
        fetch_instances()
        return
    instances = catalogue()
    if args.command == "solve" and args.instance not in instances:
        parser.error(f"unknown instance {args.instance!r}; see data/instances.csv")
    if args.command == "solve" and not 0 <= args.seed < 2**32:
        parser.error("--seed must be an unsigned 32-bit integer")
    executable = build()
    if args.command == "tune":
        tune(executable, instances)
    elif args.command == "benchmark":
        benchmark(executable, instances, selected_parameters())
    elif args.command == "compare":
        compare_settings(executable, instances, selected_parameters())
    else:
        instance = instances[args.instance]
        cost, seconds, routes = run_solver(executable, instance, selected_parameters(), args.seed)
        if cost is None:
            parser.exit(1, "No feasible solution found\n")
        path = args.output or RESULTS / "single" / f"{instance.name}-seed{args.seed}.sol"
        write_solution(cost, routes, path)
        print(f"{instance.name}: cost {cost} (optimum {instance.optimum}), {seconds:.4f} s")
        print(path)


if __name__ == "__main__":
    main()
