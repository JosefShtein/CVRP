#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

using Route = std::vector<int>;
using Routes = std::vector<Route>;

struct Problem {
    int vehicles, capacity;
    std::vector<int> demand;
    std::vector<std::vector<int>> distance;

    int clients() const { return static_cast<int>(demand.size()) - 1; }
    int excess(int load) const { return std::max(0, load - capacity); }
};

struct Solution {
    Routes routes;
    int cost = 0;
    int excess = 0;

    double score(double penalty) const { return cost + penalty * excess; }
};

int customer_or_depot(const Route& route, int position) {
    return position < 0 || position >= static_cast<int>(route.size()) ? 0 : route[position];
}

void measure(const Problem& problem, Solution& solution) {
    solution.cost = 0;
    solution.excess = 0;
    for (const auto& route : solution.routes) {
        int previous = 0;
        int load = 0;
        for (int customer : route) {
            solution.cost += problem.distance[previous][customer];
            load += problem.demand[customer];
            previous = customer;
        }
        solution.cost += problem.distance[previous][0];
        solution.excess += problem.excess(load);
    }
}

// Regret compares the best insertion places in two different routes.
void repair(const Problem& problem, Routes& routes, Route pending, double penalty) {
    struct Insertion {
        double delta = std::numeric_limits<double>::infinity();
        int route = 0;
        int position = 0;
    };
    auto best_in_route = [&](int customer, int r, int load) {
        const auto& route = routes[r];
        const auto& distance = problem.distance;
        const double overload_cost = penalty * (problem.excess(load + problem.demand[customer])
                                                - problem.excess(load));
        Insertion best;
        for (int j = 0; j <= static_cast<int>(route.size()); ++j) {
            const int a = customer_or_depot(route, j - 1);
            const int b = customer_or_depot(route, j);
            const double delta = distance[a][customer] + distance[customer][b] - distance[a][b]
                                 + overload_cost;
            if (delta < best.delta) best = {delta, r, j};
        }
        return best;
    };

    const int k = static_cast<int>(routes.size());
    std::vector<int> loads(k);
    std::vector<std::vector<Insertion>> choices(pending.size(), std::vector<Insertion>(k));
    for (int r = 0; r < k; ++r) {
        for (int customer : routes[r]) loads[r] += problem.demand[customer];
        for (size_t i = 0; i < pending.size(); ++i)
            choices[i][r] = best_in_route(pending[i], r, loads[r]);
    }

    while (!pending.empty()) {
        size_t selected = 0;
        Insertion selected_move;
        double largest_regret = -1;
        for (size_t i = 0; i < pending.size(); ++i) {
            Insertion first, second;
            for (const auto& option : choices[i]) {
                if (option.delta < first.delta) {
                    second = first;
                    first = option;
                } else if (option.delta < second.delta) {
                    second = option;
                }
            }
            const double regret = k > 1 ? second.delta - first.delta : 0;
            if (regret > largest_regret
                || (regret == largest_regret && first.delta < selected_move.delta)) {
                largest_regret = regret;
                selected = i;
                selected_move = first;
            }
        }
        const int r = selected_move.route;
        routes[r].insert(routes[r].begin() + selected_move.position, pending[selected]);
        loads[r] += problem.demand[pending[selected]];
        pending.erase(pending.begin() + selected);
        choices.erase(choices.begin() + selected);
        for (size_t i = 0; i < pending.size(); ++i)
            choices[i][r] = best_in_route(pending[i], r, loads[r]);
    }
}

enum class Kind { none, reverse, relocate, swap, exchange_tails, exchange_reversed };

struct Move {
    Kind kind = Kind::none;
    int a = 0, b = 0, i = 0, j = 0, length = 0;

    void apply(Routes& routes) const {
        auto& first = routes[a];
        auto& second = routes[b];
        switch (kind) {
            case Kind::reverse:
                std::reverse(first.begin() + i, first.begin() + j + 1);
                break;
            case Kind::relocate:
                second.insert(second.begin() + j, first.begin() + i, first.begin() + i + length);
                first.erase(first.begin() + i, first.begin() + i + length);
                break;
            case Kind::swap:
                std::swap(first[i], second[j]);
                break;
            case Kind::exchange_tails: {
                Route tail(first.begin() + i, first.end());
                first.erase(first.begin() + i, first.end());
                first.insert(first.end(), second.begin() + j, second.end());
                second.erase(second.begin() + j, second.end());
                second.insert(second.end(), tail.begin(), tail.end());
                break;
            }
            case Kind::exchange_reversed: {
                Route tail(first.rbegin(), first.rend() - i);
                first.erase(first.begin() + i, first.end());
                first.insert(first.end(), second.rend() - j, second.rend());
                tail.insert(tail.end(), second.begin() + j, second.end());
                second = std::move(tail);
                break;
            }
            case Kind::none:
                break;
        }
    }
};

Move best_move(const Problem& problem, const Routes& routes, double penalty) {
    const int k = static_cast<int>(routes.size());
    const auto& d = problem.distance;
    std::vector<Route> prefix(k);
    for (int r = 0; r < k; ++r) {
        prefix[r].push_back(0);
        for (int customer : routes[r])
            prefix[r].push_back(prefix[r].back() + problem.demand[customer]);
    }

    double best_delta = -1e-8;
    Move best;
    auto consider = [&](double delta, Move move) {
        if (delta < best_delta) {
            best_delta = delta;
            best = move;
        }
    };

    for (int a = 0; a < k; ++a) {
        const auto& u = routes[a];
        const int m = static_cast<int>(u.size());
        const int load_a = prefix[a].back();
        for (int i = 0; i < m; ++i) {
            const int before = customer_or_depot(u, i - 1);
            for (int j = i + 1; j < m; ++j) {
                const int after = customer_or_depot(u, j + 1);
                consider(d[before][u[j]] + d[u[i]][after] - d[before][u[i]] - d[u[j]][after],
                         {Kind::reverse, a, a, i, j});
            }
        }

        for (int b = 0; b < k; ++b) {
            if (b == a) continue;
            const auto& v = routes[b];
            const int n = static_cast<int>(v.size());
            const int load_b = prefix[b].back();
            const int old_excess = problem.excess(load_a) + problem.excess(load_b);
            auto load_delta = [&](int new_a) {
                const int new_b = load_a + load_b - new_a;
                return penalty * (problem.excess(new_a) + problem.excess(new_b) - old_excess);
            };

            for (int length = 1; length <= 2 && length < m; ++length) {
                for (int i = 0; i + length <= m; ++i) {
                    const int first = u[i], last = u[i + length - 1];
                    const int before = customer_or_depot(u, i - 1);
                    const int after = customer_or_depot(u, i + length);
                    const int moved_load = prefix[a][i + length] - prefix[a][i];
                    const double removal = d[before][after] - d[before][first] - d[last][after]
                                           + load_delta(load_a - moved_load);
                    for (int j = 0; j <= n; ++j) {
                        const int left = customer_or_depot(v, j - 1);
                        const int right = customer_or_depot(v, j);
                        consider(removal + d[left][first] + d[last][right] - d[left][right],
                                 {Kind::relocate, a, b, i, j, length});
                    }
                }
            }
            if (b < a) continue;

            for (int i = 0; i <= m; ++i) {
                const int left_a = customer_or_depot(u, i - 1);
                const int right_a = customer_or_depot(u, i);
                for (int j = 0; j <= n; ++j) {
                    const int left_b = customer_or_depot(v, j - 1);
                    const int right_b = customer_or_depot(v, j);
                    const int removed = d[left_a][right_a] + d[left_b][right_b];
                    if (i < m && j < n) {
                        const int after_a = customer_or_depot(u, i + 1);
                        const int after_b = customer_or_depot(v, j + 1);
                        const int new_a = load_a - problem.demand[right_a] + problem.demand[right_b];
                        consider(d[left_a][right_b] + d[right_b][after_a] + d[left_b][right_a]
                                 + d[right_a][after_b] - removed - d[right_a][after_a]
                                 - d[right_b][after_b] + load_delta(new_a),
                                 {Kind::swap, a, b, i, j});
                    }
                    if (i + n - j > 0 && j + m - i > 0) {
                        const int new_a = prefix[a][i] + load_b - prefix[b][j];
                        consider(d[left_a][right_b] + d[left_b][right_a] - removed + load_delta(new_a),
                                 {Kind::exchange_tails, a, b, i, j});
                    }
                    if (i + j > 0 && m + n - i - j > 0) {
                        const int new_a = prefix[a][i] + prefix[b][j];
                        consider(d[left_a][left_b] + d[right_a][right_b] - removed + load_delta(new_a),
                                 {Kind::exchange_reversed, a, b, i, j});
                    }
                }
            }
        }
    }
    return best;
}

void local_search(const Problem& problem, Solution& solution, double penalty, Solution& best) {
    while (true) {
        measure(problem, solution);
        if (solution.excess == 0 && (best.routes.empty() || solution.cost < best.cost))
            best = solution;
        const Move move = best_move(problem, solution.routes, penalty);
        if (move.kind == Kind::none) return;
#ifdef CHECK_MOVES
        const double old_score = solution.score(penalty);
#endif
        move.apply(solution.routes);
#ifdef CHECK_MOVES
        measure(problem, solution);
        if (!(solution.score(penalty) < old_score - 1e-8))
            throw std::logic_error("Incorrect move delta");
#endif
    }
}

Solution initial_solution(const Problem& problem, double penalty, std::mt19937& random) {
    Route pending(problem.clients());
    std::iota(pending.begin(), pending.end(), 1);
    Routes routes(problem.vehicles);
    std::vector<int> nearest(problem.clients() + 1, std::numeric_limits<int>::max());
    for (auto& route : routes) {
        auto selected = pending.begin() + std::uniform_int_distribution<int>(
            0, static_cast<int>(pending.size()) - 1)(random);
        if (&route != &routes.front()) {
            for (auto it = pending.begin(); it != pending.end(); ++it)
                if (nearest[*it] > nearest[*selected]) selected = it;
        }
        route.push_back(*selected);
        for (int customer : pending)
            nearest[customer] = std::min(nearest[customer], problem.distance[customer][*selected]);
        pending.erase(selected);
    }
    repair(problem, routes, std::move(pending), penalty);
    return {std::move(routes)};
}

// Capacity-only fallback for tightly packed instances. Route order is optimized afterwards.
Solution capacity_start(const Problem& problem, std::mt19937& random) {
    Route customers(problem.clients());
    std::iota(customers.begin(), customers.end(), 1);
    std::shuffle(customers.begin(), customers.end(), random);
    std::stable_sort(customers.begin(), customers.end(), [&](int a, int b) {
        return problem.demand[a] > problem.demand[b];
    });
    Routes routes(problem.vehicles);
    std::vector<int> room(problem.vehicles, problem.capacity);
    int nodes_left = 100000;
    auto place = [&](auto&& recurse, int i, int empty) -> bool {
        if (i == problem.clients()) return empty == 0;
        if (nodes_left <= 0) return false;
        --nodes_left;
        const int customer = customers[i];
        const int load = problem.demand[customer];
        Route order(problem.vehicles);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return std::pair{room[a], routes[a].empty()} < std::pair{room[b], routes[b].empty()};
        });
        std::pair<int, bool> previous{-1, false};
        for (int r : order) {
            const bool is_empty = routes[r].empty();
            if (room[r] < load || (!is_empty && problem.clients() - i == empty)) continue;
            const std::pair state{room[r], is_empty};
            if (state == previous) continue;
            previous = state;
            room[r] -= load;
            routes[r].push_back(customer);
            if (recurse(recurse, i + 1, empty - is_empty)) return true;
            routes[r].pop_back();
            room[r] += load;
        }
        return false;
    };
    if (!place(place, 0, problem.vehicles)) return {};

    for (auto& route : routes) {
        int previous = 0;
        for (auto position = route.begin(); position != route.end(); ++position) {
            const auto& distance = problem.distance[previous];
            std::iter_swap(position, std::min_element(position, route.end(),
                [&](int a, int b) { return distance[a] < distance[b]; }));
            previous = *position;
        }
    }
    return {std::move(routes)};
}

Solution perturb(const Problem& problem, const Solution& current, double fraction,
                 double penalty, std::mt19937& random) {
    Solution next = current;
    const int size = std::min(problem.clients() - problem.vehicles,
                              std::max(1, static_cast<int>(std::lround(problem.clients() * fraction))));
    Route order(problem.clients());
    std::iota(order.begin(), order.end(), 1);
    std::shuffle(order.begin(), order.end(), random);
    if (std::bernoulli_distribution(0.5)(random)) {
        const auto& near_seed = problem.distance[order.front()];
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return near_seed[a] < near_seed[b]; });
    }
    std::vector<int> owner(problem.clients() + 1);
    for (int r = 0; r < problem.vehicles; ++r)
        for (int customer : next.routes[r]) owner[customer] = r;

    Route removed;
    for (int customer : order) {
        if (static_cast<int>(removed.size()) == size) break;
        auto& route = next.routes[owner[customer]];
        if (route.size() == 1) continue;
        route.erase(std::find(route.begin(), route.end(), customer));
        removed.push_back(customer);
    }
    repair(problem, next.routes, std::move(removed), penalty);
    return next;
}

Solution anneal(const Problem& problem, unsigned seed, int iterations,
                double fraction, double temperature_factor) {
    std::mt19937 random(seed);
    const int total_demand = std::accumulate(problem.demand.begin(), problem.demand.end(), 0);
    const double base_penalty = std::max(1, std::accumulate(problem.distance[0].begin(),
                                        problem.distance[0].end(), 0)) / std::max(1.0, double(total_demand));
    double penalty = 2 * base_penalty;
    Solution best;
    Solution current = initial_solution(problem, penalty, random);
    local_search(problem, current, penalty, best);
    if (best.routes.empty()) {
        Solution fallback = capacity_start(problem, random);
        if (!fallback.routes.empty()) {
            local_search(problem, fallback, penalty, best);
            if (fallback.score(penalty) < current.score(penalty)) current = std::move(fallback);
        }
    }
    const double initial_temperature = temperature_factor * std::max(
        1.0, static_cast<double>(current.cost) / (problem.clients() + problem.vehicles));
    std::uniform_real_distribution<double> uniform(0, 1);

    int feasible_in_window = 0;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        Solution next = perturb(problem, current, fraction, penalty, random);
        local_search(problem, next, penalty, best);
        feasible_in_window += next.excess == 0;
        const double progress = static_cast<double>(iteration) / std::max(1, iterations - 1);
        const double temperature = initial_temperature * std::pow(0.01, progress);
        const double delta = next.score(penalty) - current.score(penalty);
        if (delta <= 0 || uniform(random) < std::exp(-delta / temperature))
            current = std::move(next);

        if ((iteration + 1) % 20 == 0) {
            if (feasible_in_window < 4) penalty *= 1.4;
            if (feasible_in_window > 8) penalty /= 1.4;
            penalty = std::clamp(penalty, base_penalty / 16, 512 * base_penalty);
            feasible_in_window = 0;
            if (!best.routes.empty() && best.score(penalty) < current.score(penalty))
                current = best;
        }
    }
    return best;
}

int main() {
    try {
        Problem problem{};
        int dimension, iterations;
        unsigned seed;
        double fraction, temperature;
        if (!(std::cin >> dimension >> problem.vehicles >> problem.capacity
                      >> seed >> iterations >> fraction >> temperature))
            throw std::runtime_error("Missing problem or solver parameters");
        problem.demand.resize(dimension);
        problem.distance.assign(dimension, std::vector<int>(dimension));
        for (auto& value : problem.demand) std::cin >> value;
        for (auto& row : problem.distance)
            for (auto& value : row) std::cin >> value;
        if (!std::cin) throw std::runtime_error("Incomplete demand or distance data");

        const auto start = std::chrono::steady_clock::now();
        const Solution best = anneal(problem, seed, iterations, fraction, temperature);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << best.cost << ' ' << std::setprecision(9) << seconds << '\n';
        if (best.routes.empty()) return 2;
        for (const auto& route : best.routes) {
            for (int customer : route) std::cout << customer << ' ';
            std::cout << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
