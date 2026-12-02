from __future__ import annotations
import math
import random
import time
import numpy as np
from src.grid_map import GridMap
from src.geometry import (
    octile_distance,
    get_neighbors_8,
    line_of_sight_collisions,
    compute_path_metrics,
)
from src.astar import SearchResult

SQRT2 = math.sqrt(2.0)


class GAPlanner:
    """MPMGA tối ưu tốc độ cao bám sát Hao et al. (Sensors, 2020)."""

    def __init__(
        self,
        name: str = "MPMGA",
        pop_size: int = 30,
        generations: int = 35,
        num_subpops: int = 3,
        migration_interval: int = 10,
        migration_size: int = 2,
        crossover_rates: list[float] | None = None,
        mutation_rates: list[float] | None = None,
        tournament_k: int = 3,
        use_pruning: bool = True,
        multi_obj: bool = True,
        w_length: float = 1.0,
        w_turn: float = 0.15,
        w_clearance: float = 0.30,
        safe_distance: float = 2.0,
        collision_penalty: float = 1000.0,
        **kwargs,
    ):
        self.name = name
        self.pop_size = pop_size
        self.generations = generations
        self.num_subpops = max(1, num_subpops)
        self.migration_interval = migration_interval
        self.migration_size = migration_size
        self.crossover_rates = crossover_rates or [0.85, 0.75, 0.60]
        self.mutation_rates = mutation_rates or [0.10, 0.25, 0.45]
        self.tournament_k = tournament_k
        self.use_pruning = kwargs.get("use_shortcut", use_pruning)
        self.multi_obj = multi_obj
        self.w_length = w_length
        self.w_turn = w_turn
        self.w_clearance = w_clearance
        self.safe_distance = safe_distance
        self.collision_penalty = collision_penalty

    def guided_walk(
        self,
        grid_map: GridMap,
        nbr_cache: dict[tuple[int, int], list[tuple[int, int]]],
        start: tuple[int, int],
        goal: tuple[int, int],
        rng: random.Random,
        max_steps: int = 600,
        noise: float = 3.0,
    ):
        """Khởi tạo đường đi 8 hướng có định hướng về đích + quay lui."""
        path, visited, dead_ends = [start], {start}, set()
        for _ in range(max_steps):
            curr = path[-1]
            if curr == goal:
                return path
            if curr not in nbr_cache:
                nbr_cache[curr] = [n for n, _ in get_neighbors_8(grid_map, curr)]
            neighbors = [n for n in nbr_cache[curr] if n not in visited and n not in dead_ends]
            if not neighbors:
                dead_ends.add(curr)
                path.pop()
                if not path:
                    return None
                continue
            nxt = min(neighbors, key=lambda n: octile_distance(n, goal) + rng.random() * noise)
            path.append(nxt)
            visited.add(nxt)
        return None

    def remove_loops(self, path: list[tuple[int, int]]):
        """Loại bỏ chu trình lặp với độ phức tạp tuyến tính O(L)."""
        seen = set()
        cleaned: list[tuple[int, int]] = []
        for node in path:
            if node in seen:
                while cleaned[-1] != node:
                    seen.remove(cleaned.pop())
            else:
                seen.add(node)
                cleaned.append(node)
        return cleaned

    def evaluate(self, grid_map: GridMap, danger_grid: np.ndarray, path: list[tuple[int, int]]):
        """Tính hàm mục tiêu 3 thành phần: Độ dài + Góc rẽ + Mật độ vật cản 8 ô lân cận."""
        if len(path) < 2:
            return float("inf"), float("inf"), 1

        collisions = 0
        raw_len = 0.0
        for i in range(len(path) - 1):
            r1, c1 = path[i]
            r2, c2 = path[i + 1]
            dr, dc = abs(r2 - r1), abs(c2 - c1)
            if dr <= 1 and dc <= 1:
                if not grid_map.is_free(r2, c2):
                    collisions += 1
                raw_len += SQRT2 if (dr == 1 and dc == 1) else 1.0
            else:
                ok, cols = line_of_sight_collisions(grid_map, (r1, c1), (r2, c2))
                if not ok:
                    collisions += cols
                raw_len += math.hypot(r2 - r1, c2 - c1)

        if not self.multi_obj:
            return raw_len + self.collision_penalty * collisions, raw_len, collisions

        total_turn = 0.0
        for i in range(1, len(path) - 1):
            v1r, v1c = path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]
            v2r, v2c = path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1]
            if v1r * v2c != v1c * v2r:
                n1 = math.hypot(v1r, v1c)
                n2 = math.hypot(v2r, v2c)
                if n1 > 0.0 and n2 > 0.0:
                    cos_a = max(-1.0, min(1.0, (v1r * v2r + v1c * v2c) / (n1 * n2)))
                    total_turn += math.acos(cos_a)

        danger = sum(float(danger_grid[r, c]) for r, c in path)
        obj = self.w_length * raw_len + self.w_turn * total_turn + self.w_clearance * danger
        return obj + self.collision_penalty * collisions, raw_len, collisions

    def crossover(self, p1: list[tuple[int, int]], p2: list[tuple[int, int]], rng: random.Random):
        """Lai ghép tại một đỉnh chung giữa hai đường đi."""
        common = list(set(p1[1:-1]) & set(p2[1:-1]))
        if not common:
            return list(p1)
        pivot = rng.choice(common)
        return self.remove_loops(p1[: p1.index(pivot)] + p2[p2.index(pivot) :])

    def prune(self, grid_map: GridMap, path: list[tuple[int, int]]):
        """Xóa các nút gãy khúc dư thừa với cửa sổ tầm nhìn giới hạn để đảm bảo tốc độ O(L)."""
        if len(path) <= 2:
            return path
        pruned, idx = [path[0]], 0
        max_lookahead = 35
        while idx < len(path) - 1:
            end_limit = min(len(path) - 1, idx + max_lookahead)
            farthest = next(
                (c for c in range(end_limit, idx + 1, -1)
                 if line_of_sight_collisions(grid_map, path[idx], path[c])[0]),
                idx + 1,
            )
            pruned.append(path[farthest])
            idx = farthest
        return pruned

    def mutate(
        self,
        grid_map: GridMap,
        nbr_cache: dict[tuple[int, int], list[tuple[int, int]]],
        danger_grid: np.ndarray,
        path: list[tuple[int, int]],
        mut_rate: float,
        rng: random.Random,
    ):
        """Đột biến tái tạo đoạn cục bộ kết hợp xóa nút dư thừa."""
        mutated = list(path)
        if len(mutated) > 4 and rng.random() < mut_rate:
            i = rng.randint(1, len(mutated) - 3)
            j = rng.randint(i + 1, min(len(mutated) - 1, i + 12))
            sub = self.guided_walk(grid_map, nbr_cache, mutated[i], mutated[j], rng, max_steps=40, noise=3.5)
            if sub:
                mutated = self.remove_loops(mutated[:i] + sub + mutated[j + 1 :])

        if self.use_pruning and rng.random() < 0.6:
            cand = self.prune(grid_map, mutated)
            if not self.multi_obj or self.evaluate(grid_map, danger_grid, cand)[0] <= self.evaluate(grid_map, danger_grid, mutated)[0]:
                mutated = cand
        return mutated

    def select(self, pop: list[list[tuple[int, int]]], evals: list[tuple[float, float, int]], rng: random.Random):
        k = min(self.tournament_k, len(pop))
        idxs = rng.sample(range(len(pop)), k)
        return pop[min(idxs, key=lambda i: evals[i][0])]

    def solve(self, grid_map: GridMap, start: tuple[int, int], goal: tuple[int, int], seed: int = 42):
        t0 = time.perf_counter()
        rng = random.Random(seed)
        sub_size = max(5, self.pop_size // self.num_subpops)
        max_steps = grid_map.height * 6

        padded = np.pad(grid_map.grid, 1, mode="constant", constant_values=1)
        danger_grid = (
            padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
            + padded[1:-1, :-2] + padded[1:-1, 2:]
            + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
        ) / 8.0
        nbr_cache: dict[tuple[int, int], list[tuple[int, int]]] = {}

        subpops, sub_evals = [], []
        best_ind, best_fit, best_len, best_cols = [start, goal], float("inf"), float("inf"), 1
        first_sol_time: float | None = None
        eval_count = 0

        for sp in range(self.num_subpops):
            pop = [
                self.guided_walk(grid_map, nbr_cache, start, goal, rng, max_steps, noise=2.0 + sp * 1.2) or [start, goal]
                for _ in range(sub_size)
            ]
            if self.use_pruning:
                pop = [self.prune(grid_map, ind) if rng.random() < 0.4 else ind for ind in pop]
            ev = [self.evaluate(grid_map, danger_grid, ind) for ind in pop]
            eval_count += sub_size
            subpops.append(pop)
            sub_evals.append(ev)

            for ind, (fit, length, cols) in zip(pop, ev):
                if cols == 0 and first_sol_time is None:
                    first_sol_time = time.perf_counter() - t0
                if fit < best_fit:
                    best_ind, best_fit, best_len, best_cols = list(ind), fit, length, cols

        history = [best_fit if best_cols == 0 else best_fit]

        for gen in range(1, self.generations + 1):
            for sp in range(self.num_subpops):
                pop, ev = subpops[sp], sub_evals[sp]
                cx_rate = self.crossover_rates[sp % len(self.crossover_rates)]
                mut_rate = self.mutation_rates[sp % len(self.mutation_rates)]

                elite_idx = min(range(len(pop)), key=lambda i: ev[i][0])
                new_pop = [list(pop[elite_idx])]
                while len(new_pop) < sub_size:
                    p1, p2 = self.select(pop, ev, rng), self.select(pop, ev, rng)
                    child = self.crossover(p1, p2, rng) if rng.random() < cx_rate else list(p1)
                    new_pop.append(self.mutate(grid_map, nbr_cache, danger_grid, child, mut_rate, rng))

                new_ev = [self.evaluate(grid_map, danger_grid, ind) for ind in new_pop]
                eval_count += len(new_pop)
                subpops[sp], sub_evals[sp] = new_pop, new_ev

                for ind, (fit, length, cols) in zip(new_pop, new_ev):
                    if cols == 0 and first_sol_time is None:
                        first_sol_time = time.perf_counter() - t0
                    if fit < best_fit:
                        best_ind, best_fit, best_len, best_cols = list(ind), fit, length, cols

            if self.num_subpops > 1 and gen % self.migration_interval == 0:
                m_count = min(self.migration_size, sub_size // 2)
                for sp in range(self.num_subpops):
                    ranked_src = sorted(zip(subpops[sp], sub_evals[sp]), key=lambda x: x[1][0])
                    nxt = (sp + 1) % self.num_subpops
                    ranked_dst = sorted(zip(subpops[nxt], sub_evals[nxt]), key=lambda x: x[1][0])
                    merged = ranked_dst[:-m_count] + [(list(ind), ev) for ind, ev in ranked_src[:m_count]]
                    subpops[nxt] = [x[0] for x in merged]
                    sub_evals[nxt] = [x[1] for x in merged]

            curr_metric = best_len if best_cols == 0 else best_fit
            history.append(min(history[-1], curr_metric))

        runtime = time.perf_counter() - t0
        success = best_cols == 0
        m_final = compute_path_metrics(grid_map, best_ind, safe_distance=self.safe_distance)

        return SearchResult(
            algorithm=self.name,
            success=success,
            path=best_ind,
            cost=best_len if success else float("inf"),
            objective_score=best_fit if success else float("inf"),
            total_turn_rad=m_final["total_turn_rad"] if success else float("inf"),
            min_clearance=m_final["min_clearance"] if success else 0.0,
            runtime_sec=runtime,
            first_sol_time_sec=first_sol_time if first_sol_time is not None else runtime,
            expanded_nodes=eval_count,
            evaluations=eval_count,
            history=history,
        )