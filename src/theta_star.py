from __future__ import annotations
import heapq
import time
from src.grid_map import GridMap
from src.geometry import (
    euclidean_distance,
    get_neighbors_8,
    line_of_sight_collisions,
    compute_path_metrics,
)
from src.astar import SearchResult


def run_theta_star(
    grid_map: GridMap,
    start: tuple[int, int],
    goal: tuple[int, int],
    w_length: float = 1.0,
    w_turn: float = 0.35,
    w_clearance: float = 1.50,
    safe_distance: float = 2.5,
):
    """
    Thuật toán Basic Theta* (Daniel et al., JAIR 2010 - arXiv:1401.3843).
    Kiểm tra Line-of-Sight từ parent(current) tới neighbor để rút ngắn góc đi trên lưới.
    """
    t0 = time.perf_counter()
    if not grid_map.is_free(*start) or not grid_map.is_free(*goal):
        return SearchResult("Theta*", False, [], float("inf"), float("inf"), 0.0, 0.0, 0.0, 0.0, 0, 0)

    open_heap: list[tuple[float, float, tuple[int, int]]] = []
    g_score: dict[tuple[int, int], float] = {start: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {start: start}
    closed: set[tuple[int, int]] = set()

    heapq.heappush(open_heap, (euclidean_distance(start, goal), 0.0, start))
    expanded_nodes = 0
    los_checks = 0

    while open_heap:
        _, current_g, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        closed.add(current)
        expanded_nodes += 1

        if current == goal:
            path = []
            curr = goal
            while curr != parent[curr]:
                path.append(curr)
                curr = parent[curr]
            path.append(start)
            path.reverse()
            runtime = time.perf_counter() - t0
            m = compute_path_metrics(grid_map, path, safe_distance=safe_distance)
            obj = (
                w_length * m["length"]
                + w_turn * m["total_turn_rad"]
                + w_clearance * m["clearance_penalty"]
            )
            return SearchResult(
                algorithm="Theta*",
                success=True,
                path=path,
                cost=current_g,
                objective_score=obj,
                total_turn_rad=m["total_turn_rad"],
                min_clearance=m["min_clearance"],
                runtime_sec=runtime,
                first_sol_time_sec=runtime,
                expanded_nodes=expanded_nodes,
                evaluations=los_checks,
            )

        p_curr = parent[current]
        for nxt, step_cost in get_neighbors_8(grid_map, current):
            if nxt in closed:
                continue

            los_checks += 1
            is_clear, _ = line_of_sight_collisions(grid_map, p_curr, nxt)
            if is_clear:
                tentative_g = g_score[p_curr] + euclidean_distance(p_curr, nxt)
                candidate_parent = p_curr
            else:
                tentative_g = current_g + step_cost
                candidate_parent = current

            if tentative_g < g_score.get(nxt, float("inf")):
                g_score[nxt] = tentative_g
                parent[nxt] = candidate_parent
                f_score = tentative_g + euclidean_distance(nxt, goal)
                heapq.heappush(open_heap, (f_score, tentative_g, nxt))

    runtime = time.perf_counter() - t0
    return SearchResult("Theta*", False, [], float("inf"), float("inf"), 0.0, 0.0, runtime, runtime, expanded_nodes, los_checks)