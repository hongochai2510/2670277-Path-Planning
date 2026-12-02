from __future__ import annotations
import heapq
import time
from src.grid_map import GridMap
from src.geometry import octile_distance, get_neighbors_8, compute_path_metrics

class SearchResult:
    def __init__(
        self,
        algorithm: str,
        success: bool,
        path: list[tuple[int, int]],
        cost: float,
        objective_score: float,
        total_turn_rad: float,
        min_clearance: float,
        runtime_sec: float,
        first_sol_time_sec: float,
        expanded_nodes: int,
        evaluations: int,
        history: list[float] | None = None,
    ):
        self.algorithm = algorithm
        self.success = success
        self.path = path
        self.cost = cost
        self.objective_score = objective_score
        self.total_turn_rad = total_turn_rad
        self.min_clearance = min_clearance
        self.runtime_sec = runtime_sec
        self.first_sol_time_sec = first_sol_time_sec
        self.expanded_nodes = expanded_nodes
        self.evaluations = evaluations
        self.history = history if history is not None else []

def run_astar(
    grid_map: GridMap,
    start: tuple[int, int],
    goal: tuple[int, int],
    w_length: float = 1.0,
    w_turn: float = 0.35,
    w_clearance: float = 1.50,
    safe_distance: float = 2.5,
):
    """Thuật toán A* chuẩn (8-connected)."""
    t0 = time.perf_counter()
    if not grid_map.is_free(*start) or not grid_map.is_free(*goal):
        return SearchResult("A*", False, [], float("inf"), float("inf"), 0.0, 0.0, 0.0, 0.0, 0, 0)

    open_heap: list[tuple[float, float, tuple[int, int]]] = []
    g_score: dict[tuple[int, int], float] = {start: 0.0}
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    closed: set[tuple[int, int]] = set()

    heapq.heappush(open_heap, (octile_distance(start, goal), 0.0, start))
    expanded_nodes = 0
    checks = 0

    while open_heap:
        _, current_g, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        closed.add(current)
        expanded_nodes += 1

        if current == goal:
            path = []
            curr: tuple[int, int] | None = goal
            while curr is not None:
                path.append(curr)
                curr = parent[curr]
            path.reverse()
            runtime = time.perf_counter() - t0
            m = compute_path_metrics(grid_map, path, safe_distance=safe_distance)
            obj = (
                w_length * m["length"]
                + w_turn * m["total_turn_rad"]
                + w_clearance * m["clearance_penalty"]
            )
            return SearchResult(
                algorithm="A*",
                success=True,
                path=path,
                cost=current_g,
                objective_score=obj,
                total_turn_rad=m["total_turn_rad"],
                min_clearance=m["min_clearance"],
                runtime_sec=runtime,
                first_sol_time_sec=runtime,
                expanded_nodes=expanded_nodes,
                evaluations=checks,
            )

        checks += 8
        for nxt, step_cost in get_neighbors_8(grid_map, current):
            if nxt in closed:
                continue
            tentative_g = current_g + step_cost
            if tentative_g < g_score.get(nxt, float("inf")):
                g_score[nxt] = tentative_g
                parent[nxt] = current
                f_score = tentative_g + octile_distance(nxt, goal)
                heapq.heappush(open_heap, (f_score, tentative_g, nxt))

    runtime = time.perf_counter() - t0
    return SearchResult("A*", False, [], float("inf"), float("inf"), 0.0, 0.0, runtime, runtime, expanded_nodes, checks)