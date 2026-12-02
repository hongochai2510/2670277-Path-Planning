from pathlib import Path
import numpy as np
from src.grid_map import GridMap
from src.geometry import octile_distance, line_of_sight_collisions, compute_path_metrics
from src.astar import run_astar
from src.theta_star import run_theta_star
from src.ga_planner import GAPlanner


def test_movingai_map_and_scen_parser(tmp_path: Path):
    map_file = tmp_path / "demo.map"
    map_file.write_text(
        "type octile\nheight 4\nwidth 5\nmap\n.....\n.@@..\n.....\n.....\n",
        encoding="utf-8",
    )
    scen_file = tmp_path / "demo.map.scen"
    scen_file.write_text(
        "version 1\n0\tdemo.map\t5\t4\t0\t0\t4\t3\t5.41421356\n",
        encoding="utf-8",
    )

    gmap = GridMap.from_movingai_map(map_file)
    assert gmap.height == 4 and gmap.width == 5
    assert not gmap.is_free(1, 1) and not gmap.is_free(1, 2)

    tasks = GridMap.load_movingai_scen(scen_file)
    assert len(tasks) == 1
    assert tasks[0].start == (0, 0)
    assert tasks[0].goal == (3, 4)


def test_octile_heuristic_and_clearance():
    h = octile_distance((0, 0), (3, 4))
    assert np.isclose(h, 1.0 + 3.0 * np.sqrt(2.0))

    grid = np.zeros((8, 8), dtype=np.uint8)
    grid[3, 3] = 1
    gmap = GridMap(grid)
    assert gmap.get_clearance(3, 3) == 0.0
    assert np.isclose(gmap.get_clearance(3, 5), 2.0)


def test_theta_star_vs_astar_and_counterexample():
    # 1. Trên bản đồ thường, Theta* (any-angle) ngắn hơn hoặc bằng A* (8-connected)
    grid = np.zeros((12, 12), dtype=np.uint8)
    grid[4, 0:8] = 1
    gmap = GridMap(grid)
    res_a = run_astar(gmap, (1, 1), (9, 2))
    res_t = run_theta_star(gmap, (1, 1), (9, 2))
    assert res_a.success and res_t.success
    assert res_t.cost <= res_a.cost + 1e-6

    # 2. Phản ví dụ Daniel et al. (2010): Theta* không tối ưu any-angle tuyệt đối
    # Vì parent(s) chỉ xét đỉnh tổ tiên trực tiếp trên cây tìm kiếm mà không rẽ qua đỉnh góc khác
    ce_grid = np.zeros((6, 7), dtype=np.uint8)
    ce_grid[1:4, 2] = 1
    ce_grid[2, 4] = 1
    ce_map = GridMap(ce_grid)
    res_ce = run_theta_star(ce_map, (3, 0), (1, 5))
    assert res_ce.success
    # Quỹ đạo tối ưu hình học thực tế rẽ qua góc (4, 2) rồi thẳng tới (1, 5)
    true_any_angle = np.hypot(4 - 3, 2 - 0) + np.hypot(1 - 4, 5 - 2)
    assert res_ce.cost >= true_any_angle - 1e-6


def test_ga_multipop_reproducibility():
    gmap = GridMap.generate_random_map(size=24, obstacle_ratio=0.15, seed=10)
    gmap.grid[1, 1] = 0
    gmap.grid[22, 22] = 0

    ga = GAPlanner(pop_size=30, generations=30, num_subpops=3, use_pruning=True, multi_obj=True)
    r1 = ga.solve(gmap, (1, 1), (22, 22), seed=99)
    r2 = ga.solve(gmap, (1, 1), (22, 22), seed=99)
    assert r1.cost == r2.cost
    assert r1.path == r2.path