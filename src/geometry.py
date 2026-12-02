from __future__ import annotations
import math
import numpy as np
from src.grid_map import GridMap

SQRT2 = math.sqrt(2.0)

DIRECTIONS_8 = [
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, SQRT2), (-1, 1, SQRT2), (1, -1, SQRT2), (1, 1, SQRT2),
]


def octile_distance(a: tuple[int, int], b: tuple[int, int]):
    """Heuristic Octile chuẩn cho lưới 8 hướng (admissible & consistent - Foead et al., 2021)."""
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    d_min, d_max = (dr, dc) if dr < dc else (dc, dr)
    return (d_max - d_min) + SQRT2 * d_min


def euclidean_distance(a: tuple[int, int], b: tuple[int, int]):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def get_neighbors_8(grid_map: GridMap, node: tuple[int, int]):
    """Trả về láng giềng 8 hướng hợp lệ, cấm đi chéo cắt qua góc tường."""
    r, c = node
    neighbors = []
    for dr, dc, cost in DIRECTIONS_8:
        nr, nc = r + dr, c + dc
        if not grid_map.is_free(nr, nc):
            continue
        if dr != 0 and dc != 0:
            if not (grid_map.is_free(r + dr, c) and grid_map.is_free(r, c + dc)):
                continue
        neighbors.append(((nr, nc), cost))
    return neighbors


def trace_segment_cells(p1: tuple[int, int], p2: tuple[int, int]):
    """Liệt kê các ô lưới đi qua theo thuật toán đường thẳng Bresenham (Daniel et al., 2010)."""
    r0, c0 = p1
    r1, c1 = p2
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc

    cells = []
    while True:
        cells.append((r0, c0))
        if r0 == r1 and c0 == c1:
            break
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r0 += sr
        if e2 < dr:
            err += dr
            c0 += sc
    return cells


def line_of_sight_collisions(grid_map: GridMap, p1: tuple[int, int], p2: tuple[int, int]):
    """
    Kiểm tra tầm nhìn thẳng (Line-of-Sight) giữa p1 và p2.
    Trả về: (is_clear, num_collisions).
    """
    r0, c0 = p1
    r1, c1 = p2
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc

    collisions = 0
    while True:
        if not grid_map.is_free(r0, c0):
            collisions += 1
        if r0 == r1 and c0 == c1:
            break
        e2 = 2 * err
        prev_r, prev_c = r0, c0
        if e2 > -dc:
            err -= dc
            r0 += sr
        if e2 < dr:
            err += dr
            c0 += sc
        # Ngăn lách qua khe chéo giữa 2 góc vật cản
        if r0 != prev_r and c0 != prev_c:
            if not grid_map.is_free(prev_r, c0) and not grid_map.is_free(r0, prev_c):
                collisions += 1

    return (collisions == 0), collisions


def compute_path_metrics(grid_map: GridMap, path: list[tuple[int, int]], safe_distance: float = 2.5):
    """
    Tính toán bộ chỉ số đa mục tiêu cho quỹ đạo (Hao et al., 2020 & Li et al., 2021):
    - length: Tổng chiều dài đường đi
    - total_turn_rad: Tổng góc rẽ (đo độ trơn quỹ đạo; càng nhỏ càng mượt)
    - num_turns: Số điểm đổi hướng
    - min_clearance: Khoảng cách nhỏ nhất tới vật cản (càng lớn càng an toàn)
    - clearance_penalty: Tổng phạt khi đi vào vùng cận vật cản (< safe_distance)
    """
    if len(path) < 2:
        return {
            "length": float("inf"),
            "total_turn_rad": 0.0,
            "num_turns": 0.0,
            "min_clearance": 0.0,
            "clearance_penalty": float("inf"),
        }

    # Rút gọn các điểm thẳng hàng liên tiếp trước khi tính góc rẽ
    compressed = [path[0]]
    for i in range(1, len(path) - 1):
        v1 = (path[i][0] - compressed[-1][0], path[i][1] - compressed[-1][1])
        v2 = (path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
        if v1[0] * v2[1] != v1[1] * v2[0]:
            compressed.append(path[i])
    compressed.append(path[-1])

    length = 0.0
    min_clear = float("inf")
    clear_pen = 0.0

    for i in range(len(compressed) - 1):
        length += euclidean_distance(compressed[i], compressed[i + 1])
        for cr, cc in trace_segment_cells(compressed[i], compressed[i + 1]):
            c_val = grid_map.get_clearance(cr, cc)
            if c_val < min_clear:
                min_clear = c_val
            if c_val < safe_distance:
                clear_pen += (safe_distance - c_val) / safe_distance

    total_turn = 0.0
    for i in range(1, len(compressed) - 1):
        v1 = (compressed[i][0] - compressed[i - 1][0], compressed[i][1] - compressed[i - 1][1])
        v2 = (compressed[i + 1][0] - compressed[i][0], compressed[i + 1][1] - compressed[i][1])
        n1 = math.hypot(v1[0], v1[1])
        n2 = math.hypot(v2[0], v2[1])
        if n1 > 0 and n2 > 0:
            cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
            total_turn += math.acos(cos_a)

    return {
        "length": length,
        "total_turn_rad": total_turn,
        "num_turns": float(max(0, len(compressed) - 2)),
        "min_clearance": min_clear if min_clear != float("inf") else 0.0,
        "clearance_penalty": clear_pen,
    }