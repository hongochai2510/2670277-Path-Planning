from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt

class ScenarioTask:
    def __init__(
        self,
        bucket: int,
        map_name: str,
        start: tuple[int, int],
        goal: tuple[int, int],
        optimal_length: float,
    ):
        self.bucket = bucket
        self.map_name = map_name
        self.start = start
        self.goal = goal
        self.optimal_length = optimal_length


class GridMap:
    """
    Biểu diễn bản đồ lưới 2D chuẩn MovingAI (Sturtevant, 2012).
    Quy ước: 0 = ô trống (traversable), 1 = vật cản (obstacle).
    """

    def __init__(self, grid: np.ndarray, name: str = "custom", family: str = "unknown"):
        self.grid = grid.astype(np.uint8)
        self.height, self.width = self.grid.shape
        self.name = name
        self.family = family
        # Tính sẵn trường khoảng cách Euclid tới vật cản gần nhất phục vụ đánh giá Clearance
        if np.any(self.grid == 1):
            self.clearance_map = distance_transform_edt(self.grid == 0)
        else:
            self.clearance_map = np.full(
                (self.height, self.width), float(max(self.height, self.width)), dtype=np.float64
            )

    def is_free(self, r: int, c: int):
        return 0 <= r < self.height and 0 <= c < self.width and self.grid[r, c] == 0

    def get_clearance(self, r: int, c: int):
        if 0 <= r < self.height and 0 <= c < self.width:
            return float(self.clearance_map[r, c])
        return 0.0

    def from_movingai_map(filepath: str | Path, family: str = "movingai"):
        """Đọc file .map chuẩn của MovingAI (movingai.com/benchmarks/grids)."""
        path = Path(filepath)
        with path.open("r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        height = int(lines[1].split()[1])
        width = int(lines[2].split()[1])
        map_lines = lines[4 : 4 + height]

        grid = np.zeros((height, width), dtype=np.uint8)
        obstacle_chars = {"@", "O", "T", "W"}
        for r, row_str in enumerate(map_lines):
            for c, ch in enumerate(row_str[:width]):
                if ch in obstacle_chars:
                    grid[r, c] = 1
        return GridMap(grid=grid, name=path.stem, family=family)

    def load_movingai_scen(scen_path: str | Path):
        """
        Đọc file .scen chuẩn của MovingAI.
        Lưu ý: MovingAI lưu tọa độ (x=col, y=row), hàm tự chuyển về chuẩn mảng (row, col).
        """
        path = Path(scen_path)
        tasks: list[ScenarioTask] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if not parts or parts[0] == "version":
                    continue
                bucket = int(parts[0])
                map_name = parts[1]
                start_col, start_row = int(parts[4]), int(parts[5])
                goal_col, goal_row = int(parts[6]), int(parts[7])
                opt_len = float(parts[8])
                tasks.append(
                    ScenarioTask(
                        bucket=bucket,
                        map_name=map_name,
                        start=(start_row, start_col),
                        goal=(goal_row, goal_col),
                        optimal_length=opt_len,
                    )
                )
        return tasks

    def generate_random_map(size: int, obstacle_ratio: float = 0.20, seed: int = 42):
        """Họ bản đồ 1: Vật cản phân bố ngẫu nhiên (tương đương MovingAI random maps)."""
        rng = np.random.default_rng(seed)
        grid = (rng.random((size, size)) < obstacle_ratio).astype(np.uint8)
        grid[0, :] = 0
        grid[-1, :] = 0
        grid[:, 0] = 0
        grid[:, -1] = 0
        return GridMap(grid=grid, name=f"random_{size}_s{seed}", family="random")

    def generate_room_map(size: int, seed: int = 42):
        """Họ bản đồ 2: Phòng và cửa hẹp (tương đương MovingAI room/warehouse maps)."""
        rng = np.random.default_rng(seed)
        grid = np.zeros((size, size), dtype=np.uint8)
        step = max(8, size // 4)

        for r in range(step, size - 1, step):
            grid[r, :] = 1
            for c_start in range(0, size, step):
                door = int(rng.integers(c_start + 1, min(size - 1, c_start + step - 1) + 1))
                grid[r, max(0, door - 1) : min(size, door + 1)] = 0

        for c in range(step, size - 1, step):
            grid[:, c] = 1
            for r_start in range(0, size, step):
                door = int(rng.integers(r_start + 1, min(size - 1, r_start + step - 1) + 1))
                grid[max(0, door - 1) : min(size, door + 1), c] = 0

        return GridMap(grid=grid, name=f"room_{size}_s{seed}", family="room")

    def sample_valid_pair(self, seed: int = 42):
        """Lấy một cặp (start, goal) hợp lệ có khoảng cách đủ lớn."""
        rng = np.random.default_rng(seed)
        free_cells = np.argwhere(self.grid == 0)
        if len(free_cells) < 2:
            raise ValueError("Bản đồ không đủ ô trống.")

        min_dist = 0.55 * (self.height + self.width) / 2.0
        for _ in range(500):
            idx1, idx2 = rng.choice(len(free_cells), size=2, replace=False)
            p1 = (int(free_cells[idx1][0]), int(free_cells[idx1][1]))
            p2 = (int(free_cells[idx2][0]), int(free_cells[idx2][1]))
            if abs(p1[0] - p2[0]) + abs(p1[1] - p2[1]) >= min_dist:
                return p1, p2

        return (int(free_cells[0][0]), int(free_cells[0][1])), (
            int(free_cells[-1][0]),
            int(free_cells[-1][1]),
        )