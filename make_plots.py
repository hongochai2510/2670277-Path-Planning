from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.grid_map import GridMap
from src.astar import run_astar
from src.theta_star import run_theta_star
from src.ga_planner import GAPlanner


def load_csv(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_path_comparison(fig_dir: Path):
    """So sánh trực quan quỹ đạo A*, Theta* và MPMGA trên 2 họ bản đồ."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    maps = [
        GridMap.generate_random_map(48, obstacle_ratio=0.20, seed=101),
        GridMap.generate_room_map(48, seed=202),
    ]
    titles = ["Random Obstacles (48x48)", "Room / Warehouse Layout (48x48)"]

    for ax, gmap, title in zip(axes, maps, titles):
        start, goal = gmap.sample_valid_pair(seed=77)
        res_a = run_astar(gmap, start, goal)
        res_t = run_theta_star(gmap, start, goal)
        ga = GAPlanner(
            name="MPMGA",
            pop_size=45,
            generations=50,
            num_subpops=3,
            w_turn=0.15,
            w_clearance=0.30,
            safe_distance=2.0,
        )
        res_ga = ga.solve(gmap, start, goal, seed=42)

        ax.imshow(gmap.grid, cmap="Greys", origin="upper")
        if res_a.success:
            ys, xs = zip(*res_a.path)
            ax.plot(
                xs, ys, "-b", linewidth=1.8,
                label=f"A* (Len={res_a.cost:.1f}, Turn={res_a.total_turn_rad:.1f}rad)"
            )
        if res_t.success:
            ys, xs = zip(*res_t.path)
            ax.plot(
                xs, ys, "--g", linewidth=2.0,
                label=f"Theta* (Len={res_t.cost:.1f}, Turn={res_t.total_turn_rad:.1f}rad)"
            )
        if res_ga.success:
            ys, xs = zip(*res_ga.path)
            ax.plot(
                xs, ys, "-r", linewidth=2.2,
                label=f"MPMGA (Len={res_ga.cost:.1f}, Clear={res_ga.min_clearance:.1f})"
            )

        ax.scatter([start[1]], [start[0]], c="cyan", s=80, edgecolors="black", zorder=5, label="Start")
        ax.scatter([goal[1]], [goal[0]], c="yellow", s=100, marker="*", edgecolors="black", zorder=5, label="Goal")
        ax.set_title(title)
        ax.legend(loc="best", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(fig_dir / "path_comparison.png", dpi=200)
    plt.close()


def plot_loglog_scaling(raw_rows: list[dict], fig_dir: Path):
    """Đồ thị Log-Log Runtime theo kích thước lưới N (Mục 3.2.4)."""
    families = sorted(list({r["family"] for r in raw_rows}))
    fig, axes = plt.subplots(1, len(families), figsize=(6 * len(families), 5))
    if len(families) == 1:
        axes = [axes]

    algos = ["A*", "Theta*", "MPMGA", "SGA_Base"]
    for ax, fam in zip(axes, families):
        for algo in algos:
            sizes = sorted(list({int(r["num_cells"]) for r in raw_rows if r["family"] == fam}))
            med_rts = []
            for n in sizes:
                rts = [
                    float(r["runtime_sec"])
                    for r in raw_rows
                    if r["family"] == fam and int(r["num_cells"]) == n and r["algorithm"] == algo
                ]
                med_rts.append(np.median(rts) if rts else np.nan)
            ax.loglog(sizes, med_rts, marker="o", linewidth=2, label=algo)

        ax.set_title(f"Log-Log Runtime Scaling ({fam.capitalize()})")
        ax.set_xlabel("Grid Size N (total cells)")
        ax.set_ylabel("Median Runtime (seconds)")
        ax.grid(True, which="both", linestyle="--", alpha=0.5)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(fig_dir / "loglog_scaling.png", dpi=200)
    plt.close()


def plot_optimality_gap(raw_rows: list[dict], fig_dir: Path):
    """Biểu đồ Boxplot Optimality Gap (%) so với A* (Mục 3.2.6)."""
    families = sorted(list({r["family"] for r in raw_rows}))
    fig, axes = plt.subplots(1, len(families), figsize=(6 * len(families), 5))
    if len(families) == 1:
        axes = [axes]

    algos = ["Theta*", "MPMGA", "SGA_Base"]
    for ax, fam in zip(axes, families):
        data = []
        for algo in algos:
            gaps = [
                float(r["optimality_gap_pct"])
                for r in raw_rows
                if r["family"] == fam and r["algorithm"] == algo and int(r["success"]) == 1
            ]
            data.append(gaps if gaps else [0.0])

        ax.boxplot(data, tick_labels=algos, patch_artist=True)
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=1)
        ax.set_title(f"Length Optimality Gap vs A* ({fam.capitalize()})")
        ax.set_ylabel("Gap (%) [Negative = Shorter than 8-conn A*]")
        ax.tick_params(axis="x", rotation=15)
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(fig_dir / "optimality_gap_boxplot.png", dpi=200)
    plt.close()


def plot_convergence(conv_path: Path, fig_dir: Path):
    """Đường hội tụ Median + IQR cho Ablation Study (MPMGA vs SGA_Base)."""
    if not conv_path.exists():
        return
    rows = load_csv(conv_path)
    families = sorted(list({r["family"] for r in rows}))
    fig, axes = plt.subplots(1, len(families), figsize=(6 * len(families), 5))
    if len(families) == 1:
        axes = [axes]

    styles = [
        ("MPMGA", "tab:blue"),
        ("SGA_Base", "tab:orange"),
    ]
    for ax, fam in zip(axes, families):
        for algo, color in styles:
            gens = sorted(list({int(r["generation"]) for r in rows if r["family"] == fam and r["algorithm"] == algo}))
            if not gens:
                continue
            meds, q25s, q75s = [], [], []
            for g in gens:
                vals = [
                    float(r["fitness"])
                    for r in rows
                    if r["family"] == fam and r["algorithm"] == algo and int(r["generation"]) == g
                ]
                meds.append(np.median(vals))
                q25s.append(np.percentile(vals, 25))
                q75s.append(np.percentile(vals, 75))
            ax.plot(gens, meds, label=algo, color=color, linewidth=2)
            ax.fill_between(gens, q25s, q75s, color=color, alpha=0.18)

        ax.set_yscale("log")
        ax.set_title(f"Ablation Convergence Curve ({fam.capitalize()})")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Objective Fitness (log scale)")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()

    plt.tight_layout()
    plt.savefig(fig_dir / "convergence_curve.png", dpi=200)
    plt.close()


def main():
    res_dir = Path("results")
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = load_csv(res_dir / "raw_results.csv")
    plot_path_comparison(fig_dir)
    plot_loglog_scaling(raw_rows, fig_dir)
    plot_optimality_gap(raw_rows, fig_dir)
    plot_convergence(res_dir / "convergence.csv", fig_dir)
    print("Da xuat toan bo 4 bieu do tai results/figures/.")


if __name__ == "__main__":
    main()