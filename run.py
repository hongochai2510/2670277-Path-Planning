from __future__ import annotations
import csv
import cProfile
import io
import platform
import pstats
import sys
import tracemalloc
from pathlib import Path
import numpy as np
import yaml
from scipy import stats

from src.grid_map import GridMap
from src.astar import run_astar
from src.theta_star import run_theta_star
from src.ga_planner import GAPlanner


def save_system_info(out_dir: Path):
    info = [
        f"Python: {sys.version}",
        f"OS: {platform.platform()}",
        f"Processor: {platform.processor()}",
        f"NumPy: {np.__version__}",
    ]
    (out_dir / "system_info.txt").write_text("\n".join(info), encoding="utf-8")


def run_with_memory_tracking(fn, *args, **kwargs):
    tracemalloc.start()
    result = fn(*args, **kwargs)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, peak_bytes / (1024.0 * 1024.0)


def run_tuning(cfg: dict, out_dir: Path):
    """Chạy chỉnh tham số trên tập Tuning riêng biệt (Mục 3.3)."""
    t_cfg = cfg["tuning"]
    g_cfg = cfg["ga_params"]
    base_seed = cfg["seed"]
    rows = []

    for pop_size in t_cfg["pop_sizes"]:
        for mut_rate in t_cfg["mutation_rates"]:
            objs, times = [], []
            for inst in range(t_cfg["num_instances"]):
                gmap = GridMap.generate_random_map(t_cfg["map_size"], seed=base_seed + 900 + inst)
                start, goal = gmap.sample_valid_pair(seed=base_seed + 900 + inst)
                ga = GAPlanner(
                    pop_size=pop_size,
                    generations=60,
                    num_subpops=g_cfg["num_subpops"],
                    mutation_rates=[mut_rate],
                    use_pruning=True,
                    multi_obj=True,
                )
                res = ga.solve(gmap, start, goal, seed=base_seed + inst)
                if res.success:
                    objs.append(res.objective_score)
                times.append(res.runtime_sec)
            rows.append({
                "pop_size": pop_size,
                "mutation_rate": mut_rate,
                "success_rate": round(len(objs) / t_cfg["num_instances"] * 100.0, 2),
                "mean_objective": round(float(np.mean(objs)), 3) if objs else float("inf"),
                "mean_runtime_sec": round(float(np.mean(times)), 5),
            })

    with (out_dir / "tuning_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run_profiling(out_dir: Path):
    """Profiling hàm tốn thời gian nhất (Mục 3.2.4)."""
    gmap = GridMap.generate_room_map(96, seed=42)
    start, goal = gmap.sample_valid_pair(seed=42)
    ga = GAPlanner(pop_size=60, generations=50, num_subpops=3, use_pruning=True, multi_obj=True)

    pr = cProfile.Profile()
    pr.enable()
    run_theta_star(gmap, start, goal)
    ga.solve(gmap, start, goal, seed=42)
    pr.disable()

    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("tottime")
    ps.print_stats(15)
    (out_dir / "profile_report.txt").write_text(s.getvalue(), encoding="utf-8")


def collect_benchmark_instances(cfg: dict):
    """
    Nạp trực tiếp các file .map và .scen trong data/movingai (hoặc data/),
    cắt vùng [64, 128, 256] để bảo toàn nguyên vẹn các cửa hẹp rộng 1 ô.
    """
    movingai_dir = Path(cfg["movingai_dir"])
    search_dir = movingai_dir if movingai_dir.exists() and list(movingai_dir.glob("*.map")) else Path("data")
    instances = []
    base_seed = cfg["seed"]

    map_files = sorted(search_dir.glob("*.map")) if search_dir.exists() else []
    if map_files:
        for mf in map_files:
            stem_lower = mf.stem.lower()
            family = "room" if "room" in stem_lower else ("random" if "random" in stem_lower else mf.stem)
            raw_map = GridMap.from_movingai_map(mf, family=family)

            scen_file = Path(str(mf) + ".scen")
            if not scen_file.exists():
                scen_file = mf.with_suffix(".scen")
            tasks = GridMap.load_movingai_scen(scen_file) if scen_file.exists() else []

            for target_size in [64, 128, 256]:
                sub_grid = raw_map.grid[:target_size, :target_size]
                gmap = GridMap(sub_grid, name=f"{raw_map.name}_{target_size}", family=family)

                in_bounds = [
                    t for t in tasks
                    if max(t.start[0], t.goal[0]) < target_size and max(t.start[1], t.goal[1]) < target_size
                ]
                in_bounds.sort(key=lambda t: t.optimal_length, reverse=True)

                chosen = None
                for t in in_bounds:
                    if run_astar(gmap, t.start, t.goal).success:
                        chosen = (t.start, t.goal)
                        break

                if chosen is None:
                    for attempt in range(40):
                        s, g = gmap.sample_valid_pair(seed=base_seed + target_size + attempt * 17)
                        if run_astar(gmap, s, g).success:
                            chosen = (s, g)
                            break

                if chosen is not None:
                    instances.append((gmap, chosen[0], chosen[1], 0))

        if instances:
            return instances

    r_cfg = cfg["reporting"]
    for family in r_cfg["map_families"]:
        for size in r_cfg["map_sizes"]:
            for inst_idx in range(r_cfg["instances_per_config"]):
                inst_seed = base_seed + size * 10 + inst_idx
                gmap = (
                    GridMap.generate_random_map(size, seed=inst_seed)
                    if family == "random"
                    else GridMap.generate_room_map(size, seed=inst_seed)
                )
                for attempt in range(20):
                    start, goal = gmap.sample_valid_pair(seed=inst_seed + attempt * 17)
                    if run_astar(gmap, start, goal).success:
                        instances.append((gmap, start, goal, inst_idx))
                        break
    return instances


def main():
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    save_system_info(out_dir)

    print("1. Chay tinh chinh tham so (Tuning set)...")
    run_tuning(cfg, out_dir)

    print("2. Chay Profiling xac dinh nut that tinh toan (cProfile)...")
    run_profiling(out_dir)

    print("3. Chay thuc nghiem chinh thuc (Reporting set, >=30 runs/instance)...")
    g_cfg = cfg["ga_params"]
    num_runs = cfg["num_runs"]
    base_seed = cfg["seed"]

    planners = [
        GAPlanner(
            name="MPMGA",
            pop_size=g_cfg["pop_size"],
            generations=g_cfg["generations"],
            num_subpops=g_cfg["num_subpops"],
            migration_interval=g_cfg["migration_interval"],
            migration_size=g_cfg["migration_size"],
            mutation_rates=g_cfg["mutation_rates"],
            tournament_k=g_cfg["tournament_k"],
            use_pruning=True,
            multi_obj=True,
            w_length=g_cfg["w_length"],
            w_turn=g_cfg["w_turn"],
            w_clearance=g_cfg["w_clearance"],
            safe_distance=g_cfg["safe_distance"],
            collision_penalty=g_cfg["collision_penalty"],
        ),
        GAPlanner(
            name="SGA_Base",
            pop_size=g_cfg["pop_size"],
            generations=g_cfg["generations"],
            num_subpops=1,
            mutation_rates=[0.25],
            tournament_k=g_cfg["tournament_k"],
            use_pruning=False,
            multi_obj=False,
            safe_distance=g_cfg["safe_distance"],
            collision_penalty=g_cfg["collision_penalty"],
        ),
    ]

    instances = collect_benchmark_instances(cfg)
    raw_rows = []
    convergence_rows = []

    for gmap, start, goal, inst_idx in instances:
        size = gmap.height
        num_cells = gmap.height * gmap.width

        res_a, mem_a = run_with_memory_tracking(
            run_astar,
            gmap,
            start,
            goal,
            g_cfg["w_length"],
            g_cfg["w_turn"],
            g_cfg["w_clearance"],
            g_cfg["safe_distance"],
        )
        if not res_a.success:
            continue

        res_t, mem_t = run_with_memory_tracking(
            run_theta_star,
            gmap,
            start,
            goal,
            g_cfg["w_length"],
            g_cfg["w_turn"],
            g_cfg["w_clearance"],
            g_cfg["safe_distance"],
        )

        for res, peak_mem in ((res_a, mem_a), (res_t, mem_t)):
            gap = ((res.cost - res_a.cost) / res_a.cost) * 100.0 if res.success else float("nan")
            raw_rows.append({
                "family": gmap.family,
                "map_name": gmap.name,
                "size": size,
                "num_cells": num_cells,
                "instance": inst_idx,
                "algorithm": res.algorithm,
                "run": 0,
                "success": int(res.success),
                "length": res.cost,
                "objective_score": res.objective_score,
                "total_turn_rad": res.total_turn_rad,
                "min_clearance": res.min_clearance,
                "astar_length": res_a.cost,
                "optimality_gap_pct": gap,
                "runtime_sec": res.runtime_sec,
                "first_sol_time_sec": res.first_sol_time_sec,
                "evaluations": res.evaluations,
                "peak_mem_mb": peak_mem,
            })

        for planner in planners:
            for run_idx in range(num_runs):
                if run_idx == 0:
                    res_ga, peak_mem = run_with_memory_tracking(
                        planner.solve, gmap, start, goal, seed=base_seed + run_idx * 31
                    )
                else:
                    res_ga = planner.solve(gmap, start, goal, seed=base_seed + run_idx * 31)
                    peak_mem = float("nan")

                gap = (
                    ((res_ga.cost - res_a.cost) / res_a.cost) * 100.0
                    if res_ga.success
                    else float("nan")
                )
                raw_rows.append({
                    "family": gmap.family,
                    "map_name": gmap.name,
                    "size": size,
                    "num_cells": num_cells,
                    "instance": inst_idx,
                    "algorithm": planner.name,
                    "run": run_idx,
                    "success": int(res_ga.success),
                    "length": res_ga.cost,
                    "objective_score": res_ga.objective_score,
                    "total_turn_rad": res_ga.total_turn_rad,
                    "min_clearance": res_ga.min_clearance,
                    "astar_length": res_a.cost,
                    "optimality_gap_pct": gap,
                    "runtime_sec": res_ga.runtime_sec,
                    "first_sol_time_sec": res_ga.first_sol_time_sec,
                    "evaluations": res_ga.evaluations,
                    "peak_mem_mb": peak_mem,
                })

                if size == 128 and inst_idx == 0 and res_ga.history:
                    for gen, fit in enumerate(res_ga.history):
                        convergence_rows.append({
                            "family": gmap.family,
                            "algorithm": planner.name,
                            "run": run_idx,
                            "generation": gen,
                            "fitness": fit,
                        })

    with (out_dir / "raw_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=raw_rows[0].keys())
        writer.writeheader()
        writer.writerows(raw_rows)

    if convergence_rows:
        with (out_dir / "convergence.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=convergence_rows[0].keys())
            writer.writeheader()
            writer.writerows(convergence_rows)

    print("4. Tinh toan thong ke mo ta & kiem dinh phi tham so...")
    summary_rows = []
    algos = ["A*", "Theta*", "MPMGA", "SGA_Base"]
    families = sorted(list({r["family"] for r in raw_rows}))
    sizes = sorted(list({int(r["size"]) for r in raw_rows}))

    for family in families:
        for size in sizes:
            subset = [r for r in raw_rows if r["family"] == family and int(r["size"]) == size]
            if not subset:
                continue
            for algo in algos:
                a_rows = [r for r in subset if r["algorithm"] == algo]
                if not a_rows:
                    continue
                succ_rate = np.mean([r["success"] for r in a_rows]) * 100.0
                valid = [r for r in a_rows if r["success"] == 1]

                lens = [r["length"] for r in valid]
                gaps = [r["optimality_gap_pct"] for r in valid]
                turns = [r["total_turn_rad"] for r in valid]
                clears = [r["min_clearance"] for r in valid]
                rts = [r["runtime_sec"] for r in a_rows]
                mems = [r["peak_mem_mb"] for r in a_rows if not np.isnan(r["peak_mem_mb"])]

                med_len = float(np.median(lens)) if lens else float("nan")
                iqr_len = float(np.percentile(lens, 75) - np.percentile(lens, 25)) if lens else float("nan")
                mean_gap = float(np.mean(gaps)) if gaps else float("nan")
                ci95_gap = (
                    float(1.96 * np.std(gaps, ddof=1) / np.sqrt(len(gaps))) if len(gaps) > 1 else 0.0
                )

                summary_rows.append({
                    "family": family,
                    "size": size,
                    "algorithm": algo,
                    "success_rate_pct": round(succ_rate, 2),
                    "median_length": round(med_len, 3),
                    "iqr_length": round(iqr_len, 3),
                    "mean_gap_pct": round(mean_gap, 3),
                    "ci95_gap_pct": round(ci95_gap, 3),
                    "median_turn_rad": round(float(np.median(turns)), 3) if turns else float("nan"),
                    "median_min_clearance": round(float(np.median(clears)), 3) if clears else float("nan"),
                    "median_runtime_sec": round(float(np.median(rts)), 5),
                    "peak_mem_mb": round(float(np.max(mems)), 3) if mems else float("nan"),
                })

            # Kiểm định Mann-Whitney U so sánh MPMGA vs GA_Base
            c_mp = [r["objective_score"] for r in subset if r["algorithm"] == "MPMGA" and r["success"] == 1]
            c_base = [r["objective_score"] for r in subset if r["algorithm"] == "SGA_Base" and r["success"] == 1]
            if len(c_mp) >= 5 and len(c_base) >= 5:
                try:
                    u_stat, p_val = stats.mannwhitneyu(c_mp, c_base, alternative="two-sided")
                except ValueError:
                    u_stat, p_val = 0.0, 1.0
                summary_rows.append({
                    "family": family,
                    "size": size,
                    "algorithm": f"MannWhitneyU(MPMGA vs SGA_Base): U={u_stat:.1f}, p={p_val:.4e}",
                    "success_rate_pct": "",
                    "median_length": "",
                    "iqr_length": "",
                    "mean_gap_pct": "",
                    "ci95_gap_pct": "",
                    "median_turn_rad": "",
                    "median_min_clearance": "",
                    "median_runtime_sec": "",
                    "peak_mem_mb": "",
                })

    with (out_dir / "summary_table.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    print("Hoan tat! Da xuat toan bo ket qua tai results/.")


if __name__ == "__main__":
    main()