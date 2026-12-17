"""Check the frozen Module III metrics and optionally a fresh CPU replay."""
import argparse
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_metrics(data):
    exact = data["rkhs_closed_form_consistency"]
    flow = data["counterflow_benchmark"]
    roi = data["occlusion_roi_ablation"]
    require(exact["gate_1e3_passed"] is True and exact["max_overall_rel_err"] < 1e-3,
            "Closed-form integration error exceeds tolerance")
    require(flow["v2_rkhs_speed_preservation_pct"] > 95 and
            flow["pde_1st_order_speed_preservation_pct"] < 75, "Counterflow gate failed")
    require(roi["error_reduction_pct"] > 50, "Occlusion gate failed")
    held = data["heldout_multirobot_comparison"]
    methods = held["methods"]
    require(held["n_heldout_scenes"] == 60 and
            all(m["n_windows"] == 120 for m in methods.values()), "Unexpected sample count")
    for key in ("corridor_count_mae", "wasserstein_w1_2s_m"):
        require(methods["v2_hybrid_rkhs"][key] < methods["first_order_grid_pde"][key], key)
    with (HERE / "tables/table2_module3_rkhs_field_comparison.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len(methods) and {r["method"] for r in rows} == set(methods),
            "Unexpected CSV methods")
    for row in rows:
        for key, value in methods[row["method"]].items():
            column = "n_heldout_windows" if key == "n_windows" else key
            require(float(row[column]) == value, f"CSV mismatch for {row['method']} {column}")


def compare(actual, expected, path=""):
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), f"Different keys at {path}")
        for key, value in expected.items():
            if key != "median_eval_latency_ms":
                compare(actual[key], value, f"{path}/{key}")
    elif isinstance(expected, float):
        require(math.isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-12),
                f"{path} got {actual}, expected {expected}")
    else:
        require(actual == expected, f"{path} got {actual}, expected {expected}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    frozen = json.loads((HERE / "module3_rkhs_results.json").read_text())
    check_metrics(frozen)
    print("Module III v1 evidence checks passed")
    if args.replay:
        if args.synthetic:
            del frozen["heldout_multirobot_comparison"]
        compare(json.loads(args.replay.read_text()), frozen)
        print("Replay matches frozen metrics within tolerance (timings excluded)")
