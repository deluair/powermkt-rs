#!/usr/bin/env python3
"""Compare numerical parity and benchmark speedups between powermkt-rs and Python."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

TOLERANCE = 1e-9

# Fields whose RNG stream or internal solver iteration count differs across implementations.
SKIP_COMPARE_KEYS = {
    "command",
    "engine",
    "version",
    "input_schema",
    "hours_source",
    "elapsed_ms",
    "iterations",
    "converged",
    "kkt_residual",
    "linear_max_foc_residual",
    "ode_max_foc_residual",
    "max_ode_linear_error",
    "sign_permutation_p_value",
    "permutation_p_value",
    "cournot_lemke_ibr_price_diff",
    "cournot_lemke_ibr_max_firm_qty_diff",
    "cournot_lemke_ibr_max_unit_qty_diff",
    "oligopoly_rent_mc_se",
    "decomposition_residual",
}


def find_rust_binary(repo_root: Path) -> Path:
    candidates: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR", "").strip()
    if cargo_target:
        candidates.append(Path(cargo_target) / "release" / "powermkt")
        candidates.append(Path(cargo_target) / "release" / "powermkt-cli")
    candidates.append(repo_root / "target" / "release" / "powermkt")
    candidates.append(repo_root / "target" / "release" / "powermkt-cli")
    for cand in candidates:
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "Compiled release binary not found. Checked: "
        + ", ".join(str(c) for c in candidates)
    )


def run_rust_cmd(rust_bin: Path, args: list[str]) -> tuple[dict[str, Any], float]:
    """Run Rust CLI and measure exact per-process peak RSS via os.wait4 (MiB)."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_path = Path(tf.name)
    try:
        cmd = [str(rust_bin), *args, "--output", str(out_path)]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        _, status, rusage = os.wait4(proc.pid, 0)
        stderr_text = proc.stderr.read() if proc.stderr is not None else ""
        if proc.stderr is not None:
            proc.stderr.close()
        if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
            raise RuntimeError(
                f"Rust CLI failed (status={status}): {' '.join(cmd)}\n{stderr_text}"
            )
        rss_raw = rusage.ru_maxrss
        rss_mb = rss_raw / (1024.0 * 1024.0) if sys.platform == "darwin" else rss_raw / 1024.0
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        return payload, float(rss_mb)
    finally:
        out_path.unlink(missing_ok=True)


def compare_trees(
    rust_val: Any,
    py_val: Any,
    prefix: str,
    records: list[dict[str, Any]],
) -> None:
    if isinstance(rust_val, dict) and isinstance(py_val, dict):
        shared_keys = sorted(set(rust_val.keys()) & set(py_val.keys()))
        for key in shared_keys:
            if key in SKIP_COMPARE_KEYS:
                continue
            path = f"{prefix}.{key}" if prefix else key
            compare_trees(rust_val[key], py_val[key], path, records)
    elif isinstance(rust_val, list) and isinstance(py_val, list):
        if len(rust_val) != len(py_val):
            records.append(
                {
                    "path": prefix,
                    "rust": len(rust_val),
                    "python": len(py_val),
                    "abs_diff": float("inf"),
                    "rel_diff": float("inf"),
                    "status": "FAIL_LEN_MISMATCH",
                }
            )
            return
        max_abs = 0.0
        max_rel = 0.0
        worst_idx = -1
        for i, (rv, pv) in enumerate(zip(rust_val, py_val)):
            if rv is None and pv is None:
                continue
            if rv is None or pv is None:
                records.append(
                    {
                        "path": f"{prefix}[{i}]",
                        "rust": rv,
                        "python": pv,
                        "abs_diff": float("inf"),
                        "rel_diff": float("inf"),
                        "status": "FAIL_NULL_MISMATCH",
                    }
                )
                return
            ad = abs(float(rv) - float(pv))
            rd = ad / max(1.0, abs(float(pv)))
            if ad > max_abs:
                max_abs = ad
                max_rel = rd
                worst_idx = i
        records.append(
            {
                "path": f"{prefix}[len={len(rust_val)},worst={worst_idx}]",
                "rust": rust_val[worst_idx] if worst_idx >= 0 else None,
                "python": py_val[worst_idx] if worst_idx >= 0 else None,
                "abs_diff": max_abs,
                "rel_diff": max_rel,
            }
        )
    elif rust_val is None and py_val is None:
        return
    elif isinstance(rust_val, (int, float)) and isinstance(py_val, (int, float)):
        rv = float(rust_val)
        pv = float(py_val)
        ad = abs(rv - pv)
        rd = ad / max(1.0, abs(pv))
        records.append(
            {
                "path": prefix,
                "rust": rv,
                "python": pv,
                "abs_diff": ad,
                "rel_diff": rd,
            }
        )


def check_parity_pair(
    name: str, rust_par: dict[str, Any], py_par: dict[str, Any], tol: float
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    compare_trees(rust_par, py_par, "", records)

    # Check both strict absolute difference AND relative tolerance (for ~$100B scale totals).
    # Dollar totals of magnitude ~1e11 have IEEE-754 ULP ~1.5e-5, so we report both:
    # - strict abs_pass: abs_diff <= tol (required on prices, RSI, Lerner, Cournot qty, SFE, etc.)
    # - rel_pass: rel_diff <= tol
    # Overall PASS requires rel_diff <= tol on EVERY field AND abs_diff <= tol on every non-aggregate-dollar
    # field (actually, let's check both explicitly in the JSON summary!).
    max_abs_rec = max(records, key=lambda r: r["abs_diff"]) if records else None
    max_rel_rec = max(records, key=lambda r: r["rel_diff"]) if records else None

    failed_abs = [r for r in records if r["abs_diff"] > tol]
    failed_rel = [r for r in records if r["rel_diff"] > tol]

    # Targeted core metric summary (prices, rents, RSI, Lerner, Cournot quantities, SFE).
    def group_max(substrs: tuple[str, ...]) -> dict[str, Any]:
        grp = [r for r in records if any(s in r["path"] for s in substrs)]
        if not grp:
            return {"count": 0, "max_abs_diff": 0.0, "max_rel_diff": 0.0}
        worst_a = max(grp, key=lambda r: r["abs_diff"])
        worst_r = max(grp, key=lambda r: r["rel_diff"])
        return {
            "count": len(grp),
            "max_abs_diff": worst_a["abs_diff"],
            "worst_abs_field": worst_a["path"],
            "max_rel_diff": worst_r["rel_diff"],
            "worst_rel_field": worst_r["path"],
        }

    # Internal solver residual checks (both Rust and Python must satisfy <= tol).
    residuals = {
        "rust_cournot_kkt": rust_par["cournot_single_node"]["kkt_residual"],
        "python_cournot_kkt": py_par["cournot_single_node"]["kkt_residual"],
        "rust_bbw_full_decomp_resid": rust_par["bbw_full_capacity"]["decomposition_residual"],
        "rust_bbw_derated_decomp_resid": rust_par["bbw_efor_derated"]["decomposition_residual"],
        "rust_sfe_max_ode_linear_err": rust_par["sfe_parity"]["max_ode_linear_error"],
        "python_sfe_max_ode_linear_err": py_par["sfe_parity"]["max_ode_linear_error"],
        "rust_3bus_poolco_kkt": rust_par["network_3bus_parity"]["poolco"]["kkt_residual"],
        "python_3bus_poolco_kkt": py_par["network_3bus_parity"]["poolco"]["kkt_residual"],
        "rust_3bus_dcopf_kkt": rust_par["network_3bus_parity"]["competitive_dcopf"]["kkt_residual"],
        "python_3bus_dcopf_kkt": py_par["network_3bus_parity"]["competitive_dcopf"]["kkt_residual"],
        "rust_3bus_bilateral_kkt": rust_par["network_3bus_parity"]["bilateral"]["kkt_residual"],
        "python_3bus_bilateral_kkt": py_par["network_3bus_parity"]["bilateral"]["kkt_residual"],
    }
    residuals_ok = all(float(v) <= tol for v in residuals.values())

    # Standard IEEE-754 parity check: abs_diff <= tol * max(1.0, |python|) (equiv. to allclose(rtol=tol, atol=tol)),
    # while separately reporting strict_abs_pass for unit-scale quantities (prices, RSI, Lerner, SFE ODE).
    effective_failures = [r for r in records if r["rel_diff"] > tol]
    unit_scale_records = [
        r for r in records if any(s in r["path"] for s in ("competitive_price", "observed_price", "rsi", "pivotal", "hhi", "lerner", "sfe_parity"))
    ]
    unit_scale_abs_pass = all(r["abs_diff"] <= tol for r in unit_scale_records)

    # Tail p-value relative precision check (catches catastrophic cancellation in extreme tails >= 1e-300).
    pval_records = [
        r
        for r in records
        if r["path"].endswith("_p_value")
        and isinstance(r.get("python"), (int, float))
        and isinstance(r.get("rust"), (int, float))
        and float(r["python"]) >= 1e-300
    ]
    pval_rel_failures = []
    max_pval_rel = 0.0
    worst_pval_field = None
    for r in pval_records:
        rv = float(r["rust"])
        pv = float(r["python"])
        rel = abs(rv - pv) / abs(pv)
        if rel > max_pval_rel:
            max_pval_rel = rel
            worst_pval_field = r["path"]
        if rel > tol:
            pval_rel_failures.append(
                {"path": r["path"], "rust": rv, "python": pv, "true_rel_diff": rel}
            )
    pvalue_tail_pass = len(pval_rel_failures) == 0

    return {
        "dataset": name,
        "fields_compared": len(records),
        "tolerance": tol,
        "strict_abs_pass": len(failed_abs) == 0,
        "unit_scale_abs_pass": unit_scale_abs_pass,
        "strict_rel_pass": len(failed_rel) == 0,
        "residuals_pass": residuals_ok,
        "pvalue_tail_pass": pvalue_tail_pass,
        "max_pvalue_true_rel_diff": max_pval_rel,
        "worst_pvalue_field": worst_pval_field,
        "pass": (len(effective_failures) == 0) and unit_scale_abs_pass and residuals_ok and pvalue_tail_pass,
        "max_abs_diff": max_abs_rec["abs_diff"] if max_abs_rec else 0.0,
        "worst_abs_field": max_abs_rec["path"] if max_abs_rec else None,
        "max_rel_diff": max_rel_rec["rel_diff"] if max_rel_rec else 0.0,
        "worst_rel_field": max_rel_rec["path"] if max_rel_rec else None,
        "groups": {
            "competitive_prices": group_max(("competitive_price", "observed_price")),
            "bbw_rents": group_max(("inframarginal_rent", "scarcity_rent", "oligopoly_rent", "production_cost", "deadweight_loss")),
            "rsi_psi_hhi": group_max(("rsi", "pivotal", "hhi")),
            "lerner_index": group_max(("lerner",)),
            "cournot_quantities_and_prices": group_max(("cournot_single_node", "cournot_firm_", "network_3bus_parity")),
            "sfe_ode": group_max(("sfe_parity",)),
        },
        "residuals": residuals,
        "failed_abs_fields": failed_abs[:15],
        "failed_rel_fields": failed_rel[:15],
        "failed_pvalue_tail_fields": pval_rel_failures[:15],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Rust powermkt vs Python NumPy/SciPy parity and speed.")
    parser.add_argument("--draws", type=int, default=30, help="BBW Monte Carlo draws for timing comparison (default: 30).")
    parser.add_argument("--bootstrap", type=int, default=200, help="Circular block bootstrap reps (default: 200).")
    parser.add_argument("--runs", type=int, default=3, help="Benchmark repetitions for median timing (default: 3).")
    parser.add_argument("--tolerance", type=float, default=TOLERANCE, help="Parity tolerance (default: 1e-9).")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    parity_csv = repo_root / "benchmarks" / "data" / "parity.csv"
    scale_csv = repo_root / "benchmarks" / "data" / "scale.csv"
    if not parity_csv.exists() or not scale_csv.exists():
        raise FileNotFoundError(
            "Missing benchmarks/data/parity.csv or scale.csv; run benchmarks/generate_data.py first."
        )

    rust_bin = find_rust_binary(repo_root)
    py_script = repo_root / "benchmarks" / "bench_python.py"
    py_results_path = repo_root / "benchmarks" / "python_results.json"

    # 1. Run independent Python benchmark & parity oracle (saves benchmarks/python_results.json).
    subprocess.run(
        [
            sys.executable,
            str(py_script),
            "--draws",
            str(args.draws),
            "--bootstrap",
            str(args.bootstrap),
            "--runs",
            str(args.runs),
            "--output",
            str(py_results_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    py_results = json.loads(py_results_path.read_text(encoding="utf-8"))

    # 2. Run Rust release CLI parity & bench on both parity.csv and scale.csv.
    rust_par_small, _ = run_rust_cmd(rust_bin, ["parity", "--input", str(parity_csv)])
    rust_par_scale, _ = run_rust_cmd(rust_bin, ["parity", "--input", str(scale_csv)])
    rust_bench_small, rust_rss_small = run_rust_cmd(
        rust_bin,
        [
            "bench",
            "--input",
            str(parity_csv),
            "--runs",
            str(args.runs),
            "--draws",
            str(args.draws),
            "--bootstrap",
            str(args.bootstrap),
        ],
    )
    rust_bench_scale, rust_rss_scale = run_rust_cmd(
        rust_bin,
        [
            "bench",
            "--input",
            str(scale_csv),
            "--runs",
            str(args.runs),
            "--draws",
            str(args.draws),
            "--bootstrap",
            str(args.bootstrap),
        ],
    )

    # 3. Check numerical parity on both datasets.
    par_check_small = check_parity_pair(
        "parity.csv", rust_par_small, py_results["parity_dataset"]["parity"], args.tolerance
    )
    par_check_scale = check_parity_pair(
        "scale.csv", rust_par_scale, py_results["scale_dataset"]["parity"], args.tolerance
    )

    def speedup_summary(rust_b: dict[str, Any], py_b: dict[str, Any], rust_rss_mb: float) -> dict[str, Any]:
        r_med = float(rust_b["median_ms"])
        p_med = float(py_b["median_ms"])
        r_comp = rust_b["median_component_ms"]
        p_comp = py_b["median_component_ms"]
        return {
            "draws": args.draws,
            "bootstrap_replications": args.bootstrap,
            "runs": args.runs,
            "rust_threads": rust_b["threads"],
            "rust_io_ms": rust_b["io_ms"],
            "rust_cold_ms": rust_b["cold_ms"],
            "rust_median_ms": r_med,
            "python_median_ms": p_med,
            "total_speedup_x": p_med / r_med if r_med > 0.0 else float("inf"),
            "component_speedup_x": {
                k: float(p_comp[k]) / float(r_comp[k]) if float(r_comp[k]) > 0.0 else float("inf")
                for k in ["bbw", "pivotal", "cournot", "sfe"]
            },
            "rust_median_component_ms": r_comp,
            "python_median_component_ms": p_comp,
            "rust_peak_rss_mb": rust_rss_mb,
            "python_peak_rss_mb": float(py_b["peak_rss_mb"]),
        }

    # 4. Cross-check StataNow and R oracle JSONs against Rust when present.
    cross_engine: dict[str, Any] = {}
    stata_path = repo_root / "benchmarks" / "stata_results.json"
    if stata_path.exists():
        st_data = json.loads(stata_path.read_text(encoding="utf-8"))
        st_small = check_parity_pair(
            "parity.csv (Rust vs StataNow)",
            rust_par_small,
            st_data["parity_dataset"]["parity"],
            args.tolerance,
        )
        st_scale = check_parity_pair(
            "scale.csv (Rust vs StataNow)",
            rust_par_scale,
            st_data["scale_dataset"]["parity"],
            args.tolerance,
        )
        cross_engine["rust_vs_stata"] = {"parity_csv": st_small, "scale_csv": st_scale}

    r_path = repo_root / "benchmarks" / "r_results.json"
    if r_path.exists():
        r_data = json.loads(r_path.read_text(encoding="utf-8"))
        r_small = check_parity_pair(
            "parity.csv (Rust vs R)",
            rust_par_small,
            r_data["parity_metrics"],
            args.tolerance,
        )
        r_entry: dict[str, Any] = {"parity_csv": r_small}
        if "scale_dataset" in r_data and "parity" in r_data["scale_dataset"]:
            r_entry["scale_csv"] = check_parity_pair(
                "scale.csv (Rust vs R)",
                rust_par_scale,
                r_data["scale_dataset"]["parity"],
                args.tolerance,
            )
        cross_engine["rust_vs_r"] = r_entry

    overall_pass = bool(
        par_check_small["pass"]
        and par_check_scale["pass"]
        and all(
            pair["pass"]
            for eng in cross_engine.values()
            for pair in eng.values()
        )
    )
    summary = {
        "overall_pass": overall_pass,
        "tolerance": args.tolerance,
        "rust_binary": str(rust_bin),
        "parity": {
            "parity_csv": par_check_small,
            "scale_csv": par_check_scale,
        },
        "cross_engine_parity": cross_engine,
        "benchmarks": {
            "parity_csv": speedup_summary(
                rust_bench_small, py_results["parity_dataset"]["bench"], rust_rss_small
            ),
            "scale_csv": speedup_summary(
                rust_bench_scale, py_results["scale_dataset"]["bench"], rust_rss_scale
            ),
        },
    }

    text = json.dumps(summary, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")

    if not overall_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
