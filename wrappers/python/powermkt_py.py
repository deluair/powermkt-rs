"""Zero-extra-crate Python wrapper for the ``powermkt-rs`` pure-Rust engine.

Calls the compiled ``powermkt`` (``powermkt-cli``) binary over temporary CSV
and JSON files, returning Python dictionaries with IEEE-754 ``numpy.ndarray``
(``dtype=np.float64``) vectors for every numeric series.

Quickstart / Runnable Doctest
-----------------------------
>>> import numpy as np
>>> sfe_res = sfe(cost_slopes=[0.02, 0.05, 0.10], demand_slope=8.0)
>>> isinstance(sfe_res["linear_slopes"], np.ndarray)
True
>>> sfe_res["linear_slopes"].shape
(3,)
>>> bool(sfe_res["is_monotone"]) and sfe_res["max_foc_residual"] < 1e-10
True
>>> fleet = [
...     {"id": "U1", "firm_id": 0, "firm_name": "Alpha", "is_strategic": True,
...      "forward_contract_mw": 50.0, "capacity_mw": 300.0, "heat_rate": 7.5,
...      "fuel_price": 3.5, "variable_om": 2.0, "efor": 0.05, "is_must_take": False},
...     {"id": "U2", "firm_id": 1, "firm_name": "Beta", "is_strategic": True,
...      "forward_contract_mw": 0.0, "capacity_mw": 300.0, "heat_rate": 9.0,
...      "fuel_price": 3.5, "variable_om": 3.0, "efor": 0.05, "is_must_take": False},
...     {"id": "U3", "firm_id": 2, "firm_name": "Gamma", "is_strategic": True,
...      "forward_contract_mw": 0.0, "capacity_mw": 250.0, "heat_rate": 11.0,
...      "fuel_price": 3.5, "variable_om": 4.0, "efor": 0.05, "is_must_take": False},
... ]
>>> hours = {
...     "hour": np.arange(48),
...     "gross_demand_mw": 450.0 + 180.0 * np.abs(np.sin(np.arange(48) * np.pi / 12.0)),
...     "must_take_mw": np.zeros(48),
...     "net_imports_mw": np.zeros(48),
...     "observed_price": 45.0 + 18.0 * np.abs(np.sin(np.arange(48) * np.pi / 12.0)),
... }
>>> bbw_res = bbw(fleet, hours, draws=0, bootstrap=0, elasticity=-0.2)
>>> abs(bbw_res["summary"]["decomposition_residual"]) < 1e-9
True
>>> isinstance(bbw_res["decomposition_array"], np.ndarray)
True
>>> bbw_res["decomposition_array"].shape
(4,)
>>> piv_res = pivotal(fleet, hours, basis="derated")
>>> isinstance(piv_res["rsi_quantiles_array"], np.ndarray)
True
>>> piv_res["rsi_quantiles_array"].shape
(9,)
>>> crn_res = cournot(fleet, demand_intercept=150.0, demand_slope=0.1, model="single", method="lemke")
>>> bool(crn_res["solution"]["converged"]) and crn_res["solution"]["kkt_residual"] < 1e-9
True
>>> par_res = parity(fleet=fleet, hours=hours)
>>> isinstance(par_res["hourly_competitive_prices_full"], np.ndarray)
True
>>> par_res["hourly_competitive_prices_full"].shape
(48,)
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "PowermktBinaryNotFoundError",
    "PowermktCLIError",
    "PowermktClient",
    "PowermktError",
    "bbw",
    "bench",
    "cournot",
    "estimate",
    "find_binary",
    "info",
    "parity",
    "pivotal",
    "sfe",
]

TableInput = (
    str
    | os.PathLike[str]
    | Mapping[str, Sequence[Any] | NDArray[Any]]
    | Sequence[Mapping[str, Any]]
    | NDArray[Any]
    | Any
)

_BINARY_NAMES = (
    ("powermkt.exe", "powermkt-cli.exe", "powermkt", "powermkt-cli")
    if sys.platform == "win32"
    else ("powermkt", "powermkt-cli")
)

_RSI_QUANTILE_KEYS = ("p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99")
_INT_COLUMNS = frozenset({"node_id", "bus_id", "hour", "t", "firm_id", "utility_id"})


class PowermktError(RuntimeError):
    """Base exception raised by the ``powermkt_py`` wrapper."""


class PowermktBinaryNotFoundError(PowermktError, FileNotFoundError):
    """Raised when the compiled ``powermkt`` CLI binary cannot be located."""


class PowermktCLIError(PowermktError):
    """Raised when the ``powermkt`` CLI exits with a non-zero status code."""

    def __init__(self, cmd: list[str], returncode: int, stderr: str) -> None:
        self.cmd = cmd
        self.returncode = returncode
        self.stderr = stderr
        detail = stderr.strip() or "(no stderr)"
        super().__init__(
            f"powermkt CLI failed (exit code {returncode}): {' '.join(cmd)}\n{detail}"
        )


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def find_binary(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled ``powermkt`` (``powermkt-cli``) executable.

    Search order:
    1. Explicit ``binary`` argument.
    2. ``POWERMKT_BIN`` environment variable.
    3. ``CARGO_TARGET_DIR/{release,debug}/{powermkt,powermkt-cli}``.
    4. Repository-relative and CWD-relative ``target/{release,debug}/``.
    5. System ``PATH`` lookup for ``powermkt`` or ``powermkt-cli``.
    """
    if binary is not None:
        explicit = Path(binary).expanduser().resolve()
        if _is_executable_file(explicit):
            return explicit
        raise PowermktBinaryNotFoundError(
            f"Specified powermkt binary is not an executable file: {explicit}"
        )

    checked: list[Path] = []
    env_bin = os.environ.get("POWERMKT_BIN", "").strip()
    if env_bin:
        cand = Path(env_bin).expanduser()
        checked.append(cand)
        if _is_executable_file(cand):
            return cand.resolve()

    target_dirs: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR", "").strip()
    if cargo_target:
        target_dirs.append(Path(cargo_target).expanduser())

    repo_root = Path(__file__).resolve().parents[2]
    target_dirs.append(repo_root / "target")
    cwd_target = Path.cwd() / "target"
    if cwd_target != target_dirs[-1]:
        target_dirs.append(cwd_target)

    for tdir in target_dirs:
        for profile in ("release", "debug"):
            for name in _BINARY_NAMES:
                cand = tdir / profile / name
                checked.append(cand)
                if _is_executable_file(cand):
                    return cand.resolve()

    for name in _BINARY_NAMES:
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    checked_str = ", ".join(str(p) for p in checked[:8])
    raise PowermktBinaryNotFoundError(
        "Compiled powermkt binary not found. Build it with `cargo build --release` "
        f"or set POWERMKT_BIN. Checked: {checked_str}"
    )


def _format_csv_cell(value: Any, *, int_col: bool = False) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isnan(fval):
            return ""
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite numeric value in CSV input: {fval!r}")
        if int_col and fval.is_integer():
            return str(int(fval))
        return repr(fval)
    return str(value)


def _normalize_pandas_int_columns(df: Any) -> Any:
    """Convert float64 integer-ID columns (from NaN promotion in unified CSVs) to nullable Int64."""
    cols = getattr(df, "columns", None)
    if cols is None:
        return df
    targets = [c for c in cols if str(c).strip().lower() in _INT_COLUMNS]
    if not targets:
        return df
    out = df.copy(deep=False)
    for col in targets:
        series = out[col]
        dtype_kind = getattr(getattr(series, "dtype", None), "kind", None)
        if dtype_kind == "f":
            vals = series.to_numpy(dtype=np.float64, na_value=np.nan)
            finite = vals[~np.isnan(vals)]
            if finite.size == 0 or np.all(np.floor(finite) == finite):
                out[col] = series.astype("Int64")
    return out


def _write_table_csv(data: TableInput, dest: Path) -> Path:
    """Marshal a path, DataFrame, columnar dict, row sequence, or structured ndarray to CSV."""
    if isinstance(data, (str, os.PathLike)):
        path = Path(data)
        if not path.is_file():
            raise FileNotFoundError(f"Input CSV file does not exist: {path}")
        return path

    # Duck-typed pandas DataFrame
    to_csv = getattr(data, "to_csv", None)
    if callable(to_csv):
        clean_df = _normalize_pandas_int_columns(data)
        clean_df.to_csv(dest, index=False, na_rep="")
        return dest

    # Duck-typed polars DataFrame
    write_csv = getattr(data, "write_csv", None)
    if callable(write_csv):
        write_csv(dest)
        return dest

    # Structured NumPy array
    if isinstance(data, np.ndarray):
        if data.dtype.names is None:
            raise TypeError(
                "Unstructured NumPy arrays cannot be marshaled without column headers; "
                "pass a dict of arrays, a structured ndarray, or a DataFrame."
            )
        headers = list(data.dtype.names)
        int_flags = [h.strip().lower() in _INT_COLUMNS for h in headers]
        with dest.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            for row in data:
                writer.writerow(
                    [
                        _format_csv_cell(row[col], int_col=is_int)
                        for col, is_int in zip(headers, int_flags, strict=True)
                    ]
                )
        return dest

    # Columnar mapping: {col_name: sequence_or_ndarray}
    if isinstance(data, Mapping):
        if not data:
            raise ValueError("Input column mapping must not be empty.")
        headers = [str(k) for k in data]
        int_flags = [h.strip().lower() in _INT_COLUMNS for h in headers]
        columns = [list(v) for v in data.values()]
        n_rows = len(columns[0])
        for col_name, col_vals in zip(headers, columns, strict=True):
            if len(col_vals) != n_rows:
                raise ValueError(
                    f"Column `{col_name}` has length {len(col_vals)}, expected {n_rows}."
                )
        with dest.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            for i in range(n_rows):
                writer.writerow(
                    [
                        _format_csv_cell(col[i], int_col=is_int)
                        for col, is_int in zip(columns, int_flags, strict=True)
                    ]
                )
        return dest

    # Row-oriented sequence of dicts
    if isinstance(data, Sequence) and not isinstance(data, (bytes, bytearray)):
        if len(data) == 0:
            raise ValueError("Input row sequence must not be empty.")
        headers: list[str] = []
        seen: set[str] = set()
        for row in data:
            if not isinstance(row, Mapping):
                raise TypeError(
                    f"Expected sequence of mappings, got element of type {type(row).__name__}."
                )
            for key in row:
                skey = str(key)
                if skey not in seen:
                    seen.add(skey)
                    headers.append(skey)
        int_flags = [h.strip().lower() in _INT_COLUMNS for h in headers]
        with dest.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            for row in data:
                writer.writerow(
                    [
                        _format_csv_cell(row.get(col), int_col=is_int)
                        for col, is_int in zip(headers, int_flags, strict=True)
                    ]
                )
        return dest

    raise TypeError(
        "Unsupported table input type "
        f"`{type(data).__name__}`. Pass a CSV path, DataFrame, column dict, "
        "sequence of row dicts, or structured NumPy array."
    )


def _split_unified_csv(unified_path: Path, tmp_dir: Path) -> tuple[Path, Path]:
    """Split a unified `record_type` CSV into separate fleet and hours CSVs."""
    fleet_path = tmp_dir / "fleet_split.csv"
    hours_path = tmp_dir / "hours_split.csv"
    with unified_path.open("r", encoding="utf-8", newline="") as src:
        reader = csv.reader(src)
        header = next(reader, None)
        if not header:
            raise ValueError(f"Empty CSV file: {unified_path}")
        lower = [h.strip().lower() for h in header]
        type_idx = next(
            (i for i, h in enumerate(lower) if h in ("record_type", "row_type")),
            None,
        )
        if type_idx is None:
            raise ValueError(
                f"CSV `{unified_path}` is not a unified `record_type` file; pass `hours` explicitly."
            )
        n_units = 0
        n_hours = 0
        with (
            fleet_path.open("w", encoding="utf-8", newline="") as f_out,
            hours_path.open("w", encoding="utf-8", newline="") as h_out,
        ):
            f_writer = csv.writer(f_out)
            h_writer = csv.writer(h_out)
            f_writer.writerow(header)
            h_writer.writerow(header)
            for row in reader:
                if type_idx >= len(row):
                    continue
                kind = row[type_idx].strip().lower()
                if kind in ("unit", "generator"):
                    f_writer.writerow(row)
                    n_units += 1
                elif kind in ("hour", "market_hour"):
                    h_writer.writerow(row)
                    n_hours += 1
    if n_units == 0:
        raise ValueError(f"Unified CSV `{unified_path}` contains no `unit` rows.")
    if n_hours == 0:
        raise ValueError(f"Unified CSV `{unified_path}` contains no `hour` rows.")
    return fleet_path, hours_path


def _is_numeric_or_null_list(items: list[Any]) -> bool:
    if not items:
        return False
    has_num = False
    for el in items:
        if el is None:
            continue
        if isinstance(el, bool) or not isinstance(el, (int, float)):
            return False
        has_num = True
    return has_num


def _convert_json_arrays(obj: Any) -> Any:
    """Recursively convert numeric JSON arrays to IEEE-754 ``np.float64`` ndarrays."""
    if isinstance(obj, dict):
        return {k: _convert_json_arrays(v) for k, v in obj.items()}
    if isinstance(obj, list):
        if _is_numeric_or_null_list(obj):
            return np.array(
                [np.nan if v is None else float(v) for v in obj],
                dtype=np.float64,
            )
        return [_convert_json_arrays(v) for v in obj]
    return obj


def _bbw_decomposition_array(bbw_summary: Mapping[str, Any]) -> NDArray[np.float64]:
    """Return `[production_cost, inframarginal_rent, scarcity_rent, oligopoly_rent]`."""
    return np.array(
        [
            float(bbw_summary["total_production_cost"]),
            float(bbw_summary["total_inframarginal_rent"]),
            float(bbw_summary["total_scarcity_rent"]),
            float(bbw_summary["total_oligopoly_rent"]),
        ],
        dtype=np.float64,
    )


def _rsi_quantiles_array(pivotal_summary: Mapping[str, Any]) -> NDArray[np.float64]:
    """Return the 9 Hyndman-Fan Type 7 RSI quantiles `[p01..p99]` as a float64 ndarray."""
    q = pivotal_summary.get("market_rsi_quantiles")
    if not isinstance(q, Mapping):
        return np.full(len(_RSI_QUANTILE_KEYS), np.nan, dtype=np.float64)
    return np.array(
        [np.nan if q.get(k) is None else float(q[k]) for k in _RSI_QUANTILE_KEYS],
        dtype=np.float64,
    )


def _run_cli_json(
    subcommand: str,
    args: list[str],
    *,
    binary: str | os.PathLike[str] | None = None,
    use_output_file: bool = True,
) -> dict[str, Any]:
    bin_path = find_binary(binary)
    if not use_output_file:
        cmd = [str(bin_path), subcommand, *args]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise PowermktCLIError(cmd, proc.returncode, proc.stderr)
        parsed = json.loads(proc.stdout)
        return _convert_json_arrays(parsed)

    with tempfile.TemporaryDirectory(prefix="powermkt_out_") as tmp_dir:
        out_path = Path(tmp_dir) / "result.json"
        cmd = [str(bin_path), subcommand, *args, "--output", str(out_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise PowermktCLIError(cmd, proc.returncode, proc.stderr)
        parsed = json.loads(out_path.read_text(encoding="utf-8"))
        return _convert_json_arrays(parsed)


def _append_opt(args: list[str], flag: str, value: Any) -> None:
    if value is not None:
        args.extend([flag, str(value)])


def info(*, binary: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Return default solver configuration and metadata from ``powermkt info``."""
    return _run_cli_json("info", [], binary=binary, use_output_file=False)


def estimate(
    data: TableInput | None = None,
    *,
    fleet: TableInput | None = None,
    hours: TableInput | None = None,
    eia860: str | os.PathLike[str] | None = None,
    eia923: str | os.PathLike[str] | None = None,
    state: str | None = None,
    max_units: int | None = None,
    num_hours: int | None = None,
    draws: int = 100,
    seed: int = 20_021_201,
    bootstrap: int = 200,
    block_hours: int = 24,
    price_cap: float = 1_000.0,
    elasticity: float | None = None,
    demand_intercept: float | None = None,
    demand_slope: float | None = None,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run the full BBW, Pivotal/RSI, Cournot-Nash, and SFE estimation suite.

    Accepts either a unified dataset (`data`), separate `fleet` and `hours`
    tables/CSV paths, or raw US EIA Form 860/923 paths (`eia860`, `eia923`).
    Numeric arrays (e.g. ``result["sfe"]["linear_slopes"]``,
    ``result["bbw_decomposition_array"]``, ``result["rsi_quantiles_array"]``)
    are returned as ``np.ndarray`` (``dtype=np.float64``).
    """
    with tempfile.TemporaryDirectory(prefix="powermkt_in_") as tmp_str:
        tmp_dir = Path(tmp_str)
        args: list[str] = []
        if data is not None:
            in_path = _write_table_csv(data, tmp_dir / "input.csv")
            args.extend(["--input", str(in_path)])
            if hours is not None:
                h_path = _write_table_csv(hours, tmp_dir / "hours.csv")
                args.extend(["--hours", str(h_path)])
        elif eia860 is not None:
            args.extend(["--eia860", str(Path(eia860))])
            if eia923 is not None:
                args.extend(["--eia923", str(Path(eia923))])
            if hours is not None:
                h_path = _write_table_csv(hours, tmp_dir / "hours.csv")
                args.extend(["--hours", str(h_path)])
        elif fleet is not None:
            f_path = _write_table_csv(fleet, tmp_dir / "fleet.csv")
            args.extend(["--fleet", str(f_path)])
            if hours is not None:
                h_path = _write_table_csv(hours, tmp_dir / "hours.csv")
                args.extend(["--hours", str(h_path)])
        else:
            raise ValueError("Provide `data`, `fleet`, or `eia860` (+ `eia923`).")

        _append_opt(args, "--state", state)
        _append_opt(args, "--max-units", max_units)
        _append_opt(args, "--num-hours", num_hours)
        _append_opt(args, "--draws", draws)
        _append_opt(args, "--seed", seed)
        _append_opt(args, "--bootstrap", bootstrap)
        _append_opt(args, "--block-hours", block_hours)
        _append_opt(args, "--price-cap", price_cap)
        _append_opt(args, "--elasticity", elasticity)
        _append_opt(args, "--demand-intercept", demand_intercept)
        _append_opt(args, "--demand-slope", demand_slope)
        _append_opt(args, "--threads", threads)

        res = _run_cli_json("estimate", args, binary=binary)
        if "bbw" in res:
            res["bbw_decomposition_array"] = _bbw_decomposition_array(res["bbw"])
        if "pivotal" in res:
            res["rsi_quantiles_array"] = _rsi_quantiles_array(res["pivotal"])
        return res


def bbw(
    fleet: TableInput,
    hours: TableInput | None = None,
    *,
    draws: int = 100,
    seed: int = 20_021_201,
    bootstrap: int = 200,
    block_hours: int = 24,
    price_cap: float = 1_000.0,
    elasticity: float | None = None,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run Borenstein, Bushnell & Wolak (2002, AER) markup decomposition.

    Pass separate ``fleet`` and ``hours`` tables/paths, or pass a single unified
    ``record_type`` CSV/table as ``fleet`` with ``hours=None``. Adds
    ``decomposition_array`` (``[production_cost, inframarginal_rent,
    scarcity_rent, oligopoly_rent]``) as a ``float64`` NumPy array.
    """
    with tempfile.TemporaryDirectory(prefix="powermkt_bbw_") as tmp_str:
        tmp_dir = Path(tmp_str)
        if hours is None:
            unified_path = _write_table_csv(fleet, tmp_dir / "unified.csv")
            f_path, h_path = _split_unified_csv(unified_path, tmp_dir)
        else:
            f_path = _write_table_csv(fleet, tmp_dir / "fleet.csv")
            h_path = _write_table_csv(hours, tmp_dir / "hours.csv")

        args: list[str] = ["--fleet", str(f_path), "--hours", str(h_path)]
        _append_opt(args, "--draws", draws)
        _append_opt(args, "--seed", seed)
        _append_opt(args, "--bootstrap", bootstrap)
        _append_opt(args, "--block-hours", block_hours)
        _append_opt(args, "--price-cap", price_cap)
        _append_opt(args, "--elasticity", elasticity)
        _append_opt(args, "--threads", threads)

        res = _run_cli_json("bbw", args, binary=binary)
        res["decomposition_array"] = _bbw_decomposition_array(res["summary"])
        return res


def pivotal(
    fleet: TableInput,
    hours: TableInput | None = None,
    *,
    basis: str = "derated",
    elasticity: float | None = None,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run PSI, RSI, TPS, HHI, and Sheffrin (2002) market-power screens.

    Adds ``rsi_quantiles_array`` (9-element ``float64`` NumPy array for
    ``[p01, p05, p10, p25, p50, p75, p90, p95, p99]``).
    """
    if basis not in ("full", "derated"):
        raise ValueError(f"`basis` must be 'full' or 'derated', got {basis!r}.")
    with tempfile.TemporaryDirectory(prefix="powermkt_piv_") as tmp_str:
        tmp_dir = Path(tmp_str)
        if hours is None:
            unified_path = _write_table_csv(fleet, tmp_dir / "unified.csv")
            f_path, h_path = _split_unified_csv(unified_path, tmp_dir)
        else:
            f_path = _write_table_csv(fleet, tmp_dir / "fleet.csv")
            h_path = _write_table_csv(hours, tmp_dir / "hours.csv")

        args: list[str] = [
            "--fleet",
            str(f_path),
            "--hours",
            str(h_path),
            "--basis",
            basis,
        ]
        _append_opt(args, "--elasticity", elasticity)
        _append_opt(args, "--threads", threads)

        res = _run_cli_json("pivotal", args, binary=binary)
        res["rsi_quantiles_array"] = _rsi_quantiles_array(res["summary"])
        return res


def cournot(
    fleet: TableInput,
    *,
    demand_intercept: float = 150.0,
    demand_slope: float = 0.01,
    model: str = "single",
    method: str = "ibr",
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Solve Cournot-Nash oligopoly equilibrium (single-node / POOLCO / bilateral / DC-OPF)."""
    if model not in ("single", "poolco", "bilateral", "dcopf", "competitive"):
        raise ValueError(f"Unsupported Cournot `model`: {model!r}.")
    if method not in ("ibr", "lemke", "pgs"):
        raise ValueError(f"Unsupported Cournot `method`: {method!r}.")

    with tempfile.TemporaryDirectory(prefix="powermkt_crn_") as tmp_str:
        tmp_dir = Path(tmp_str)
        f_path = _write_table_csv(fleet, tmp_dir / "fleet.csv")
        # Support unified CSVs seamlessly by keeping only unit rows
        with f_path.open("r", encoding="utf-8", newline="") as fh:
            first_line = fh.readline().lower()
        if "record_type" in first_line or "row_type" in first_line:
            f_path, _ = _split_unified_csv(f_path, tmp_dir)

        args: list[str] = [
            "--fleet",
            str(f_path),
            "--demand-intercept",
            repr(float(demand_intercept)),
            "--demand-slope",
            repr(float(demand_slope)),
            "--model",
            model,
            "--method",
            method,
        ]
        return _run_cli_json("cournot", args, binary=binary)


def sfe(
    cost_slopes: Sequence[float] | NDArray[np.floating[Any]] = (0.02, 0.04),
    *,
    demand_slope: float = 10.0,
    cost_intercept: float = 20.0,
    price_min: float | None = None,
    price_max: float | None = None,
    grid: int = 21,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Solve Klemperer-Meyer (1989) / Green-Newbery (1992) asymmetric linear SFE.

    Returns ``linear_slopes`` as a 1D ``np.ndarray`` (``dtype=np.float64``).
    """
    slopes_arr = np.asarray(cost_slopes, dtype=np.float64)
    if slopes_arr.ndim != 1 or slopes_arr.size < 2:
        raise ValueError("`cost_slopes` must be a 1D sequence of at least 2 positive slopes.")
    slopes_csv = ",".join(repr(float(x)) for x in slopes_arr)

    args: list[str] = [
        "--cost-slopes",
        slopes_csv,
        "--demand-slope",
        repr(float(demand_slope)),
        "--cost-intercept",
        repr(float(cost_intercept)),
        "--grid",
        str(int(grid)),
    ]
    _append_opt(args, "--price-min", repr(float(price_min)) if price_min is not None else None)
    _append_opt(args, "--price-max", repr(float(price_max)) if price_max is not None else None)
    return _run_cli_json("sfe", args, binary=binary)


def parity(
    data: TableInput | None = None,
    *,
    fleet: TableInput | None = None,
    hours: TableInput | None = None,
    price_cap: float = 1_000.0,
    elasticity: float = -0.2,
    demand_intercept: float | None = None,
    demand_slope: float | None = None,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run exact deterministic parity bundle returning NumPy arrays for hourly & firm series.

    Returns NumPy ``float64`` arrays in ``hourly_competitive_prices_full``,
    ``hourly_market_rsi_full``, ``firm_pivotal_hours_full``,
    ``cournot_firm_quantities_mw``, ``cournot_firm_profits``, and
    ``sfe_parity["linear_slopes"]``.
    """
    with tempfile.TemporaryDirectory(prefix="powermkt_par_") as tmp_str:
        tmp_dir = Path(tmp_str)
        args: list[str] = []
        if data is not None:
            in_path = _write_table_csv(data, tmp_dir / "input.csv")
            args.extend(["--input", str(in_path)])
            if hours is not None:
                h_path = _write_table_csv(hours, tmp_dir / "hours.csv")
                args.extend(["--hours", str(h_path)])
        elif fleet is not None:
            f_path = _write_table_csv(fleet, tmp_dir / "fleet.csv")
            args.extend(["--fleet", str(f_path)])
            if hours is not None:
                h_path = _write_table_csv(hours, tmp_dir / "hours.csv")
                args.extend(["--hours", str(h_path)])
        else:
            raise ValueError("Provide `data` or `fleet` (with optional `hours`).")

        _append_opt(args, "--price-cap", price_cap)
        _append_opt(args, "--elasticity", elasticity)
        _append_opt(args, "--demand-intercept", demand_intercept)
        _append_opt(args, "--demand-slope", demand_slope)
        _append_opt(args, "--threads", threads)
        return _run_cli_json("parity", args, binary=binary)


def bench(
    data: TableInput | None = None,
    *,
    fleet: TableInput | None = None,
    hours: TableInput | None = None,
    runs: int = 3,
    draws: int = 100,
    seed: int = 20_021_201,
    bootstrap: int = 200,
    block_hours: int = 24,
    price_cap: float = 1_000.0,
    elasticity: float | None = None,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run cold + warm multi-run timing benchmark with ``warm_runs_ms`` as a NumPy array."""
    with tempfile.TemporaryDirectory(prefix="powermkt_bench_") as tmp_str:
        tmp_dir = Path(tmp_str)
        args: list[str] = []
        if data is not None:
            in_path = _write_table_csv(data, tmp_dir / "input.csv")
            args.extend(["--input", str(in_path)])
            if hours is not None:
                h_path = _write_table_csv(hours, tmp_dir / "hours.csv")
                args.extend(["--hours", str(h_path)])
        elif fleet is not None:
            f_path = _write_table_csv(fleet, tmp_dir / "fleet.csv")
            args.extend(["--fleet", str(f_path)])
            if hours is not None:
                h_path = _write_table_csv(hours, tmp_dir / "hours.csv")
                args.extend(["--hours", str(h_path)])
        else:
            raise ValueError("Provide `data` or `fleet`.")

        _append_opt(args, "--runs", runs)
        _append_opt(args, "--draws", draws)
        _append_opt(args, "--seed", seed)
        _append_opt(args, "--bootstrap", bootstrap)
        _append_opt(args, "--block-hours", block_hours)
        _append_opt(args, "--price-cap", price_cap)
        _append_opt(args, "--elasticity", elasticity)
        _append_opt(args, "--threads", threads)
        return _run_cli_json("bench", args, binary=binary)


class PowermktClient:
    """Reusable handle binding a specific ``powermkt`` binary path and default thread count."""

    def __init__(
        self,
        binary: str | os.PathLike[str] | None = None,
        *,
        threads: int = 0,
    ) -> None:
        self.binary = find_binary(binary)
        self.threads = int(threads)

    def info(self) -> dict[str, Any]:
        return info(binary=self.binary)

    def estimate(self, data: TableInput | None = None, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("threads", self.threads)
        return estimate(data, binary=self.binary, **kwargs)

    def bbw(
        self,
        fleet: TableInput,
        hours: TableInput | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        kwargs.setdefault("threads", self.threads)
        return bbw(fleet, hours, binary=self.binary, **kwargs)

    def pivotal(
        self,
        fleet: TableInput,
        hours: TableInput | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        kwargs.setdefault("threads", self.threads)
        return pivotal(fleet, hours, binary=self.binary, **kwargs)

    def cournot(self, fleet: TableInput, **kwargs: Any) -> dict[str, Any]:
        return cournot(fleet, binary=self.binary, **kwargs)

    def sfe(
        self,
        cost_slopes: Sequence[float] | NDArray[np.floating[Any]] = (0.02, 0.04),
        **kwargs: Any,
    ) -> dict[str, Any]:
        return sfe(cost_slopes, binary=self.binary, **kwargs)

    def parity(self, data: TableInput | None = None, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("threads", self.threads)
        return parity(data, binary=self.binary, **kwargs)

    def bench(self, data: TableInput | None = None, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("threads", self.threads)
        return bench(data, binary=self.binary, **kwargs)


def _run_example() -> None:
    import doctest

    # Allow doctest imports whether invoked from repo root or wrappers/python/
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    failures, attempted = doctest.testmod(verbose=False)
    if failures > 0:
        raise SystemExit(f"Doctests failed: {failures}/{attempted}")

    client = PowermktClient()
    meta = client.info()
    print(f"powermkt {meta['version']} ({client.binary})")
    print(f"Doctests passed: {attempted}/{attempted}")

    parity_csv = Path(repo_root) / "benchmarks" / "data" / "parity.csv"
    if parity_csv.is_file():
        res = client.estimate(parity_csv, draws=30, bootstrap=100, elasticity=-0.2)
        print(
            f"parity.csv estimate ({res['elapsed_ms']:.2f} ms): "
            f"BBW P_comp=${res['bbw']['weighted_competitive_price']:.2f}/MWh, "
            f"Lerner={res['bbw']['weighted_lerner_index']:.4f}, "
            f"Mean RSI={res['pivotal']['mean_market_rsi']:.4f}, "
            f"Cournot P*=${res['cournot']['hub_price']:.2f}/MWh, "
            f"SFE slopes={np.round(res['sfe']['linear_slopes'], 4)}"
        )


if __name__ == "__main__":
    _run_example()
