#!/usr/bin/env python3
"""Serial Monte Carlo stock price simulation (Geometric Brownian Motion).

For each stock CSV in the input directory:
  1. Read closing prices
  2. Compute daily log returns to get mean (mu) and std dev (sigma)
  3. Simulate N price paths over T trading days
  4. Summarise the final-price distribution (mean, median, 5th/95th pct,
     95% VaR, probability of profit)
"""

import math
import os
import sys
import time

import numpy as np


def fnv1a(s):
    """FNV-1a 64-bit hash. Set same seed so serial and parallel match."""
    h = 1469598103934665603
    for c in s.encode("utf-8"):
        h ^= c
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def read_closes(path):
    """Read the 'close' column (index 4). Skip header and bad/empty rows."""
    closes = []
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            next(f, None)  # ignore header
            for line in f:
                fields = line.rstrip("\r\n").split(",")
                if len(fields) <= 4:
                    continue
                field = fields[4]
                if not field:
                    continue
                try:
                    v = float(field)
                except ValueError:
                    continue
                if v > 0:
                    closes.append(v)
    except OSError:
        return []
    return closes


def percentile_sorted(sorted_vals, p):
    """Compute the p-th percentile of a sorted array (linear interpolation)."""
    if len(sorted_vals) == 0:
        return 0.0
    idx = p * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def simulate_stock(file_path, num_paths, horizon, base_seed):
    """Simulate a stock's future price distribution using Monte Carlo."""
    r = {
        "name": os.path.splitext(os.path.basename(file_path))[0],
        "n_days": 0,
        "s0": 0.0,
        "mu": 0.0,
        "sigma": 0.0,
        "mean_final": 0.0,
        "median_final": 0.0,
        "p5_final": 0.0,
        "p95_final": 0.0,
        "var95": 0.0,
        "prob_profit": 0.0,
        "ok": False,
    }
    pos = r["name"].find("_data")
    if pos != -1:
        r["name"] = r["name"][:pos]

    closes = read_closes(file_path)
    r["n_days"] = len(closes)
    if len(closes) < 30:
        return r

    # Calculate daily log returns to get mu and sigma
    prices = np.asarray(closes, dtype=np.float64)
    log_returns = np.log(prices[1:] / prices[:-1])
    n = len(log_returns)
    r["mu"] = float(log_returns.sum() / n)
    r["sigma"] = float(math.sqrt(
        (np.square(log_returns).sum() - n * r["mu"] * r["mu"]) / (n - 1)
    ))
    r["s0"] = float(prices[-1])

    # Monte Carlo. Same seed per stock as the C++ version.
    rng = np.random.default_rng((base_seed ^ fnv1a(r["name"])) & 0xFFFFFFFFFFFFFFFF)
    shocks = rng.standard_normal((num_paths, horizon))
    log_s = math.log(r["s0"]) + r["mu"] * horizon + r["sigma"] * shocks.sum(axis=1)
    finals = np.exp(log_s)

    # Statistics
    wins = int(np.count_nonzero(finals > r["s0"]))
    finals.sort()
    r["mean_final"] = float(finals.mean())
    r["median_final"] = percentile_sorted(finals, 0.50)
    r["p5_final"] = percentile_sorted(finals, 0.05)
    r["p95_final"] = percentile_sorted(finals, 0.95)
    r["var95"] = r["s0"] - r["p5_final"]
    r["prob_profit"] = wins / num_paths
    r["ok"] = True
    return r


def main(argv):
    data_dir = argv[1] if len(argv) > 1 else "../individual_stocks_5yr"
    num_paths = int(argv[2]) if len(argv) > 2 else 10000
    horizon = int(argv[3]) if len(argv) > 3 else 252
    out = argv[4] if len(argv) > 4 else "results_serial.csv"
    base_seed = 42

    t_start = time.perf_counter()

    if not os.path.isdir(data_dir):
        print(f"Data directory not found: {data_dir}", file=sys.stderr)
        return 1

    # Collect and sort file list
    files = sorted(
        os.path.join(data_dir, e)
        for e in os.listdir(data_dir)
        if e.endswith(".csv") and os.path.isfile(os.path.join(data_dir, e))
    )

    print("Serial Monte Carlo")
    print(f"  stocks : {len(files)}")
    print(f"  paths  : {num_paths} per stock")
    print(f"  horizon: {horizon} trading days")

    t0 = time.perf_counter()  # Start of simulation

    results = []
    total = len(files)
    for i, path in enumerate(files):
        results.append(simulate_stock(path, num_paths, horizon, base_seed))

        # Live progress counter
        el = time.perf_counter() - t0
        eta = el / (i + 1) * (total - i - 1)
        print(f"\r  progress: {i + 1:4d}/{total}  elapsed {el:.1f} s  "
              f"ETA {eta} s   ", end="", flush=True)
    print()

    t1 = time.perf_counter()  # end of simulation
    elapsed = t1 - t0

    # Write results
    ok = 0
    skipped = 0
    with open(out, "w", encoding="utf-8", newline="") as os_:
        os_.write("name,n_days,s0,mu,sigma,mean_final,median_final,p5_final,"
                  "p95_final,var95,prob_profit\n")
        for r in results:
            if not r["ok"]:
                skipped += 1
                continue
            ok += 1
            os_.write(
                f'{r["name"]},{r["n_days"]},{r["s0"]:.6f},{r["mu"]:.6f},'
                f'{r["sigma"]:.6f},{r["mean_final"]:.6f},{r["median_final"]:.6f},'
                f'{r["p5_final"]:.6f},{r["p95_final"]:.6f},{r["var95"]:.6f},'
                f'{r["prob_profit"]:.6f}\n'
            )

    t2 = time.perf_counter()  # End of output

    print(f"  done   : {ok} simulated, {skipped} skipped (insufficient data)")
    print(f"  output : {out}")
    print("Timing")
    print(f"  setup      : {t0 - t_start:.3f} s")
    line = f"  simulation : {elapsed:.3f} s"
    if ok > 0:
        line += f"  ({elapsed / ok * 1000.0:.3f} ms/stock)"
    print(line)
    print(f"  write csv  : {t2 - t1:.3f} s")
    print(f"  total      : {t2 - t_start:.3f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
