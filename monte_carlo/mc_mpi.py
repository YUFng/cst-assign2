#!/usr/bin/env python3
"""Distributed (MPI) Monte Carlo stock price simulation (Geometric Brownian Motion).

  1. Rank 0 lists and reads every stock CSV.
  2. Stocks are split cyclically: stock i -> rank (i % size). Rank 0 sends
     each rank the names + closing prices of its stocks.
  3. Every rank (including 0) simulates its own stocks independently.
  4. Each rank sends its results back to rank 0, which writes the CSV.

Run with:  mpiexec -n 4 python3 mc_mpi.py <data_dir> <paths> <horizon> <out>
"""

import math
import os
import sys

import numpy as np
from mpi4py import MPI


def fnv1a(s):
    """FNV-1a 64-bit hash of a stock name, used to give each stock its own seed."""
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


def simulate_closes(name, closes, num_paths, horizon, base_seed):
    r = {
        "name": name,
        "n_days": len(closes),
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
    if len(closes) < 30:  # too little history to estimate
        return r

    # Log returns -> mu, sigma
    prices = np.asarray(closes, dtype=np.float64)
    log_returns = np.log(prices[1:] / prices[:-1])
    n = len(log_returns)
    r["mu"] = float(log_returns.sum() / n)
    r["sigma"] = float(math.sqrt(
        (np.square(log_returns).sum() - n * r["mu"] * r["mu"]) / (n - 1)
    ))
    r["s0"] = float(prices[-1])

    # Monte Carlo
    rng = np.random.default_rng((base_seed ^ fnv1a(name)) & 0xFFFFFFFFFFFFFFFF)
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
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    data_dir = argv[1] if len(argv) > 1 else "../individual_stocks_5yr"
    num_paths = int(argv[2]) if len(argv) > 2 else 100000
    horizon = int(argv[3]) if len(argv) > 3 else 252
    out = argv[4] if len(argv) > 4 else "results_mpi.csv"
    base_seed = 42

    # Report which machine each rank runs on.
    host = MPI.Get_processor_name()
    all_hosts = comm.gather(host, root=0)

    comm.Barrier()
    t_start = MPI.Wtime()

    # ---- 1. Rank 0: list + read all stocks ----
    all_stocks = []  # rank 0 only
    ok_dir = 1
    if rank == 0:
        if not os.path.isdir(data_dir):
            print(f"Data directory not found: {data_dir}", file=sys.stderr)
            ok_dir = 0
        else:
            files = sorted(
                os.path.join(data_dir, e)
                for e in os.listdir(data_dir)
                if e.endswith(".csv") and os.path.isfile(os.path.join(data_dir, e))
            )
            for path in files:
                name = os.path.splitext(os.path.basename(path))[0]
                pos = name.find("_data")
                if pos != -1:
                    name = name[:pos]
                all_stocks.append((name, read_closes(path)))

            print("MPI Monte Carlo")
            print(f"  stocks   : {len(all_stocks)}")
            print(f"  paths    : {num_paths} per stock")
            print(f"  horizon  : {horizon} trading days")
            print(f"  processes: {size}")
            for r in range(size):
                print(f"    rank {r} on {all_hosts[r]}")

    # Broadcast whether the data directory was found. If not, all ranks exit.
    ok_dir = comm.bcast(ok_dir, root=0)
    if not ok_dir:
        MPI.COMM_WORLD.Abort(1)
        return 1
    t_read = MPI.Wtime()

    # ---- 2. Distribute: stock i -> rank i % size ----
    if rank == 0:
        for r in range(1, size):
            comm.send(all_stocks[r::size], dest=r)
        mine = all_stocks[0::size]
    else:
        mine = comm.recv(source=0)
    comm.Barrier()
    t_dist = MPI.Wtime()

    # ---- 3. Simulate local stocks ----
    n_mine = len(mine)
    packed = []
    for k, (name, closes) in enumerate(mine):
        packed.append(simulate_closes(name, closes, num_paths, horizon, base_seed))

        # Live progress counter (rank 0 only)
        if rank == 0:
            el = MPI.Wtime() - t_dist
            eta = el / (k + 1) * (n_mine - k - 1)
            print(f"\r  progress (rank 0): {k + 1:4d}/{n_mine}  elapsed "
                  f"{el:.1f} s  ETA {eta:.1f} s   ", end="", flush=True)
    my_compute = MPI.Wtime() - t_dist
    if rank == 0:
        print()

    comm.Barrier()  # wait for the slowest rank
    t_sim = MPI.Wtime()

    # Get each rank compute times
    compute_times = comm.gather(my_compute, root=0)

    # ---- 4. Combine results on rank 0 ----
    if rank == 0:
        results = [None] * len(all_stocks)
        # Rank 0's own results
        for k, r in enumerate(packed):
            results[k * size] = r

        # Receive results from other ranks
        for src in range(1, size):
            buf = comm.recv(source=src)
            for k, r in enumerate(buf):
                results[src + k * size] = r
    else:
        comm.send(packed, dest=0)
    t_gather = MPI.Wtime()

    # ---- 5. Rank 0 writes the CSV ----
    if rank == 0:
        ok = 0
        skipped = 0
        with open(out, "w", encoding="utf-8", newline="") as f:
            f.write("name,n_days,s0,mu,sigma,mean_final,median_final,p5_final,"
                    "p95_final,var95,prob_profit\n")
            for r in results:
                if not r["ok"]:
                    skipped += 1
                    continue
                ok += 1
                f.write(
                    f'{r["name"]},{r["n_days"]},{r["s0"]:.6f},{r["mu"]:.6f},'
                    f'{r["sigma"]:.6f},{r["mean_final"]:.6f},{r["median_final"]:.6f},'
                    f'{r["p5_final"]:.6f},{r["p95_final"]:.6f},{r["var95"]:.6f},'
                    f'{r["prob_profit"]:.6f}\n'
                )
        t_end = MPI.Wtime()
        elapsed = t_sim - t_dist

        print(f"  done   : {ok} simulated, {skipped} skipped (insufficient data)")
        print(f"  output : {out}")
        print("Timing")
        print(f"  read data  : {t_read - t_start:.3f} s  (rank 0)")
        print(f"  distribute : {t_dist - t_read:.3f} s")
        line = f"  simulation : {elapsed:.3f} s"
        if ok > 0:
            line += f"  ({elapsed / ok * 1000.0:.3f} ms/stock)"
        print(line)
        print(f"  gather     : {t_gather - t_sim:.3f} s")
        print(f"  write csv  : {t_end - t_gather:.3f} s")
        print(f"  total      : {t_end - t_start:.3f} s")
        print("Per-rank compute time")
        for r in range(size):
            print(f"  rank {r} : {compute_times[r]:.3f} s")

    comm.Barrier()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
