# CST Assignment 2: Monte Carlo Stock Simulation
This repository contains a Monte Carlo stock-price simulation implemented in
Python and C++, with serial and MPI-parallel variants. It reads five years of
historical daily market data, estimates each stock's geometric Brownian motion
parameters, and writes a summary of the simulated final-price distribution.

## Repository layout
```text
.
├── Dockerfile
├── all_stocks_5yr.csv       # Combined historical dataset
├── individual_stocks_5yr/   # 505 ticker-specific CSV files
└── monte_carlo/
    ├── mc_serial.py         # Python serial implementation
    ├── mc_mpi.py            # Python + mpi4py implementation
    ├── mc_serial.cpp        # C++ serial implementation
    ├── mc_mpi.cpp           # C++ MPI implementation
    ├── mc_serial / mc_mpi   # Prebuilt C++ executables
    ├── machinefile          # Example MPI hosts and process slots
    ├── requirements.txt     # Python dependencies
    ├── results_serial.csv   # Example serial results
    └── results_mpi.csv      # Example MPI results
```
## Dataset
The combined file is `all_stocks_5yr.csv` (approximately 29 MB). The other
505 CSV files provide the same data split by ticker under
`individual_stocks_5yr/`.
Each row has the following columns:
```text
date,open,high,low,close,volume,Name
```
The simulators use the fourth 0-based column (the `close` column), skip rows
with missing or invalid closing prices, and require at least 30 valid closing
prices before simulating a stock.
## Simulation method
For each ticker, the program:
1. Reads closing prices in chronological order.
2. Calculates daily log returns.
3. Estimates the mean daily log return (`mu`) and its sample standard deviation
   (`sigma`).
4. Generates `N` terminal prices over a horizon of `T` trading days.
5. Writes summary statistics for the terminal-price distribution.
The terminal price is calculated as:
```text
S(T) = exp(log(S0) + mu * T + sigma * sum(normal shocks))
```
The fixed seed and ticker-specific FNV-1a seed hashing keep results reproducible
across the serial and parallel implementations.
## Output format
The output CSV contains one row per successfully simulated ticker:
| Column | Description |
| --- | --- |
| `name` | Ticker symbol |
| `n_days` | Number of valid closing prices |
| `s0` | Last observed closing price |
| `mu` | Mean daily log return |
| `sigma` | Daily log-return volatility |
| `mean_final` | Mean simulated terminal price |
| `median_final` | Median simulated terminal price |
| `p5_final` | 5th percentile of terminal prices |
| `p95_final` | 95th percentile of terminal prices |
| `var95` | 95% VaR: `s0 - p5_final` |
| `prob_profit` | Fraction of paths ending above `s0` |
Stocks with fewer than 30 valid closing prices are reported as skipped.
## Python usage
Python 3.12+ and NumPy are required for the serial implementation. MPI support
requires mpi4py and an MPI runtime.
```bash
python3 -m pip install -r monte_carlo/requirements.txt
```
Run the serial simulator:
```bash
cd monte_carlo
python3 mc_serial.py ../individual_stocks_5yr 10000 252 results_serial.csv
```
Arguments are:
```text
<data-directory> <number-of-paths> <horizon-days> <output-csv>
```
Run the MPI implementation with four processes:
```bash
cd monte_carlo
mpiexec -n 4 python3 mc_mpi.py ../individual_stocks_5yr 100000 252 results_mpi.csv
```
Each stock is assigned cyclically to a rank (`stock i -> rank i % size`). Rank 0
gathers the results and writes the output CSV.
## C++ usage
A C++17 or newer compiler is required for the source builds. For the MPI
versions, MPI development headers and a compiler wrapper such as `mpicxx` are
also required.
```bash
cd monte_carlo
g++ -O2 -std=c++17 mc_serial.cpp -o mc_serial
./mc_serial ../individual_stocks_5yr 10000 252 results_serial.csv
mpicxx -O2 -std=c++17 mc_mpi.cpp -o mc_mpi
mpiexec -n 4 ./mc_mpi ../individual_stocks_5yr 100000 252 results_mpi.csv
```
The C++ command-line arguments and output format match the Python programs.
## Docker usage
The Docker image installs Python 3.12, NumPy, mpi4py, MPICH, and the required
build tools. It copies the stock-data directory into the image and defaults to
the serial Python simulator.
Build the image:
```bash
docker build -t mc-sim .
```
Run 10,000 paths for a 252-trading-day horizon:
```bash
docker run --rm mc-sim
```
To keep generated results on the host, mount the output directory:
```bash
docker run --rm \
  -v "$(pwd)/monte_carlo:/app/monte_carlo" \
  mc-sim
```
Run the MPI variant inside the container:
```bash
docker run --rm \
  -v "$(pwd)/monte_carlo:/app/monte_carlo" \
  mc-sim mpiexec -n 4 python3 mc_mpi.py \
  /app/individual_stocks_5yr 100000 252 results_mpi.csv
```
## Reproducing the example results
The included `results_serial.csv` and `results_mpi.csv` are sample summaries
generated from the bundled stock data. Re-run a variant with the arguments
shown above to regenerate it.
