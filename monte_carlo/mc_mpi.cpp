// Distributed (MPI) Monte Carlo stock price simulation (Geometric Brownian Motion)
//
//   1. Rank 0 lists and reads every stock CSV.
//   2. Stocks are split cyclically: stock i -> rank (i % size). Rank 0 sends
//      each rank the names + closing prices of its stocks (MPI_Send).
//   3. Every rank (including 0) simulates its own stocks independently.
//   4. Each rank sends its results back to rank 0, which writes the CSV.
//

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <mpi.h>
#include <vector>

namespace fs = std::filesystem;

struct StockResult {
    std::string name;
    int n_days = 0;          // number of valid closing prices
    double s0 = 0;           // last close (simulation start)
    double mu = 0;           // mean daily log return
    double sigma = 0;        // std dev of daily log return
    double mean_final = 0;
    double median_final = 0;
    double p5_final = 0;    // 5th percentile of final prices
    double p95_final = 0;   // 95th percentile of final prices
    double var95 = 0;        // 95% Value-at-Risk (loss per share)
    double prob_profit = 0;  // P(final > s0)
    bool ok = false;
};

// Set same seed. This lets serial and parallel versions produce identical output.
static uint64_t fnv1a(const std::string& s) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

// Read the 'close' column (index 4). Skips header and malformed/empty rows.
static std::vector<double> read_closes(const fs::path& file) {
    std::vector<double> closes;
    std::ifstream in(file);
    if (!in) return closes;

    std::string line;
    std::getline(in, line);  // ignore header
    while (std::getline(in, line)) {
        std::stringstream ss(line);
        std::string field;
        int col = 0;
        while (std::getline(ss, field, ',')) {
            if (col == 4) {
                if (!field.empty()) {
                    try {
                        double v = std::stod(field);
                        if (v > 0) closes.push_back(v);
                    } catch (...) { /* skip bad value */ }
                }
                break;
            }
            ++col;
        }
    }
    return closes;
}

static double percentile_sorted(const std::vector<double>& v, double p) {
    if (v.empty()) return 0;
    double idx = p * (v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = static_cast<size_t>(std::ceil(idx));
    double frac = idx - lo;
    return v[lo] * (1 - frac) + v[hi] * frac;
}

static StockResult simulate_closes(const std::string& name,
                                   const std::vector<double>& closes,
                                   int num_paths, int horizon,
                                   uint64_t base_seed) {
    StockResult r;
    r.name = name;
    r.n_days = static_cast<int>(closes.size());
    if (closes.size() < 30) return r;  // too little history to estimate

    // Log returns -> mu, sigma
    const size_t n = closes.size() - 1;
    double sum = 0, sumsq = 0;
    for (size_t i = 1; i < closes.size(); ++i) {
        double lr = std::log(closes[i] / closes[i - 1]);
        sum += lr;
        sumsq += lr * lr;
    }
    r.mu = sum / n; // average daily log return
    r.sigma = std::sqrt((sumsq - n * r.mu * r.mu) / (n - 1));
    r.s0 = closes.back();

    // Monte Carlo
    std::mt19937_64 rng(base_seed ^ fnv1a(r.name));
    std::normal_distribution<double> norm(0.0, 1.0);

    std::vector<double> finals(num_paths);
    for (int p = 0; p < num_paths; ++p) {
        double log_s = std::log(r.s0);
        for (int t = 0; t < horizon; ++t)
            log_s += r.mu + r.sigma * norm(rng);
        finals[p] = std::exp(log_s);
    }

    // Statistics
    double total = 0;
    int wins = 0;
    for (double f : finals) {
        total += f;
        if (f > r.s0) ++wins;
    }
    std::sort(finals.begin(), finals.end());
    r.mean_final = total / num_paths;
    r.median_final = percentile_sorted(finals, 0.50);
    r.p5_final = percentile_sorted(finals, 0.05);
    r.p95_final = percentile_sorted(finals, 0.95);
    r.var95 = r.s0 - r.p5_final;
    r.prob_profit = static_cast<double>(wins) / num_paths;
    r.ok = true;
    return r;
}

// ---- Message packing ------------------------------------------------------
// MPI sends flat arrays, so a batch of stocks is sent as 4 messages:
// Compile the batch into 4 messages: count, lens, names, closes
enum Tag { TAG_COUNT = 1, TAG_LENS, TAG_NAMES, TAG_CLOSES, TAG_RESULTS, TAG_RCOUNT };

struct StockInput {
    std::string name;
    std::vector<double> closes;
};

static void send_inputs(const std::vector<const StockInput*>& batch, int dest) {
    int count = static_cast<int>(batch.size());
    std::vector<int> lens;
    std::string names;
    std::vector<double> closes;
    for (const StockInput* s : batch) {
        lens.push_back(static_cast<int>(s->name.size()));
        lens.push_back(static_cast<int>(s->closes.size()));
        names += s->name;
        closes.insert(closes.end(), s->closes.begin(), s->closes.end());
    }
    MPI_Send(&count, 1, MPI_INT, dest, TAG_COUNT, MPI_COMM_WORLD);
    MPI_Send(lens.data(), static_cast<int>(lens.size()), MPI_INT, dest, TAG_LENS, MPI_COMM_WORLD);
    MPI_Send(names.data(), static_cast<int>(names.size()), MPI_CHAR, dest, TAG_NAMES, MPI_COMM_WORLD);
    MPI_Send(closes.data(), static_cast<int>(closes.size()), MPI_DOUBLE, dest, TAG_CLOSES, MPI_COMM_WORLD);
}

static std::vector<StockInput> recv_inputs() {
    int count = 0;
    MPI_Recv(&count, 1, MPI_INT, 0, TAG_COUNT, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    std::vector<int> lens(2 * count);
    MPI_Recv(lens.data(), 2 * count, MPI_INT, 0, TAG_LENS, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    size_t name_total = 0, close_total = 0;
    // Read lens[2*k] = name length, lens[2*k+1] = n_closes
    for (int k = 0; k < count; ++k) {
        name_total += lens[2 * k];
        close_total += lens[2 * k + 1];
    }
    std::string names(name_total, '\0');
    std::vector<double> closes(close_total);
    // Receive the names and closes
    MPI_Recv(&names[0], static_cast<int>(name_total), MPI_CHAR, 0, TAG_NAMES, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Recv(closes.data(), static_cast<int>(close_total), MPI_DOUBLE, 0, TAG_CLOSES, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    std::vector<StockInput> out(count);
    // Split the flat names and closes into per-stock structs
    size_t np = 0, cp = 0;
    for (int k = 0; k < count; ++k) {
        out[k].name = names.substr(np, lens[2 * k]);
        // Assign the position of the closes vector
        out[k].closes.assign(closes.begin() + cp, closes.begin() + cp + lens[2 * k + 1]);
        np += lens[2 * k];
        cp += lens[2 * k + 1];
    }
    return out;
}

constexpr int RESULT_FIELDS = 11;

// Pack/unpack StockResult into a flat array for MPI communication
static void pack_result(const StockResult& r, double* d) {
    d[0] = r.ok; 
    d[1] = r.n_days; 
    d[2] = r.s0; 
    d[3] = r.mu; 
    d[4] = r.sigma;
    d[5] = r.mean_final; 
    d[6] = r.median_final; 
    d[7] = r.p5_final;
    d[8] = r.p95_final; 
    d[9] = r.var95; 
    d[10] = r.prob_profit;
}

static void unpack_result(const double* d, StockResult& r) {
    r.ok = d[0] != 0;
    r.n_days = static_cast<int>(d[1]); 
    r.s0 = d[2];
    r.mu = d[3]; 
    r.sigma = d[4]; 
    r.mean_final = d[5]; 
    r.median_final = d[6];
    r.p5_final = d[7]; 
    r.p95_final = d[8]; 
    r.var95 = d[9]; 
    r.prob_profit = d[10];
}

// ---------------------------------------------------------------------------

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    fs::path data_dir = argc > 1 ? argv[1] : "../individual_stocks_5yr";
    int num_paths     = argc > 2 ? std::stoi(argv[2]) : 100000;
    int horizon       = argc > 3 ? std::stoi(argv[3]) : 252;
    std::string out   = argc > 4 ? argv[4] : "results_mpi.csv";
    const uint64_t base_seed = 42;

    // Report which machine each rank runs on.
    char host[MPI_MAX_PROCESSOR_NAME];
    int host_len = 0;
    MPI_Get_processor_name(host, &host_len);
    std::vector<char> all_hosts(rank == 0 ? size * MPI_MAX_PROCESSOR_NAME : 0);
    MPI_Gather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, all_hosts.data(),
               MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    // ---- 1. Rank 0: list + read all stocks ----
    std::vector<StockInput> all;  // rank 0 only
    int ok_dir = 1;
    if (rank == 0) {
        if (!fs::is_directory(data_dir)) {
            std::cerr << "Data directory not found: " << data_dir << "\n";
            ok_dir = 0;
        } else {
            // Collect and sort file list
            std::vector<fs::path> files;
            for (const auto& e : fs::directory_iterator(data_dir))
                if (e.is_regular_file() && e.path().extension() == ".csv")
                    files.push_back(e.path());
            std::sort(files.begin(), files.end());

            // Get the name and closing prices of every stock.
            all.resize(files.size());
            for (size_t i = 0; i < files.size(); ++i) {
                std::string name = files[i].stem().string();
                if (auto pos = name.find("_data"); pos != std::string::npos)
                    name = name.substr(0, pos);
                all[i].name = name;
                all[i].closes = read_closes(files[i]);
            }

            std::cout << "MPI Monte Carlo\n"
                      << "  stocks   : " << all.size() << "\n"
                      << "  paths    : " << num_paths << " per stock\n"
                      << "  horizon  : " << horizon << " trading days\n"
                      << "  processes: " << size << "\n";
            for (int r = 0; r < size; ++r)
                std::cout << "    rank " << r << " on "
                          << &all_hosts[r * MPI_MAX_PROCESSOR_NAME] << "\n";
        }
    }
    // Broadcast whether the data directory was found. If not, all ranks exit.
    MPI_Bcast(&ok_dir, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!ok_dir) { MPI_Finalize(); return 1; }
    double t_read = MPI_Wtime();

    // ---- 2. Distribute: stock i -> rank i % size ----
    std::vector<StockInput> mine;
    if (rank == 0) {
        for (int r = 1; r < size; ++r) {
            std::vector<const StockInput*> batch;
            for (size_t i = r; i < all.size(); i += size) batch.push_back(&all[i]);
            send_inputs(batch, r);
        }
        for (size_t i = 0; i < all.size(); i += size) mine.push_back(all[i]);
    } else {
        mine = recv_inputs();
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double t_dist = MPI_Wtime();

    // ---- 3. Simulate local stocks ----
    const int n_mine = static_cast<int>(mine.size());
    std::vector<double> packed(static_cast<size_t>(n_mine) * RESULT_FIELDS);
    for (int k = 0; k < n_mine; ++k) {
        StockResult r = simulate_closes(mine[k].name, mine[k].closes,
                                        num_paths, horizon, base_seed);
        pack_result(r, &packed[static_cast<size_t>(k) * RESULT_FIELDS]);

        // Live progress counter (rank 0's own share of the work excluded the communication time)
        if (rank == 0) {
            double el = MPI_Wtime() - t_dist;
            double eta = el / (k + 1) * (n_mine - k - 1);
            std::cout << "\r  progress (rank 0): " << std::setw(4) << (k + 1)
                      << "/" << n_mine << "  elapsed " << std::fixed
                      << std::setprecision(1) << el << " s  ETA " << eta
                      << " s   " << std::flush;
        }
    }
    double my_compute = MPI_Wtime() - t_dist;
    if (rank == 0) std::cout << "\n";

    MPI_Barrier(MPI_COMM_WORLD);  // wait for the slowest rank
    double t_sim = MPI_Wtime();

    // Get each rank compute times
    std::vector<double> compute_times(rank == 0 ? size : 0);
    MPI_Gather(&my_compute, 1, MPI_DOUBLE, compute_times.data(), 1, MPI_DOUBLE,
               0, MPI_COMM_WORLD);

    // ---- 4. Combine results on rank 0 ----
    std::vector<StockResult> results;
    if (rank == 0) {
        results.resize(all.size());
        for (size_t i = 0; i < all.size(); ++i) 
            results[i].name = all[i].name;
        // Unpack rank 0's own results
        for (int k = 0; k < n_mine; ++k)
            unpack_result(&packed[static_cast<size_t>(k) * RESULT_FIELDS],
                          results[static_cast<size_t>(k) * size]);
        
        // Receive and unpack results from other ranks
        for (int r = 1; r < size; ++r) {
            int cnt = 0;
            MPI_Recv(&cnt, 1, MPI_INT, r, TAG_RCOUNT, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            std::vector<double> buf(static_cast<size_t>(cnt) * RESULT_FIELDS);
            MPI_Recv(buf.data(), cnt * RESULT_FIELDS, MPI_DOUBLE, r, TAG_RESULTS,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            for (int k = 0; k < cnt; ++k)
                unpack_result(&buf[static_cast<size_t>(k) * RESULT_FIELDS],
                              results[r + static_cast<size_t>(k) * size]);
        }
    } else {
        // Send results to rank 0
        MPI_Send(&n_mine, 1, MPI_INT, 0, TAG_RCOUNT, MPI_COMM_WORLD);
        MPI_Send(packed.data(), n_mine * RESULT_FIELDS, MPI_DOUBLE, 0, TAG_RESULTS,
                 MPI_COMM_WORLD);
    }
    double t_gather = MPI_Wtime();

    // ---- 5. Rank 0 writes the CSV ----
    if (rank == 0) {
        std::ofstream os(out);
        os << "name,n_days,s0,mu,sigma,mean_final,median_final,p5_final,"
              "p95_final,var95,prob_profit\n";
        os << std::fixed << std::setprecision(6);
        int ok = 0, skipped = 0;
        for (const auto& r : results) {
            if (!r.ok) { ++skipped; continue; }
            ++ok;
            os << r.name << ',' << r.n_days << ',' << r.s0 << ',' << r.mu << ','
               << r.sigma << ',' << r.mean_final << ',' << r.median_final << ','
               << r.p5_final << ',' << r.p95_final << ',' << r.var95 << ','
               << r.prob_profit << '\n';
        }
        os.close();
        double t_end = MPI_Wtime();
        double elapsed = t_sim - t_dist;

        std::cout << "  done   : " << ok << " simulated, " << skipped
                  << " skipped (insufficient data)\n"
                  << "  output : " << out << "\n"
                  << std::fixed << std::setprecision(3)
                  << "Timing\n"
                  << "  read data  : " << t_read - t_start << " s  (rank 0)\n"
                  << "  distribute : " << t_dist - t_read << " s\n"
                  << "  simulation : " << elapsed << " s";
        if (ok > 0)
            std::cout << "  (" << elapsed / ok * 1000.0 << " ms/stock)";
        std::cout << "\n"
                  << "  gather     : " << t_gather - t_sim << " s\n"
                  << "  write csv  : " << t_end - t_gather << " s\n"
                  << "  total      : " << t_end - t_start << " s\n"
                  << "Per-rank compute time\n";
        for (int r = 0; r < size; ++r)
            std::cout << "  rank " << r << " : " << compute_times[r] << " s\n";
    }

    MPI_Finalize();
    return 0;
}
