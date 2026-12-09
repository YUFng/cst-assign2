// Serial Monte Carlo stock price simulation (Geometric Brownian Motion)
//
// For each stock CSV in the input directory:
//   1. Read closing prices
//   2. Compute daily log returns to get mean (mu) and std dev (sigma)
//   3. Simulate N price paths over T trading days
//   4. Summarise the final-price distribution (mean, median, 5th/95th pct,
//      95% VaR, probability of profit)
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
#include <vector>

namespace fs = std::filesystem;

struct StockResult {
    std::string name;
    int n_days = 0;          // number of valid closing prices
    double s0 = 0;           // last observed close (simulation start)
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
// Compute the p-th percentile of a sorted vector.
static double percentile_sorted(const std::vector<double>& v, double p) {
    if (v.empty()) return 0;
    double idx = p * (v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = static_cast<size_t>(std::ceil(idx));
    double frac = idx - lo;
    return v[lo] * (1 - frac) + v[hi] * frac;
}

// Simulate a stock's future price distribution using Monte Carlo.
static StockResult simulate_stock(const fs::path& file, int num_paths,
                                  int horizon, uint64_t base_seed) {
    StockResult r;
    // Get the stock name from the file name
    r.name = file.stem().string();
    if (auto pos = r.name.find("_data"); pos != std::string::npos)
        r.name = r.name.substr(0, pos);

    // Read closing prices
    std::vector<double> closes = read_closes(file);
    r.n_days = static_cast<int>(closes.size());
    if (closes.size() < 30) return r;  

    // Calculate daily log returns to get mu and sigma
    const size_t n = closes.size() - 1;
    double sum = 0, sumsq = 0;
    for (size_t i = 1; i < closes.size(); ++i) {
        double lr = std::log(closes[i] / closes[i - 1]);
        sum += lr;
        sumsq += lr * lr;
    }
    r.mu = sum / n; 
    r.sigma = std::sqrt((sumsq - n * r.mu * r.mu) / (n - 1));
    r.s0 = closes.back();

    // Monte Carlo
    std::mt19937_64 rng(base_seed ^ fnv1a(r.name));
    std::normal_distribution<double> norm(0.0, 1.0);

    // finals[p] = the simulated price at the end of path p
    std::vector<double> finals(num_paths);

    for (int p = 0; p < num_paths; ++p) {
        // Calculate the final price after simulating the stock price over the given horizon.
        double log_s = std::log(r.s0);
        for (int t = 0; t < horizon; ++t)
            // Daily log return = average drift (mu) + random shock.
            log_s += r.mu + r.sigma * norm(rng);
        // Convert back from log(price) to price after the last day.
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

int main(int argc, char* argv[]) {
    fs::path data_dir = argc > 1 ? argv[1] : "../individual_stocks_5yr";
    int num_paths     = argc > 2 ? std::stoi(argv[2]) : 10000;
    int horizon       = argc > 3 ? std::stoi(argv[3]) : 252;
    std::string out   = argc > 4 ? argv[4] : "results_serial.csv";
    const uint64_t base_seed = 42;

    using clock = std::chrono::steady_clock;
    auto secs = [](clock::time_point a, clock::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    };
    auto t_start = clock::now();

    if (!fs::is_directory(data_dir)) {
        std::cerr << "Data directory not found: " << data_dir << "\n";
        return 1;
    }

    // Collect and sort file list 
    std::vector<fs::path> files;
    for (const auto& e : fs::directory_iterator(data_dir))
        if (e.is_regular_file() && e.path().extension() == ".csv")
            files.push_back(e.path());
    std::sort(files.begin(), files.end());

    std::cout << "Serial Monte Carlo\n"
              << "  stocks : " << files.size() << "\n"
              << "  paths  : " << num_paths << " per stock\n"
              << "  horizon: " << horizon << " trading days\n";

    auto t0 = clock::now(); // Start of simulation

    std::vector<StockResult> results;
    results.reserve(files.size());
    const size_t total = files.size();
    for (size_t i = 0; i < total; ++i) {
        results.push_back(simulate_stock(files[i], num_paths, horizon, base_seed));

        // Live progress counter
        double el = secs(t0, clock::now());
        double eta = el / (i + 1) * (total - i - 1);
        std::cout << "\r  progress: " << std::setw(4) << (i + 1) << "/" << total
                  << "  elapsed " << std::fixed << std::setprecision(1) << el
                  << " s  ETA " << eta << " s   " << std::flush;
    }
    std::cout << "\n";

    auto t1 = clock::now();  // end of simulation
    double elapsed = secs(t0, t1);

    // Write results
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
    auto t2 = clock::now();  // End of output

    std::cout << "  done   : " << ok << " simulated, " << skipped
              << " skipped (insufficient data)\n"
              << "  output : " << out << "\n"
              << std::fixed << std::setprecision(3)
              << "Timing\n"
              << "  setup      : " << secs(t_start, t0) << " s\n"
              << "  simulation : " << elapsed << " s";
    if (ok > 0)
        std::cout << "  (" << elapsed / ok * 1000.0 << " ms/stock)";
    std::cout << "\n"
              << "  write csv  : " << secs(t1, t2) << " s\n"
              << "  total      : " << secs(t_start, t2) << " s\n";
    return 0;
}
