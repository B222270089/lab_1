#pragma once
#include <chrono>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>

using Clock = std::chrono::steady_clock;

inline double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

inline double mean(const std::vector<double>& x) {
    double s = 0.0;
    for (double v : x) s += v;
    return x.empty() ? 0.0 : s / (double)x.size();
}

// P95: nearest-rank style index ceil(0.95*n)-1 after sorting
inline double p95(std::vector<double> x) {
    if (x.empty()) return 0.0;
    std::sort(x.begin(), x.end());
    const int n = (int)x.size();
    int idx = (int)std::ceil(0.95 * n) - 1;
    if (idx < 0) idx = 0;
    if (idx >= n) idx = n - 1;
    return x[idx];
}

// Lab-required CSV (raw runs)
inline void raw_header(std::ofstream& out) {
    out << "workload,impl,threads,size,run_i,elapsed_ms,notes\n";
}

inline void raw_row(std::ofstream& out,
                    const std::string& workload, const std::string& impl,
                    int threads, long long size, int run_i,
                    double elapsed_ms, const std::string& notes) {
    out << workload << "," << impl << "," << threads << "," << size << ","
        << run_i << "," << elapsed_ms << "," << notes << "\n";
}

// Summary CSV (mean/p95 + speedup/efficiency)
inline void summary_header(std::ofstream& out) {
    out << "workload,impl,threads,size,mean_ms,p95_ms,speedup,efficiency\n";
}

inline void summary_row(std::ofstream& out,
                        const std::string& workload, const std::string& impl,
                        int threads, long long size,
                        double mean_ms, double p95_ms,
                        double speedup, double efficiency) {
    out << workload << "," << impl << "," << threads << "," << size << ","
        << mean_ms << "," << p95_ms << "," << speedup << "," << efficiency << "\n";
}
