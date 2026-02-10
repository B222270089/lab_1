// sum.cpp (paste-replace full file)
#include <vector>
#include <thread>
#include <numeric>
#include <fstream>
#include <iostream>
#include <sstream>
#include "bench.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

static double sum_serial(const std::vector<double>& a) {
    return std::accumulate(a.begin(), a.end(), 0.0);
}

static double sum_threads(const std::vector<double>& a, int T) {
    if (T <= 1) return sum_serial(a);

    const size_t n = a.size();
    const size_t chunk = n / (size_t)T;

    std::vector<double> part((size_t)T, 0.0);
    std::vector<std::thread> th;
    th.reserve((size_t)T);

    for (int t = 0; t < T; ++t) {
        th.emplace_back([&, t] {
            size_t begin = (size_t)t * chunk;
            size_t end = (t == T - 1) ? n : begin + chunk;
            double s = 0.0;
            for (size_t i = begin; i < end; ++i) s += a[i];
            part[(size_t)t] = s;
        });
    }
    for (auto& x : th) x.join();

    return std::accumulate(part.begin(), part.end(), 0.0);
}

static double sum_openmp(const std::vector<double>& a, int T) {
#ifndef _OPENMP
    (void)T;
    return sum_serial(a);
#else
    omp_set_dynamic(0);
    omp_set_num_threads(T);
    double s = 0.0;
    #pragma omp parallel for reduction(+:s)
    for (long long i = 0; i < (long long)a.size(); ++i) s += a[(size_t)i];
    return s;
#endif
}

int main() {
    const std::string workload = "sum";
    const long long N = 80'000'000;
    const int warmup = 3;
    const int runs = 10;
    const int max_threads = 15;

    std::vector<double> a((size_t)N, 1.0);

    std::ofstream raw("results_raw.csv", std::ios::app);
    std::ofstream sum("results_summary.csv", std::ios::app);
    if (raw.tellp() == 0) raw_header(raw);
    if (sum.tellp() == 0) summary_header(sum);

    // Reference value (also prevents some aggressive optimization assumptions)
    const double ref = (double)N;

    // -------------------------
    // Serial baseline (FIXED: prevent optimizer deleting the work)
    // -------------------------
    for (int i = 0; i < warmup; ++i) {
        volatile double tmp = sum_serial(a);
        (void)tmp;
    }

    std::vector<double> t_serial;
    t_serial.reserve((size_t)runs);

    for (int r = 0; r < runs; ++r) {
        auto t1 = Clock::now();
        volatile double res = sum_serial(a);
        auto t2 = Clock::now();

        t_serial.push_back(ms(t1, t2));

        std::ostringstream note;
        note << "res=" << (double)res << ((double)res == ref ? "" : ";mismatch");
        raw_row(raw, workload, "serial", 1, N, r, t_serial.back(), note.str());
    }

    double base_mean = mean(t_serial);
    double base_p95  = p95(t_serial);
    summary_row(sum, workload, "serial", 1, N, base_mean, base_p95, 1.0, 1.0);

    // -------------------------
    // Threads 1..15 (std::thread + OpenMP)
    // -------------------------
    for (int T = 1; T <= max_threads; ++T) {
        // std::thread
        for (int i = 0; i < warmup; ++i) {
            volatile double tmp = sum_threads(a, T);
            (void)tmp;
        }

        std::vector<double> times;
        times.reserve((size_t)runs);

        for (int r = 0; r < runs; ++r) {
            auto t1 = Clock::now();
            volatile double res = sum_threads(a, T);
            auto t2 = Clock::now();

            times.push_back(ms(t1, t2));

            std::ostringstream note;
            note << "res=" << (double)res << ((double)res == ref ? "" : ";mismatch");
            raw_row(raw, workload, "threads", T, N, r, times.back(), note.str());
        }

        double m = mean(times), q = p95(times);
        double sp = base_mean / m;
        summary_row(sum, workload, "threads", T, N, m, q, sp, sp / T);

        // OpenMP
        for (int i = 0; i < warmup; ++i) {
            volatile double tmp = sum_openmp(a, T);
            (void)tmp;
        }

        times.clear();

        for (int r = 0; r < runs; ++r) {
            auto t1 = Clock::now();
            volatile double res = sum_openmp(a, T);
            auto t2 = Clock::now();

            times.push_back(ms(t1, t2));

            std::ostringstream note;
            note << "res=" << (double)res << ((double)res == ref ? "" : ";mismatch");
            raw_row(raw, workload, "openmp", T, N, r, times.back(), note.str());
        }

        m = mean(times); q = p95(times);
        sp = base_mean / m;
        summary_row(sum, workload, "openmp", T, N, m, q, sp, sp / T);
    }

    std::cout << "OK: sum appended\n";
    return 0;
}
