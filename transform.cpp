#include <vector>
#include <thread>
#include <fstream>
#include <iostream>
#include <sstream>
#include <cmath>
#include <algorithm>
#include "bench.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

static inline double f(double x) { return std::sin(x) * 0.5 + 0.25; }

static void transform_serial(std::vector<double>& a) {
    for (double& x : a) x = f(x);
}

static void transform_threads(std::vector<double>& a, int T) {
    if (T <= 1) { transform_serial(a); return; }

    const size_t n = a.size();
    const size_t chunk = n / (size_t)T;

    std::vector<std::thread> th;
    th.reserve((size_t)T);

    for (int t = 0; t < T; ++t) {
        th.emplace_back([&, t] {
            size_t begin = (size_t)t * chunk;
            size_t end = (t == T - 1) ? n : begin + chunk;
            for (size_t i = begin; i < end; ++i) a[i] = f(a[i]);
        });
    }
    for (auto& x : th) x.join();
}

static void transform_openmp(std::vector<double>& a, int T) {
#ifndef _OPENMP
    (void)T;
    transform_serial(a);
#else
    omp_set_dynamic(0);
    omp_set_num_threads(T);
    #pragma omp parallel for
    for (long long i = 0; i < (long long)a.size(); ++i) a[(size_t)i] = f(a[(size_t)i]);
#endif
}

static double checksum(const std::vector<double>& a) {
    double s = 0.0;
    for (double v : a) s += v;
    return s;
}

static void fill_ones(std::vector<double>& a) {
    std::fill(a.begin(), a.end(), 1.0);
}

int main() {
    const std::string workload = "transform";
    const long long N = 80'000'000;
    const int warmup = 3;
    const int runs = 10;
    const int max_threads = 15;

    std::vector<double> a((size_t)N);

    std::ofstream raw("results_raw.csv", std::ios::app);
    std::ofstream sum("results_summary.csv", std::ios::app);
    if (raw.tellp() == 0) raw_header(raw);
    if (sum.tellp() == 0) summary_header(sum);

    // reference
    fill_ones(a);
    transform_serial(a);
    double ref = checksum(a);

    // serial baseline
    for (int i = 0; i < warmup; ++i) { fill_ones(a); transform_serial(a); }
    std::vector<double> t_serial;
    t_serial.reserve((size_t)runs);
    for (int r = 0; r < runs; ++r) {
        fill_ones(a);
        auto t1 = Clock::now();
        transform_serial(a);
        auto t2 = Clock::now();
        t_serial.push_back(ms(t1,t2));
        std::ostringstream note; note << "chk=" << ref;
        raw_row(raw, workload, "serial", 1, N, r, t_serial.back(), note.str());
    }
    double base_mean = mean(t_serial);
    double base_p95  = p95(t_serial);
    summary_row(sum, workload, "serial", 1, N, base_mean, base_p95, 1.0, 1.0);

    for (int T = 1; T <= max_threads; ++T) {
        // threads
        for (int i = 0; i < warmup; ++i) { fill_ones(a); transform_threads(a, T); }
        std::vector<double> times;
        times.reserve((size_t)runs);
        for (int r = 0; r < runs; ++r) {
            fill_ones(a);
            auto t1 = Clock::now();
            transform_threads(a, T);
            auto t2 = Clock::now();
            times.push_back(ms(t1,t2));
            double chk = checksum(a);
            std::ostringstream note; note << "chk=" << chk << ((chk == ref) ? "" : ";mismatch");
            raw_row(raw, workload, "threads", T, N, r, times.back(), note.str());
        }
        double m = mean(times), q = p95(times);
        double sp = base_mean / m;
        summary_row(sum, workload, "threads", T, N, m, q, sp, sp / T);

        // openmp
        for (int i = 0; i < warmup; ++i) { fill_ones(a); transform_openmp(a, T); }
        times.clear();
        for (int r = 0; r < runs; ++r) {
            fill_ones(a);
            auto t1 = Clock::now();
            transform_openmp(a, T);
            auto t2 = Clock::now();
            times.push_back(ms(t1,t2));
            double chk = checksum(a);
            std::ostringstream note; note << "chk=" << chk << ((chk == ref) ? "" : ";mismatch");
            raw_row(raw, workload, "openmp", T, N, r, times.back(), note.str());
        }
        m = mean(times); q = p95(times);
        sp = base_mean / m;
        summary_row(sum, workload, "openmp", T, N, m, q, sp, sp / T);
    }

    std::cout << "OK: transform appended\n";
    return 0;
}
