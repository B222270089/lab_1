#include <vector>
#include <thread>
#include <fstream>
#include <iostream>
#include <sstream>
#include <algorithm>
#include "bench.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

static inline float at(const std::vector<float>& M, int n, int i, int j) {
    return M[(size_t)i * (size_t)n + (size_t)j];
}
static inline void set(std::vector<float>& M, int n, int i, int j, float v) {
    M[(size_t)i * (size_t)n + (size_t)j] = v;
}

// Bt[j][i] = B[i][j] (main diagonal transpose)
static void make_Bt(const std::vector<float>& B, std::vector<float>& Bt, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            set(Bt, n, j, i, at(B, n, i, j));
}

// Use Bt[j][k] == B[k][j]
static void mulT_serial(const std::vector<float>& A, const std::vector<float>& Bt,
                        std::vector<float>& C, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            float s = 0.0f;
            for (int k = 0; k < n; ++k) s += at(A,n,i,k) * at(Bt,n,j,k);
            set(C,n,i,j,s);
        }
}

static void mulT_threads(const std::vector<float>& A, const std::vector<float>& Bt,
                         std::vector<float>& C, int n, int T) {
    auto worker = [&](int r0, int r1) {
        for (int i = r0; i < r1; ++i)
            for (int j = 0; j < n; ++j) {
                float s = 0.0f;
                for (int k = 0; k < n; ++k) s += at(A,n,i,k) * at(Bt,n,j,k);
                set(C,n,i,j,s);
            }
    };

    if (T <= 1) { worker(0, n); return; }

    int rows_per = (n + T - 1) / T;
    std::vector<std::thread> th;
    th.reserve((size_t)T);
    for (int t = 0; t < T; ++t) {
        int r0 = t * rows_per;
        int r1 = std::min(n, r0 + rows_per);
        if (r0 < r1) th.emplace_back(worker, r0, r1);
    }
    for (auto& x : th) x.join();
}

static void mulT_openmp(const std::vector<float>& A, const std::vector<float>& Bt,
                        std::vector<float>& C, int n, int T) {
#ifndef _OPENMP
    (void)T;
    mulT_serial(A,Bt,C,n);
#else
    omp_set_dynamic(0);
    omp_set_num_threads(T);
    #pragma omp parallel for
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            float s = 0.0f;
            for (int k = 0; k < n; ++k) s += at(A,n,i,k) * at(Bt,n,j,k);
            set(C,n,i,j,s);
        }
#endif
}

static float c00(const std::vector<float>& C, int n) { return at(C,n,0,0); }

int main() {
    const std::string workload = "matmulT";
    const int n = 300;
    const long long size = 1LL * n * n;
    const int warmup = 3;
    const int runs = 10;
    const int max_threads = 15;

    std::vector<float> A((size_t)size, 1.0f);
    std::vector<float> B((size_t)size, 1.0f);
    std::vector<float> Bt((size_t)size, 0.0f);
    std::vector<float> C((size_t)size, 0.0f);

    make_Bt(B, Bt, n);

    std::ofstream raw("results_raw.csv", std::ios::app);
    std::ofstream sum("results_summary.csv", std::ios::app);
    if (raw.tellp() == 0) raw_header(raw);
    if (sum.tellp() == 0) summary_header(sum);

    // Reference from serial
    mulT_serial(A,Bt,C,n);
    float ref = c00(C,n);

    // Serial baseline
    for (int i = 0; i < warmup; ++i) mulT_serial(A,Bt,C,n);
    std::vector<double> t_serial;
    t_serial.reserve((size_t)runs);
    for (int r = 0; r < runs; ++r) {
        auto t1 = Clock::now();
        mulT_serial(A,Bt,C,n);
        auto t2 = Clock::now();
        t_serial.push_back(ms(t1,t2));
        std::ostringstream note; note << "c00=" << ref;
        raw_row(raw, workload, "serial", 1, size, r, t_serial.back(), note.str());
    }
    double base_mean = mean(t_serial);
    double base_p95  = p95(t_serial);
    summary_row(sum, workload, "serial", 1, size, base_mean, base_p95, 1.0, 1.0);

    for (int T = 1; T <= max_threads; ++T) {
        // std::thread
        for (int i = 0; i < warmup; ++i) mulT_threads(A,Bt,C,n,T);
        std::vector<double> times;
        times.reserve((size_t)runs);
        for (int r = 0; r < runs; ++r) {
            auto t1 = Clock::now();
            mulT_threads(A,Bt,C,n,T);
            auto t2 = Clock::now();
            times.push_back(ms(t1,t2));
            float v = c00(C,n);
            std::ostringstream note; note << "c00=" << v << ((v == ref) ? "" : ";mismatch");
            raw_row(raw, workload, "threads", T, size, r, times.back(), note.str());
        }
        double m = mean(times), q = p95(times);
        double sp = base_mean / m;
        summary_row(sum, workload, "threads", T, size, m, q, sp, sp / T);

        // OpenMP
        for (int i = 0; i < warmup; ++i) mulT_openmp(A,Bt,C,n,T);
        times.clear();
        for (int r = 0; r < runs; ++r) {
            auto t1 = Clock::now();
            mulT_openmp(A,Bt,C,n,T);
            auto t2 = Clock::now();
            times.push_back(ms(t1,t2));
            float v = c00(C,n);
            std::ostringstream note; note << "c00=" << v << ((v == ref) ? "" : ";mismatch");
            raw_row(raw, workload, "openmp", T, size, r, times.back(), note.str());
        }
        m = mean(times); q = p95(times);
        sp = base_mean / m;
        summary_row(sum, workload, "openmp", T, size, m, q, sp, sp / T);
    }

    std::cout << "OK: matmulT appended\n";
    return 0;
}
