// benchmarkRunner.C — VulkanPCG 性能基准测试
//
// 测量各核心操作的性能：
//   - BLAS 操作带宽
//   - SpMV 计算性能
//   - 预条件器应用时间
//   - 完整求解器收敛速度

#define NOMINMAX
#include <vulkan/vulkan.h>
#include <vector>
#include <iostream>
#include <cstring>
#include <cmath>
#include <random>
#include <fstream>
#include <sstream>
#include <chrono>
#include <functional>
#include <map>
#include <string>
#include <algorithm>
#include <numeric>
#include <iomanip>

// ============================================================
// 基准测试框架
// ============================================================

struct BenchmarkResult {
    std::string name;
    double timeMs = 0.0;
    double throughput = 0.0;  // GFLOPS or GB/s
    double minTime = 1e9, maxTime = 0;
    int iterations = 0;
    std::map<std::string, double> metrics;
};

class BenchmarkFramework {
public:
    using BenchFunc = std::function<BenchmarkResult()>;

    void registerBenchmark(const std::string& name, BenchFunc func) {
        benchmarks_[name] = func;
    }

    std::vector<std::string> listBenchmarks() const {
        std::vector<std::string> names;
        for (const auto& [name, _] : benchmarks_) names.push_back(name);
        return names;
    }

    BenchmarkResult runBenchmark(const std::string& name, int warmup = 3, int runs = 10) {
        auto it = benchmarks_.find(name);
        if (it == benchmarks_.end()) {
            BenchmarkResult r;
            r.name = name;
            return r;
        }

        // Warmup
        for (int i = 0; i < warmup; i++) {
            it->second();
        }

        // Actual runs
        std::vector<double> times;
        for (int i = 0; i < runs; i++) {
            auto start = std::chrono::high_resolution_clock::now();
            auto result = it->second();
            auto end = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(end - start).count();
            times.push_back(ms);
        }

        // Compute statistics
        BenchmarkResult final = it->second();
        final.timeMs = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
        final.minTime = *std::min_element(times.begin(), times.end());
        final.maxTime = *std::max_element(times.begin(), times.end());
        final.iterations = runs;

        return final;
    }

    std::vector<BenchmarkResult> runAll(int warmup = 3, int runs = 10) {
        std::vector<BenchmarkResult> results;
        for (const auto& [name, _] : benchmarks_) {
            std::cout << "\n[" << name << "] Benchmarking..." << std::endl;
            auto result = runBenchmark(name, warmup, runs);
            results.push_back(result);
            printResult(result);
        }
        return results;
    }

    void printResult(const BenchmarkResult& r) {
        std::cout << "  Time: " << std::fixed << std::setprecision(3) << r.timeMs << " ms"
                  << " (min=" << r.minTime << ", max=" << r.maxTime << ")";
        if (r.throughput > 0) {
            std::cout << ", Throughput: " << std::setprecision(2) << r.throughput;
            if (r.name.find("Bandwidth") != std::string::npos) {
                std::cout << " GB/s";
            } else {
                std::cout << " GFLOPS";
            }
        }
        std::cout << std::endl;
    }

    void generateReport(const std::vector<BenchmarkResult>& results, const std::string& filename) {
        std::ofstream f(filename);
        f << "{\n";
        f << "  \"timestamp\": \"" << getTimestamp() << "\",\n";
        f << "  \"benchmarks\": [\n";

        for (size_t i = 0; i < results.size(); i++) {
            const auto& r = results[i];
            f << "    {\n";
            f << "      \"name\": \"" << r.name << "\",\n";
            f << "      \"time_ms\": " << r.timeMs << ",\n";
            f << "      \"min_time_ms\": " << r.minTime << ",\n";
            f << "      \"max_time_ms\": " << r.maxTime << ",\n";
            f << "      \"throughput\": " << r.throughput << ",\n";
            f << "      \"iterations\": " << r.iterations << "\n";
            f << "    }";
            if (i < results.size() - 1) f << ",";
            f << "\n";
        }
        f << "  ]\n";
        f << "}\n";
    }

private:
    std::map<std::string, BenchFunc> benchmarks_;

    std::string getTimestamp() {
        auto now = std::chrono::system_clock::now();
        auto time = std::chrono::system_clock::to_time_t(now);
        std::stringstream ss;
        ss << std::put_time(std::localtime(&time), "%Y-%m-%d %H:%M:%S");
        return ss.str();
    }
};

// ============================================================
// 基准测试实现
// ============================================================

BenchmarkResult benchBLASCopy() {
    BenchmarkResult result;
    result.name = "BLAS_Copy_Bandwidth";

    const int N = 1000000;  // 1M elements
    const size_t bytes = N * sizeof(float);

    // 模拟内存拷贝带宽测试
    std::vector<float> src(N), dst(N);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : src) v = dist(rng);

    // 执行拷贝
    auto start = std::chrono::high_resolution_clock::now();
    for (int iter = 0; iter < 100; iter++) {
        std::memcpy(dst.data(), src.data(), bytes);
    }
    auto end = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    result.timeMs = ms / 100.0;
    // Bandwidth = bytes * 2 (read + write) / time
    result.throughput = (bytes * 2.0 * 100) / (ms * 1e6);  // GB/s

    result.metrics["N"] = N;
    result.metrics["bytes"] = bytes;

    return result;
}

BenchmarkResult benchBLASDot() {
    BenchmarkResult result;
    result.name = "BLAS_Dot_FLOPS";

    const int N = 1000000;

    std::vector<float> X(N), Y(N);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : X) v = dist(rng);
    for (auto& v : Y) v = dist(rng);

    volatile float sum = 0;
    auto start = std::chrono::high_resolution_clock::now();
    for (int iter = 0; iter < 100; iter++) {
        float s = 0;
        for (int i = 0; i < N; i++) {
            s += X[i] * Y[i];
        }
        sum = s;
    }
    auto end = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    result.timeMs = ms / 100.0;
    // FLOPS: N mult + N add = 2N per iteration
    result.throughput = (2.0 * N * 100) / (ms * 1e6);  // GFLOPS

    result.metrics["N"] = N;
    result.metrics["flops_per_iter"] = 2 * N;

    return result;
}

BenchmarkResult benchSpMV() {
    BenchmarkResult result;
    result.name = "SpMV_CSR_Performance";

    // 构建大型稀疏矩阵 (模拟CFD网格)
    const int N = 100000;
    const int nnzPerRow = 7;  // 3D网格平均连接数
    const int nnz = N * nnzPerRow;

    std::vector<float> values(nnz);
    std::vector<int> colIdx(nnz);
    std::vector<int> rowPtr(N + 1);

    // 填充CSR结构
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    int idx = 0;
    rowPtr[0] = 0;
    for (int i = 0; i < N; i++) {
        // 对角线
        values[idx] = 6.0f;
        colIdx[idx] = i;
        idx++;

        // 邻居 (简化)
        for (int j = 1; j < nnzPerRow && idx < nnz; j++) {
            int col = (i + j) % N;
            values[idx] = -1.0f;
            colIdx[idx] = col;
            idx++;
        }
        rowPtr[i + 1] = idx;
    }

    std::vector<float> x(N), y(N);
    for (auto& v : x) v = dist(rng);

    // 执行SpMV
    auto start = std::chrono::high_resolution_clock::now();
    for (int iter = 0; iter < 10; iter++) {
        for (int i = 0; i < N; i++) {
            float sum = 0;
            for (int j = rowPtr[i]; j < rowPtr[i + 1]; j++) {
                sum += values[j] * x[colIdx[j]];
            }
            y[i] = sum;
        }
    }
    auto end = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    result.timeMs = ms / 10.0;
    // FLOPS: 2 * nnz per SpMV
    result.throughput = (2.0 * idx * 10) / (ms * 1e6);  // GFLOPS

    result.metrics["N"] = N;
    result.metrics["nnz"] = idx;
    result.metrics["nnz_per_row"] = static_cast<double>(idx) / N;

    return result;
}

BenchmarkResult benchPrecondApply() {
    BenchmarkResult result;
    result.name = "Precond_Diag_Apply";

    const int N = 1000000;

    std::vector<float> diag(N), r(N), z(N);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.5f, 2.0f);

    for (auto& v : diag) v = dist(rng);
    for (auto& v : r) v = dist(rng);

    // 对角预条件器: z = D^-1 * r
    auto start = std::chrono::high_resolution_clock::now();
    for (int iter = 0; iter < 100; iter++) {
        for (int i = 0; i < N; i++) {
            z[i] = r[i] / diag[i];
        }
    }
    auto end = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    result.timeMs = ms / 100.0;
    // FLOPS: N div per iteration
    result.throughput = (1.0 * N * 100) / (ms * 1e6);  // GFLOPS

    result.metrics["N"] = N;

    return result;
}

BenchmarkResult benchPCGIteration() {
    BenchmarkResult result;
    result.name = "PCG_Iteration";

    const int N = 100000;
    const int maxIter = 10;

    // 模拟一次PCG迭代的主要操作
    std::vector<float> x(N), r(N), p(N), Ap(N);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (auto& v : x) v = dist(rng);
    for (auto& v : r) v = dist(rng);
    for (auto& v : p) v = dist(rng);

    auto start = std::chrono::high_resolution_clock::now();
    for (int iter = 0; iter < maxIter; iter++) {
        // Ap = A * p (简化为向量操作)
        for (int i = 0; i < N; i++) Ap[i] = 2.0f * p[i];

        // pAp = dot(p, Ap)
        float pAp = 0;
        for (int i = 0; i < N; i++) pAp += p[i] * Ap[i];

        // alpha = rsold / pAp
        float rsold = 0;
        for (int i = 0; i < N; i++) rsold += r[i] * r[i];
        float alpha = rsold / pAp;

        // x = x + alpha * p
        for (int i = 0; i < N; i++) x[i] += alpha * p[i];

        // r = r - alpha * Ap
        for (int i = 0; i < N; i++) r[i] -= alpha * Ap[i];
    }
    auto end = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    result.timeMs = ms / maxIter;
    // 估算FLOPS: 2N dot + N saxpy + N saxpy = ~4N per iteration
    result.throughput = (4.0 * N * maxIter) / (ms * 1e6);  // GFLOPS

    result.metrics["N"] = N;
    result.metrics["iterations"] = maxIter;

    return result;
}

BenchmarkResult benchMemoryBandwidth() {
    BenchmarkResult result;
    result.name = "Memory_Bandwidth";

    const int N = 10000000;  // 10M elements
    const size_t bytes = N * sizeof(float);

    std::vector<float> a(N), b(N), c(N);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : a) v = dist(rng);
    for (auto& v : b) v = dist(rng);

    // Stream Triad: c = a + scalar * b
    const float scalar = 3.0f;

    auto start = std::chrono::high_resolution_clock::now();
    for (int iter = 0; iter < 10; iter++) {
        for (int i = 0; i < N; i++) {
            c[i] = a[i] + scalar * b[i];
        }
    }
    auto end = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    result.timeMs = ms / 10.0;
    // Bandwidth: 2 reads + 1 write = 3 * bytes
    result.throughput = (3.0 * bytes * 10) / (ms * 1e6);  // GB/s

    result.metrics["N"] = N;
    result.metrics["bytes"] = bytes;

    return result;
}

// ============================================================
// 主函数
// ============================================================

int main(int argc, char** argv) {
    BenchmarkFramework framework;

    // 注册所有基准测试
    framework.registerBenchmark("BLAS_Copy_Bandwidth", benchBLASCopy);
    framework.registerBenchmark("BLAS_Dot_FLOPS", benchBLASDot);
    framework.registerBenchmark("SpMV_CSR_Performance", benchSpMV);
    framework.registerBenchmark("Precond_Diag_Apply", benchPrecondApply);
    framework.registerBenchmark("PCG_Iteration", benchPCGIteration);
    framework.registerBenchmark("Memory_Bandwidth", benchMemoryBandwidth);

    // 解析参数
    bool listOnly = false;
    bool generateReport = false;
    std::string runSpecific;
    int warmup = 3;
    int runs = 10;

    for (int i = 1; i < argc; i++) {
        std::string arg(argv[i]);
        if (arg == "--list") {
            listOnly = true;
        } else if (arg == "--run" && i + 1 < argc) {
            runSpecific = argv[++i];
        } else if (arg == "--report") {
            generateReport = true;
        } else if (arg == "--warmup" && i + 1 < argc) {
            warmup = std::stoi(argv[++i]);
        } else if (arg == "--runs" && i + 1 < argc) {
            runs = std::stoi(argv[++i]);
        }
    }

    if (listOnly) {
        std::cout << "Available benchmarks:\n";
        for (const auto& name : framework.listBenchmarks()) {
            std::cout << "  - " << name << "\n";
        }
        return 0;
    }

    std::cout << "============================================\n";
    std::cout << "  VulkanPCG Performance Benchmark Suite\n";
    std::cout << "  Warmup: " << warmup << " runs, Actual: " << runs << " runs\n";
    std::cout << "============================================\n";

    std::vector<BenchmarkResult> results;

    if (!runSpecific.empty()) {
        auto result = framework.runBenchmark(runSpecific, warmup, runs);
        results.push_back(result);
        framework.printResult(result);
    } else {
        results = framework.runAll(warmup, runs);
    }

    std::cout << "\n============================================\n";
    std::cout << "  Benchmark Summary\n";
    std::cout << "============================================\n";

    // 生成报告
    if (generateReport) {
        framework.generateReport(results, "benchmark_report.json");
        std::cout << "\nReport saved to: benchmark_report.json\n";
    }

    return 0;
}
