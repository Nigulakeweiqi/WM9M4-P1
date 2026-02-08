#pragma once
#include <chrono>
#include <type_traits>
#include <utility>
#include <limits>
#include <algorithm>
#include <iostream>

// ===================== getTime =====================
template <typename F>
auto getTime(F&& f) {
    using R = std::invoke_result_t<F>;
    auto t0 = std::chrono::high_resolution_clock::now();
    if constexpr (std::is_void_v<R>) {
        f();
        auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    else {
        auto res = f();
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return std::make_pair(std::move(res), ms);
    }
}

// ===================== Frame statistics =====================
struct FrameStatistic {
    double total_ms = 0.0;
    double min_ms = std::numeric_limits<double>::infinity();
    double max_ms = 0.0;
    int count = 0;

    void add(double ms) {
        total_ms += ms;
        min_ms = std::min(min_ms, ms);
        max_ms = std::max(max_ms, ms);
        ++count;
    }
    void reset() {
        total_ms = 0.0;
        min_ms = std::numeric_limits<double>::infinity();
        max_ms = 0.0;
        count = 0;
    }
    double avg() const { return count ? (total_ms / count) : 0.0; }
    double fps() const { double a = avg(); return a > 0.0 ? 1000.0 / a : 0.0; }

    void print(const char* label) const {
        if (count == 0) return;
        std::cout << label
            << " frames=" << count
            << " avg=" << avg() << "ms"
            << " fps=" << fps()
            << " min=" << min_ms << "ms"
            << " max=" << max_ms << "ms\n";
    }
};

// ===================== benchmarkFrames: warmup + sample =====================
template <typename FrameFunc>
FrameStatistic measureFramesTime(int warmupFrames, int sampleFrames, FrameFunc&& doFrame) {
    for (int i = 0; i < warmupFrames; ++i) {
        (void)doFrame(); // not warmup
    }

    FrameStatistic stats;
    for (int i = 0; i < sampleFrames; ++i) {
        stats.add(doFrame()); // ms
    }
    return stats;
}