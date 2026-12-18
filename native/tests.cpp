#include "engine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("native reference comparison failed");
}

void rolling(std::size_t window, std::size_t minimum) {
    std::mt19937 rng(static_cast<unsigned>(window));
    std::vector<double> x(2255);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = ((i >= 900 && i < 1011) || rng() % 11 == 0) ? NAN :
               (i % 2 == 0 ? 0.25 : static_cast<double>(rng() % 45));
    }
    auto* state = vl_create(window, minimum);
    require(state != nullptr);
    std::vector<double> y(x.size() * 7);
    require(vl_update(state, x.data(), x.size(), y.data(), y.size() - 1) != 0);
    std::size_t pos = 0;
    while (pos < x.size()) {
        const auto n = std::min<std::size_t>(1 + rng() % 191, x.size() - pos);
        require(vl_update(state, x.data() + pos, n, y.data() + pos * 7, n * 7) == 0);
        pos += n;
    }
    vl_destroy(state);
    constexpr double ps[]{.05, .1, .25, .5, .75, .9, .95};
    // Sort each window from scratch. No shared code with the moving cursors.
    for (std::size_t i = 0; i < x.size(); ++i) {
        std::vector<double> seen;
        for (auto j = (i >= window ? i + 1 - window : 0); j <= i; ++j) {
            if (std::isfinite(x[j])) seen.push_back(x[j]);
        }
        std::sort(seen.begin(), seen.end());
        for (std::size_t k = 0; k < 7; ++k) {
            const auto actual = y[i * 7 + k];
            if (seen.size() < minimum) {
                require(std::isnan(actual));
            } else {
                const double at = ps[k] * (seen.size() - 1);
                const auto lo = static_cast<std::size_t>(at);
                const auto hi = std::min(lo + 1, seen.size() - 1);
                const double expected = seen[lo] + (at - lo) * (seen[hi] - seen[lo]);
                require(std::abs(expected - actual) < 1e-12);
            }
        }
    }
}

void rejected_chunk_does_not_age_window() {
    auto* w = vl_create(3, 1);
    require(w != nullptr);
    constexpr double good[] = {1., 3., 4.};
    constexpr double bad[] = {2., 3., INFINITY};
    std::array<double, 21> out{};
    require(vl_update(w, good, 1, out.data(), 7) == 0);
    require(vl_update(w, bad, 3, out.data(), out.size()) == 1);
    require(vl_update(w, good + 1, 1, out.data(), 7) == 0);
    require(out[3] == 2.);
    std::size_t live = 0, peak = 0, calls = 0;
    require(vl_stats(w, &live, &peak, &calls) == 0);
    require(live > 0 && peak >= live && calls > 0);
    require(vl_stats(w, nullptr, &peak, &calls) != 0);
    vl_destroy(w);
}

void hourly() {
    std::array<double, 181 * 3> x{};
    std::array<double, 36> out{};
    for (std::size_t i = 0; i < 181; ++i) {
        x[i * 3] = i == 13 ? std::exp(.02) : 1;
        x[3 * i + 1] = x[3 * i + 2] = 10;
    }
    x[90 * 3] = NAN;
    require(vl_hours(x.data(), 181, out.data(), out.size() - 1) != 0);
    require(vl_hours(x.data(), 179, out.data(), out.size()) != 0);
    require(vl_hours(nullptr, 181, out.data(), out.size()) != 0);
    require(vl_hours(x.data(), 181, out.data(), out.size()) == 0);
    require(std::abs(out[0] - .0008) < 1e-14 && out[1] == 0);
    require(out[11] > 0 && out[11] < .5);
    for (auto i = 12; i < 24; ++i) require(std::isnan(out[i]));
    require(out[24] == 0 && out[35] == 0);
    x[90 * 3] = 0;
    require(vl_hours(x.data(), 181, out.data(), out.size()) != 0);
}
}  // namespace

int main() {
    require(vl_version() == 1);
    require(vl_create(0, 0) == nullptr && vl_create(3, 4) == nullptr);
    require(vl_update(nullptr, nullptr, 0, nullptr, 0) != 0);
    for (auto w : {1, 2, 3, 10, 63, 121, 1440}) rolling(w, (w + 1) / 2);
    rejected_chunk_does_not_age_window();
    hourly();
    std::cout << "Streaming quantiles, chunk boundaries, missing trades and intraday moments passed.\n";
}
