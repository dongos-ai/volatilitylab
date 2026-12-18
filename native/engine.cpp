#include "engine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <memory_resource>
#include <set>
#include <utility>
#include <vector>

namespace {

constexpr std::size_t kMinutes = 60;
constexpr std::size_t kFields = 12;
constexpr double kPi = 3.14159265358979323846;
constexpr double kMissing = std::numeric_limits<double>::quiet_NaN();
constexpr std::array<double, 7> kProbabilities = {.05, .1, .25, .5, .75, .9, .95};

// Record requested bytes, including simultaneous old and new ring buffers
// during growth. Use the standard heap underneath and no shared counters.
class Meter final : public std::pmr::memory_resource {
public:
    std::size_t live = 0, peak = 0, allocations = 0;

private:
    void* do_allocate(std::size_t bytes, std::size_t alignment) override {
        auto* block = std::pmr::new_delete_resource()->allocate(bytes, alignment);
        ++allocations;
        live += bytes;
        peak = std::max(peak, live);
        return block;
    }
    void do_deallocate(void* p, std::size_t bytes, std::size_t alignment) override {
        std::pmr::new_delete_resource()->deallocate(p, bytes, alignment);
        live -= bytes;
    }
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
        return this == &other;
    }
};

// One ordered tree, seven moving lower order statistics. The ring index
// distinguishes ties. Reusing the expired node avoids churn on a full stream.
class Window {
    using Key = std::pair<double, std::size_t>;
    using Tree = std::pmr::set<Key>;
    struct Cursor {
        Tree::iterator it;
        std::size_t rank = 0;
    };

public:
    Meter memory;

    Window(std::size_t length, std::size_t minimum) : length_(length), minimum_(minimum) {}
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    void push(double value, double* out) {
        if (ring_.size() < length_) ring_.push_back(tree_.end());
        auto& slot = ring_[next_];
        if (slot != tree_.end()) {
            // Fix cursors before invalidating the victim iterator. If this
            // was the final observation, insertion will reset all cursors.
            if (tree_.size() > 1) {
                for (auto& c : cursors_) {
                    if (slot == c.it) {
                        if (c.rank) {
                            --c.it;
                            --c.rank;
                        } else {
                            ++c.it;
                        }
                    } else if (*slot < *c.it) {
                        --c.rank;
                    }
                }
            }
        }
        auto old = slot == tree_.end() ? Tree::node_type{} : tree_.extract(slot);
        slot = tree_.end();
        if (!std::isnan(value)) {
            const Key key{value, next_};
            if (old) {
                old.value() = key;
                slot = tree_.insert(std::move(old)).position;
            } else {
                slot = tree_.insert(key).first;
            }
            for (auto& c : cursors_) {
                if (tree_.size() == 1) c = {slot, 0};
                else if (key < *c.it) ++c.rank;
            }
        }
        if (++next_ == length_) next_ = 0;
        if (tree_.empty()) {
            std::fill_n(out, kProbabilities.size(), kMissing);
            return;
        }
        // Each rank moves by a bounded number of steps per update. Keep
        // tracking during warm-up and gaps even below the emission threshold.
        for (std::size_t j = 0; j < cursors_.size(); ++j) {
            const double exact = kProbabilities[j] * (tree_.size() - 1);
            const auto rank = static_cast<std::size_t>(exact);
            auto& c = cursors_[j];
            while (c.rank < rank) {
                ++c.it;
                ++c.rank;
            }
            while (c.rank > rank) {
                --c.it;
                --c.rank;
            }
            if (tree_.size() < minimum_) {
                out[j] = kMissing;
                continue;
            }
            const double low = c.it->first;
            out[j] = low;
            if (exact != rank) {
                const double high = std::next(c.it)->first;
                out[j] += (exact - rank) * (high - low);
            }
        }
    }

private:
    const std::size_t length_, minimum_;
    std::size_t next_ = 0;
    Tree tree_{&memory};
    std::pmr::vector<Tree::iterator> ring_{&memory};
    std::array<Cursor, kProbabilities.size()> cursors_{};
};

bool valid(const double* row) {
    // NaN denotes a missing observation. Reject infinities even in an
    // otherwise incomplete hour. The caller supplies the fixed minute grid.
    return !(std::isinf(row[0]) || std::isinf(row[1]) || std::isinf(row[2]) ||
             row[0] <= 0 || row[1] < 0 || row[2] < 0 || row[2] > row[1]);
}

double reversal(const double* r) {
    if (*r == 0) return 0;
    return std::clamp(-(r[1] + r[2] + r[3] + r[4] + r[5]) / *r, 0., 1.);
}

bool hour(const double* x, double* out) {
    std::array<double, kMinutes> r;
    double rv = 0, rv5 = 0, bv = 0, downside = 0, total = 0, volume = 0, buy = 0;
    for (std::size_t i = 0; i < kMinutes; ++i) {
        const auto* row = x + 3 * (i + 1);
        if (!valid(row)) return false;
        const double ret = r[i] = std::log(row[0] / row[-3]);
        rv += ret * ret;
        if (ret < 0) downside += ret * ret;
        total += ret;
        if (i) bv += std::abs(ret * r[i - 1]);
        volume += row[1];
        buy += row[2];
    }
    for (std::size_t i = 0; i < kMinutes; i += 5) {
        const double ret = std::log(x[3 * (i + 5)] / x[3 * i]);
        rv5 += ret * ret;
    }
    out[0] = rv;
    out[1] = rv5;
    out[2] = (kPi / 2) * (60. / 59) * bv;
    out[3] = rv == 0 ? 0 : downside / rv;
    out[4] = rv == 0 ? 0 : total / std::sqrt(rv);
    out[5] = volume;
    out[6] = volume == 0 ? 0 : std::abs(2 * buy - volume) / volume;
    std::fill(out + 7, out + kFields, 0.);
    const double scale = std::sqrt(rv / 60);
    for (std::size_t i = 0; i < 55; ++i) {
        const double sq = r[i] * r[i];
        if (!(sq > 4 * rv / 60)) continue;
        const double w = sq / rv;
        const auto* row = x + 3 * (i + 1);
        const double undo = reversal(&r[i]);
        out[7] += w;
        out[9] += w * undo;
        if (row[1] == 0) continue;
        const double signed_flow = (r[i] > 0 ? 1 : -1) * (2 * (row[2] / row[1]) - 1);
        if (signed_flow <= 0) continue;
        const double amplitude = std::abs(r[i]);
        const double impact = amplitude / (amplitude + scale * (row[1] / (volume / 60)));
        const double wp = w * (signed_flow * impact);
        out[8] += wp;
        out[10] += wp * reversal(&r[(i + 55 - 27) % 55]);
        out[11] += wp * undo;
    }
    if (!std::all_of(out, out + kFields, [](double v) { return std::isfinite(v); }))
        std::fill_n(out, kFields, kMissing);
    return true;
}

}  // namespace

extern "C" int vl_version() { return 1; }

extern "C" int vl_hours(const double* inputs, std::size_t rows, double* out, std::size_t capacity) {
    if (!inputs || !out || rows <= kMinutes || (rows - 1) % kMinutes ||
        rows > std::numeric_limits<std::size_t>::max() / (3 * sizeof(double))) return 1;
    const auto hours = (rows - 1) / kMinutes;
    if (hours > capacity / kFields || !valid(inputs)) return 1;
    for (std::size_t i = 0; i < hours; ++i) {
        if (!hour(inputs + i * 3 * kMinutes, out + i * kFields)) return 1;
    }
    return 0;
}

extern "C" void* vl_create(std::size_t window, std::size_t minimum) {
    if (minimum == 0 || minimum > window) return nullptr;
    try {
        return new Window(window, minimum);
    } catch (...) {
        return nullptr;
    }
}

extern "C" void vl_destroy(void* stream) { delete static_cast<Window*>(stream); }

extern "C" int vl_update(void* stream, const double* values, std::size_t n, double* out,
                         std::size_t capacity) {
    if (!stream || !values || !out || n > capacity / kProbabilities.size() ||
        n > std::numeric_limits<std::size_t>::max() / (kProbabilities.size() * sizeof(double)))
        return 1;
    // Check the entire chunk before mutating a stream on malformed input.
    for (std::size_t i = 0; i < n; ++i)
        if (std::isinf(values[i])) return 1;
    try {
        auto& state = *static_cast<Window*>(stream);
        for (std::size_t i = 0; i < n; ++i) state.push(values[i], out + i * kProbabilities.size());
    } catch (...) {
        return 2;
    }
    return 0;
}

extern "C" int vl_stats(const void* stream, std::size_t* live, std::size_t* peak, std::size_t* allocations) {
    if (!stream || !live || !peak || !allocations) return 1;
    const auto& m = static_cast<const Window*>(stream)->memory;
    *live = m.live;
    *peak = m.peak;
    *allocations = m.allocations;
    return 0;
}
