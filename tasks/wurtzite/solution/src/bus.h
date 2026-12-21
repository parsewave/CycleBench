#pragma once
#include "timing.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

namespace vp {
using U = std::uint32_t;
using I = std::int32_t;
using LineData = std::array<U, 4>;
constexpr U aperture = 1u << 16;  // words per data path
constexpr U maxCycles = 200000, maxRetired = 8192, interval = 256;

inline U merge(U v, U data, U be) {
    for (int i = 0; i < 4; ++i) if ((be >> i) & 1) {
        U mask = 255u << (8*i);
        v = (v & ~mask) | (data & mask);
    }
    return v;
}

struct Request {
    U addr = 0, mask = 0, data = 0;
    bool valid = false, write = false;
    U path() const { return addr >> 28; }
    U word() const { return (addr >> 2) & (aperture - 1); }
};

using Response = std::optional<U>;
struct Offers {
    Request direct[2];
    std::optional<U> refill;
    struct Beat { U line, data; };
    std::optional<Beat> eviction;
};

struct Returns {
    bool accepted[3]{}, tookBeat = false;
    Response data[3];
};

struct Record { U id, delta, crc; };
}
