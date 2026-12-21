#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace conv {
using Word = std::uint32_t;
using Bytes = std::vector<std::uint8_t>;

struct Tile {
    Word act, wt, idx, out, hwkgrp, strides, flags;
    int height() const { return hwkgrp >> 24; }
    int width() const { return (hwkgrp >> 16) & 255; }
    int taps() const { return (hwkgrp >> 8) & 255; }
    int count() const { return height() * width() * taps(); }
    int group() const { return hwkgrp & 63; }
    int row_stride() const { return strides & 65535; }
    int out_stride() const { return strides >> 16; }
    bool comp() const { return flags & 1; }
    bool gather() const { return flags & 2; }
    bool reuse() const { return flags & 4; }
    bool bypass() const { return flags & 8; }
    bool direct() const { return flags & 16; }
    int post() const { return (flags >> 5) & 3; }
};

struct Move {
    Word src, dst, rows_lines, strides;
    int lines() const { return rows_lines & 65535; }
    int rows() const { return rows_lines >> 16; }
    int source_step() const { return strides & 65535; }
    int dest_step() const { return strides >> 16; }
};
struct Checkpoint {
    Word eng, idx, delta, crc;
};
struct Device {
    static constexpr Word limit = 2000000;
    Bytes mem = Bytes(1 << 24);
    std::array<std::vector<Tile>, 2> tiles;
    std::vector<Move> moves;
    std::vector<Checkpoint> checkpoints;
    std::array<Word, 3> counts{}, sums{};
    Word max_cycles = limit, elapsed = 0, status = 0;
    void reset();
    void run();
};

inline Word get(const unsigned char* p) {
    return p[0] | Word(p[1]) << 8 | Word(p[2]) << 16 | Word(p[3]) << 24;
}
inline void put(unsigned char* p, Word w) {
    for (int i = 0; i < 4; ++i) p[i] = w >> (8 * i);
}
}
