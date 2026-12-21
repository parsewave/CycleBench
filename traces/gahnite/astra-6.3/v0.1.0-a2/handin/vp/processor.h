#pragma once
#include <cstdint>
#include <array>

namespace tex {
using Word = uint32_t;
using Quad = uint64_t;
constexpr int limit = 262144;
struct Config {
    Word surf[4]{}, mask[32]{}, map[8192]{};
    bool zero(int tile) const {
        return (mask[(tile >> 11) * 8 + ((tile >> 5) & 7)] >> (tile & 31)) & 1;
    }
    int physical(int tile) const {
        if (!(surf[tile >> 11] & 1)) return tile;
        return map[tile] ? map[tile] & 8191 : tile ^ ((tile >> 4) & 15);
    }
};

struct Device {
    Config cfg;
    Word imem[2][1024]{};
    Word status{}, count[2]{}, digest[2]{}, records[3072]{};
    int ncheck{};
    void run();
    void reset();
};

struct Gradient {
    int taps = 1, du = 0, dv = 0, lod = 0, lf = 0;
    Word update(Word, Word);
};

struct Block {
    int tile, sub;
    int address(const Config& cfg) const { return cfg.physical(tile) * 16 + sub; }
};

struct Pass {
    int count = 0;
    Block block[4]{};
    int mip = 0;
    int lead = 0, mask[4]{};
};

struct Sample {
    int stream, tag, mode, n;
    bool quad;
    Pass pass[8]{};
    Quad evaluate(const Config&, const Gradient&, Word op, Word uv);
};
}
