#include "processor.h"
#include <algorithm>
#include <cstdlib>

namespace tex {
Word Gradient::update(Word a, Word b) {
    auto length = [](int u, int v) {
        u = std::abs(u);
        v = std::abs(v);
        return std::max(u, v) + std::min(u, v) / 2;
    };
    int x = length(int16_t(a), int16_t(a >> 16)), y = length(int16_t(b), int16_t(b >> 16));
    int minor = std::max(16, std::min(x, y));
    lod = 0;
    while (lod < 7 && minor >= (32 << lod)) ++lod;
    lf = (minor >> lod) & 15;
    taps = std::clamp((std::max(x, y) + minor - 1) / minor, 1, 8);
    auto sign = [](int16_t z) { return (z > 0) - (z < 0); };
    Word major = x >= y ? a : b;
    du = sign(major);
    dv = sign(major >> 16);
    return Word(taps << 11 | (du & 3) << 9 | (dv & 3) << 7 | lod << 4 | lf) << 17;
}

Quad Sample::evaluate(const Config& cfg, const Gradient& g, Word inst, Word uv) {
    quad = (inst >> 26) == 21;
    int s = (inst >> 16) & 3, base = std::min(7, g.lod + int((inst >> 13) & 7));
    mode = (inst >> 11) & 3;
    n = mode == 3 ? g.taps : mode == 2 && g.lf && base != 7 ? 2 : 1;
    int sum[4]{};
    for (int t = 0; t < n; ++t) {
        Pass& p = pass[t];
        int h = p.mip = base + (mode == 2 ? t : 0);
        int u = (uv & 4095) >> h, v = ((uv >> 16) & 4095) >> h;
        int x0 = (u >> 4) + (mode == 3 ? t * g.du : 0), y0 = (v >> 4) + (mode == 3 ? t * g.dv : 0);
        auto bound = [&](int c) {
            int mask = (256 >> h) - 1;
            return (cfg.surf[s] & 2) ? std::clamp(c, 0, mask) : c & mask;
        };
        // Scan the union of the footprints in row-major order. Each
        // lane records the blocks it needs independently of the others.
        int texel[3][3]{};
        int size = 1 + int(quad) + int(mode != 0);
        for (int j = 0; j < size; ++j) for (int i = 0; i < size; ++i) {
            int x = bound(x0 + i), y = bound(y0 + j);
            int tile = (s << 11) | (h << 8) | ((y >> 4) << 4) | (x >> 4);
            int sub = (y & 12) | ((x >> 2) & 3);
            int b = 0;
            while (b < p.count && (p.block[b].tile != tile || p.block[b].sub != sub)) ++b;
            if (b == p.count) p.block[p.count++] = {tile, sub};
            for (int k = 0; k < (quad ? 4 : 1); ++k) {
                int dx = i - (k & 1), dy = j - (k >> 1);
                if (dx >= 0 && dx <= int(mode != 0) && dy >= 0 && dy <= int(mode != 0))
                    p.mask[k] |= 1 << b;
            }
            if (!cfg.zero(tile)) {
                Word a = p.block[b].address(cfg);
                Word word = (4 * a + (y & 3)) * 0x04010201u + 0x13572468u;
                texel[j][i] = (word >> ((x & 3) * 8)) & 255;
            }
        }
        // The splitter first processes the lane origin, then the
        // horizontal and vertical neighbours. A tile edge needs two
        // additional clocks even when both axes cross it.
        bool sx = (bound(x0) >> 2) != (bound(x0 + size - 1) >> 2);
        bool sy = (bound(y0) >> 2) != (bound(y0 + size - 1) >> 2);
        bool edge = (bound(x0) >> 4) != (bound(x0 + size - 1) >> 4) ||
                    (bound(y0) >> 4) != (bound(y0 + size - 1) >> 4);
        p.lead = int(sx) + int(sy) + 2 * int(edge);
        for (int k = 0; k < (quad ? 4 : 1); ++k) {
            int i = k & 1, j = k >> 1;
            int fu = mode ? u & 15 : 0, fv = mode ? v & 15 : 0;
            int val = (16 - fv) * ((16 - fu) * texel[j][i] + fu * texel[j][i + 1])
                + fv * ((16 - fu) * texel[j + 1][i] + fu * texel[j + 1][i + 1]);
            if (mode == 2 && t) sum[k] = ((16 - g.lf) * sum[k] + g.lf * val) >> 4;
            else sum[k] += val;
        }
    }
    if (!quad) return Word(n) << 28 | Word(base) << 25 | Word(sum[0]);
    constexpr int reciprocal[] = {0, 256, 128, 85, 64, 51, 42, 36, 32};
    Quad result = 0;
    for (int k = 0; k < 4; ++k) {
        int pixel = mode == 3 ? (sum[k] * reciprocal[n]) >> 8 : sum[k];
        result |= Quad(pixel & 65535) << (k * 16);
    }
    return result;
}
}
