#pragma once
#include <array>
#include <cstdint>

namespace texvp {

constexpr std::uint32_t kCycleLimit = 262144;
constexpr std::uint32_t kMaxCheckpoints = 1024;
constexpr std::uint32_t kInitDigest = 0x811c9dc5u;

enum Opcode : std::uint8_t {
    OP_ADD = 0x00,
    OP_SUB = 0x01,
    OP_AND = 0x02,
    OP_OR = 0x03,
    OP_XOR = 0x04,
    OP_ADDI = 0x05,
    OP_SHLI = 0x06,
    OP_SHRI = 0x07,
    OP_LUI = 0x08,
    OP_MUL = 0x09,
    OP_LODCALC = 0x0a,
    OP_BEQ = 0x0b,
    OP_BNE = 0x0c,
    OP_BLT = 0x0d,
    OP_JMP = 0x0e,
    OP_QPACK = 0x0f,
    OP_QADD = 0x10,
    OP_QMUL = 0x11,
    OP_QMAD = 0x12,
    OP_QREDUCE = 0x13,
    OP_SAMPLE = 0x14,
    OP_QSAMPLE = 0x15,
    OP_FENCE = 0x16,
    OP_HALT = 0x17,
};

enum FilterMode : std::uint8_t {
    MODE_NEAR = 0,
    MODE_BILIN = 1,
    MODE_TRILIN = 2,
    MODE_ANISO = 3,
};

struct DecodedInst {
    std::uint8_t op = 0;
    std::uint8_t rd = 0;
    std::uint8_t ra = 0;
    std::uint8_t rb = 0;
    std::int32_t imm = 0;
    std::uint32_t uimm = 0;
    std::uint8_t surf = 0;
    std::uint8_t bias = 0;
    std::uint8_t mode = 0;
    std::uint16_t pc = 0;
    std::uint16_t target = 0;
};

inline DecodedInst decode_inst(std::uint32_t w, std::uint16_t pc) {
    DecodedInst d{};
    d.op = static_cast<std::uint8_t>((w >> 26) & 0x3fu);
    d.rd = static_cast<std::uint8_t>((w >> 22) & 0x0fu);
    d.ra = static_cast<std::uint8_t>((w >> 18) & 0x0fu);
    d.rb = static_cast<std::uint8_t>((w >> 14) & 0x0fu);
    d.pc = pc;
    if (d.op == OP_ADDI) {
        std::int32_t v = static_cast<std::int32_t>((w >> 6) & 0xfffu);
        if (v & 0x800) v -= 0x1000;
        d.imm = v;
    } else if (d.op == OP_SHLI || d.op == OP_SHRI) {
        d.uimm = (w >> 6) & 0x1fu;
    } else if (d.op == OP_LUI) {
        d.uimm = (w >> 6) & 0xffffu;
    } else if (d.op == OP_BEQ || d.op == OP_BNE || d.op == OP_BLT) {
        std::int32_t off = static_cast<std::int32_t>((w >> 4) & 0x3ffu);
        if (off & 0x200) off -= 0x400;
        d.imm = off;
        d.target = static_cast<std::uint16_t>((static_cast<std::int32_t>(pc) + off) & 1023);
    } else if (d.op == OP_JMP) {
        d.target = static_cast<std::uint16_t>(w & 0x3ffu);
    } else if (d.op == OP_SAMPLE || d.op == OP_QSAMPLE) {
        d.surf = static_cast<std::uint8_t>((w >> 16) & 0x3u);
        d.bias = static_cast<std::uint8_t>((w >> 13) & 0x7u);
        d.mode = static_cast<std::uint8_t>((w >> 11) & 0x3u);
    }
    return d;
}

inline std::uint32_t fnv1a_step(std::uint32_t h, std::uint8_t tag, std::uint32_t val) {
    const std::uint8_t bytes[5] = {
        tag,
        static_cast<std::uint8_t>(val & 0xffu),
        static_cast<std::uint8_t>((val >> 8) & 0xffu),
        static_cast<std::uint8_t>((val >> 16) & 0xffu),
        static_cast<std::uint8_t>((val >> 24) & 0xffu),
    };
    for (std::uint8_t b : bytes) {
        h = (h ^ b) * 0x01000193u;
    }
    return h;
}

inline std::uint16_t compute_lodcalc_grad(std::uint32_t ra, std::uint32_t rb) {
    auto s16 = [](std::uint32_t v) -> std::int32_t {
        return static_cast<std::int16_t>(v & 0xffffu);
    };
    auto iabs = [](std::int32_t v) -> std::uint32_t {
        return static_cast<std::uint32_t>(v < 0 ? -v : v);
    };
    auto length = [&](std::int32_t a, std::int32_t b) -> std::uint32_t {
        std::uint32_t aa = iabs(a), ab = iabs(b);
        std::uint32_t mx = aa >= ab ? aa : ab;
        std::uint32_t mn = aa >= ab ? ab : aa;
        return mx + (mn >> 1);
    };
    std::int32_t dudx = s16(ra);
    std::int32_t dvdx = s16(ra >> 16);
    std::int32_t dudy = s16(rb);
    std::int32_t dvdy = s16(rb >> 16);

    std::uint32_t lx = length(dudx, dvdx);
    std::uint32_t ly = length(dudy, dvdy);
    std::uint32_t major = lx >= ly ? lx : ly;
    std::uint32_t minor = lx >= ly ? ly : lx;
    if (minor < 16u) minor = 16u;

    std::uint32_t mshift = minor >> 4;
    std::uint32_t lod = 0;
    while ((mshift >> (lod + 1)) != 0u && lod < 7u) {
        ++lod;
    }
    std::uint32_t lf = (minor >> lod) & 15u;
    std::uint32_t taps = (major + minor - 1u) / minor;
    if (taps < 1u) taps = 1u;
    if (taps > 8u) taps = 8u;

    std::int32_t gu = (lx >= ly) ? dudx : dudy;
    std::int32_t gv = (lx >= ly) ? dvdx : dvdy;
    auto sgn2 = [](std::int32_t v) -> std::uint32_t {
        return v > 0 ? 1u : (v < 0 ? 3u : 0u);
    };
    std::uint32_t grad = ((taps & 0xfu) << 11) | (sgn2(gu) << 9) |
                         (sgn2(gv) << 7) | ((lod & 7u) << 4) | (lf & 0xfu);
    return static_cast<std::uint16_t>(grad);
}

inline std::uint8_t backing_texel(std::uint32_t phys_block, std::uint32_t x, std::uint32_t y) {
    std::uint32_t p = 4u * (y & 3u) + (x & 3u);
    std::uint32_t w = p >> 2;
    std::uint32_t word = (((phys_block << 2) | w) * 0x04010201u) + 0x13572468u;
    return static_cast<std::uint8_t>((word >> (8u * (p & 3u))) & 0xffu);
}

inline std::uint32_t l1_set_index(std::uint32_t a) {
    std::uint32_t lo = (((a >> 8) & 1u) << 5) | (((a >> 2) & 3u) << 3) |
                       (((a >> 4) & 1u) << 2) | (a & 3u);
    std::uint32_t hi = (((a >> 12) & 7u) << 3) | (((a >> 15) & 3u) << 1) |
                       ((a >> 9) & 1u);
    return (lo ^ hi) & 0x3fu;
}

inline std::uint32_t l1_tag(std::uint32_t a) {
    return (((a >> 9) & 0xffu) << 3) | ((a >> 5) & 0x7u);
}

inline std::uint32_t sram_bank(std::uint32_t a) {
    return ((a & 3u) ^ ((a >> 4) & 3u)) & 3u;
}

struct SurfaceConfig {
    bool virt = false;
    bool clamp = false;
    std::array<std::uint32_t, 8> zmask{};
};

struct ConfigState {
    std::array<SurfaceConfig, 4> surf{};
    std::array<std::uint16_t, 8192> ptmap{};
    std::array<bool, 8192> ptmap_custom{};

    void reset() {
        for (auto& s : surf) {
            s.virt = false;
            s.clamp = false;
            s.zmask.fill(0);
        }
        ptmap.fill(0);
        ptmap_custom.fill(false);
    }

    std::uint16_t lookup_pt(std::uint16_t vtile) const {
        if (ptmap_custom[vtile]) return ptmap[vtile] & 0x1fffu;
        std::uint16_t ty = (vtile >> 4) & 0xfu;
        return static_cast<std::uint16_t>((vtile ^ ty) & 0x1fffu);
    }

    bool is_zmasked(std::uint8_t s, std::uint32_t tx, std::uint32_t ty) const {
        std::uint32_t w = ty >> 1;
        std::uint32_t bit = 16u * (ty & 1u) + tx;
        return ((surf[s].zmask[w] >> bit) & 1u) != 0u;
    }

    std::uint32_t bound_coord(std::uint8_t s, std::uint8_t mip, std::int32_t c) const {
        std::int32_t dim = 256 >> mip;
        if (surf[s].clamp) {
            if (c < 0) return 0;
            if (c >= dim) return static_cast<std::uint32_t>(dim - 1);
            return static_cast<std::uint32_t>(c);
        }
        return static_cast<std::uint32_t>(c & (dim - 1));
    }
};

struct CheckpointRecord {
    std::uint8_t stream = 0;
    std::uint16_t idx = 0;
    std::uint32_t cyc = 0;
    std::uint32_t digest = 0;
};

}  // namespace texvp
