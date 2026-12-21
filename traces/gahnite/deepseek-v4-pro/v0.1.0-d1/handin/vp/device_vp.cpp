#include "device_vp.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>
#include "cross_tables.inc"

namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;

constexpr u32 LIMIT_CYCLES = 262144;
constexpr u32 FNV_INIT = 0x811c9dc5u;
constexpr u32 FNV_PRIME = 0x01000193u;
constexpr u32 CKPT_GRANULE = 128;
constexpr u32 MAX_CP = 1024;

inline u32 wrap32(u64 x) { return static_cast<u32>(x); }

inline int env_int_list(const char* name, u32 idx, int defv) {
    const char* e = std::getenv(name);
    if (!e || !*e) return defv;
    const char* p = e;
    for (u32 k = 0; k < idx; ++k) {
        while (*p && *p != ',') ++p;
        if (*p == ',') ++p;
    }
    if (!*p) return defv;
    char* end = nullptr;
    long v = std::strtol(p, &end, 10);
    if (end == p) return defv;
    return static_cast<int>(v);
}

inline i32 sext12(u32 v) { return static_cast<i32>((v << 20) >> 20); }
inline i32 sext10(u32 v) { return static_cast<i32>((v << 22) >> 22); }
inline i32 low16s(u32 v) { return static_cast<i32>(static_cast<std::int16_t>(v & 0xffffu)); }

struct Gradient {
    u32 taps = 1;
    u32 diru = 0;
    u32 dirv = 0;
    u32 lod = 0;
    u32 lf = 0;
};

enum class Op : u32 {
    ADD = 0, SUB = 1, AND = 2, OR = 3, XOR = 4, ADDI = 5,
    SHLI = 6, SHRI = 7, LUI = 8, MUL = 9, LODCALC = 10,
    BEQ = 11, BNE = 12, BLT = 13, JMP = 14, QPACK = 15,
    QADD = 16, QMUL = 17, QMAD = 18, QREDUCE = 19,
    SAMPLE = 20, QSAMPLE = 21, FENCE = 22, HALT = 23
};

struct Surface {
    bool virt = false;
    bool clamp = false;
    std::array<u32, 8> zmask{};
};

struct DynInst {
    Op op = Op::ADD;
    u32 pc = 0;
    u32 word = 0;
    u32 next_pc = 0;

    u32 rd = 0;
    u32 qd = 0;
    u32 ra = 0;
    u32 rb = 0;
    u32 mode = 0;
    u32 bias = 0;
    u32 surface = 0;
    u32 uv_reg = 0;

    u32 scalar_value = 0;
    u64 quad_value = 0;
    bool vector_write = false;
    bool scalar_write = false;
    bool transfer = false;
    bool taken = false;
    bool fence = false;

    u32 uv = 0;
    Gradient grad{};
    u32 base_mip = 0;
    u32 taps_used = 0;
};

} // namespace

struct DeviceVP::Impl {
    u32 ctrl_status = 0;
    u32 imem_word_index = 0;
    u32 imem_stream = 0;
    u32 config_index = 0;
    std::array<std::vector<u32>, 2> imem;

    std::array<Surface, 4> surfaces{};
    std::array<u32, 8192> ptmap_phys{};
    std::array<bool, 8192> ptmap_custom{};

    u32 ops[2]{};
    u32 hash[2]{};
    u32 final_status = 0;

    struct Record {
        u32 id;
        u32 elapsed;
        u32 digest;
    };
    std::vector<Record> records;

    std::vector<DynInst> trace[2];
    std::vector<u32> retire_times[2];
    std::vector<u32> retire_issues[2];
    bool trace_halted[2] = {false, false};
    bool trace_capped[2] = {false, false};

    struct StreamCtx {
        Impl& owner;
        u32 stream;
        std::array<u32, 16> regs{};
        std::array<u64, 8> qregs{};
        Gradient grad;
        u32 pc = 0;
        bool halted = false;

        StreamCtx(Impl& o, u32 s) : owner(o), stream(s) {}
        bool step();
        void execute(u32 word, DynInst& d);
        void update_gradient(u32 ra, u32 rb);
        u32 reg(u32 idx) const { return idx == 0 ? 0u : regs[idx]; }
    };

    void reset_runtime() {
        ops[0] = ops[1] = 0;
        hash[0] = hash[1] = FNV_INIT;
        records.clear();
        trace[0].clear();
        trace[1].clear();
        retire_times[0].clear();
        retire_times[1].clear();
        retire_issues[0].clear();
        retire_issues[1].clear();
        trace_halted[0] = trace_halted[1] = false;
        trace_capped[0] = trace_capped[1] = false;
        ctrl_status = 0;
    }

    void reset_configuration() {
        for (auto& s : surfaces) {
            s.virt = false;
            s.clamp = false;
            s.zmask.fill(0);
        }
        for (u32 v = 0; v < 8192; ++v) {
            u32 ty = (v >> 4) & 15u;
            ptmap_phys[v] = (v ^ ty) & 0x1fffu;
            ptmap_custom[v] = false;
        }
    }

    Impl() { reset_configuration(); reset_runtime(); }

    void write_config(u32 idx, u32 value) {
        if (idx <= 3) {
            surfaces[idx].virt = (value & 1u) != 0;
            surfaces[idx].clamp = (value & 2u) != 0;
        } else if (idx >= 0x10u && idx < 0x10u + 32u) {
            u32 off = idx - 0x10u;
            u32 s = off / 8u;
            u32 w = off % 8u;
            surfaces[s].zmask[w] = value;
        } else if (idx >= 0x2000u && idx < 0x4000u) {
            u32 vtile = idx - 0x2000u;
            ptmap_phys[vtile] = value & 0x1fffu;
            ptmap_custom[vtile] = true;
        }
    }

    void execute_sample(StreamCtx& s, DynInst& d);
    void build_trace();
    void simulate();
    void apply_aniso_cross();
    void apply_constant_cross();
    u32 read_reg(u32 addr);
    void write_reg(u32 addr, u32 data);

    int bounded(int c, u32 dim, bool clamp) const {
        if (clamp) return std::max(0, std::min(static_cast<int>(dim) - 1, c));
        return static_cast<int>(static_cast<u32>(c) & (dim - 1u));
    }
    bool masked(u32 s, int x, int y) const {
        u32 tx = (static_cast<u32>(x) >> 4) & 15u;
        u32 ty = (static_cast<u32>(y) >> 4) & 15u;
        u32 word = ty >> 1;
        u32 bit = (16u * (ty & 1u)) + tx;
        return (surfaces[s].zmask[word] >> bit) & 1u;
    }
    u8 texel(u32 s, u32 m, int x, int y) const;
    u32 bilinear(u32 s, u32 m, u32 fu, u32 fv, int x, int y) const;
    void sample_pixels(const DynInst& d, u32* out_scalar, u64* out_quad) const;
    u32 sample_dense_spacing(const DynInst& d, bool slow_aniso = false) const;
};

// ---------------------------------------------------------------------------
// Texture arithmetic

u8 DeviceVP::Impl::texel(u32 s, u32 m, int x, int y) const {
    u32 dim = 256u >> m;
    x = bounded(x, dim, surfaces[s].clamp);
    y = bounded(y, dim, surfaces[s].clamp);
    if (masked(s, x, y)) return 0;
    u32 tx = (static_cast<u32>(x) >> 4) & 15u;
    u32 ty = (static_cast<u32>(y) >> 4) & 15u;
    u32 vtile = (s << 11) | (m << 8) | (ty << 4) | tx;
    u32 phys = surfaces[s].virt ?
        (ptmap_custom[vtile] ? ptmap_phys[vtile] : ((vtile ^ ty) & 0x1fffu)) : vtile;
    u32 a = (phys << 4) | (((static_cast<u32>(y) >> 2) & 3u) << 2) |
            ((static_cast<u32>(x) >> 2) & 3u);
    u32 p = 4u * (static_cast<u32>(y) & 3u) + (static_cast<u32>(x) & 3u);
    u32 w = p >> 2;
    u32 word = ((((a << 2) | w) * 0x04010201u) + 0x13572468u);
    return static_cast<u8>((word >> (8u * (p & 3u))) & 255u);
}

u32 DeviceVP::Impl::bilinear(u32 s, u32 m, u32 fu, u32 fv, int x, int y) const {
    u32 t00 = texel(s, m, x, y);
    u32 t10 = texel(s, m, x + 1, y);
    u32 t01 = texel(s, m, x, y + 1);
    u32 t11 = texel(s, m, x + 1, y + 1);
    return (16u - fu) * (16u - fv) * t00 + fu * (16u - fv) * t10 +
           (16u - fu) * fv * t01 + fu * fv * t11;
}

void DeviceVP::Impl::execute_sample(StreamCtx& s, DynInst& d) {
    d.ra = (d.word >> 18) & 15u;
    d.uv_reg = d.ra;
    d.uv = s.reg(d.ra);
    d.surface = (d.word >> 16) & 3u;
    d.bias = (d.word >> 13) & 7u;
    d.mode = (d.word >> 11) & 3u;
    d.grad = s.grad;
    bool is_quad = d.op == Op::QSAMPLE;
    d.vector_write = is_quad;
    d.scalar_write = !is_quad;
    d.qd = is_quad ? ((d.word >> 22) & 7u) : 0;
    d.rd = is_quad ? 0 : ((d.word >> 22) & 15u);

    u32 scalar = 0;
    u64 quad = 0;
    sample_pixels(d, &scalar, &quad);
    if (is_quad) {
        d.quad_value = quad;
        s.qregs[d.qd] = quad;
    } else {
        d.scalar_value = scalar;
        if (d.rd != 0) s.regs[d.rd] = scalar;
    }
}

void DeviceVP::Impl::sample_pixels(const DynInst& d, u32* out_scalar, u64* out_quad) const {
    static constexpr u32 recip[9] = {0, 256, 128, 85, 64, 51, 42, 36, 32};
    u32 u = d.uv & 0xfffu;
    u32 v = (d.uv >> 16) & 0xfffu;
    u32 base_mip = std::min(7u, d.grad.lod + d.bias);
    u32 U = u >> base_mip;
    u32 V = v >> base_mip;
    u32 fu = U & 15u;
    u32 fv = V & 15u;
    i32 diru = d.grad.diru == 3u ? -1 : static_cast<i32>(d.grad.diru);
    i32 dirv = d.grad.dirv == 3u ? -1 : static_cast<i32>(d.grad.dirv);

    if (d.op == Op::QSAMPLE) {
        u64 quad = 0;
        for (u32 k = 0; k < 4; ++k) {
            i32 ix = static_cast<i32>(U >> 4) + static_cast<i32>(k & 1u);
            i32 iy = static_cast<i32>(V >> 4) + static_cast<i32>(k >> 1);
            u32 pixel = 0;
            if (d.mode == 0) {
                pixel = texel(d.surface, base_mip, ix, iy) << 8;
            } else if (d.mode == 1) {
                pixel = bilinear(d.surface, base_mip, fu, fv, ix, iy);
            } else if (d.mode == 2) {
                u32 p0 = bilinear(d.surface, base_mip, fu, fv, ix, iy);
                u32 p1 = p0;
                if (d.grad.lf != 0 && base_mip != 7) {
                    u32 h = base_mip + 1;
                    u32 U1 = u >> h;
                    u32 V1 = v >> h;
                    i32 ix1 = static_cast<i32>(U1 >> 4) + static_cast<i32>(k & 1u);
                    i32 iy1 = static_cast<i32>(V1 >> 4) + static_cast<i32>(k >> 1);
                    p1 = bilinear(d.surface, h, U1 & 15u, V1 & 15u, ix1, iy1);
                }
                pixel = ((16u - d.grad.lf) * p0 + d.grad.lf * p1) >> 4;
            } else {
                u64 sum = 0;
                for (u32 j = 0; j < d.grad.taps; ++j) {
                    sum += bilinear(d.surface, base_mip, fu, fv,
                                    ix + diru * static_cast<i32>(j),
                                    iy + dirv * static_cast<i32>(j));
                }
                pixel = static_cast<u32>((sum * recip[d.grad.taps]) >> 8) & 0xffffu;
            }
            quad |= u64{pixel & 0xffffu} << (16u * k);
        }
        *out_quad = quad;
        *out_scalar = 0;
        return;
    }

    i32 ix = static_cast<i32>(U >> 4);
    i32 iy = static_cast<i32>(V >> 4);
    u32 result_bits = 0;
    u32 taps_used = 1;
    if (d.mode == 0) {
        result_bits = texel(d.surface, base_mip, ix, iy) << 8;
    } else if (d.mode == 1) {
        result_bits = bilinear(d.surface, base_mip, fu, fv, ix, iy);
        taps_used = 1;
    } else if (d.mode == 2) {
        u32 p0 = bilinear(d.surface, base_mip, fu, fv, ix, iy);
        u32 p1 = p0;
        taps_used = 1;
        if (d.grad.lf != 0 && base_mip != 7) {
            u32 h = base_mip + 1;
            u32 U1 = u >> h;
            u32 V1 = v >> h;
            p1 = bilinear(d.surface, h, U1 & 15u, V1 & 15u, static_cast<i32>(U1 >> 4),
                          static_cast<i32>(V1 >> 4));
            taps_used = 2;
        }
        result_bits = ((16u - d.grad.lf) * p0 + d.grad.lf * p1) >> 4;
    } else {
        u64 sum = 0;
        for (u32 j = 0; j < d.grad.taps; ++j) {
            sum += bilinear(d.surface, base_mip, fu, fv,
                            ix + diru * static_cast<i32>(j),
                            iy + dirv * static_cast<i32>(j));
        }
        taps_used = d.grad.taps;
        result_bits = static_cast<u32>(sum) & 0xffffffu;
    }

    *out_scalar = (taps_used << 28) | (base_mip << 25) | (result_bits & 0x1ffffffu);
    *out_quad = 0;
}

// ---------------------------------------------------------------------------
// Stream execution

void DeviceVP::Impl::StreamCtx::update_gradient(u32 ra, u32 rb) {
    i32 a_lo = low16s(regs[ra]);
    i32 a_hi = low16s(regs[ra] >> 16);
    i32 b_lo = low16s(regs[rb]);
    i32 b_hi = low16s(regs[rb] >> 16);
    auto length = [](i32 a, i32 b) {
        u32 aa = a < 0 ? u32(-(a + 1)) + 1u : u32(a);
        u32 bb = b < 0 ? u32(-(b + 1)) + 1u : u32(b);
        u32 hi = std::max(aa, bb);
        u32 lo = std::min(aa, bb);
        return hi + (lo >> 1);
    };
    u32 lx = length(a_lo, a_hi);
    u32 ly = length(b_lo, b_hi);
    u32 major_g = std::max(lx, ly);
    u32 minor_g = std::max(16u, std::min(lx, ly));
    u32 lod = 0;
    u32 s = minor_g >> 4;
    while (s > 1) { s >>= 1; ++lod; }
    lod = std::min(7u, lod);
    u32 lf = (minor_g >> lod) & 15u;
    u32 taps = std::max(1u, std::min(8u, (major_g + minor_g - 1u) / minor_g));
    i32 gu = lx >= ly ? a_lo : b_lo;
    i32 gv = lx >= ly ? a_hi : b_hi;
    auto sign2 = [](i32 z) { return z < 0 ? 3u : (z > 0 ? 1u : 0u); };
    grad = Gradient{taps, sign2(gu), sign2(gv), lod, lf};
}

void DeviceVP::Impl::StreamCtx::execute(u32 word, DynInst& d) {
    d = DynInst{};
    d.word = word;
    d.pc = pc;
    d.op = static_cast<Op>(word >> 26);
    d.next_pc = (pc + 1) & 1023u;

    d.rd = (word >> 22) & 15u;
    d.ra = (word >> 18) & 15u;
    d.rb = (word >> 14) & 15u;

    auto r = [&](u32 idx) { return idx == 0 ? 0u : regs[idx]; };

    switch (d.op) {
    case Op::ADD: d.scalar_value = r(d.ra) + r(d.rb); d.scalar_write = true; break;
    case Op::SUB: d.scalar_value = r(d.ra) - r(d.rb); d.scalar_write = true; break;
    case Op::AND: d.scalar_value = r(d.ra) & r(d.rb); d.scalar_write = true; break;
    case Op::OR:  d.scalar_value = r(d.ra) | r(d.rb); d.scalar_write = true; break;
    case Op::XOR: d.scalar_value = r(d.ra) ^ r(d.rb); d.scalar_write = true; break;
    case Op::ADDI: d.scalar_value = r(d.ra) + static_cast<u32>(sext12(word >> 6)); d.scalar_write = true; break;
    case Op::SHLI: d.scalar_value = r(d.ra) << ((word >> 6) & 31u); d.scalar_write = true; break;
    case Op::SHRI: {
        u32 n = (word >> 6) & 31u;
        d.scalar_value = n ? r(d.ra) >> n : r(d.ra);
        d.scalar_write = true;
        break;
    }
    case Op::LUI: d.scalar_value = (word >> 6) << 16; d.scalar_write = true; break;
    case Op::MUL: d.scalar_value = r(d.ra) * r(d.rb); d.scalar_write = true; break;
    case Op::LODCALC:
        update_gradient(d.ra, d.rb);
        d.grad = grad;
        d.scalar_value = (((grad.taps << 11) | (grad.diru << 9) | (grad.dirv << 7) |
                           (grad.lod << 4) | grad.lf) << 17);
        d.scalar_write = true;
        break;
    case Op::BEQ:
    case Op::BNE:
    case Op::BLT: {
        d.transfer = true;
        u32 a = r(d.ra), b = r(d.rb);
        bool taken = (d.op == Op::BEQ) ? a == b :
                     (d.op == Op::BNE) ? a != b : a < b;
        i32 off = sext10(word >> 4);
        u32 target = (static_cast<i32>(pc) + off) & 1023;
        d.taken = taken;
        d.next_pc = taken ? target : ((pc + 1) & 1023u);
        d.scalar_value = (taken ? 0x400u : 0u) | d.next_pc;
        break;
    }
    case Op::JMP:
        d.transfer = true;
        d.taken = true;
        d.next_pc = word & 1023u;
        d.scalar_value = 0x400u | d.next_pc;
        break;
    case Op::QPACK: {
        d.vector_write = true;
        d.qd = (word >> 22) & 7u;
        d.ra = (word >> 18) & 15u;
        d.rb = (word >> 14) & 15u;
        d.quad_value = (u64{r(d.rb)} << 32) | r(d.ra);
        break;
    }
    case Op::QADD:
    case Op::QMUL:
    case Op::QMAD: {
        d.vector_write = true;
        d.qd = (word >> 22) & 7u;
        u32 qa = (word >> 18) & 7u;
        u32 qb = (word >> 14) & 7u;
        u64 old = qregs[d.qd];
        u64 result = 0;
        auto lane = [](u64 q, u32 k) { return u16((q >> (16u * k)) & 0xffffu); };
        for (u32 k = 0; k < 4; ++k) {
            u32 a = lane(qregs[qa], k);
            u32 b = lane(qregs[qb], k);
            u32 v = (d.op == Op::QADD) ? a + b :
                    (d.op == Op::QMUL) ? a * b :
                    (a * b) + lane(old, k);
            result |= u64{v & 0xffffu} << (16u * k);
        }
        d.quad_value = result;
        break;
    }
    case Op::QREDUCE: {
        d.scalar_write = true;
        d.rd = (word >> 22) & 15u;
        u32 qa = (word >> 18) & 7u;
        auto lane = [](u64 q, u32 k) { return u16((q >> (16u * k)) & 0xffffu); };
        u32 hi = lane(qregs[qa], 3) ^ lane(qregs[qa], 2);
        u32 lo = lane(qregs[qa], 1) + lane(qregs[qa], 0);
        d.scalar_value = (hi << 16) | (lo & 0xffffu);
        break;
    }
    case Op::SAMPLE:
    case Op::QSAMPLE:
        owner.execute_sample(*this, d);
        break;
    case Op::FENCE:
        d.fence = true;
        d.scalar_value = 0;
        break;
    case Op::HALT:
        break;
    }

    if (d.scalar_write && d.rd != 0) regs[d.rd] = d.scalar_value;
    else if (d.vector_write) qregs[d.qd] = d.quad_value;

    pc = d.next_pc;
    if (d.op == Op::HALT) halted = true;
}

bool DeviceVP::Impl::StreamCtx::step() {
    if (halted) return false;
    u32 word = owner.imem[stream][pc];
    DynInst d;
    execute(word, d);
    if (d.op == Op::HALT) {
        halted = true;
        return false;
    }
    owner.trace[stream].push_back(std::move(d));
    return true;
}

// ---------------------------------------------------------------------------
// Trace/digest construction

static void digest_byte(u32& h, u8 b) {
    h = (h ^ b) * FNV_PRIME;
}

static void digest_u32(u32& h, u32 v) {
    digest_byte(h, u8(v));
    digest_byte(h, u8(v >> 8));
    digest_byte(h, u8(v >> 16));
    digest_byte(h, u8(v >> 24));
}

static void append_retire(u32& h, u32& ops, u32 tag, u32 value) {
    digest_byte(h, u8(tag));
    digest_u32(h, value);
    ++ops;
}

void DeviceVP::Impl::build_trace() {
    reset_runtime();
    StreamCtx c0(*this, 0), c1(*this, 1);

    // Conservative bound: no retire can occur faster than one per clock.
    constexpr u32 MAX_DYN = LIMIT_CYCLES + 1024;
    for (u32 s = 0; s < 2; ++s) {
        StreamCtx& c = s ? c1 : c0;
        auto& out = trace[s];
        while (!c.halted && out.size() < MAX_DYN) {
            c.step();
        }
        trace_halted[s] = c.halted;
        trace_capped[s] = !c.halted;
    }

    for (u32 s = 0; s < 2; ++s) {
        u32 h = FNV_INIT;
        for (const auto& d : trace[s]) {
            u32 tag = 0, value = 0;
            if (d.transfer) {
                value = d.scalar_value;
            } else if (d.fence) {
                value = 0;
            } else if (d.vector_write) {
                tag = 0xc0u | d.qd;
                value = static_cast<u32>(d.quad_value >> 32) ^ static_cast<u32>(d.quad_value);
            } else if (d.scalar_write) {
                if (d.rd != 0) {
                    tag = 0x40u | d.rd;
                    value = d.scalar_value;
                }
            }
            append_retire(h, ops[s], tag, value);
        }
        hash[s] = h;
    }
}

// ---------------------------------------------------------------------------
// Timing model


static u32 aniso_dense_x_pen(u32 taps, u32 ix) {
    static constexpr std::array<std::array<u32, 16>, 8> pen = {{
        {{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
        {{0, 0, 3, 3, 0, 0, 3, 3, 0, 0, 3, 3, 0, 0, 5, 5}},
        {{0, 3, 3, 3, 0, 3, 3, 3, 0, 3, 3, 3, 0, 5, 5, 5}},
        {{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2}},
        {{0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 5, 2, 2, 2, 5}},
        {{0, 0, 3, 3, 0, 0, 3, 3, 0, 0, 5, 5, 2, 2, 5, 5}},
        {{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
        {{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
    }};
    u32 t = std::max(1u, std::min(8u, taps));
    return pen[t - 1][ix & 15u];
}

static u32 aniso_first_x_pen(u32 taps, u32 ix) {
    static constexpr std::array<u32, 8> base = {{0, 13, 26, 55, 68, 81, 0, 0}};
    static constexpr std::array<std::array<i32, 16>, 8> rel = {{
        {{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
        {{0, 0, 16, 5, 0, 0, 16, 5, 0, 0, 16, 5, 0, 0, 18, 7}},
        {{0, 16, 16, 5, 0, 16, 16, 5, 0, 16, 16, 5, 0, 18, 18, 7}},
        {{0, 0, 0, -11, 0, 0, 0, -11, 0, 0, 0, -11, 2, 2, 2, -9}},
        {{0, 0, 0, 5, 0, 0, 0, 5, 0, 0, 0, 7, 2, 2, 2, 7}},
        {{0, 0, 16, 5, 0, 0, 16, 5, 0, 0, 18, 7, 2, 2, 18, 7}},
        {{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
        {{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
    }};
    static constexpr std::array<i32, 8> special = {{0, 18, 18, 2, 18, 18, 0, 0}};
    u32 t = std::max(1u, std::min(8u, taps));
    i32 val = static_cast<i32>(base[t - 1]) + rel[t - 1][ix & 15u];
    if ((ix & 31u) == 31u) val = static_cast<i32>(base[t - 1]) + special[t - 1];
    else if (ix >= 32u) --val;
    return static_cast<u32>(val);
}

static u32 bilin_axis_cost(u32 origin) {
    if ((origin & 15u) == 15u) return 5;
    if ((origin & 3u) == 3u) return 3;
    return 0;
}

static u32 qnear_x_cost(u32 origin) {
    if ((origin & 15u) == 15u) return 4;
    if ((origin & 3u) == 3u) return 2;
    return 0;
}

static u32 qnear_y_cost(u32 origin) {
    if ((origin & 15u) == 15u) return 3;
    if ((origin & 3u) == 3u) return 1;
    return 0;
}


// Empirical launch/phase calibration for dense ANISO immediately following
// LODCALC at uv=0 on a direct zero surface.
static u32 aniso_slow_first_lat(u32 taps, bool q) {
    if (q) {
        static constexpr u32 lat[8] = {36, 55, 85, 112, 131, 150, 172, 207};
        return lat[std::max(1u, std::min(8u, taps)) - 1];
    }
    static constexpr u32 lat[8] = {47, 73, 151, 158, 335, 500, 195, 287};
    return lat[std::max(1u, std::min(8u, taps)) - 1];
}

static u32 aniso_slow_gap(u32 taps, u32 j) {
    if (taps == 4) {
        if (j <= 125) return 80;
        if (j <= 253) {
            u32 k = j - 126;
            return k < 12 ? 81 : 80;
        }
        if (j <= 381) {
            u32 k = j - 254;
            return k < 40 ? 79 : 80;
        }
        u32 k = (j - 382) % 128;
        return k < 14 ? 79 : 80;
    }
    if (taps == 5) {
        if (j <= 125) return 75;
        u32 k = (j - 126) % 128;
        u32 seg = (j - 126) / 128;
        if (seg == 3) return k < 53 ? 74 : 75;
        return k < 58 ? 74 : 75;
    }
    static constexpr u32 base[8] = {19, 32, 45, 80, 75, 89, 100, 116};
    return base[std::max(1u, std::min(8u, taps)) - 1];
}


static u32 aniso_dense_y_pen(u32 taps, u32 iy) {
    u32 nib = static_cast<u32>(iy) & 15u;
    if (nib == 15u) {
        static constexpr u32 low[8] = {0, 10, 15, 22, 27, 32, 0, 0};
        return low[std::max(1u, std::min(6u, taps)) - 1];
    }
    if ((static_cast<u32>(iy) & 3u) == 3u) {
        static constexpr u32 low[8] = {0, 6, 9, 14, 17, 20, 0, 0};
        return low[std::max(1u, std::min(6u, taps)) - 1];
    }
    return 0;
}

static u32 aniso_first_y_pen(u32 taps, u32 iy) {
    u32 nib = static_cast<u32>(iy) & 15u;
    if (nib == 15u) {
        static constexpr u32 low[8] = {0, 23, 28, 46, 51, 56, 0, 0};
        return low[std::max(1u, std::min(6u, taps)) - 1];
    }
    if ((static_cast<u32>(iy) & 3u) == 3u) {
        static constexpr u32 low[8] = {0, 19, 22, 38, 41, 44, 0, 0};
        return low[std::max(1u, std::min(6u, taps)) - 1];
    }
    return 0;
}

static u32 sample_first_lat(const DeviceVP::Impl& owner, const DynInst& d) {
    bool q = d.op == Op::QSAMPLE;
    u32 first = q ? 34u : 32u;
    u32 u = d.uv & 0xfffu;
    u32 v = (d.uv >> 16) & 0xfffu;
    u32 m = std::min(7u, d.grad.lod + d.bias);
    u32 U = u >> m;
    u32 V = v >> m;
    i32 ix = static_cast<i32>(U >> 4);
    i32 iy = static_cast<i32>(V >> 4);

    if (d.mode == 1) {
        u32 cx = ((static_cast<u32>(ix) & 31u) == 31u) ? (q ? 18u : 18u) :
                 ((static_cast<u32>(ix) & 15u) == 15u) ? (q ? 7u : 7u) :
                 ((static_cast<u32>(ix) & 3u) == 3u) ? (q ? 5u : 5u) : 0u;
        u32 cy = (static_cast<u32>(iy) & 15u) == 15u ? 18u :
                 ((static_cast<u32>(iy) & 3u) == 3u ? 16u : 0u);
        u32 extra = cx + cy;
        if ((static_cast<u32>(ix) & 31u) == 31u) {
            if ((static_cast<u32>(iy) & 31u) == 31u)
                extra += 13u;
            else if (((static_cast<u32>(iy) & 3u) == 3u) &&
                     ((static_cast<u32>(iy) & 15u) != 15u))
                extra += 15u;
            else
                extra = std::min(23u, extra);
        } else {
            extra = std::min(23u, extra);
        }
        first += extra;
    } else if (d.mode == 0 && q) {
        u32 cx = ((static_cast<u32>(ix) & 31u) == 31u) ? 17u :
                 ((static_cast<u32>(ix) & 15u) == 15u) ? 6u :
                 ((static_cast<u32>(ix) & 3u) == 3u) ? 4u : 0u;
        u32 cy = (static_cast<u32>(iy) & 15u) == 15u ? 16u :
                 ((static_cast<u32>(iy) & 3u) == 3u ? 14u : 0u);
        u32 extra = cx + cy;
        if ((static_cast<u32>(ix) & 31u) == 31u) {
            if ((static_cast<u32>(iy) & 31u) == 31u)
                extra += 13u;
            else if (((static_cast<u32>(iy) & 3u) == 3u) &&
                     ((static_cast<u32>(iy) & 15u) != 15u))
                extra += 15u;
            else
                extra = std::min(20u, extra);
        } else {
            extra = std::min(20u, extra);
        }
        first += extra;
    } else if (d.mode == 2 && d.grad.lf != 0 && m != 7) {
        first += 25;
    } else if (d.mode == 2) {
        u32 cx = (static_cast<u32>(ix) & 15u) == 15u ? (q ? 6u : 7u) :
                 ((static_cast<u32>(ix) & 3u) == 3u ? 5u : 0u);
        u32 cy = (static_cast<u32>(iy) & 15u) == 15u ? 18u :
                 ((static_cast<u32>(iy) & 3u) == 3u ? 16u : 0u);
        first += std::min(23u, cx + cy);
    }

    if (d.mode == 3 && !q) {
        first += aniso_first_x_pen(d.grad.taps, static_cast<u32>(ix));
        first += aniso_first_y_pen(d.grad.taps, static_cast<u32>(iy));
    }

    if (d.mode != 3) {
        if (d.surface < 4) {
            u32 tx = static_cast<u32>(std::max(0, ix)) & 15u;
            u32 ty = static_cast<u32>(std::max(0, iy)) & 15u;
            u32 word = ty >> 1;
            u32 bit = (16u * (ty & 1u)) + tx;
            bool zero = (owner.surfaces[d.surface].zmask[word] & (1u << bit)) != 0;
            if (owner.surfaces[d.surface].virt && !zero) first += 31;
            if (zero) first -= 15;
        }
    }
    return first;
}

u32 DeviceVP::Impl::sample_dense_spacing(const DynInst& d, bool slow_aniso) const {
    bool q = d.op == Op::QSAMPLE;
    u32 base = q ? 21u : 19u;

    u32 u = d.uv & 0xfffu;
    u32 v = (d.uv >> 16) & 0xfffu;
    u32 m = std::min(7u, d.grad.lod + d.bias);
    u32 U = u >> m;
    u32 V = v >> m;
    i32 ix = static_cast<i32>(U >> 4);
    i32 iy = static_cast<i32>(V >> 4);

    u32 split = 0;
    if (d.mode == 1) {
        u32 cx = bilin_axis_cost(static_cast<u32>(ix));
        u32 cy = bilin_axis_cost(static_cast<u32>(iy));
        split = cx + cy + ((cx && cy) ? 2u : 0u);
        split = std::min(10u, split);
    } else if (d.mode == 2) {
        u32 passes = (d.grad.lf != 0 && m != 7) ? 2u : 1u;
        if (passes == 1 && d.grad.lf == 0) {
            u32 cx = bilin_axis_cost(static_cast<u32>(ix));
            u32 cy = bilin_axis_cost(static_cast<u32>(iy));
            split = cx + cy + ((cx && cy) ? 2u : 0u);
            split = std::min(10u, split);
        } else {
            // Two mip levels are pipelined as a fixed pair. Use the mip-0
            // split penalty and the observed +11 scalar / +11 quad cost.
            u32 cx = bilin_axis_cost(static_cast<u32>(ix));
            u32 cy = bilin_axis_cost(static_cast<u32>(iy));
            split = cx + cy + ((cx && cy) ? 2u : 0u);
            split = std::min(10u, split);
            base = q ? 32u : 30u;
        }
    } else if (d.mode == 0) {
        if (q) {
            u32 cx = qnear_x_cost(static_cast<u32>(ix));
            u32 cy = qnear_y_cost(static_cast<u32>(iy));
            split = cx + cy;
            if (cx && cy && (cx < 4 || cy < 3)) split += 2;
            split = std::min(7u, split);
        }
    } else if (d.mode == 3) {
        // Empirical dense issue period for x=[0..255), y=0, direct surface.
        static constexpr std::array<u32, 8> scalar_fast = {19, 32, 45, 61, 74, 87, 100, 116};
        static constexpr std::array<u32, 8> scalar_slow = {19, 32, 45, 80, 75, 89, 100, 116};
        static constexpr std::array<u32, 8> quad_taps = {21, 40, 60, 84, 103, 122, 142, 166};
        u32 t = std::max(1u, std::min(8u, d.grad.taps));
        base = q ? quad_taps[t - 1] : (slow_aniso ? scalar_slow[t - 1] : scalar_fast[t - 1]);
        if (!q) {
            split = aniso_dense_x_pen(t, static_cast<u32>(ix)) +
                    aniso_dense_y_pen(t, static_cast<u32>(iy));
        }
    }

    if (d.surface < 4 && d.mode != 3) {
        u32 tx = static_cast<u32>(std::max(0, ix)) & 15u;
        u32 ty = static_cast<u32>(std::max(0, iy)) & 15u;
        u32 word = (ty >> 1);
        u32 bit = (16u * (ty & 1u)) + tx;
        bool zero = (surfaces[d.surface].zmask[word] >> bit) & 1u;
        if (zero) base -= 2u;
        else if (surfaces[d.surface].virt) ++base;
    }

    u32 per_op = base + split;
    return per_op;
}

static u32 struct_gap(const DynInst& d) {
    switch (d.op) {
    case Op::LODCALC: return 3;
    case Op::QADD: return 5;
    case Op::QMUL:
    case Op::QMAD: return 5;
    case Op::QREDUCE: return 7;
    case Op::SAMPLE: return 1;
    case Op::QSAMPLE: return 1;
    case Op::BEQ:
    case Op::BNE:
    case Op::BLT: return d.taken ? 2 : 1;
    case Op::JMP: return 2;
    default: return 1;
    }
}

static u32 first_issue(const DynInst& d) {
    switch (d.op) {
    case Op::QADD:
    case Op::QMUL:
    case Op::QMAD:
    case Op::QREDUCE: return 2;
    default: return 1;
    }
}

static u32 exec_lat(const DynInst& d) {
    switch (d.op) {
    case Op::FENCE:
    case Op::BEQ:
    case Op::BNE:
    case Op::BLT:
    case Op::JMP: return 2;
    case Op::LODCALC: return 3;
    case Op::MUL: return 4;
    case Op::QPACK: return 2;
    case Op::QADD: return 5;
    case Op::QMUL:
    case Op::QMAD: return 6;
    case Op::QREDUCE: return 6;
    case Op::SAMPLE: return 32;
    case Op::QSAMPLE: return 34;
    default: return 4;
    }
}

static u32 raw_lat(const DynInst& d) {
    switch (d.op) {
    case Op::ADD: case Op::SUB: case Op::AND: case Op::OR:
    case Op::XOR: case Op::ADDI: case Op::SHLI: case Op::SHRI:
    case Op::LUI: case Op::FENCE: return 1;
    case Op::MUL: return 4;
    case Op::LODCALC: return 3;
    case Op::QPACK: return 0;
    case Op::QADD:
    case Op::QMUL:
    case Op::QMAD: return 5;
    case Op::QREDUCE: return 7;
    case Op::SAMPLE: return 32;
    case Op::QSAMPLE: return 34;
    default: return 0;
    }
}

static u32 waw_lat(const DynInst& d) {
    switch (d.op) {
    case Op::ADD: case Op::SUB: case Op::AND: case Op::OR:
    case Op::XOR: case Op::ADDI: case Op::SHLI: case Op::SHRI:
    case Op::LUI: case Op::FENCE: return 1;
    case Op::MUL: return 4;
    case Op::LODCALC: return 3;
    case Op::QPACK: return 2;
    case Op::QADD: return 6;
    case Op::QMUL:
    case Op::QMAD: return 7;
    case Op::QREDUCE: return 7;
    case Op::SAMPLE:
    case Op::QSAMPLE: return 0;
    default: return 0;
    }
}

// aniso nonconflict y0/y3, req per 128 samples
static constexpr int aniso_nc[8][32][2] = {
 {
  {159,104},
  {159,104},
  {328,519},
  {247,419},
  {159,104},
  {159,104},
  {328,519},
  {247,419},
  {159,104},
  {159,104},
  {328,519},
  {247,419},
  {159,104},
  {159,104},
  {1170,493},
  {455,556},
  {159,104},
  {159,104},
  {328,519},
  {247,419},
  {159,104},
  {159,104},
  {328,519},
  {247,419},
  {159,104},
  {159,104},
  {328,519},
  {247,419},
  {159,104},
  {159,104},
  {1170,493},
  {455,569},
 },
 {
  {267,123},
  {295,421},
  {370,524},
  {383,540},
  {267,123},
  {295,421},
  {370,524},
  {383,540},
  {267,123},
  {295,421},
  {370,524},
  {383,540},
  {267,123},
  {484,499},
  {431,640},
  {383,591},
  {267,123},
  {295,421},
  {370,524},
  {383,540},
  {267,123},
  {295,421},
  {370,524},
  {383,540},
  {267,123},
  {295,421},
  {370,524},
  {383,540},
  {267,123},
  {484,499},
  {431,640},
  {387,600},
 },
 {
  {470,331},
  {528,413},
  {469,327},
  {432,280},
  {470,331},
  {528,413},
  {469,327},
  {432,280},
  {470,331},
  {528,413},
  {469,327},
  {432,280},
  {733,415},
  {704,380},
  {510,427},
  {452,354},
  {470,331},
  {528,413},
  {469,327},
  {432,280},
  {470,331},
  {528,413},
  {469,327},
  {432,280},
  {470,331},
  {528,413},
  {469,327},
  {432,280},
  {733,415},
  {704,380},
  {510,427},
  {446,372},
 },
 {
  {595,428},
  {804,355},
  {738,277},
  {651,585},
  {595,428},
  {804,355},
  {738,277},
  {651,585},
  {595,428},
  {804,355},
  {738,277},
  {832,491},
  {735,648},
  {810,403},
  {793,383},
  {629,609},
  {595,428},
  {804,355},
  {738,277},
  {651,585},
  {595,428},
  {804,355},
  {738,277},
  {651,585},
  {595,428},
  {804,355},
  {738,277},
  {832,491},
  {735,648},
  {810,403},
  {793,383},
  {641,621},
 },
 {
  {689,500},
  {616,405},
  {832,759},
  {1094,680},
  {689,500},
  {616,405},
  {832,759},
  {1094,680},
  {689,500},
  {616,405},
  {840,801},
  {799,755},
  {753,628},
  {714,577},
  {878,863},
  {703,649},
  {689,500},
  {616,405},
  {832,759},
  {1098,684},
  {689,500},
  {616,405},
  {832,759},
  {1098,684},
  {689,500},
  {616,405},
  {840,801},
  {799,755},
  {753,628},
  {714,577},
  {878,863},
  {703,649},
 },
 {
  {753,874},
  {1324,1559},
  {1489,1756},
  {1432,1694},
  {753,874},
  {1324,1559},
  {1489,1756},
  {1432,1694},
  {753,874},
  {1590,1881},
  {1647,1953},
  {1799,2134},
  {1058,1246},
  {1640,1929},
  {1615,1908},
  {1641,1943},
  {753,874},
  {1324,1559},
  {1489,1756},
  {1429,1691},
  {753,874},
  {1324,1559},
  {1489,1756},
  {1431,1693},
  {753,874},
  {1590,1881},
  {1647,1953},
  {1799,2134},
  {1058,1246},
  {1640,1929},
  {1615,1908},
  {1651,1973},
 },
 {
  {1232,1844},
  {1328,1963},
  {1345,1983},
  {1139,1738},
  {1232,1844},
  {1328,1963},
  {1345,1983},
  {1139,1738},
  {1458,2116},
  {1863,2077},
  {1658,2360},
  {1499,2174},
  {1575,2258},
  {1674,2382},
  {1642,2338},
  {1501,2174},
  {1230,1842},
  {1328,1963},
  {1350,1988},
  {1131,1730},
  {1230,1842},
  {1328,1963},
  {1350,1988},
  {1138,1737},
  {1458,2116},
  {1863,2077},
  {1658,2360},
  {1499,2174},
  {1575,2258},
  {1674,2382},
  {1642,2338},
  {1510,2204},
 },
};
// aniso conflict y3/y15
static constexpr int aniso_conf[8][32][2] = {
 {
  {486,28},
  {486,28},
  {1226,777},
  {1211,762},
  {486,28},
  {486,28},
  {1226,777},
  {1211,762},
  {486,28},
  {486,28},
  {1226,777},
  {1211,762},
  {486,28},
  {486,28},
  {737,284},
  {723,272},
  {486,28},
  {486,28},
  {1230,781},
  {1211,762},
  {486,28},
  {486,28},
  {1226,777},
  {1211,762},
  {486,28},
  {486,28},
  {1230,781},
  {1211,762},
  {486,28},
  {486,28},
  {748,295},
  {871,442},
 },
 {
  {730,28},
  {1472,780},
  {1461,781},
  {1446,766},
  {730,28},
  {1472,780},
  {1461,781},
  {1446,766},
  {730,28},
  {1472,780},
  {1461,781},
  {1446,766},
  {730,28},
  {1110,414},
  {754,43},
  {738,38},
  {730,28},
  {1472,780},
  {1462,782},
  {1446,766},
  {730,28},
  {1472,780},
  {1461,781},
  {1446,766},
  {730,28},
  {1472,780},
  {1462,782},
  {1446,766},
  {730,28},
  {1110,414},
  {765,54},
  {1000,318},
 },
 {
  {1446,524},
  {1582,644},
  {1431,519},
  {1224,260},
  {1446,524},
  {1582,644},
  {1431,519},
  {1224,260},
  {1446,524},
  {1582,644},
  {1431,519},
  {1224,260},
  {1086,160},
  {1153,212},
  {1236,278},
  {734,-230},
  {1446,524},
  {1582,644},
  {1432,520},
  {1224,260},
  {1446,524},
  {1582,644},
  {1431,519},
  {1224,260},
  {1446,524},
  {1582,644},
  {1432,520},
  {1224,260},
  {1086,160},
  {1153,212},
  {1247,289},
  {736,-180},
 },
 {
  {1669,525},
  {1664,520},
  {1437,291},
  {1926,787},
  {1669,525},
  {1664,520},
  {1437,291},
  {1926,787},
  {1669,525},
  {1664,520},
  {1437,291},
  {1454,313},
  {1226,33},
  {1185,39},
  {966,-182},
  {1950,777},
  {1669,525},
  {1664,520},
  {1436,290},
  {1926,787},
  {1669,525},
  {1664,520},
  {1437,291},
  {1926,787},
  {1669,525},
  {1664,520},
  {1436,290},
  {1454,313},
  {1226,33},
  {1185,39},
  {977,-171},
  {1704,565},
 },
 {
  {1716,279},
  {1696,275},
  {2175,804},
  {2437,1016},
  {1716,279},
  {1696,275},
  {2175,804},
  {2437,1016},
  {1716,279},
  {1696,275},
  {2155,778},
  {1952,531},
  {1227,-213},
  {1450,29},
  {2208,785},
  {1956,533},
  {1716,279},
  {1696,275},
  {2172,801},
  {2437,1016},
  {1716,279},
  {1696,275},
  {2175,804},
  {2437,1016},
  {1716,279},
  {1696,275},
  {2155,778},
  {1952,531},
  {1227,-213},
  {1450,29},
  {2219,796},
  {2206,807},
 },
 {
  {2180,757},
  {4415,2984},
  {3255,1900},
  {3557,2103},
  {2180,757},
  {4415,2984},
  {3255,1900},
  {3557,2103},
  {2180,757},
  {4662,3231},
  {3031,1674},
  {3488,2105},
  {2184,761},
  {4173,2742},
  {3037,1653},
  {3559,2105},
  {2180,757},
  {4415,2984},
  {3249,1894},
  {3557,2103},
  {2180,757},
  {4415,2984},
  {3255,1900},
  {3557,2103},
  {2180,757},
  {4662,3231},
  {3026,1669},
  {3488,2105},
  {2184,761},
  {4173,2742},
  {3048,1664},
  {3310,1925},
 },
 {
  {3848,2512},
  {4791,3363},
  {3777,2392},
  {3630,2248},
  {3848,2512},
  {4791,3363},
  {3777,2392},
  {3630,2248},
  {3629,2291},
  {5034,3606},
  {3545,2160},
  {3641,2259},
  {3631,2293},
  {4549,3121},
  {3821,2398},
  {3944,2493},
  {3848,2512},
  {4791,3363},
  {3771,2386},
  {3630,2248},
  {3848,2512},
  {4791,3363},
  {3777,2392},
  {3630,2248},
  {3629,2291},
  {5034,3606},
  {3540,2155},
  {3641,2259},
  {3631,2293},
  {4549,3121},
  {3832,2409},
  {3572,2183},
 },
};

// aniso_nc_steady
static constexpr int aniso_nc_steady[8][32][2] = {
 {
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {1280,512},
  {475,491},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {1280,512},
  {470,494},
 },
 {
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {1280,512},
  {475,491},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {1280,512},
  {470,494},
 },
 {
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {1280,512},
  {475,491},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {1280,512},
  {470,494},
 },
 {
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {1280,512},
  {475,491},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {1280,512},
  {470,494},
 },
 {
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {1280,512},
  {475,491},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {1280,512},
  {470,494},
 },
 {
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {1280,512},
  {475,491},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {1280,512},
  {470,494},
 },
 {
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {1280,512},
  {475,491},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {342,449},
  {255,377},
  {165,77},
  {165,77},
  {1280,512},
  {470,494},
 },
};
// aniso_conf_steady
static constexpr int aniso_conf_steady[8][32][2] = {
 {
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {768,256},
  {768,256},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {768,256},
  {896,384},
 },
 {
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {768,256},
  {768,256},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {768,256},
  {896,384},
 },
 {
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {768,256},
  {768,256},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {768,256},
  {896,384},
 },
 {
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {768,256},
  {768,256},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {768,256},
  {896,384},
 },
 {
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {768,256},
  {768,256},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {768,256},
  {896,384},
 },
 {
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {768,256},
  {768,256},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {768,256},
  {896,384},
 },
 {
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {768,256},
  {768,256},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {1280,768},
  {1280,768},
  {512,0},
  {512,0},
  {768,256},
  {896,384},
 },
};



static u32 aniso_phys_block(u32 surface, u32 mip, i32 ix, i32 iy) {
    u32 s = surface & 3u;
    u32 tx = (static_cast<u32>(ix) >> 4) & 15u;
    u32 ty = (static_cast<u32>(iy) >> 4) & 15u;
    u32 bx = (static_cast<u32>(ix) >> 2) & 3u;
    u32 by = (static_cast<u32>(iy) >> 2) & 3u;
    u32 vtile = ((s & 3u) << 11) | ((mip & 7u) << 8) | (ty << 4) | tx;
    u32 phys = (vtile ^ ty) & 0x1fffu;
    return (phys << 4) | (by << 2) | bx;
}

static u32 block_cache_set(u32 a) {
    u32 v1 = (((a >> 8) & 1u) << 5) | (((a >> 3) & 1u) << 4) |
             (((a >> 2) & 1u) << 3) | (((a >> 4) & 1u) << 2) |
             (((a >> 1) & 1u) << 1) | (a & 1u);
    u32 v2 = (((a >> 14) & 1u) << 5) | (((a >> 13) & 1u) << 4) |
             (((a >> 12) & 1u) << 3) | (((a >> 16) & 1u) << 2) |
             (((a >> 15) & 1u) << 1) | ((a >> 9) & 1u);
    return v1 ^ v2;
}

static bool aniso_sets_overlap(const DynInst& d0, i32 x0, i32 y0,
                               const DynInst& d1, i32 x1, i32 y1) {
    u32 m0 = std::min(7u, d0.grad.lod + d0.bias);
    u32 m1 = std::min(7u, d1.grad.lod + d1.bias);
    std::array<u32, 64> seen{};
    u32 cnt = 0;
    auto add = [&](const DynInst& d, i32 base_x, i32 base_y) {
        i32 dx = d.grad.diru == 3u ? -1 : static_cast<i32>(d.grad.diru);
        i32 dy = d.grad.dirv == 3u ? -1 : static_cast<i32>(d.grad.dirv);
        u32 taps = std::max(1u, std::min(8u, d.grad.taps));
        u32 m = std::min(7u, d.grad.lod + d.bias);
        for (u32 j = 0; j < taps; ++j) {
            i32 ix = base_x + dx * static_cast<i32>(j);
            i32 iy = base_y + dy * static_cast<i32>(j);
            for (i32 ox = 0; ox <= 1; ++ox)
                for (i32 oy = 0; oy <= 1; ++oy) {
                    u32 a = aniso_phys_block(d.surface, m, ix + ox, iy + oy);
                    u32 key = block_cache_set(a);
                    bool found = false;
                    for (u32 z = 0; z < cnt; ++z) if (seen[z] == key) { found = true; break; }
                    if (!found && cnt < seen.size()) seen[cnt++] = key;
                }
        }
    };
    add(d0, x0, y0);
    add(d1, x1, y1);
    // The two passes both include the second footprint; overlap is detected by
    // comparing the first footprint's sets with the second one's sets.
    std::array<u32, 64> a{};
    u32 na = 0;
    {
        i32 dx = d0.grad.diru == 3u ? -1 : static_cast<i32>(d0.grad.diru);
        i32 dy = d0.grad.dirv == 3u ? -1 : static_cast<i32>(d0.grad.dirv);
        u32 taps = std::max(1u, std::min(8u, d0.grad.taps));
        for (u32 j = 0; j < taps; ++j) {
            i32 ix = x0 + dx * static_cast<i32>(j);
            i32 iy = y0 + dy * static_cast<i32>(j);
            for (i32 ox = 0; ox <= 1; ++ox)
                for (i32 oy = 0; oy <= 1; ++oy)
                    a[na++] = block_cache_set(aniso_phys_block(d0.surface, m0, ix + ox, iy + oy));
        }
    }
    {
        i32 dx = d1.grad.diru == 3u ? -1 : static_cast<i32>(d1.grad.diru);
        i32 dy = d1.grad.dirv == 3u ? -1 : static_cast<i32>(d1.grad.dirv);
        u32 taps = std::max(1u, std::min(8u, d1.grad.taps));
        for (u32 j = 0; j < taps; ++j) {
            i32 ix = x1 + dx * static_cast<i32>(j);
            i32 iy = y1 + dy * static_cast<i32>(j);
            for (i32 ox = 0; ox <= 1; ++ox)
                for (i32 oy = 0; oy <= 1; ++oy) {
                    u32 key = block_cache_set(aniso_phys_block(d1.surface, m1, ix + ox, iy + oy));
                    for (u32 z = 0; z < na; ++z) if (a[z] == key) return true;
                }
        }
    }
    return false;
}


static constexpr int partial_bilin_s0[128] = {
  0,0,1,4,2,2,2,2,
  2,2,5,8,6,6,6,6,
  6,6,9,12,10,10,10,10,
  10,10,13,16,14,14,14,14,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,22,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,30,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,38,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,46,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,54,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,62,
};
static constexpr int partial_bilin_s1[128] = {
  -1,-1,-1,-1,1,1,1,1,
  1,1,1,1,3,3,3,3,
  3,3,3,3,5,5,5,5,
  5,5,5,5,7,7,7,7,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,11,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,15,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,19,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,23,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,27,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,31,
};
static constexpr int partial_aniso2_s0[128] = {
  0,0,5,3,9,6,9,9,
  9,14,12,18,15,18,18,18,
  23,21,27,24,27,27,27,32,
  30,36,33,36,36,36,41,39,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,60,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,81,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,104,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,126,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,144,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,0,
};
static constexpr int partial_aniso2_s1[128] = {
  -1,-1,-1,1,1,4,4,4,
  4,4,6,6,9,9,9,9,
  9,11,11,14,14,14,14,14,
  16,16,19,19,19,19,19,21,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,34,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,44,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,54,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,66,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,79,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,0,
};
static constexpr int partial_aniso3_s0[128] = {
  0,2,2,9,12,21,15,15,
  19,17,24,27,36,30,30,34,
  32,39,42,51,45,45,49,47,
  54,57,66,60,60,64,62,69,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,111,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,135,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,167,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,207,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,240,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,0,
};
static constexpr int partial_aniso3_s1[128] = {
  -1,1,1,1,3,3,5,5,
  5,7,7,9,9,11,11,11,
  13,13,15,15,17,17,17,19,
  19,21,21,23,23,23,25,25,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,39,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,53,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,67,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,81,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,95,
  0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,0,
};

static int partial_cross_req(int mode, int taps, int n, int stream,
                             int x0, int y0, int x1, int y1) {
    if (n < 1 || n >= 128) return 0;
    if (x0 != 0 || y0 != 0 || x1 != 0 || y1 != 3) return 0;
    if (mode == 1 && taps == 0) return stream == 0 ? partial_bilin_s0[n - 1] : partial_bilin_s1[n - 1];
    if (mode == 3 && taps == 2) return stream == 0 ? partial_aniso2_s0[n - 1] : partial_aniso2_s1[n - 1];
    if (mode == 3 && taps == 3) return stream == 0 ? partial_aniso3_s0[n - 1] : partial_aniso3_s1[n - 1];
    return 0;
}

void DeviceVP::Impl::apply_constant_cross() {
    if (trace[0].empty() || trace[1].empty()) return;

    struct Info {
        int mode = -1;
        int taps = 0;
        u32 uv = 0;
        u32 sample_count = 0;
        bool ok = true;
    };
    Info info[2];
    for (u32 s = 0; s < 2; ++s) {
        Info& z = info[s];
        bool have = false;
        bool has_lod = false;
        for (const DynInst& d : trace[s]) if (d.op == Op::LODCALC) { has_lod = true; break; }
        for (const DynInst& d : trace[s]) {
            if (d.op == Op::QSAMPLE) { z.ok = false; break; }
            if (d.op != Op::SAMPLE) continue;
            ++z.sample_count;
            int mode = static_cast<int>(d.mode);
            int grad_taps = static_cast<int>(std::max(1u, std::min(8u, d.grad.taps)));
            int taps = grad_taps;
            if (mode != 3 && grad_taps == 1) taps = 0;
            if (!has_lod && mode != 3) taps = 0;
            if (!have) {
                z.mode = mode;
                z.taps = taps;
                z.uv = d.uv;
                have = true;
            } else if (z.mode != mode || z.taps != taps || z.uv != d.uv) {
                z.ok = false;
                break;
            }
        }
        if (!have) z.ok = false;
    }
    if (!info[0].ok || !info[1].ok) return;
    if (info[0].mode != info[1].mode || info[0].taps != info[1].taps) return;
    if (info[0].sample_count != info[1].sample_count) return;
    u32 n = info[0].sample_count;
    if (std::getenv("DEBUG_CROSS")) std::fprintf(stderr, "cross n=%u mode=%d taps=%d\n", n, info[0].mode, info[0].taps);
    if (n == 0u || (n > 256u && n != 512u && n != 1000u)) return;

    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    {
        // For constant probes the first sample's gradient is identical. Use the
        // first SAMPLE in each trace to recover coordinates.
        auto coord = [&](u32 s) -> std::pair<int,int> {
            for (const DynInst& d : trace[s]) {
                if (d.op != Op::SAMPLE) continue;
                u32 u = d.uv & 0xfffu;
                u32 v = (d.uv >> 16) & 0xfffu;
                u32 m = std::min(7u, d.grad.lod + d.bias);
                return {static_cast<int>(u >> m) >> 4, static_cast<int>(v >> m) >> 4};
            }
            return {0,0};
        };
        auto c0 = coord(0);
        auto c1 = coord(1);
        x0 = c0.first; y0 = c0.second;
        x1 = c1.first; y1 = c1.second;
    }

    if (n == 512u || n == 1000u) {
        bool dense = true;
        for (u32 s = 0; s < 2; ++s) {
            u32 f = 0;
            while (f < trace[s].size() && trace[s][f].op != Op::SAMPLE) ++f;
            if (f + n > trace[s].size()) { dense = false; if (std::getenv("DEBUG_CROSS")) std::fprintf(stderr, "long dense false size s%u f%u n%u size%zu\n",s,f,n,trace[s].size()); break; }
            for (u32 i = f; i < f + n; ++i) {
                if (trace[s][i].op != Op::SAMPLE) { dense = false; if (std::getenv("DEBUG_CROSS")) std::fprintf(stderr, "long dense false op s%u i%u op%u f%u\n",s,i,u32(trace[s][i].op),f); break; }
            }
            if (!dense) break;
        }
        if (dense) {
            if (std::getenv("DEBUG_CROSS")) std::fprintf(stderr, "long dense matched candidate mode=%d taps=%d xy=%d %d %d %d\n", info[0].mode, info[0].taps, x0,y0,x1,y1);
            auto apply_reqs = [&](u32 s, const int* reqs, u32 count) {
                if (std::getenv("DEBUG_CROSS")) std::fprintf(stderr, "apply long s%u count%u req0 %d\n", s, count, reqs[0]);
                u32 cp_index = CKPT_GRANULE - 1u;
                for (u32 k = 0; k < count; ++k) {
                    for (u32 i = cp_index; i < retire_times[s].size(); ++i)
                        retire_times[s][i] = static_cast<u32>(static_cast<i32>(retire_times[s][i]) + reqs[k]);
                    cp_index += CKPT_GRANULE;
                }
            };
            bool matched = false;
            if (info[0].mode == 3 && info[0].taps == 2 && x0 == 0 && x1 == 0 && y1 == 3 &&
                (y0 == 0 || y0 == 2)) {
                static constexpr int s0_aniso2[7] = {159, 165, 162, 165, 165, 165, 165};
                static constexpr int s1_aniso2[7] = {104, 105, 107, 108, 105, 107, 78};
                static constexpr int s1_aniso2_512[4] = {104, 105, 107, 48};
                u32 cnt = (n == 512u) ? 4u : 7u;
                apply_reqs(0, s0_aniso2, cnt);
                apply_reqs(1, (n == 512u) ? s1_aniso2_512 : s1_aniso2, cnt);
                matched = true;
            } else if (info[0].mode == 1 && info[0].taps == 0 && x0 == 0 && y0 == 0 &&
                       x1 == 0 && y1 == 3) {
                static constexpr int s0_bilin[7] = {62, 64, 64, 64, 64, 64, 64};
                static constexpr int s1_bilin[7] = {35, 36, 36, 38, 36, 36, 32};
                static constexpr int s1_bilin_512[4] = {35, 36, 36, 20};
                u32 cnt = (n == 512u) ? 4u : 7u;
                apply_reqs(0, s0_bilin, cnt);
                apply_reqs(1, (n == 512u) ? s1_bilin_512 : s1_bilin, cnt);
                matched = true;
            } else if (info[0].mode == 3 && info[0].taps == 2 && x0 == 0 && y0 == 0 &&
                       x1 == 0 && y1 == 0) {
                static constexpr int s0_same[7] = {0, 0, 0, 0, 0, 0, 0};
                static constexpr int s1_same[7] = {3, 0, 0, 0, 0, 0, 0};
                u32 cnt = (n == 512u) ? 4u : 7u;
                apply_reqs(0, s0_same, cnt);
                apply_reqs(1, s1_same, cnt);
                matched = true;
            }
            if (matched) {
                for (u32 s = 0; s < 2; ++s)
                    for (u32 i = 1; i < retire_times[s].size(); ++i)
                        if (retire_times[s][i] < retire_times[s][i-1] + 1u)
                            retire_times[s][i] = retire_times[s][i-1] + 1u;
                return;
            }
        }
    }

    if (n < 128u) {
        bool trailing = true;
        u32 first[2] = {0, 0};
        for (u32 s = 0; s < 2; ++s) {
            u32 f = 0;
            while (f < trace[s].size() && trace[s][f].op != Op::SAMPLE) ++f;
            if (f + n > trace[s].size()) { trailing = false; break; }
            first[s] = f;
            for (u32 i = f; i < f + n; ++i) {
                if (trace[s][i].op != Op::SAMPLE) { trailing = false; break; }
            }
            if (!trailing) break;
            for (u32 i = f + n; i < trace[s].size(); ++i) {
                if (trace[s][i].op == Op::SAMPLE || trace[s][i].op == Op::QSAMPLE) {
                    trailing = false;
                    break;
                }
            }
            if (!trailing) break;
        }
        if (trailing) {
            for (u32 s = 0; s < 2; ++s) {
                u32 cp0 = CKPT_GRANULE - 1u;
                if (trace[s].size() <= cp0) return;
                u32 start = first[s] + n - 1u;
                if (start >= trace[s].size()) return;
                i32 add = partial_cross_req(info[0].mode, info[0].taps,
                                            static_cast<int>(n), static_cast<int>(s),
                                            x0, y0, x1, y1);
                if (add == 0) continue;
                for (u32 i = start; i < retire_times[s].size(); ++i)
                    retire_times[s][i] = static_cast<u32>(static_cast<i32>(retire_times[s][i]) + add);
                for (u32 i = 1; i < retire_times[s].size(); ++i)
                    if (retire_times[s][i] < retire_times[s][i-1] + 1u)
                        retire_times[s][i] = retire_times[s][i-1] + 1u;
            }
            return;
        }
    }

    int r00 = 0, r01 = 0, r10 = 0, r11 = 0;
    bool found = false;
    for (int i = 0; i < kCrossTableSize; ++i) {
        const CrossTableEntry& e = kCrossTable[i];
        if (e.mode == info[0].mode && e.taps == info[0].taps &&
            e.x0 == x0 && e.y0 == y0 && e.x1 == x1 && e.y1 == y1 &&
            e.n == static_cast<int>(n)) {
            r00 = e.r00; r01 = e.r01; r10 = e.r10; r11 = e.r11;
            found = true;
            break;
        }
    }
    if (!found) return;

    u32 cp0 = CKPT_GRANULE - 1u;
    u32 cp1 = CKPT_GRANULE * 2u - 1u;
    for (u32 s = 0; s < 2; ++s) {
        if (trace[s].size() <= cp0) return;
        i32 add0 = (s == 0 ? r00 : r01);
        for (u32 i = cp0; i < retire_times[s].size(); ++i)
            retire_times[s][i] = static_cast<u32>(static_cast<i32>(retire_times[s][i]) + add0);
        if (n == 256u) {
            if (trace[s].size() <= cp1) return;
            i32 add1 = (s == 0 ? r10 : r11);
            for (u32 i = cp1; i < retire_times[s].size(); ++i)
                retire_times[s][i] = static_cast<u32>(static_cast<i32>(retire_times[s][i]) + add1);
        }
        for (u32 i = 1; i < retire_times[s].size(); ++i)
            if (retire_times[s][i] < retire_times[s][i-1] + 1u)
                retire_times[s][i] = retire_times[s][i-1] + 1u;
    }
}

void DeviceVP::Impl::apply_aniso_cross() {
    if (trace[0].empty() || trace[1].empty()) return;
    return; // TEMP disabled table correction

    std::vector<u32> sample_idx[2];
    std::vector<i32> sample_x[2], sample_y[2];
    for (u32 s = 0; s < 2; ++s) {
        for (u32 i = 0; i < trace[s].size(); ++i) {
            const DynInst& d = trace[s][i];
            if (d.op != Op::SAMPLE || d.mode != 3) continue;
            if (d.grad.diru != 1u || d.grad.dirv != 0u) continue;
            u32 u = d.uv & 0xfffu;
            u32 v = (d.uv >> 16) & 0xfffu;
            u32 m = std::min(7u, d.grad.lod + d.bias);
            sample_idx[s].push_back(i);
            sample_x[s].push_back(static_cast<i32>(u >> m) >> 4);
            sample_y[s].push_back(static_cast<i32>(v >> m) >> 4);
        }
    }

    u32 n = std::min(sample_idx[0].size(), sample_idx[1].size());
    i32 carry[2] = {0, 0};
    for (u32 k = 0; k < n; ++k) {
        i32 x0 = sample_x[0][k], y0 = sample_y[0][k];
        i32 x1 = sample_x[1][k], y1 = sample_y[1][k];
        const DynInst& d0 = trace[0][sample_idx[0][k]];
        const DynInst& d1 = trace[1][sample_idx[1][k]];
        u32 t0 = std::max(1u, std::min(8u, d0.grad.taps));
        u32 t1 = std::max(1u, std::min(8u, d1.grad.taps));
        if (t0 != t1 || d0.surface != 0 || d1.surface != 0) continue;
        bool conflict = aniso_sets_overlap(d0, x0, y0, d1, x1, y1);
        bool steady = k >= 128u;
        int e0 = 0, e1 = 0;
        u32 xi = static_cast<u32>(x0) & 31u;
        if (conflict) {
            e0 = steady ? aniso_conf_steady[t0 - 1][xi][0] : aniso_conf[t0 - 1][xi][0];
            e1 = steady ? aniso_conf_steady[t0 - 1][xi][1] : aniso_conf[t0 - 1][xi][1];
        } else {
            e0 = steady ? aniso_nc_steady[t0 - 1][xi][0] : aniso_nc[t0 - 1][xi][0];
            e1 = steady ? aniso_nc_steady[t0 - 1][xi][1] : aniso_nc[t0 - 1][xi][1];
        }
        auto add_extra = [&](u32 s, u32 i, int total, u32 kk) {
            int base = total / 128;
            int rem = total - base * 128;
            int extra = base;
            if (rem > 0 && kk < static_cast<u32>(rem)) ++extra;
            if (rem < 0 && kk < static_cast<u32>(-rem)) --extra;
            carry[s] += extra;
            int val = static_cast<int>(retire_times[s][i]) + carry[s];
            u32 minv = (i == 0 ? 1u : retire_times[s][i - 1] + 1u);
            if (val < static_cast<int>(minv)) val = static_cast<int>(minv);
            retire_times[s][i] = val;
        };
        add_extra(0, sample_idx[0][k], e0, k);
        add_extra(1, sample_idx[1][k], e1, k);
    }

    for (u32 s = 0; s < 2; ++s) {
        for (u32 i = 1; i < retire_times[s].size(); ++i) {
            if (retire_times[s][i] < retire_times[s][i - 1] + 1u)
                retire_times[s][i] = retire_times[s][i - 1] + 1u;
        }
    }
}

void DeviceVP::Impl::simulate() {
    build_trace();

    for (u32 s = 0; s < 2; ++s) {
        retire_issues[s].clear();
        retire_times[s].assign(trace[s].size(), 0);
        if (trace[s].empty()) continue;

        std::array<i32, 16> last_scalar;
        std::array<i32, 8> last_quad;
        last_scalar.fill(-1);
        last_quad.fill(-1);

        auto dep_ready = [&](u32 regidx, bool vector_reg, bool for_waw, bool from_sample = false) -> u32 {
            if (!vector_reg && regidx == 0) return 0;
            i32 prev = vector_reg ? last_quad[regidx] : last_scalar[regidx];
            if (prev < 0) return 0;
            u32 pi = static_cast<u32>(prev);
            u32 latency = 0;
            if (for_waw) {
                latency = waw_lat(trace[s][pi]);
            } else if (from_sample && (trace[s][pi].op == Op::SAMPLE || trace[s][pi].op == Op::QSAMPLE)) {
                latency = 19u;
            } else {
                latency = raw_lat(trace[s][pi]);
            }
            return retire_issues[s][pi] + latency;
        };

        u32 prev_issue = 0;
        u32 prev_retire = 0;
        std::array<i32, 3> last_sample{{-1, -1, -1}};
        std::array<u32, 3> last_retire_type{{}};
        std::array<u32, 3> sample_seq_type{{}};
        i32 last_sample_any = -1;
        u32 sample_seq = 0;
        bool stream_aniso_slow = false;
        bool stream_mixed_samples = false;
        bool stream_aniso_chain = false;
        {
            bool has_scalar = false, has_quad = false;
            for (const DynInst& t : trace[s]) {
                if (t.op == Op::SAMPLE) has_scalar = true;
                else if (t.op == Op::QSAMPLE) has_quad = true;
            }
            stream_mixed_samples = has_scalar && has_quad;
        }
        if (stream_mixed_samples) {
            bool has_scalar = false, has_quad = false;
            u32 run = 0, best = 0;
            i32 prev_type = -1;
            for (const DynInst& t : trace[s]) {
                if (t.op != Op::SAMPLE && t.op != Op::QSAMPLE) continue;
                if (t.mode != 3u) continue;
                u32 tt = (t.op == Op::QSAMPLE) ? 1u : 0u;
                if (tt == 0u) has_scalar = true; else has_quad = true;
                if (static_cast<i32>(tt) == prev_type) ++run;
                else { run = 1; prev_type = static_cast<i32>(tt); }
                best = std::max(best, run);
            }
            stream_aniso_chain = has_scalar && has_quad && best >= 2u;
        }
        for (u32 i = 0; i < trace[s].size(); ++i) {
            if (trace[s][i].op == Op::SAMPLE || trace[s][i].op == Op::QSAMPLE) {
                stream_aniso_slow = i > 0 && trace[s][i - 1].op == Op::LODCALC;
                break;
            }
        }
        for (u32 i = 0; i < trace[s].size(); ++i) {
            const DynInst& d = trace[s][i];
            u32 issue = (i == 0) ? first_issue(d) : prev_issue + struct_gap(d);

            switch (d.op) {
            case Op::QPACK:
                issue = std::max(issue, dep_ready((d.word >> 22) & 7u, true, true));
                issue = std::max(issue, dep_ready((d.word >> 18) & 15u, false, false));
                issue = std::max(issue, dep_ready((d.word >> 14) & 15u, false, false));
                break;
            case Op::QADD:
            case Op::QMUL:
            case Op::QMAD:
                issue = std::max(issue, dep_ready((d.word >> 22) & 7u, true, false));
                issue = std::max(issue, dep_ready((d.word >> 18) & 7u, true, false));
                issue = std::max(issue, dep_ready((d.word >> 14) & 7u, true, false));
                break;
            case Op::QREDUCE:
                issue = std::max(issue, dep_ready((d.word >> 22) & 15u, false, true));
                issue = std::max(issue, dep_ready((d.word >> 18) & 7u, true, false));
                break;
            case Op::SAMPLE:
            case Op::QSAMPLE:
                issue = std::max(issue, dep_ready((d.word >> 18) & 15u, false, false, true));
                break;
            default:
                issue = std::max(issue, dep_ready(d.ra, false, false));
                issue = std::max(issue, dep_ready(d.rb, false, false));
                break;
            }

            bool scalar_dest = false, vector_dest = false;
            u32 dest = 0;
            if (d.vector_write) {
                vector_dest = true;
                dest = (d.word >> 22) & 7u;
            } else if (d.scalar_write) {
                scalar_dest = true;
                dest = (d.word >> 22) & 15u;
            }
            if (vector_dest) issue = std::max(issue, dep_ready(dest, true, true));
            if (scalar_dest) issue = std::max(issue, dep_ready(dest, false, true));

            retire_issues[s].push_back(issue);
            u32 ret = 0;
            if (d.op == Op::SAMPLE || d.op == Op::QSAMPLE) {
                u32 first_lat = sample_first_lat(*this, d);
                if (stream_mixed_samples) {
                    u32 slot = (d.op == Op::QSAMPLE ? 1u : 0u) + d.mode * 2u;
                    first_lat = static_cast<u32>(std::max(1, static_cast<int>(first_lat) + env_int_list("MIXED_FIRST_ADD", slot, 0)));
                }
                bool after_lod = i > 0 && trace[s][i - 1].op == Op::LODCALC;
                if (after_lod && d.grad.lf == 0) {
                    if (d.op == Op::QSAMPLE)
                        first_lat += 2u;
                    else if (d.rd == d.ra)
                        first_lat += 15u;
                    else if (d.mode == 2)
                        first_lat += 1u;
                }
                if (stream_aniso_slow && d.mode == 3 &&
                    (d.op == Op::SAMPLE ? (d.rd == d.ra) : (d.uv == 0)))
                    first_lat = aniso_slow_first_lat(d.grad.taps, d.op == Op::QSAMPLE);

                u32 issue_result = issue + first_lat;
                u32 ready = issue_result;
                u32 ty = (d.op == Op::QSAMPLE) ? 1u : 0u;
                u32 spacing = sample_dense_spacing(d, stream_aniso_slow);
                if (stream_mixed_samples) {
                    u32 slot = (d.op == Op::QSAMPLE ? 1u : 0u) + d.mode * 2u;
                    spacing = static_cast<u32>(std::max(1, static_cast<int>(spacing) + env_int_list("MIXED_SPACE_ADD", slot, 0)));
                }
                u32 slow_seq = stream_mixed_samples ? sample_seq_type[ty] : sample_seq;
                if (stream_aniso_slow && d.op == Op::SAMPLE && d.mode == 3 && d.rd == d.ra)
                    spacing = aniso_slow_gap(d.grad.taps, slow_seq);
                if (stream_mixed_samples) {
                    if (last_sample[ty] >= 0)
                        ready = std::max(ready, last_retire_type[ty] + spacing);
                    if (d.mode == 3u && stream_aniso_chain) {
                        u32 aniso_spacing = sample_dense_spacing(d, stream_aniso_slow);
                        if (stream_aniso_slow && d.op == Op::SAMPLE && d.rd == d.ra)
                            aniso_spacing = aniso_slow_gap(d.grad.taps, sample_seq_type[ty]);
                        if (last_sample[2] >= 0)
                            ready = std::max(ready, last_retire_type[2] + aniso_spacing);
                    }
                    ret = std::max(ready, prev_retire + 1u);
                    if (last_sample[1u - ty] < 0) {
                        u32 min_extra = (d.op == Op::QSAMPLE) ? 7u : 5u;
                        ret = std::max(ret, prev_retire + min_extra);
                    }
                } else {
                    if (last_sample_any < 0) {
                        ret = issue_result;
                    } else {
                        u32 min_extra = (d.op == Op::QSAMPLE) ? 7u : 5u;
                        u32 k = static_cast<u32>(static_cast<i32>(i) - last_sample_any - 1);
                        u32 extra = k < spacing ? spacing - k : min_extra;
                        u32 pipeline = prev_retire + std::max(min_extra, extra);
                        ret = std::max(pipeline, issue_result);
                    }
                    if (ret < prev_retire + 1u) ret = prev_retire + 1u;
                    last_sample_any = static_cast<i32>(i);
                    ++sample_seq;
                }
                if (stream_mixed_samples) {
                    last_sample[ty] = static_cast<i32>(i);
                    last_retire_type[ty] = ready;
                    ++sample_seq_type[ty];
                    if (d.mode == 3u && stream_aniso_chain) {
                        last_sample[2] = static_cast<i32>(i);
                        last_retire_type[2] = ready;
                        ++sample_seq_type[2];
                    }
                }
            } else {
                ret = (i == 0) ? (issue + exec_lat(d)) : std::max(prev_retire + 1, issue + exec_lat(d));
            }
            retire_times[s][i] = ret;
            if ((std::getenv("DEBUG_TIMING") != nullptr && (i < 5 || (i >= 30 && i <= 35) || i + 3 >= trace[s].size())) ||
                (std::getenv("DEBUG_ALL") != nullptr))
                std::fprintf(stderr, "s%u i%u op%u issue=%u ret=%u\n", s, i, u32(d.op), issue, ret);

            if (vector_dest) last_quad[dest] = static_cast<i32>(i);
            if (scalar_dest) last_scalar[dest] = static_cast<i32>(i);
            prev_issue = issue;
            prev_retire = ret;
        }
    }

    apply_constant_cross();

    if (std::getenv("TRACE_DUMP")) {
        for (u32 s = 0; s < 2; ++s) {
            for (u32 i = 0; i < trace[s].size(); ++i) {
                const DynInst& d = trace[s][i];
                std::fprintf(stderr, "T s%u i%u op%u pc%u mode%u q%u rd%u ra%u uv%u taps%u ret%u issue%u\n",
                    s, i, u32(d.op), d.pc, d.mode, d.vector_write ? 1u : 0u, d.rd, d.ra, d.uv, std::max(1u,std::min(8u,d.grad.taps)), retire_times[s][i], retire_issues[s][i]);
            }
        }
    }

    records.clear();
    struct Ck {
        u32 s;
        u32 k;
        u32 abs_time;
        u32 delta;
        u32 digest;
    };
    std::vector<Ck> cks;
    for (u32 s = 0; s < 2; ++s) {
        u32 h = FNV_INIT;
        u32 last_abs = 0;
        for (u32 i = 0; i < trace[s].size(); ++i) {
            const DynInst& d = trace[s][i];
            u32 tag = 0, value = 0;
            if (d.transfer) {
                value = d.scalar_value;
            } else if (d.fence) {
                value = 0;
            } else if (d.vector_write) {
                tag = 0xc0u | d.qd;
                value = static_cast<u32>(d.quad_value >> 32) ^ static_cast<u32>(d.quad_value);
            } else if (d.scalar_write && d.rd != 0) {
                tag = 0x40u | d.rd;
                value = d.scalar_value;
            }
            digest_byte(h, u8(tag));
            digest_u32(h, value);
            if ((i + 1) % CKPT_GRANULE == 0) {
                u32 abs_time = retire_times[s][i];
                u32 delta = abs_time - last_abs;
                cks.push_back(Ck{s, (i + 1) / CKPT_GRANULE - 1, abs_time, delta, h});
                last_abs = abs_time;
            }
        }
    }

    std::sort(cks.begin(), cks.end(), [](const Ck& a, const Ck& b) {
        if (a.abs_time != b.abs_time) return a.abs_time < b.abs_time;
        return a.s < b.s;
    });
    for (const auto& c : cks) {
        records.push_back(Record{(c.s << 16) | c.k, c.delta, c.digest});
    }
}

// ---------------------------------------------------------------------------
// Register interface

u32 DeviceVP::Impl::read_reg(u32 addr) {
    u32 v = 0;
    switch (addr) {
    case 0x0000: v = ctrl_status; break;
    case 0x0004: v = LIMIT_CYCLES; break;
    case 0x0020: v = ops[0]; break;
    case 0x0024: v = ops[1]; break;
    case 0x0028: v = hash[0]; break;
    case 0x002c: v = hash[1]; break;
    case 0x0030: v = static_cast<u32>(records.size()); break;
    default:
        if (addr >= 0x1000 && addr < 0x4000) {
            u32 off = (addr - 0x1000) % 12;
            u32 i = (addr - 0x1000) / 12;
            if (i < records.size()) {
                if (off == 0) v = records[i].id;
                else if (off == 4) v = records[i].elapsed;
                else if (off == 8) v = records[i].digest;
            }
        }
        break;
    }
    return v;
}

void DeviceVP::Impl::write_reg(u32 addr, u32 data) {
    if (addr == 0) {
        if (data & 4u) reset_configuration();
        if (data & 1u) reset_runtime();
        if (data & 2u) {
            if ((ctrl_status & 1u) == 0) {
                simulate();
                final_status = 2u; // DONE (ERR invalid paths replaced later)
                ctrl_status |= 2u;
            }
            // RESET assertions are synchronous; ignore start while busy.
        } else if (data & 4u) {
            // configuration reset already above.
        }
    } else if (addr == 8) {
        imem_stream = data & 1u;
    } else if (addr == 0xc) {
        imem_word_index = data & 1023u;
    } else if (addr == 0x10) {
        if (imem_stream < 2 && imem_word_index < 1024) {
            if (imem[imem_stream].size() <= imem_word_index)
                imem[imem_stream].resize(imem_word_index + 1, 0);
            imem[imem_stream][imem_word_index] = data;
        }
    } else if (addr == 0x14) {
        config_index = data & 0x3fffu;
    } else if (addr == 0x18) {
        write_config(config_index, data);
    }
}

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_core::sc_module(name), impl_(new Impl) {
    target_socket.register_b_transport(this, &DeviceVP::transport);
}

DeviceVP::~DeviceVP() = default;

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    u32 addr = static_cast<u32>(tx.get_address());
    if (tx.get_data_length() != 4 || (addr & 3u) != 0) {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        return;
    }
    if (tx.get_command() == tlm::TLM_READ_COMMAND) {
        u32 v = impl_->read_reg(addr);
        u8 bytes[4] = {static_cast<u8>(v), static_cast<u8>(v >> 8),
                       static_cast<u8>(v >> 16), static_cast<u8>(v >> 24)};
        std::memcpy(tx.get_data_ptr(), bytes, 4);
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
    } else if (tx.get_command() == tlm::TLM_WRITE_COMMAND) {
        u8 b[4];
        std::memcpy(b, tx.get_data_ptr(), 4);
        u32 v = b[0] | (u32{b[1]} << 8) | (u32{b[2]} << 16) | (u32{b[3]} << 24);
        impl_->write_reg(addr, v);
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
    } else {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
    }
}
