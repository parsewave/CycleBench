#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace vp {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i8 = std::int8_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;

constexpr u32 CYCLE_LIMIT = 262144;
constexpr u32 MAX_CKPTS = 1024;
constexpr u32 FNV_INIT = 0x811c9dc5U;
constexpr u32 FNV_PRIME = 0x01000193U;

enum Opcode : u32 {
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

enum SampleMode : u32 {
    MODE_NEAR = 0,
    MODE_BILIN = 1,
    MODE_TRILIN = 2,
    MODE_ANISO = 3,
};

inline u32 fnv_step(u32 h, u8 tag, u32 val) {
    auto byte_step = [&](u8 b) {
        h = (h ^ b) * FNV_PRIME;
    };
    byte_step(tag);
    byte_step(u8(val & 0xffU));
    byte_step(u8((val >> 8) & 0xffU));
    byte_step(u8((val >> 16) & 0xffU));
    byte_step(u8((val >> 24) & 0xffU));
    return h;
}

inline i32 sign_extend(u32 val, int bits) {
    u32 mask = (1U << bits) - 1U;
    val &= mask;
    u32 sign = 1U << (bits - 1);
    if (val & sign) return i32(val | ~mask);
    return i32(val);
}

struct Checkpoint {
    u32 stream = 0;
    u32 stream_idx = 0;
    u32 delta_cyc = 0;
    u32 digest = 0;
};

struct ConfigSpace {
    std::array<u32, 4> surf{};
    std::array<std::array<u32, 8>, 4> zmask{};
    std::array<u8, 8192> ptmap_custom{};
    std::array<u16, 8192> ptmap_val{};

    void reset_config() {
        surf.fill(0);
        for (auto& zm : zmask) zm.fill(0);
        ptmap_custom.fill(0);
        ptmap_val.fill(0);
    }

    bool is_virt(u32 s) const { return (surf[s & 3] & 1U) != 0; }
    bool is_clamp(u32 s) const { return (surf[s & 3] & 2U) != 0; }

    u32 bound_coord(u32 s, u32 m, i32 c) const {
        i32 dim = 256 >> (m & 7);
        if (is_clamp(s)) {
            if (c < 0) return 0;
            if (c >= dim) return u32(dim - 1);
            return u32(c);
        }
        return u32(c & (dim - 1));
    }

    bool is_zmasked(u32 s, u32 tx, u32 ty) const {
        u32 w = (ty >> 1) & 7U;
        u32 bit = 16U * (ty & 1U) + (tx & 15U);
        return ((zmask[s & 3][w] >> bit) & 1U) != 0;
    }

    u32 lookup_ptmap(u32 vtile) const {
        vtile &= 0x1fffU;
        if (ptmap_custom[vtile]) return ptmap_val[vtile] & 0x1fffU;
        u32 ty = (vtile >> 4) & 0xfU;
        return (vtile ^ ty) & 0x1fffU;
    }

    static u32 make_vtile(u32 s, u32 m, u32 ty, u32 tx) {
        return ((s & 3U) << 11) | ((m & 7U) << 8) | ((ty & 0xfU) << 4) | (tx & 0xfU);
    }

    static u32 dir_key(u32 vtile) {
        return (vtile >> 6) & 0x7fU;
    }

    static u32 phys_block_addr(u32 phys_tile, u32 bx, u32 by) {
        return ((phys_tile & 0x1fffU) << 4) | ((by & 3U) << 2) | (bx & 3U);
    }

    static u32 l1_set(u32 a) {
        u32 left = (((a >> 8) & 1U) << 5) | (((a >> 2) & 3U) << 3) |
                   (((a >> 4) & 1U) << 2) | (a & 3U);
        u32 right = (((a >> 12) & 7U) << 3) | (((a >> 15) & 3U) << 1) |
                    ((a >> 9) & 1U);
        return (left ^ right) & 0x3fU;
    }

    static u32 l1_tag(u32 a) {
        return (((a >> 9) & 0xffU) << 3) | ((a >> 5) & 7U);
    }

    static u32 sram_bank(u32 a) {
        return ((a & 3U) ^ ((a >> 4) & 3U)) & 3U;
    }

    static std::array<u32, 4> read_block_words(u32 a) {
        std::array<u32, 4> words{};
        for (u32 w = 0; w < 4; ++w) {
            words[w] = u32((((a << 2) | w) * 0x04010201U) + 0x13572468U);
        }
        return words;
    }

    static u8 extract_texel(const std::array<u32, 4>& words, u32 x, u32 y) {
        u32 p = 4U * (y & 3U) + (x & 3U);
        u32 w = p >> 2;
        return u8((words[w] >> (8U * (p & 3U))) & 0xffU);
    }
};

// Two-entry skid buffer (registered: items pushed in cycle t become visible at t+1)
template <typename T>
struct SkidBuffer {
    std::array<T, 2> buf{};
    int head = 0;
    int count = 0;
    int avail = 0;
    bool pushed_this_cycle = false;

    void reset() {
        head = 0;
        count = 0;
        avail = 0;
        pushed_this_cycle = false;
    }
    void begin_cycle() {
        avail = count;
        pushed_this_cycle = false;
    }
    bool can_push() const { return count < 2 && !pushed_this_cycle; }
    bool has_data() const { return avail > 0; }
    const T& front() const { return buf[head]; }
    T& front_mut() { return buf[head]; }

    void push(const T& item) {
        buf[(head + count) & 1] = item;
        ++count;
        pushed_this_cycle = true;
    }
    void pop() {
        head = (head + 1) & 1;
        --count;
        --avail;
    }
    void end_cycle() { pushed_this_cycle = false; }
};

// Generic N-entry FIFO (with optional registered avail snapshot)
template <typename T, int N>
struct Fifo {
    std::array<T, N> buf{};
    int head = 0;
    int count = 0;
    int avail = 0;

    void reset() { head = 0; count = 0; avail = 0; }
    void begin_cycle() { avail = count; }
    bool empty() const { return count == 0; }
    bool has_data() const { return avail > 0; }
    bool full() const { return count == N; }
    int size() const { return count; }
    const T& front() const { return buf[head]; }
    T& front_mut() { return buf[head]; }
    const T& at(int idx) const { return buf[(head + idx) % N]; }
    T& at_mut(int idx) { return buf[(head + idx) % N]; }

    void push(const T& item) {
        buf[(head + count) % N] = item;
        ++count;
    }
    void pop() {
        head = (head + 1) % N;
        --count;
        if (avail > 0) --avail;
    }
};

// Tree-PLRU for power-of-two N entries (N-1 internal node bits)
template <int N>
struct TreePLRU {
    std::array<bool, N> valid{};
    std::array<u16, N> key{};
    std::array<u16, N> val{};
    u32 bits = 0;

    void reset() {
        valid.fill(false);
        key.fill(0);
        val.fill(0);
        bits = 0;
    }

    int find(u16 k) const {
        for (int i = 0; i < N; ++i) {
            if (valid[i] && key[i] == k) return i;
        }
        return -1;
    }

    void touch(int way) {
        int idx = 0;
        int lo = 0, hi = N;
        while (hi - lo > 1) {
            int mid = (lo + hi) >> 1;
            if (way < mid) {
                bits |= (1U << idx); // point away from left -> go right next
                hi = mid;
                idx = 2 * idx + 1;
            } else {
                bits &= ~(1U << idx); // point away from right -> go left next
                lo = mid;
                idx = 2 * idx + 2;
            }
        }
    }

    int alloc_victim() const {
        for (int i = 0; i < N; ++i) {
            if (!valid[i]) return i;
        }
        int idx = 0;
        int lo = 0, hi = N;
        while (hi - lo > 1) {
            int mid = (lo + hi) >> 1;
            bool go_right = ((bits >> idx) & 1U) != 0;
            if (!go_right) {
                hi = mid;
                idx = 2 * idx + 1;
            } else {
                lo = mid;
                idx = 2 * idx + 2;
            }
        }
        return lo;
    }

    void insert(u16 k, u16 v) {
        int hit = find(k);
        if (hit >= 0) {
            val[hit] = v;
            touch(hit);
            return;
        }
        int way = alloc_victim();
        valid[way] = true;
        key[way] = k;
        val[way] = v;
        touch(way);
    }
};

// LODCALC functional calculation
inline u32 compute_lodcalc(u32 ra, u32 rb) {
    auto s16 = [](u32 v) -> i64 {
        u16 x = u16(v & 0xffffU);
        return (x & 0x8000U) ? i64(i32(x | 0xffff0000U)) : i64(x);
    };
    i64 dudx = s16(ra);
    i64 dvdx = s16(ra >> 16);
    i64 dudy = s16(rb);
    i64 dvdy = s16(rb >> 16);

    auto length = [](i64 a, i64 b) -> i64 {
        i64 aa = a < 0 ? -a : a;
        i64 bb = b < 0 ? -b : b;
        i64 mx = std::max(aa, bb);
        i64 mn = std::min(aa, bb);
        return mx + (mn >> 1);
    };

    i64 lx = length(dudx, dvdx);
    i64 ly = length(dudy, dvdy);
    i64 major = std::max(lx, ly);
    i64 minor = std::max<i64>(16, std::min(lx, ly));

    i64 shifted = minor >> 4;
    i64 lg = 0;
    while ((1LL << (lg + 1)) <= shifted) ++lg;
    u32 lod = u32(std::min<i64>(7, lg));
    u32 lf = u32((minor >> lod) & 15);
    u32 taps = u32(std::min<i64>(8, std::max<i64>(1, (major + minor - 1) / minor)));

    i64 gu = (lx >= ly) ? dudx : dudy;
    i64 gv = (lx >= ly) ? dvdx : dvdy;
    auto sign2 = [](i64 g) -> u32 {
        if (g > 0) return 1U;
        if (g < 0) return 3U; // 2-bit two's complement -1
        return 0U;
    };
    u32 dir_u = sign2(gu);
    u32 dir_v = sign2(gv);

    return ((taps & 0xfU) << 11) | ((dir_u & 3U) << 9) | ((dir_v & 3U) << 7) |
           ((lod & 7U) << 4) | (lf & 0xfU);
}

// Sampler request & reply packets across links
struct SampleReq {
    u8 stream = 0;
    u8 slot_id = 0;
    bool is_quad = false;
    u8 surf = 0;
    u8 bias = 0;
    u8 mode = 0;
    u16 u = 0;
    u16 v = 0;
    u16 grad = 0;
};

struct SampleReply {
    u8 slot_id = 0;
    bool is_quad = false;
    u8 lane = 0;
    u16 qdata = 0;
    u32 sdata = 0;
};

} // namespace vp
