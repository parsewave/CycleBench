#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace dvp {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i8 = int8_t;
using i32 = int32_t;

constexpr u32 MEM_SIZE = 1u << 24;       // 16 MiB
constexpr u32 CYCLE_CAP = 2000000u;
constexpr u32 CTRL_BASE = 0x10000000u;
constexpr u32 MAX_CKPTS = 192u;
constexpr u32 LINE_BYTES = 32u;
constexpr u32 LINE_WORDS = 8u;

enum WtFmt : u8 { WT_DENSE = 0, WT_COMP = 1 };
enum ActMode : u8 { ACT_STRIDED = 0, ACT_GATHER = 1 };
enum AccMode : u8 { ACC_SHARED = 0, ACC_DIRECT = 1 };
enum PostMode : u8 { POST_PASS = 0, POST_RELU = 1, POST_QUANT = 2 };

struct TileDesc {
    u32 act = 0;
    u32 wt = 0;
    u32 idx = 0;
    u32 out = 0;
    u8 h = 0;
    u8 w = 0;
    u8 k = 0;
    u8 ch_grp = 0;
    u16 act_row_stride_w = 0;
    u16 out_stride_w = 0;
    bool comp = false;
    bool gather = false;
    bool reuse = false;
    bool bypass = false;
    bool direct = false;
    u8 post = 0;

    u32 num_pixels() const { return u32(h) * u32(w); }
    u32 total_taps() const { return u32(h) * u32(w) * u32(k); }
};

struct DmaDesc {
    u32 src = 0;
    u32 dst = 0;
    u16 lines_per_row = 0;
    u16 rows = 0;
    u16 src_row_stride_lines = 0;
    u16 dst_row_stride_lines = 0;
};

struct CkptRecord {
    u32 eng = 0;
    u32 idx = 0;
    u32 delta_cycles = 0;
    u32 crc32 = 0;
};

inline u32 crc32_update_byte(u32 state, u8 byte) {
    state ^= u32(byte);
    for (int i = 0; i < 8; ++i) {
        state = (state >> 1) ^ ((state & 1u) ? 0xedb88320u : 0u);
    }
    return state;
}

inline u32 crc32_update_word(u32 state, u32 word) {
    for (int i = 0; i < 4; ++i) {
        state = crc32_update_byte(state, u8((word >> (8 * i)) & 0xffu));
    }
    return state;
}

inline u32 crc32_finalize(u32 state, bool any_data) {
    return any_data ? (state ^ 0xffffffffu) : 0u;
}

inline u32 postprocess(u32 acc_bits, u8 ch_grp, u8 post) {
    if (post == POST_PASS) return acc_bits;
    i32 bias = i32(ch_grp ^ 0x15u) - 32;
    i32 s = static_cast<i32>(acc_bits + static_cast<u32>(bias));
    if (s < 0) return 0u;
    u32 r = static_cast<u32>(s >> 2);
    if (post == POST_QUANT && r > 255u) r = 255u;
    return r;
}

inline constexpr std::array<i8, 16> RESET_PALETTE = {
    0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8
};

// Address region classification
inline bool is_local_addr(u32 addr) { return addr < 0x002000u; }
inline bool is_backing_addr(u32 addr) { return addr >= 0x002000u && addr < 0x010000u; }
inline bool is_ext_addr(u32 addr) { return addr >= 0x010000u; }
inline u32 local_bank(u32 addr) { return (addr >> 5) & 1u; }
inline u32 cache_set(u32 addr) { return (addr >> 5) & 63u; }
inline u32 cache_bank(u32 addr) { return (addr >> 5) & 1u; }
inline u32 cache_tag(u32 addr) { return (addr >> 11) & 0x1fffu; }
inline u32 ext_bank(u32 addr) { return (addr >> 5) & 3u; }
inline u32 ext_col(u32 addr) { return (addr >> 7) & 127u; }
inline u32 ext_page(u32 addr) { return (addr >> 14) & 0x3ffu; }

} // namespace dvp
