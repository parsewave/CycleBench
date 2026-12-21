#pragma once
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <vector>

namespace dvp {

using U32 = uint32_t;
using U64 = uint64_t;

struct TileDesc {
    U32 act = 0, wt = 0, idx = 0, out = 0;
    U32 h = 0, w = 0, k = 0, ch_grp = 0;
    U32 act_row_stride_w = 0, out_stride_w = 0;
    bool comp = false, gather = false, reuse = false, bypass = false, direct = false;
    U32 post = 0; // 0=PASS, 1=RELU, 2=QUANT
};

struct DmaDesc {
    U32 src = 0, dst = 0;
    U32 lines_per_row = 0, rows = 0;
    U32 src_row_stride_lines = 0, dst_row_stride_lines = 0;
};

struct CkptRecord {
    U32 eng = 0;
    U32 idx = 0;
    U32 delta_cycles = 0;
    U32 crc32 = 0;
};

struct SimCore {
    static constexpr U32 MEM_SIZE = 1u << 24;
    static constexpr U32 DEFAULT_LIMIT = 2000000u;

    std::vector<uint8_t> mem;
    std::deque<TileDesc> tile_fifo[2];
    std::deque<DmaDesc> dma_fifo;

    U32 max_cycles = DEFAULT_LIMIT;
    U32 total_cycles = 0;
    bool done = false;
    bool timeout = false;

    std::array<U32, 3> retired{};
    std::array<U32, 3> crc_state{};
    std::array<U32, 3> last_ckpt_cycle{};
    std::array<U32, 3> ckpt_idx{};
    std::vector<CkptRecord> ckpts;

    SimCore();
    void reset();
    void write_mem(U32 addr, const uint8_t* data, U32 len);
    void push_tile(U32 eng, const uint32_t* words);
    void push_dma(const uint32_t* words);
    void run();

    U32 crc_final(U32 eng) const {
        return retired[eng] ? (crc_state[eng] ^ 0xffffffffu) : 0u;
    }

    static U32 crc_step(U32 state, uint8_t byte) {
        state ^= byte;
        for (int i = 0; i < 8; ++i) {
            state = (state >> 1) ^ ((state & 1u) ? 0xedb88320u : 0u);
        }
        return state;
    }

    // Internal simulation state & step helper
    struct State;
};

} // namespace dvp
