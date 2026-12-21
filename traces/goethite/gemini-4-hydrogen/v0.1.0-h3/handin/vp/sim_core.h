#pragma once
#include <array>
#include <cstdint>
#include <vector>

struct TileDesc {
    uint32_t act = 0;
    uint32_t wt = 0;
    uint32_t idx = 0;
    uint32_t out = 0;
    uint8_t h = 0;
    uint8_t w = 0;
    uint8_t k = 0;
    uint8_t ch_grp = 0;
    uint16_t act_row_stride_w = 0;
    uint16_t out_stride_w = 0;
    bool comp = false;
    bool gather = false;
    bool wt_reuse = false;
    bool bypass = false;
    bool direct = false;
    uint8_t post = 0; // 0=PASS, 1=RELU, 2=QUANT
};

struct DmaDesc {
    uint32_t src = 0;
    uint32_t dst = 0;
    uint16_t lines_per_row = 0;
    uint16_t rows = 0;
    uint16_t src_row_stride_lines = 0;
    uint16_t dst_row_stride_lines = 0;
};

struct CkptRecord {
    uint32_t eng = 0;
    uint32_t idx = 0;
    uint32_t delta_cycles = 0;
    uint32_t crc = 0;
};

struct SimModel {
    static constexpr uint32_t MEM_SIZE = 1u << 24;
    static constexpr uint32_t DEFAULT_MAX_CYCLES = 2000000;

    std::vector<uint8_t> mem;

    // Host FIFOs
    std::vector<TileDesc> tile_fifo[2];
    std::vector<DmaDesc> dma_fifo;
    uint32_t max_cycles = DEFAULT_MAX_CYCLES;

    // Results
    uint32_t status = 0; // 1=done, 2=timeout
    uint32_t total_cycles = 0;
    uint32_t ops_retired[3] = {0, 0, 0};
    uint32_t crc_state[3] = {0xffffffffu, 0xffffffffu, 0xffffffffu};
    uint32_t last_ckpt_cycle[3] = {0, 0, 0};
    std::vector<CkptRecord> ckpts;

    SimModel();
    void reset();
    void push_tile(uint32_t eng, const uint32_t words[8]);
    void push_dma(const uint32_t words[5]);
    void run();

    uint32_t report_crc(uint32_t eng) const {
        return ops_retired[eng] ? (crc_state[eng] ^ 0xffffffffu) : 0u;
    }
};
