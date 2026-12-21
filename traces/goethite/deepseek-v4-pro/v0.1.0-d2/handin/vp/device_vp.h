#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <array>
#include <cstdint>
#include <deque>
#include <vector>

struct TileDescriptor {
    uint32_t act = 0, wt = 0, idx = 0, out = 0;
    uint32_t h = 0, w = 0, k = 0, ch_grp = 0;
    uint32_t act_row_stride_w = 0, out_stride_w = 0;
    bool comp = false, gather = false, reuse = false, bypass = false, direct = false;
    uint32_t post = 0;
};

struct DmaDescriptor {
    uint32_t src = 0, dst = 0;
    uint32_t lines_per_row = 0, rows = 0;
    uint32_t src_row_stride_lines = 0, dst_row_stride_lines = 0;
};

struct CheckpointRecord {
    uint32_t engine = 0;
    uint32_t index = 0;
    uint32_t cycles = 0;
    uint32_t absolute = 0;
    uint32_t crc = 0;
};

struct DeviceVp : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVp> target_sock{"target_sock"};
    explicit DeviceVp(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);

private:
    static constexpr uint32_t kMemorySize = 1u << 24;
    static constexpr uint32_t kControl = 0x10000000u;
    static constexpr uint32_t kResultAddr = 0x10000100u;
    static constexpr uint32_t kCheckpointAddr = 0x10001000u;
    static constexpr uint32_t kCycleLimit = 2000000u;

    struct Engine {
        std::deque<TileDescriptor> tiles;
        uint32_t retired = 0;
        uint32_t crc_state = 0xffffffffu;
        std::vector<uint32_t> checkpoint_times;
    };

    std::vector<uint8_t> memory_;
    uint32_t max_cycles_ = kCycleLimit;
    uint32_t status_ = 1;
    uint32_t total_cycles_ = 0;
    std::array<uint32_t, 3> counts_{};
    std::array<uint32_t, 3> final_crcs_{};
    std::vector<CheckpointRecord> checkpoints_;
    std::array<Engine, 2> engines_;
    std::deque<DmaDescriptor> dma_queue_;
    std::vector<uint32_t> dma_checkpoint_times_;
    uint32_t dma_pred_end_ = 0;
    uint32_t dma_drain_ = 29;

    void reset();
    void start();
    void deliver(const TileDescriptor&, Engine&);
    void deliver(const DmaDescriptor&);
    uint32_t commit_crc(Engine&, uint32_t word);
    void add_checkpoint(Engine&, uint32_t cycle);
    void reset_runtime();
    void finalize_results();
};
