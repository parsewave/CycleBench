#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <cstdint>
#include <array>
#include <cstring>
#include <vector>

struct DeviceVp : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVp> target_sock{"target_sock"};
    explicit DeviceVp(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);

private:
    struct TileDesc {
        uint32_t act, wt, idx, out;
        uint32_t h, w, k, group;
        uint32_t act_stride, out_stride;
        bool comp, gather, reuse, bypass, direct;
        int post; // 0 PASS 1 RELU 2 QUANT
        uint32_t taps() const { return h*w*k; }
    };
    struct DmaDesc {
        uint32_t src, dst;
        uint32_t lines, rows;
        uint32_t src_stride, dst_stride;
        uint32_t words() const { return 8u*lines*rows; }
    };
    struct Checkpoint { uint32_t eng, idx, delta, crc; };
    struct EngineStream {
        uint32_t crc_state = 0xffffffffu;
        bool crc_empty = true;
        uint16_t count = 0;      // cumulative retired count, 14-bit wrap
        uint32_t committed = 0;  // cumulative retired count total no wrap
        int palette_epoch = 0;
        std::array<int8_t,16> palette;
        EngineStream() { reset_palette(); }
        void reset_palette() {
            static const int vals[16] = {0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6,7,-7,8};
            for (int i=0;i<16;++i) palette[i]=int8_t(vals[i]);
        }
        void reset_stream() { crc_state=0xffffffffu; crc_empty=true; count=0; committed=0; palette_epoch=0; reset_palette(); }
        void add_byte(uint8_t b) {
            crc_empty=false;
            crc_state ^= b;
            for (int i=0;i<8;++i)
                crc_state = (crc_state >> 1) ^ ((crc_state & 1u) ? 0xedb88320u : 0u);
        }
        uint32_t crc() const { return crc_empty ? 0u : crc_state ^ 0xffffffffu; }
        void add_output_word(uint32_t v) {
            add_byte(v & 0xff); add_byte((v>>8)&0xff); add_byte((v>>16)&0xff); add_byte((v>>24)&0xff);
        }
        void add_line(const uint8_t* p) { for (unsigned i=0;i<32;++i) add_byte(p[i]); }
    };
    struct Result {
        uint32_t status=0, total=0;
        std::array<uint32_t,3> counts{};
        std::array<uint32_t,3> crcs{};
        uint32_t checkpoint_count=0;
        std::vector<Checkpoint> checkpoints;
    };

    std::vector<uint8_t> mem;
    std::vector<TileDesc> tiles[2];
    std::vector<DmaDesc> dmas;
    std::array<EngineStream,3> streams;
    Result result;
    uint32_t max_cycles = 2000000;
    uint32_t last_engine_cycle_at_checkpoint[3] = {0,0,0};
    bool in_reset = true;
    bool has_started = false;

    void reset_device();
    void queue_tile(uint32_t engine, const uint8_t* data);
    void queue_dma(const uint8_t* data);
    void memory_write(uint32_t address, const uint8_t* data, uint32_t length);
    void read_result(uint32_t address, uint8_t* data, uint32_t length);
    uint32_t run_device();
    void reset_streams();
    void add_retired(uint32_t eng, const std::vector<std::array<uint8_t,4>>& bytes, uint32_t unit_count, uint32_t retire_time);
    void note_checkpoint(uint32_t eng, uint32_t retire_time);

};
