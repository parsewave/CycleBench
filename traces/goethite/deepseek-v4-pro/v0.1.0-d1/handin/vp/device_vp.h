#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <array>
#include <cstdint>
#include <vector>

struct DeviceVp : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVp> target_sock{"target_sock"};
    explicit DeviceVp(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);

 private:
    struct TileDesc {
        uint32_t act=0, wt=0, idx=0, out=0;
        uint8_t h=0,w=0,k=0,ch_grp=0;
        uint16_t act_row_stride_w=0,out_stride_w=0;
        bool comp=false,gather=false,reuse=false,bypass=false,direct=false;
        uint8_t post=0; // 0 pass,1 relu,2 quant
    };
    struct DmaDesc {
        uint32_t src=0,dst=0;
        uint8_t lines_per_row=0,rows=0;
        uint8_t src_row_stride_lines=0,dst_row_stride_lines=0;
    };
    struct Checkpoint { uint32_t eng=0, idx=0, delta=0, crc=0; };
    struct Crc { uint32_t state=0xffffffffu; bool empty=true; };

    std::vector<unsigned char> mem_;
    std::vector<TileDesc> tiles_[2];
    std::vector<DmaDesc> dmas_;
    uint32_t max_cycles_=2000000;
    bool reset_done_=false;
    bool started_=false;
    std::vector<Checkpoint> checkpoints_;
    std::array<uint32_t,3> counts_{};
    std::array<uint32_t,3> crcs_{};
    std::array<int,16> palette_[2];
    uint8_t epoch_[2]={0,0};
    bool palette_init_[2]={false,false};
    uint32_t total_cycles_=0;
    uint32_t status_=0;

    void reset();
    void write_memory(uint32_t addr, const unsigned char* data, unsigned len);
    void read_memory(uint32_t addr, unsigned char* data, unsigned len) const;
    uint32_t get32(uint32_t addr) const;
    int8_t sbyte(unsigned char b) const;
    uint32_t word_to_crc_bytes(uint32_t v);
    void crc_byte(Crc& c, unsigned char b);
    uint32_t crc_final(Crc& c) const;
    void crc_word(Crc& c, uint32_t v);
    bool decode_packet(unsigned eng, uint32_t wt, uint32_t& bit, std::array<int8_t,4>& v);
    bool read_weight(unsigned eng, uint32_t wt, uint32_t j, bool reuse, std::array<int8_t,4>& v);
    uint32_t read_word_at(uint32_t addr) const;
    int run_model();
};
