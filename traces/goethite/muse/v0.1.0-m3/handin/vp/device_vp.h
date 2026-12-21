#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <cstdint>
#include <vector>
#include <array>

struct DeviceVp : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVp> target_sock{"target_sock"};
    explicit DeviceVp(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);

    struct TileDesc {
        uint32_t act=0, wt=0, idx=0, out=0;
        uint32_t h=0,w=0,k=0,ch=0;
        uint32_t act_stride=0,out_stride=0;
        bool comp=false,gather=false,reuse=false,bypass=false,direct=false;
        uint32_t post=0;
    };
    struct DmaDesc {
        uint32_t src=0,dst=0,lines=0,rows=0,src_stride=0,dst_stride=0;
    };
    struct Ckpt { uint32_t eng=0, idx=0, delta=0, crc=0; };

    std::vector<uint8_t> mem;
    std::vector<TileDesc> tiles[2];
    std::vector<DmaDesc> dmas;
    uint32_t max_cycles_reg = 0;
    uint32_t status = 0;
    uint32_t total = 0;
    std::array<uint32_t,3> counts{};
    std::array<uint32_t,3> crcs{};
    std::vector<Ckpt> ckpts;

    void reset_state();
    void run_sim();
    uint32_t read_word(uint32_t a) const;
    uint16_t read_half(uint32_t a) const;
};
