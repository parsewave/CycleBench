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

    struct TileDesc {
        uint32_t act=0, wt=0, idx=0, out=0;
        uint32_t h=0,w=0,k=0,ch=0,astride=0,ostride=0;
        bool comp=false,gather=false,reuse=false,bypass=false,direct=false;
        uint32_t post=0;
    };
    struct DmaDesc {
        uint32_t src=0,dst=0,lines=0,rows=0,sstride=0,dstride=0;
    };
    struct Ckpt { uint32_t eng=0, idx=0, delta=0, crc=0; };

    std::vector<uint8_t> mem;
    uint32_t max_cycles=2000000;
    std::array<std::vector<TileDesc>,2> tiles;
    std::vector<DmaDesc> dmas;
    // result
    uint32_t status=0, total=0;
    std::array<uint32_t,3> counts{};
    std::array<uint32_t,3> crcs{};
    std::vector<Ckpt> ckpts;
    void reset_state();
    void run_device();
};
