#pragma once
#include "cache.h"
#include "core.h"
#include "dram.h"
#include <array>
#include <cstdint>
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <vector>

struct DeviceVP : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVP> target{"target"};
    explicit DeviceVP(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);

private:
    void run_loop();
    void reset_all();
    void step_cycle();

    vp::Core cores[2];
    vp::SharedCache cache;
    vp::MemorySystem mem;

    std::array<vp::DramResp, 3> pending_dram_resps{};
    std::array<vp::CachePortResp, 2> pending_cache_resps{};
    bool pending_p2_refill_accepted = false;

    bool running = false;
    bool done = false;
    bool timeout = false;
    uint32_t cycle = 0;

    std::vector<vp::Checkpoint> records;
};
