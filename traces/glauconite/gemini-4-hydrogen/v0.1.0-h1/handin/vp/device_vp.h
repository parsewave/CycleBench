#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <array>
#include <cstdint>
#include <vector>
#include "sim_types.h"

struct DeviceVp : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVp> socket{"socket"};

    explicit DeviceVp(sc_core::sc_module_name name);
    ~DeviceVp() override;

    void transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay);

private:
    std::array<std::array<uint32_t, vp::kMaxWordsPerCore>, vp::kNumCores> insn_mem_{};
    std::array<uint8_t, vp::kMemBytes> init_mem_{};

    uint32_t target_ops_ = 0;
    uint32_t run_cap_ = vp::kDefaultCap;
    uint32_t status_word_ = 0;
    std::array<uint32_t, vp::kNumCores> frozen_totals_{};
    uint32_t final_mem_crc_ = 0;
    std::vector<vp::CkptRecord> ckpts_{};

    void run_simulation(uint32_t& elapsed_cycles);
};
