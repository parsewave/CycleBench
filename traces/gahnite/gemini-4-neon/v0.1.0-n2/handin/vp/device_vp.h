#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <array>
#include <cstdint>
#include "isa.h"

struct DeviceVP : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVP> target_socket{"target_socket"};
    explicit DeviceVP(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);

private:
    void soft_reset();
    void config_reset();
    void run_simulation();

    // MMIO selection registers
    std::uint32_t imem_stream_sel_ = 0;
    std::uint32_t imem_addr_sel_ = 0;
    std::uint32_t cfg_addr_sel_ = 0;

    // Status flags
    bool busy_ = false;
    bool done_ = false;
    bool limit_hit_ = false;
    bool err_flag_ = false;

    // Instruction memory and configuration (retained across soft reset)
    std::array<std::array<std::uint32_t, 1024>, 2> imem_{};
    texvp::ConfigState cfg_{};

    // Outputs
    std::array<std::uint32_t, 2> retired_ops_{0, 0};
    std::array<std::uint32_t, 2> digests_{texvp::kInitDigest, texvp::kInitDigest};
    std::uint32_t ckpt_count_ = 0;
    std::array<texvp::CheckpointRecord, texvp::kMaxCheckpoints> ckpts_{};
};
