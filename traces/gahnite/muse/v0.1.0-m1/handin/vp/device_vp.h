#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <array>
#include <cstdint>
#include <vector>

struct DeviceVP : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVP> target_socket{"target_socket"};
    explicit DeviceVP(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);

  private:
    struct Record {
        std::uint32_t id = 0;
        std::uint32_t delta = 0;
        std::uint32_t digest = 0;
    };
    void config_reset();
    void soft_reset();
    void run_device();
    void write_config(std::uint32_t idx, std::uint32_t value);

    std::array<std::array<std::uint32_t, 1024>, 2> imem_{};
    std::array<std::uint32_t, 4> surf_{};
    std::array<std::array<std::uint32_t, 8>, 4> zmask_{};
    std::array<std::uint32_t, 8192> ptmap_{};
    std::array<bool, 8192> ptmap_custom_{};
    std::uint32_t sel_ = 0;
    std::uint32_t imem_idx_ = 0;
    std::uint32_t cfg_idx_ = 0;
    bool busy_ = false;
    bool done_ = false;
    bool limit_ = false;
    bool err_ = false;
    std::array<std::uint32_t, 2> ops_{};
    std::array<std::uint32_t, 2> digests_{0x811c9dc5u, 0x811c9dc5u};
    std::vector<Record> records_;
};
