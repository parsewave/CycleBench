#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <memory>

class SimCore;

struct DeviceVP : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVP> target_socket{"target_socket"};
    explicit DeviceVP(sc_core::sc_module_name);
    ~DeviceVP() override;
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);

private:
    std::unique_ptr<SimCore> core_;
    std::uint8_t imem_stream_ = 0;
    std::uint16_t imem_idx_ = 0;
    std::uint16_t cfg_idx_ = 0;
};
