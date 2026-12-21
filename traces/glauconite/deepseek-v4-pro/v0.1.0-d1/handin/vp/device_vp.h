#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <cstdint>
#include <memory>
#include <array>
#include <vector>

struct DeviceVp : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVp> socket{"socket"};
    explicit DeviceVp(sc_core::sc_module_name name);
    ~DeviceVp() override;
    void transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};
