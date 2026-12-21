#pragma once
#include <memory>
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>

struct DeviceVP : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVP> target_socket{"target_socket"};
    explicit DeviceVP(sc_core::sc_module_name);
    ~DeviceVP() override;
    void transport(tlm::tlm_generic_payload &, sc_core::sc_time &);

private:
    struct Impl;
    sc_core::sc_event edge;
    void advance();
    std::unique_ptr<Impl> impl;
};
