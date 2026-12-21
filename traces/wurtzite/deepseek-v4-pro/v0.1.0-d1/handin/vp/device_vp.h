#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>

struct Simulator;

struct DeviceVP : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVP> target{"target"};
    explicit DeviceVP(sc_core::sc_module_name);
    ~DeviceVP() override;
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);
private:
    Simulator* sim = nullptr;
};
