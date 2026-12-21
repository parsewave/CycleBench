#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <memory>

struct DeviceModel;

struct DeviceVP : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVP> target{"target"};
    explicit DeviceVP(sc_core::sc_module_name);
    ~DeviceVP();
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);
private:
    std::unique_ptr<DeviceModel> model;
};
