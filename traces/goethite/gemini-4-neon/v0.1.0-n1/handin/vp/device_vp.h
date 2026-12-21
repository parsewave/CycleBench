#pragma once
#include <memory>
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>

struct DeviceModel;

struct DeviceVp : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVp> target_sock{"target_sock"};
    std::unique_ptr<DeviceModel> model;
    explicit DeviceVp(sc_core::sc_module_name);
    ~DeviceVp() override;
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);
};
