#pragma once
#include <memory>
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>

struct DeviceState;

struct DeviceVP : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVP> target_socket{"target_socket"};
    explicit DeviceVP(sc_core::sc_module_name);
    ~DeviceVP() override;
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);

private:
    std::unique_ptr<DeviceState> state_;
    void run_device();
};
