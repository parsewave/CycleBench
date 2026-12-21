#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <memory>

namespace dvp {
struct SimCore;
}

struct DeviceVp : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVp> target_sock{"target_sock"};
    explicit DeviceVp(sc_core::sc_module_name);
    ~DeviceVp();
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);

private:
    std::unique_ptr<dvp::SimCore> core_;
};
