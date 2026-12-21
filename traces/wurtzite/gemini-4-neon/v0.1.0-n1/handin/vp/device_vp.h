#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <memory>

class DualCoreSystem;

struct DeviceVP : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVP> target{"target"};
    explicit DeviceVP(sc_core::sc_module_name);
    ~DeviceVP() override;
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);

private:
    void sim_thread();
    sc_core::sc_event start_ev_{"start_ev"};
    std::unique_ptr<DualCoreSystem> sys_;
};
