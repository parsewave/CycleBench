#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include "sim_core.h"

struct DeviceVp : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVp> socket{"socket"};
    explicit DeviceVp(sc_core::sc_module_name name);
    void transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay);

private:
    devsim::Simulator sim_;
    devsim::RunResult last_res_{};
    bool has_run_ = false;
};
