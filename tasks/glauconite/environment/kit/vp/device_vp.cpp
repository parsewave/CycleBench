#include "device_vp.h"

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    socket.register_b_transport(this, &DeviceVp::transport);
}

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    // Implement the register map and the device here.
    tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
}
