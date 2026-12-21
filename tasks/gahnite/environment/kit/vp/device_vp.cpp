#include "device_vp.h"

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    target_socket.register_b_transport(this, &DeviceVP::transport);
}

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    // Implement the register interface and run the two streams here.
    tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
}
