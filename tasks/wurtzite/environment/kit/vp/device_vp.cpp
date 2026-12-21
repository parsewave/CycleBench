#include "device_vp.h"

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_module(name) {
    target.register_b_transport(this, &DeviceVP::transport);
}

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    // Implement the memory and control interface described in DEVICE.md.
    tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
}
