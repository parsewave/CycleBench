#include "device_vp.h"
#include "sim.h"
#include <cstring>

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_module(name) {
    target.register_b_transport(this, &DeviceVP::transport);
    sim = new Simulator();
}

DeviceVP::~DeviceVP() { delete sim; }

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    sc_assert(tx.get_data_length() == 4);
    unsigned char* p = tx.get_data_ptr();
    uint32_t addr = (uint32_t)tx.get_address();
    uint32_t value = 0;
    for (int i = 0; i < 4; ++i) value |= uint32_t(p[i]) << (8*i);
    tlm::tlm_command cmd = tx.get_command();

    if (cmd == tlm::TLM_WRITE_COMMAND) {
        SimResult out;
        if (sim->handle_write(addr, value, out)) {
        }
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
    } else if (cmd == tlm::TLM_READ_COMMAND) {
        uint32_t v = sim->read_word(addr);
        for (int i = 0; i < 4; ++i) p[i] = (v >> (8*i)) & 0xffu;
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
    } else {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
    }
    delay = sc_core::SC_ZERO_TIME;
}
