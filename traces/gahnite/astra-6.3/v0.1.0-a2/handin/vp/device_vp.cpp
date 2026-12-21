#include "device_vp.h"

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    target_socket.register_b_transport(this, &DeviceVP::transport);
}

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
    auto a = tx.get_address();
    if (a & 3) return;
    if (tx.get_data_length() != 4 || tx.get_streaming_width() != 4 || !tx.get_data_ptr()) {
        tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
        return;
    }
    if (tx.get_byte_enable_ptr()) {
        tx.set_response_status(tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE);
        return;
    }
    auto p = tx.get_data_ptr();
    uint32_t v = 0;
    // START runs to completion inside the blocking transaction. All
    // elapsed times that the host reads come from device clock edges.
    if (tx.is_write()) {
        for (int i = 0; i < 4; ++i) v |= uint32_t(p[i]) << (8 * i);
        switch (a) {
        case 0:
            if (v & 4) device.cfg = {};
            if (v & 1) device.reset();
            if ((v & 7) == 2) device.run();
            break;
        case 8: stream = v & 1; break;
        case 12: index = v & 1023; break;
        case 16: device.imem[stream][index] = v; break;
        case 20: config = v & 16383; break;
        case 24:
            if (config < 4) device.cfg.surf[config] = v & 3;
            else if (config >= 16 && config < 48) device.cfg.mask[config - 16] = v;
            else if (config >= 8192) device.cfg.map[config - 8192] = 8192 | (v & 8191);
            else return;
            break;
        default: return;
        }
    } else if (tx.is_read()) {
        switch (a) {
        case 0: v = device.status; break;
        case 4: v = tex::limit; break;
        case 32: case 36: v = device.count[(a - 32) / 4]; break;
        case 40: case 44: v = device.digest[(a - 40) / 4]; break;
        case 48: v = device.ncheck; break;
        default:
            if (a < 0x1000 || a >= 0x4000) return;
            v = device.records[(a - 0x1000) / 4];
        }
        for (int i = 0; i < 4; ++i) p[i] = v >> (8 * i);
    } else {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        return;
    }
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
}
