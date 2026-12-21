#include "device_vp.h"

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    target_socket.register_b_transport(this, &DeviceVP::transport);
}

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    auto addr = tx.get_address();
    auto data = tx.get_data_ptr();
    tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
    if (addr & 3) return;
    if (!data || tx.get_data_length() != 4 || tx.get_streaming_width() != 4) {
        tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
        return;
    }
    if (tx.get_byte_enable_ptr()) {
        tx.set_response_status(tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE);
        return;
    }
    uint32_t v = 0;
    if (tx.is_write()) {
        for (int i=0; i<4; ++i) v |= uint32_t(data[i]) << (8*i);
        switch (addr) {
        case 0:
            if (v&4) image.config = {};
            if (v&1) result = {};
            if ((v&7)==2) result = texture::run(image);
            break;
        case 8: stream = v&1; break;
        case 12: index = v&1023; break;
        case 16: image.code[stream][index] = v; break;
        case 20: address = v&16383; break;
        case 24:
            if (address < 4) image.config.surf[address] = v&3;
            else if (address>=16 && address<48) image.config.mask[address-16] = v;
            else if (address>=8192) image.config.page[address-8192] = v&8191;
            else return;
            break;
        default: return;
        }
    } else if (tx.is_read()) {
        switch (addr) {
        case 0: v = result.status; break;
        case 4: v = texture::limit; break;
        case 32: case 36: v = result.ops[(addr-32)/4]; break;
        case 40: case 44: v = result.hash[(addr-40)/4]; break;
        case 48: v = result.count; break;
        default:
            if (addr < 4096 || addr >= 16384) return;
            v = result.words[(addr-4096)/4];
        }
        for (int i=0; i<4; ++i) data[i] = v >> (8*i);
    } else {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        return;
    }
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
}
