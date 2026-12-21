#include "device_vp.h"
#include "machine.h"
#include <memory>

using vp::Word;
using namespace tlm;

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    socket.register_b_transport(this, &DeviceVp::transport);
}

tlm_response_status DeviceVp::write(Word address, Word value, sc_core::sc_time &delay) {
    if (address < 0x3000)
        image.code[address >> 12][(address & 0xfff) / 4] = value;
    else if (address >= 0x10000 && address < 0x20000)
        image.data[(address - 0x10000) / 4] = value;
    else if (address == 0x20000) {
        Word ops = value & 0xffff;
        if (!ops || ops > 4096 || ops % vp::Interval) return TLM_GENERIC_ERROR_RESPONSE;
        image.target = ops;
    } else if (address == 0x2000c) {
        if (!value || value > vp::RunLimit) return TLM_GENERIC_ERROR_RESPONSE;
        image.cap = value;
    } else if (address == 0x20004) {
        if (value & 1) {
            if (!image.target) return TLM_GENERIC_ERROR_RESPONSE;
            auto machine = std::make_unique<vp::Machine>(image);
            machine->execute(results);
            if (results.fault) return TLM_GENERIC_ERROR_RESPONSE;
            Word elapsed = results.timeout
                               ? image.cap
                               : *std::max_element(results.total.begin(), results.total.end());
            delay += sc_core::sc_time(elapsed * vp::ClockNs, sc_core::SC_NS);
        }
    } else
        return TLM_ADDRESS_ERROR_RESPONSE;
    return TLM_OK_RESPONSE;
}

tlm_response_status DeviceVp::read(Word address, Word &value) const {
    if (address == 0x20008)
        value = results.count | (Word(results.done) << 16) | (Word(results.timeout) << 17);
    else if (address == 0x2000c)
        value = image.cap;
    else if (address >= 0x20010 && address <= 0x20018)
        value = results.total[(address - 0x20010) / 4];
    else if (address == 0x2001c)
        value = results.crc;
    else if (address >= 0x30000 && address < 0x30000 + 16 * results.count) {
        const auto &r = results.records[(address - 0x30000) / 16];
        switch (address & 15) {
        case 0:
            value = r.core;
            break;
        case 4:
            value = r.index;
            break;
        case 8:
            value = r.duration;
            break;
        case 12:
            value = r.digest;
            break;
        }
    } else
        return TLM_ADDRESS_ERROR_RESPONSE;
    return TLM_OK_RESPONSE;
}

void DeviceVp::transport(tlm_generic_payload &tx, sc_core::sc_time &delay) {
    auto bytes = tx.get_data_ptr();
    auto address = tx.get_address();
    if (!tx.is_read() && !tx.is_write())
        tx.set_response_status(TLM_COMMAND_ERROR_RESPONSE);
    else if (address > 0xffffffffu || (address & 3))
        tx.set_response_status(TLM_ADDRESS_ERROR_RESPONSE);
    else if (tx.get_byte_enable_ptr())
        tx.set_response_status(TLM_BYTE_ENABLE_ERROR_RESPONSE);
    else if (tx.get_data_length() != 4 || tx.get_streaming_width() != 4)
        tx.set_response_status(TLM_BURST_ERROR_RESPONSE);
    else if (!bytes)
        tx.set_response_status(TLM_GENERIC_ERROR_RESPONSE);
    else {
        Word value = 0;
        if (tx.is_write()) {
            for (int j = 0; j < 4; ++j)
                value |= Word(bytes[j]) << (8 * j);
            tx.set_response_status(write(address, value, delay));
        } else {
            tx.set_response_status(read(address, value));
            if (tx.is_response_ok())
                for (int j = 0; j < 4; ++j)
                    bytes[j] = value >> (8 * j);
        }
    }
}
