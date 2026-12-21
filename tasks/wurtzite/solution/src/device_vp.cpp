#include "device_vp.h"
#include "constants.h"
#include "system.h"

DeviceVP::DeviceVP(sc_core::sc_module_name name)
    : sc_module(name), device(std::make_unique<vp::System>(vp::production)) {
    target.register_b_transport(this, &DeviceVP::transport);
}

DeviceVP::~DeviceVP() = default;

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    using vp::U;
    constexpr U control = 0x40000000, base = control + 0x100;
    const auto addr = tx.get_address();
    auto* bytes = tx.get_data_ptr();
    if (!bytes || tx.get_data_length() != 4 || tx.get_streaming_width() != 4) {
        tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
        return;
    }
    if (tx.get_byte_enable_ptr()) {
        tx.set_response_status(tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE);
        return;
    }
    tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
    if ((addr & 3) || addr > UINT32_MAX) return;

    U value = 0;
    if (tx.is_write()) {
        for (int i = 0; i < 4; ++i) value |= U(bytes[i]) << (8*i);
        if (addr < 0x8000) device->core[addr >> 14].front.image[(addr >> 2) & 4095] = value;
        else if (addr >= 0x10000000 && addr < 0x10040000)
            device->memory.words[(addr - 0x10000000) >> 2] = value;
        else if (addr >= 0x20000000 && addr < 0x20040000)
            device->memory.words[vp::aperture + ((addr - 0x20000000) >> 2)] = value;
        else if (addr == control) {
            if (value & 2) device = std::make_unique<vp::System>(vp::production);
            if ((value & 1) && !device->done) {
                // Blocking START. The initiator synchronizes once, using
                // the same completed clock count as the device monitor.
                while (!device->done) device->tick();
                delay += sc_core::sc_time(device->now, sc_core::SC_NS);
            }
        } else if (addr != control + 4) return;
    } else if (tx.is_read()) {
        if (addr == control + 4) value = vp::maxCycles;
        else if (addr == control + 8)
            value = U(device->done) | (U(device->timeout) << 1) | (U(device->records.size()) << 8);
        else if (addr >= base && (addr - base)/16 < device->records.size()) {
            auto& record = device->records[(addr - base)/16];
            switch ((addr - base) % 16) {
            case 0: value = record.id; break;
            case 4: value = record.delta; break;
            case 8: value = record.crc; break;
            default: break;
            }
        } else return;
        for (int i = 0; i < 4; ++i) bytes[i] = value >> (8*i);
    } else {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        return;
    }
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
}
