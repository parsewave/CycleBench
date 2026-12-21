#include "device_vp.h"
#include <algorithm>
#include <cstring>

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_module(name) {
    target_sock.register_b_transport(this, &DeviceVp::transport);
}

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    using namespace conv;
    constexpr Word ctrl = 0x10000000;
    const auto addr = tx.get_address();
    const auto n = tx.get_data_length();
    auto* p = tx.get_data_ptr();
    tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
    if (!p || !n || tx.get_streaming_width() < n) {
        tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
        return;
    }
    if (tx.get_byte_enable_ptr()) {
        tx.set_response_status(tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE);
        return;
    }
    if (tx.is_write()) {
        if (addr < device.mem.size() && n <= device.mem.size() - addr) {
            std::memcpy(&device.mem[addr], p, n);
        } else if (addr == ctrl && n == 4) {
            Word cmd = get(p);
            if (cmd & 2) device.reset();
            else if ((cmd & 1) && !device.status) {
                device.run();
                delay += sc_core::sc_time(device.elapsed, sc_core::SC_NS);
            } else return;
        } else if (addr == ctrl + 4 && n == 4) {
            device.max_cycles = get(p) ? std::min(get(p), Device::limit) : Device::limit;
        } else if ((addr == ctrl + 32 || addr == ctrl + 64) && n == 32) {
            auto& fifo = device.tiles[addr == ctrl + 64];
            if (fifo.size() == 64) return;
            fifo.push_back({get(p), get(p+4), get(p+8), get(p+12),
                            get(p+16), get(p+20), get(p+24)});
        } else if (addr == ctrl + 96 && n == 20 && device.moves.size() < 32) {
            device.moves.push_back({get(p), get(p+4), get(p+8), get(p+12)});
        } else return;
    } else if (tx.is_read()) {
        if (addr == ctrl + 0x100 && n == 48) {
            std::memset(p, 0, n);
            put(p, device.status);
            put(p+4, device.elapsed);
            for (int i = 0; i < 3; ++i) {
                put(p+8+4*i, device.counts[i]);
                put(p+20+4*i, device.sums[i]);
            }
            put(p+32, device.checkpoints.size());
        } else if (addr >= ctrl + 0x1000 && !(addr & 15) && n == 16) {
            auto index = (addr - ctrl - 0x1000) / 16;
            if (index >= device.checkpoints.size()) return;
            auto& record = device.checkpoints[index];
            put(p, record.eng);
            put(p+4, record.idx);
            put(p+8, record.delta);
            put(p+12, record.crc);
        } else return;
    } else {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        return;
    }
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
}
