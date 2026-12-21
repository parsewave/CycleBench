#include "device_vp.h"
#include "model.h"
#include <cstring>

DeviceVp::DeviceVp(sc_core::sc_module_name name)
    : sc_module(name), model(std::make_unique<DeviceModel>()) {
    target_sock.register_b_transport(this, &DeviceVp::transport);
}

DeviceVp::~DeviceVp() = default;

static uint32_t read_le32(const unsigned char* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

static void write_le32(unsigned char* p, uint32_t v) {
    p[0] = static_cast<unsigned char>(v & 0xffu);
    p[1] = static_cast<unsigned char>((v >> 8) & 0xffu);
    p[2] = static_cast<unsigned char>((v >> 16) & 0xffu);
    p[3] = static_cast<unsigned char>((v >> 24) & 0xffu);
}

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    const uint64_t addr = tx.get_address();
    const uint32_t len = tx.get_data_length();
    unsigned char* ptr = tx.get_data_ptr();
    const auto cmd = tx.get_command();

    if (!ptr || len == 0 || tx.get_byte_enable_ptr() != nullptr || tx.get_streaming_width() != len) {
        tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
        return;
    }

    if (cmd == tlm::TLM_WRITE_COMMAND) {
        if (addr < DeviceModel::MEM_SIZE) {
            if (addr + len > DeviceModel::MEM_SIZE) {
                tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
                return;
            }
            std::memcpy(model->mem.data() + addr, ptr, len);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x10000000ull && len == 4) {
            uint32_t v = read_le32(ptr);
            if (v & 2u) {
                model->reset();
            }
            if (v & 1u) {
                uint32_t cycles = model->run();
                delay += sc_core::sc_time(cycles, sc_core::SC_NS);
            }
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x10000004ull && len == 4) {
            uint32_t lim = read_le32(ptr);
            model->max_cycles = (lim == 0) ? DeviceModel::CYCLE_CAP : lim;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if ((addr == 0x10000020ull || addr == 0x10000040ull) && len == 32) {
            int eng = (addr == 0x10000020ull) ? 0 : 1;
            uint32_t w[8];
            for (int i = 0; i < 8; ++i) w[i] = read_le32(ptr + 4 * i);
            if (!model->push_tile_desc(eng, w)) {
                tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
                return;
            }
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x10000060ull && len == 20) {
            uint32_t w[5];
            for (int i = 0; i < 5; ++i) w[i] = read_le32(ptr + 4 * i);
            if (!model->push_dma_desc(w)) {
                tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
                return;
            }
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }

    if (cmd == tlm::TLM_READ_COMMAND) {
        if (addr == 0x10000100ull && len == 48) {
            uint32_t out[12] = {};
            out[0] = model->status;
            out[1] = model->total_cycles;
            out[2] = model->retired[0];
            out[3] = model->retired[1];
            out[4] = model->retired[2];
            out[5] = model->crc_value(0);
            out[6] = model->crc_value(1);
            out[7] = model->crc_value(2);
            out[8] = static_cast<uint32_t>(model->ckpts.size());
            out[9] = 0;
            out[10] = 0;
            out[11] = 0;
            for (int i = 0; i < 12; ++i) write_le32(ptr + 4 * i, out[i]);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr >= 0x10001000ull && len == 16 && ((addr - 0x10001000ull) % 16 == 0)) {
            size_t idx = static_cast<size_t>((addr - 0x10001000ull) / 16);
            if (idx < model->ckpts.size()) {
                const auto& c = model->ckpts[idx];
                write_le32(ptr + 0, c.eng);
                write_le32(ptr + 4, c.idx);
                write_le32(ptr + 8, c.delta_cycles);
                write_le32(ptr + 12, c.crc);
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            }
        }
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }

    tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
}
