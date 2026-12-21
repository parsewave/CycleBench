#include "device_vp.h"
#include "sim_core.h"
#include <cstring>

DeviceVp::DeviceVp(sc_core::sc_module_name name)
    : sc_module(name), model(std::make_unique<SimModel>()) {
    target_sock.register_b_transport(this, &DeviceVp::transport);
}

DeviceVp::~DeviceVp() = default;

namespace {
inline uint32_t load_le32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
inline void store_le32(uint8_t* p, uint32_t v) {
    p[0] = uint8_t(v & 0xffu);
    p[1] = uint8_t((v >> 8) & 0xffu);
    p[2] = uint8_t((v >> 16) & 0xffu);
    p[3] = uint8_t((v >> 24) & 0xffu);
}
} // namespace

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    auto cmd = tx.get_command();
    uint64_t addr = tx.get_address();
    uint8_t* ptr = tx.get_data_ptr();
    unsigned len = tx.get_data_length();
    unsigned sw = tx.get_streaming_width();

    if (!ptr || tx.get_byte_enable_ptr() != nullptr || (sw != 0 && sw != len)) {
        tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
        return;
    }

    if (cmd == tlm::TLM_WRITE_COMMAND) {
        if (addr < SimModel::MEM_SIZE) {
            if (len == 0 || addr + len > SimModel::MEM_SIZE) {
                tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
                return;
            }
            std::memcpy(&model->mem[addr], ptr, len);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x10000000u && len == 4) {
            uint32_t val = load_le32(ptr);
            if (val & 2u) model->reset();
            if (val & 1u) {
                model->run();
                delay += sc_core::sc_time(model->total_cycles, sc_core::SC_NS);
            }
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x10000004u && len == 4) {
            uint32_t val = load_le32(ptr);
            model->max_cycles = (val == 0 || val > SimModel::DEFAULT_MAX_CYCLES)
                                    ? SimModel::DEFAULT_MAX_CYCLES
                                    : val;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if ((addr == 0x10000020u || addr == 0x10000040u) && len == 32) {
            uint32_t eng = (addr == 0x10000020u) ? 0u : 1u;
            uint32_t words[8];
            for (int i = 0; i < 8; ++i) words[i] = load_le32(ptr + 4 * i);
            model->push_tile(eng, words);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x10000060u && len == 20) {
            uint32_t words[5];
            for (int i = 0; i < 5; ++i) words[i] = load_le32(ptr + 4 * i);
            model->push_dma(words);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    } else if (cmd == tlm::TLM_READ_COMMAND) {
        if (addr == 0x10000100u && len == 48) {
            uint32_t words[12]{};
            words[0] = model->status;
            words[1] = model->total_cycles;
            words[2] = model->ops_retired[0];
            words[3] = model->ops_retired[1];
            words[4] = model->ops_retired[2];
            words[5] = model->report_crc(0);
            words[6] = model->report_crc(1);
            words[7] = model->report_crc(2);
            words[8] = uint32_t(model->ckpts.size());
            words[9] = 0;
            words[10] = 0;
            words[11] = 0;
            for (int i = 0; i < 12; ++i) store_le32(ptr + 4 * i, words[i]);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr >= 0x10001000u && (addr - 0x10001000u) % 16 == 0 && len == 16) {
            uint32_t n = uint32_t((addr - 0x10001000u) / 16u);
            if (n < model->ckpts.size()) {
                const auto& c = model->ckpts[n];
                store_le32(ptr + 0, c.eng);
                store_le32(ptr + 4, c.idx);
                store_le32(ptr + 8, c.delta_cycles);
                store_le32(ptr + 12, c.crc);
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            }
        }
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }

    tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
}
