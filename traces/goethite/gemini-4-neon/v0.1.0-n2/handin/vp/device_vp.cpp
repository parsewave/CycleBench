#include "device_vp.h"
#include "sim_core.h"
#include <cstring>

DeviceVp::DeviceVp(sc_core::sc_module_name name)
    : sc_module(name), core_(std::make_unique<dvp::SimCore>()) {
    target_sock.register_b_transport(this, &DeviceVp::transport);
}

DeviceVp::~DeviceVp() = default;

namespace {
inline dvp::u32 load_u32_le(const unsigned char* p) {
    return dvp::u32(p[0]) | (dvp::u32(p[1]) << 8) | (dvp::u32(p[2]) << 16) | (dvp::u32(p[3]) << 24);
}
inline void store_u32_le(unsigned char* p, dvp::u32 v) {
    p[0] = static_cast<unsigned char>(v & 0xffu);
    p[1] = static_cast<unsigned char>((v >> 8) & 0xffu);
    p[2] = static_cast<unsigned char>((v >> 16) & 0xffu);
    p[3] = static_cast<unsigned char>((v >> 24) & 0xffu);
}
} // namespace

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    const auto cmd = tx.get_command();
    const dvp::u64 addr = tx.get_address();
    unsigned char* data = tx.get_data_ptr();
    const dvp::u32 len = tx.get_data_length();

    if (!data || len == 0 || tx.get_byte_enable_ptr() != nullptr || tx.get_streaming_width() != len) {
        tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
        return;
    }

    if (cmd == tlm::TLM_WRITE_COMMAND) {
        if (addr < dvp::MEM_SIZE) {
            if (len > dvp::MEM_SIZE - addr) {
                tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
                return;
            }
            core_->write_mem(static_cast<dvp::u32>(addr), data, len);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == dvp::CTRL_BASE && len == 4) {
            dvp::u32 ctrl = load_u32_le(data);
            if (ctrl & 2u) {
                core_->reset();
            }
            if (ctrl & 1u) {
                core_->run_until_done();
                delay += sc_core::sc_time(core_->total_cycles, sc_core::SC_NS);
            }
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == dvp::CTRL_BASE + 4u && len == 4) {
            dvp::u32 lim = load_u32_le(data);
            core_->max_cycles = (lim == 0 || lim > dvp::CYCLE_CAP) ? dvp::CYCLE_CAP : lim;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if ((addr == dvp::CTRL_BASE + 0x20u || addr == dvp::CTRL_BASE + 0x40u) && len == 32) {
            dvp::u8 eng = (addr == dvp::CTRL_BASE + 0x20u) ? 0 : 1;
            core_->push_tile_desc(eng, data);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == dvp::CTRL_BASE + 0x60u && len == 20) {
            core_->push_dma_desc(data);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }

    if (cmd == tlm::TLM_READ_COMMAND) {
        if (addr == dvp::CTRL_BASE + 0x100u && len == 48) {
            std::array<dvp::u32, 12> words{};
            words[0] = core_->status;
            words[1] = core_->total_cycles;
            words[2] = core_->tiles[0].retired_ops;
            words[3] = core_->tiles[1].retired_ops;
            words[4] = core_->dma.retired_words;
            words[5] = dvp::crc32_finalize(core_->tiles[0].crc_state, core_->tiles[0].crc_any);
            words[6] = dvp::crc32_finalize(core_->tiles[1].crc_state, core_->tiles[1].crc_any);
            words[7] = dvp::crc32_finalize(core_->dma.crc_state, core_->dma.crc_any);
            words[8] = static_cast<dvp::u32>(core_->ckpts.size());
            words[9] = 0;
            words[10] = 0;
            words[11] = 0;
            for (size_t i = 0; i < 12; ++i) {
                store_u32_le(data + 4 * i, words[i]);
            }
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr >= dvp::CTRL_BASE + 0x1000u && len == 16) {
            dvp::u64 off = addr - (dvp::CTRL_BASE + 0x1000u);
            if ((off % 16u) == 0 && (off / 16u) < dvp::MAX_CKPTS) {
                size_t idx = static_cast<size_t>(off / 16u);
                dvp::CkptRecord rec{};
                if (idx < core_->ckpts.size()) {
                    rec = core_->ckpts[idx];
                }
                store_u32_le(data + 0, rec.eng);
                store_u32_le(data + 4, rec.idx);
                store_u32_le(data + 8, rec.delta_cycles);
                store_u32_le(data + 12, rec.crc32);
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            }
        }
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }

    tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
}
