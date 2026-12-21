#include "device_vp.h"
#include <cstring>

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    socket.register_b_transport(this, &DeviceVp::transport);
}

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    if (tx.get_byte_enable_ptr() != nullptr) {
        tx.set_response_status(tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE);
        return;
    }
    if (tx.get_data_length() != 4 || tx.get_streaming_width() != 4 || tx.get_data_ptr() == nullptr) {
        tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
        return;
    }
    uint64_t addr64 = tx.get_address();
    if ((addr64 & 3u) != 0 || addr64 > 0x3FFFFu) {
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }
    uint32_t addr = static_cast<uint32_t>(addr64);
    auto cmd = tx.get_command();
    unsigned char* ptr = tx.get_data_ptr();

    auto read_u32 = [&]() -> uint32_t {
        return static_cast<uint32_t>(ptr[0]) |
               (static_cast<uint32_t>(ptr[1]) << 8) |
               (static_cast<uint32_t>(ptr[2]) << 16) |
               (static_cast<uint32_t>(ptr[3]) << 24);
    };
    auto write_u32 = [&](uint32_t v) {
        ptr[0] = static_cast<unsigned char>(v & 0xFFu);
        ptr[1] = static_cast<unsigned char>((v >> 8) & 0xFFu);
        ptr[2] = static_cast<unsigned char>((v >> 16) & 0xFFu);
        ptr[3] = static_cast<unsigned char>((v >> 24) & 0xFFu);
    };

    if (cmd == tlm::TLM_WRITE_COMMAND) {
        uint32_t val = read_u32();
        if (addr < 0x03000u) {
            uint32_t c = addr >> 12;
            uint32_t idx = (addr & 0xFFFu) >> 2;
            if (c < devsim::NUM_CORES && idx < devsim::IMEM_WORDS) {
                sim_.imem[c][idx] = val;
                if (idx + 1 > sim_.imem_len[c]) sim_.imem_len[c] = idx + 1;
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            }
        } else if (addr >= 0x10000u && addr < 0x20000u) {
            uint32_t off = addr - 0x10000u;
            sim_.init_mem[off + 0] = static_cast<uint8_t>(val & 0xFFu);
            sim_.init_mem[off + 1] = static_cast<uint8_t>((val >> 8) & 0xFFu);
            sim_.init_mem[off + 2] = static_cast<uint8_t>((val >> 16) & 0xFFu);
            sim_.init_mem[off + 3] = static_cast<uint8_t>((val >> 24) & 0xFFu);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        } else if (addr == 0x20000u) {
            sim_.ops_target = val & 0xFFFFu;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        } else if (addr == 0x2000Cu) {
            if (val == 0 || val > devsim::DEFAULT_CAP) {
                tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
                return;
            }
            sim_.run_cap = val;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        } else if (addr == 0x20004u) {
            if (val & 1u) {
                last_res_ = sim_.run();
                has_run_ = true;
                if (last_res_.error) {
                    tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
                    return;
                }
                delay += sc_core::sc_time(static_cast<double>(last_res_.elapsed_ticks) * 10.0, sc_core::SC_NS);
            }
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    } else if (cmd == tlm::TLM_READ_COMMAND) {
        if (addr == 0x20008u) {
            uint32_t st = 0;
            if (has_run_) {
                st = static_cast<uint32_t>(last_res_.ckpts.size()) & 0xFFFFu;
                if (last_res_.timeout) st |= (1u << 17);
                else if (last_res_.ok) st |= (1u << 16);
            }
            write_u32(st);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        } else if (addr == 0x2000Cu) {
            write_u32(sim_.run_cap);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        } else if (addr == 0x20010u || addr == 0x20014u || addr == 0x20018u) {
            uint32_t c = (addr - 0x20010u) >> 2;
            write_u32(has_run_ ? last_res_.totals[c] : 0u);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        } else if (addr == 0x2001Cu) {
            write_u32(has_run_ ? last_res_.mem_crc : 0u);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        } else if (addr >= 0x30000u && addr < 0x30000u + 16u * 96u) {
            uint32_t rel = addr - 0x30000u;
            uint32_t idx = rel >> 4;
            uint32_t field = rel & 0xFu;
            uint32_t out = 0;
            if (has_run_ && idx < last_res_.ckpts.size()) {
                const auto& ck = last_res_.ckpts[idx];
                if (field == 0) out = ck.core & 3u;
                else if (field == 4) out = ck.idx & 0xFFFFu;
                else if (field == 8) out = ck.dt;
                else if (field == 12) out = ck.digest;
            }
            write_u32(out);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }

    tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
}
