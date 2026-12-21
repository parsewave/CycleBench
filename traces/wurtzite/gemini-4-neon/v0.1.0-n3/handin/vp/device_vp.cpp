#include "device_vp.h"

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_module(name) {
    target.register_b_transport(this, &DeviceVP::transport);
    SC_HAS_PROCESS(DeviceVP);
    SC_THREAD(sim_thread);
}

void DeviceVP::sim_thread() {
    while (true) {
        while (!pending_start_) {
            sc_core::wait(start_event_);
        }
        pending_start_ = false;
        sim_.run();
    }
}

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    if (tx.get_data_length() != 4 || tx.get_streaming_width() != 4 ||
        tx.get_byte_enable_ptr() != nullptr) {
        tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
        return;
    }
    uint64_t addr64 = tx.get_address();
    if (addr64 > 0xffffffffULL || (addr64 & 3ULL) != 0) {
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }
    uint32_t addr = static_cast<uint32_t>(addr64);
    unsigned char* ptr = tx.get_data_ptr();

    auto read_word = [&]() -> uint32_t {
        return static_cast<uint32_t>(ptr[0]) |
               (static_cast<uint32_t>(ptr[1]) << 8) |
               (static_cast<uint32_t>(ptr[2]) << 16) |
               (static_cast<uint32_t>(ptr[3]) << 24);
    };
    auto write_word = [&](uint32_t v) {
        ptr[0] = static_cast<unsigned char>(v & 0xffu);
        ptr[1] = static_cast<unsigned char>((v >> 8) & 0xffu);
        ptr[2] = static_cast<unsigned char>((v >> 16) & 0xffu);
        ptr[3] = static_cast<unsigned char>((v >> 24) & 0xffu);
    };

    if (tx.get_command() == tlm::TLM_WRITE_COMMAND) {
        uint32_t val = read_word();
        if (addr <= 0x3fffu) {
            sim_.write_imem(0, addr >> 2, val);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr >= 0x4000u && addr <= 0x7fffu) {
            sim_.write_imem(1, (addr - 0x4000u) >> 2, val);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr >= 0x10000000u && addr <= 0x1003ffffu) {
            sim_.write_dram((addr >> 2) & 0xffffu, val);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr >= 0x20000000u && addr <= 0x2003ffffu) {
            sim_.write_dram(0x10000u | ((addr >> 2) & 0xffffu), val);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x40000000u) {
            if (val & 2u) {
                sim_.reset();
                pending_start_ = false;
            }
            if (val & 1u) {
                pending_start_ = true;
                start_event_.notify(sc_core::SC_ZERO_TIME);
            }
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x40000004u) {
            // Writes ignored
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }

    if (tx.get_command() == tlm::TLM_READ_COMMAND) {
        if (addr == 0x40000004u) {
            write_word(sim::MAX_CYCLES);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x40000008u) {
            uint32_t st = 0;
            if (sim_.is_done()) st |= 1u;
            if (sim_.is_timeout()) st |= 2u;
            uint32_t n = static_cast<uint32_t>(sim_.records().size());
            if (n > 64u) n = 64u;
            st |= (n << 8);
            write_word(st);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr >= 0x40000100u && addr < 0x40000100u + 64u * 16u) {
            uint32_t off = addr - 0x40000100u;
            uint32_t idx = off >> 4;
            uint32_t word_off = (off >> 2) & 3u;
            uint32_t v = 0;
            if (idx < sim_.records().size()) {
                const auto& r = sim_.records()[idx];
                if (word_off == 0) v = (r.core & 1u) | (r.idx << 1);
                else if (word_off == 1) v = r.delta;
                else if (word_off == 2) v = r.crc;
                else v = 0;
            }
            write_word(v);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }

    tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
}
