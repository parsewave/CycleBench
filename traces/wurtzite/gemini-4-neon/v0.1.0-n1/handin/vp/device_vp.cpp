#include "device_vp.h"
#include "sim_core.h"

DeviceVP::DeviceVP(sc_core::sc_module_name name)
    : sc_module(name), sys_(std::make_unique<DualCoreSystem>()) {
    target.register_b_transport(this, &DeviceVP::transport);
    SC_THREAD(sim_thread);
}

DeviceVP::~DeviceVP() = default;

void DeviceVP::sim_thread() {
    while (true) {
        sc_core::wait(start_ev_);
        while (sys_->running && !sys_->done) {
            sys_->tick();
        }
    }
}

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    if (tx.get_byte_enable_ptr() != nullptr) {
        tx.set_response_status(tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE);
        return;
    }
    if (tx.get_data_length() != 4 || tx.get_streaming_width() != 4) {
        tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
        return;
    }
    uint64_t addr64 = tx.get_address();
    if ((addr64 & 3u) != 0 || addr64 > 0xffffffffull) {
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }
    uint32_t addr = static_cast<uint32_t>(addr64);
    unsigned char* ptr = tx.get_data_ptr();

    if (tx.get_command() == tlm::TLM_WRITE_COMMAND) {
        uint32_t val = static_cast<uint32_t>(ptr[0]) |
                       (static_cast<uint32_t>(ptr[1]) << 8) |
                       (static_cast<uint32_t>(ptr[2]) << 16) |
                       (static_cast<uint32_t>(ptr[3]) << 24);
        if (addr <= 0x3fffu) {
            sys_->core[0].imem[addr >> 2] = val;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr >= 0x4000u && addr <= 0x7fffu) {
            sys_->core[1].imem[(addr - 0x4000u) >> 2] = val;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr >= 0x10000000u && addr <= 0x1003ffffu) {
            sys_->dram.mem[(addr >> 2) & 0xffffu] = val;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr >= 0x20000000u && addr <= 0x2003ffffu) {
            sys_->dram.mem[0x10000u | ((addr >> 2) & 0xffffu)] = val;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x40000000u) {
            if (val & 2u) {
                sys_->reset_all();
            }
            if (val & 1u) {
                sys_->start();
                start_ev_.notify(sc_core::SC_ZERO_TIME);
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
        uint32_t out = 0;
        if (addr == 0x40000004u) {
            out = sim::MAX_CYCLES;
        } else if (addr == 0x40000008u) {
            uint32_t n = static_cast<uint32_t>(std::min<size_t>(sys_->records.size(), 64));
            out = (sys_->done ? 1u : 0u) | (sys_->timeout ? 2u : 0u) | (n << 8);
        } else if (addr >= 0x40000100u && addr < 0x40000100u + 64u * 16u) {
            uint32_t off = addr - 0x40000100u;
            uint32_t idx = off >> 4;
            uint32_t word = (off >> 2) & 3u;
            if (idx < sys_->records.size()) {
                const auto& r = sys_->records[idx];
                if (word == 0) out = r.id;
                else if (word == 1) out = r.delta;
                else if (word == 2) out = r.crc;
                else out = 0;
            }
        } else {
            tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
            return;
        }
        ptr[0] = static_cast<unsigned char>(out & 0xffu);
        ptr[1] = static_cast<unsigned char>((out >> 8) & 0xffu);
        ptr[2] = static_cast<unsigned char>((out >> 16) & 0xffu);
        ptr[3] = static_cast<unsigned char>((out >> 24) & 0xffu);
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
        return;
    }

    tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
}
