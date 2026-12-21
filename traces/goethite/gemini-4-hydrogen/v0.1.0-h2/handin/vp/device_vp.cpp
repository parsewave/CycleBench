#include "device_vp.h"
#include "sim_core.h"
#include <algorithm>
#include <cstring>

DeviceVp::DeviceVp(sc_core::sc_module_name name)
    : sc_module(name), sim(std::make_unique<dvp::SimCore>()) {
    target_sock.register_b_transport(this, &DeviceVp::transport);
}

DeviceVp::~DeviceVp() = default;

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    if (tx.get_byte_enable_ptr() != nullptr) {
        tx.set_response_status(tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE);
        return;
    }
    const auto len = tx.get_data_length();
    if (tx.get_streaming_width() != len) {
        tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
        return;
    }
    const auto addr = static_cast<uint64_t>(tx.get_address());
    auto* ptr = tx.get_data_ptr();
    const auto cmd = tx.get_command();

    auto read_u32 = [&](uint32_t idx) -> uint32_t {
        uint32_t v = 0;
        std::memcpy(&v, ptr + 4 * idx, 4);
        return v;
    };
    auto write_u32 = [&](uint32_t idx, uint32_t v) {
        std::memcpy(ptr + 4 * idx, &v, 4);
    };

    if (addr < dvp::SimCore::MEM_SIZE) {
        if (cmd != tlm::TLM_WRITE_COMMAND || addr + len > dvp::SimCore::MEM_SIZE) {
            tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
            return;
        }
        sim->write_mem(static_cast<dvp::U32>(addr), ptr, len);
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
        return;
    }

    if (addr == 0x10000000ULL) {
        if (cmd != tlm::TLM_WRITE_COMMAND || len != 4) {
            tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
            return;
        }
        uint32_t val = read_u32(0);
        if (val & 2u) sim->reset();
        if (val & 1u) {
            sim->run();
            delay += sc_core::sc_time(sim->total_cycles, sc_core::SC_NS);
        }
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
        return;
    }

    if (addr == 0x10000004ULL) {
        if (cmd != tlm::TLM_WRITE_COMMAND || len != 4) {
            tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
            return;
        }
        uint32_t val = read_u32(0);
        if (val == 0 || val > dvp::SimCore::DEFAULT_LIMIT) val = dvp::SimCore::DEFAULT_LIMIT;
        sim->max_cycles = val;
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
        return;
    }

    if (addr == 0x10000020ULL || addr == 0x10000040ULL) {
        if (cmd != tlm::TLM_WRITE_COMMAND || len != 32) {
            tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
            return;
        }
        uint32_t eng = (addr == 0x10000020ULL) ? 0u : 1u;
        uint32_t words[8];
        for (int i = 0; i < 8; ++i) words[i] = read_u32(i);
        sim->push_tile(eng, words);
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
        return;
    }

    if (addr == 0x10000060ULL) {
        if (cmd != tlm::TLM_WRITE_COMMAND || len != 20) {
            tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
            return;
        }
        uint32_t words[5];
        for (int i = 0; i < 5; ++i) words[i] = read_u32(i);
        sim->push_dma(words);
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
        return;
    }

    if (addr == 0x10000100ULL) {
        if (cmd != tlm::TLM_READ_COMMAND || len != 48) {
            tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
            return;
        }
        uint32_t status = sim->done ? 1u : (sim->timeout ? 2u : 0u);
        write_u32(0, status);
        write_u32(1, sim->total_cycles);
        write_u32(2, sim->retired[0]);
        write_u32(3, sim->retired[1]);
        write_u32(4, sim->retired[2]);
        write_u32(5, sim->crc_final(0));
        write_u32(6, sim->crc_final(1));
        write_u32(7, sim->crc_final(2));
        write_u32(8, static_cast<uint32_t>(sim->ckpts.size()));
        write_u32(9, 0u);
        write_u32(10, 0u);
        write_u32(11, 0u);
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
        return;
    }

    if (addr >= 0x10001000ULL && addr < 0x10001000ULL + 16ULL * 192ULL && ((addr - 0x10001000ULL) % 16ULL == 0)) {
        if (cmd != tlm::TLM_READ_COMMAND || len != 16) {
            tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
            return;
        }
        size_t idx = static_cast<size_t>((addr - 0x10001000ULL) / 16ULL);
        if (idx >= sim->ckpts.size()) {
            tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
            return;
        }
        const auto& c = sim->ckpts[idx];
        write_u32(0, c.eng);
        write_u32(1, c.idx);
        write_u32(2, c.delta_cycles);
        write_u32(3, c.crc32);
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
        return;
    }

    tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
}
