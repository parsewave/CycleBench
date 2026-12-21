#include "device_vp.h"
#include "sim_cache.h"
#include "sim_core.h"
#include "sim_dram.h"
#include <array>
#include <vector>

struct DeviceVP::Impl {
    std::array<vp::Core, 2> cores;
    vp::DataCache cache;
    vp::DramController dram;

    bool done = false;
    bool timed_out = false;
    std::vector<vp::CheckpointRecord> records;

    Impl() { reset_all(true); }

    void reset_all(bool clear_mems) {
        cores[0].reset(0, clear_mems);
        cores[1].reset(1, clear_mems);
        cache.reset();
        dram.reset(clear_mems);
        done = false;
        timed_out = false;
        records.clear();
    }

    void run_simulation() {
        done = false;
        timed_out = false;
        records.clear();

        for (uint32_t cycle = 1; cycle <= vp::MAX_CYCLES; ++cycle) {
            // 1. Cores prepare their data port offers
            cores[0].prepare_offer();
            cores[1].prepare_offer();
            std::array<vp::PortReq, 2> core_offers = {cores[0].offer_req, cores[1].offer_req};

            // 2. Cache prepares its Port 2 offers (refill req & WBB beat)
            vp::CacheRefillReq refill_offer{};
            vp::CacheWbBeat wb_offer{};
            cache.prepare_dram_offers(refill_offer, wb_offer);

            // 3. Step DRAM Controller (handles direct offers & cache Port 2 offers)
            std::array<bool, 2> direct_accepted = {false, false};
            std::array<vp::PortResp, 2> direct_resps{};
            bool refill_accepted = false;
            bool wb_accepted = false;
            vp::CacheRefillBeat refill_beat{};

            dram.step(cycle, core_offers, direct_accepted, direct_resps,
                      refill_offer, wb_offer, refill_accepted, wb_accepted, refill_beat);

            // 4. Step Shared Data Cache (handles cached offers & refill beat)
            std::array<bool, 2> cached_accepted = {false, false};
            std::array<vp::PortResp, 2> cached_resps{};
            cache.step(core_offers, cached_accepted, cached_resps,
                       refill_accepted, wb_accepted, refill_beat);

            // 5. Step Core 0 then Core 1 (ties emit Core 0 record before Core 1 record!)
            for (int c = 0; c < 2; ++c) {
                bool acc = (core_offers[c].path == vp::MemPath::CACHED) ? cached_accepted[c]
                         : (core_offers[c].path == vp::MemPath::DIRECT) ? direct_accepted[c]
                                                                        : true;
                cores[c].step(cycle, acc, cached_resps[c], direct_resps[c], records);
            }

            if (cores[0].timeout_cap || cores[1].timeout_cap) {
                done = true;
                timed_out = true;
                return;
            }

            if (cores[0].is_drained() && cores[1].is_drained() &&
                cache.is_idle() && dram.is_drained()) {
                done = true;
                timed_out = false;
                return;
            }
        }

        done = true;
        timed_out = true;
    }
};

DeviceVP::DeviceVP(sc_core::sc_module_name name)
    : sc_module(name), impl_(std::make_unique<Impl>()) {
    target.register_b_transport(this, &DeviceVP::transport);
}

DeviceVP::~DeviceVP() = default;

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    if (tx.get_data_length() != 4 || tx.get_streaming_width() != 4 ||
        tx.get_byte_enable_ptr() != nullptr || (tx.get_address() & 3ull) != 0) {
        tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
        return;
    }
    uint64_t addr64 = tx.get_address();
    if (addr64 > 0xffffffffull) {
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }
    uint32_t addr = static_cast<uint32_t>(addr64);
    unsigned char* ptr = tx.get_data_ptr();
    auto read_le = [&]() -> uint32_t {
        return static_cast<uint32_t>(ptr[0]) |
               (static_cast<uint32_t>(ptr[1]) << 8) |
               (static_cast<uint32_t>(ptr[2]) << 16) |
               (static_cast<uint32_t>(ptr[3]) << 24);
    };
    auto write_le = [&](uint32_t v) {
        ptr[0] = static_cast<unsigned char>(v & 0xffu);
        ptr[1] = static_cast<unsigned char>((v >> 8) & 0xffu);
        ptr[2] = static_cast<unsigned char>((v >> 16) & 0xffu);
        ptr[3] = static_cast<unsigned char>((v >> 24) & 0xffu);
    };

    tlm::tlm_command cmd = tx.get_command();
    if (cmd == tlm::TLM_WRITE_COMMAND) {
        uint32_t val = read_le();
        if (addr < 0x4000u) {
            impl_->cores[0].imem[addr >> 2] = val;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else if (addr < 0x8000u) {
            impl_->cores[1].imem[(addr - 0x4000u) >> 2] = val;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else if (addr >= 0x10000000u && addr <= 0x1003fffcu) {
            impl_->dram.mem[(addr >> 2) & 0xffffu] = val;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else if (addr >= 0x20000000u && addr <= 0x2003fffcu) {
            impl_->dram.mem[0x10000u | ((addr >> 2) & 0xffffu)] = val;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else if (addr == 0x40000000u) {
            if (val & 2u) {
                impl_->reset_all(true);
            }
            if (val & 1u) {
                impl_->run_simulation();
                delay += sc_core::sc_time(1, sc_core::SC_NS);
            }
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else if (addr == 0x40000004u) {
            // Writes ignored
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else {
            tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        }
    } else if (cmd == tlm::TLM_READ_COMMAND) {
        if (addr == 0x40000004u) {
            write_le(vp::MAX_CYCLES);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else if (addr == 0x40000008u) {
            uint32_t n = static_cast<uint32_t>(std::min<size_t>(impl_->records.size(), 64));
            uint32_t status = (impl_->done ? 1u : 0u) |
                              (impl_->timed_out ? 2u : 0u) |
                              (n << 8);
            write_le(status);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else if (addr >= 0x40000100u && addr < 0x40000100u + 64u * 16u) {
            uint32_t off = addr - 0x40000100u;
            uint32_t rec_idx = off >> 4;
            uint32_t word_idx = (off >> 2) & 3u;
            uint32_t v = 0;
            if (rec_idx < impl_->records.size()) {
                const auto& r = impl_->records[rec_idx];
                if (word_idx == 0) v = (r.idx << 1) | (r.core & 1u);
                else if (word_idx == 1) v = r.delta;
                else if (word_idx == 2) v = r.crc;
                else v = 0;
            }
            write_le(v);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else {
            tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        }
    } else {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
    }
}
