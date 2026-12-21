#include "device_vp.h"

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_module(name) {
    target.register_b_transport(this, &DeviceVP::transport);
    reset_all();
    SC_THREAD(run_loop);
}

void DeviceVP::reset_all() {
    cores[0].reset(0);
    cores[1].reset(1);
    cache.reset();
    mem.reset();
    for (auto& r : pending_dram_resps) r = vp::DramResp{};
    for (auto& r : pending_cache_resps) r = vp::CachePortResp{};
    pending_p2_refill_accepted = false;
    running = false;
    done = false;
    timeout = false;
    cycle = 0;
    records.clear();
}

void DeviceVP::run_loop() {
    while (true) {
        wait(1, sc_core::SC_NS);
        if (running && !done) {
            step_cycle();
        }
    }
}

void DeviceVP::step_cycle() {
    if (cycle >= 200000) {
        timeout = true;
        done = true;
        running = false;
        return;
    }

    // 1. Advance cache & memory (delivering responses produced at cycle-1, or producing responses for this cycle)
    //Wait: let's advance cores first with pending_dram_resps / pending_cache_resps,
    //then offer new port requests, then tick cache and memory!
    bool to0 = false, to1 = false;
    cores[0].step_before_downstream(cycle, pending_dram_resps[0], pending_cache_resps[0], to0, records);
    cores[1].step_before_downstream(cycle, pending_dram_resps[1], pending_cache_resps[1], to1, records);
    if (to0 || to1) {
        timeout = true;
        done = true;
        running = false;
        return;
    }

    std::array<vp::CachePortResp, 2> next_cache_resps{};
    cache.tick(cycle, mem, pending_dram_resps[2], pending_p2_refill_accepted, next_cache_resps);

    // Collect port offers (accepted into Cache PortSlot for next cycle, or Direct DRAM this cycle)
    vp::DramReq d_req[2]{};
    bool want_d[2]{false, false};
    vp::CachePortReq c_req[2]{};
    bool want_c[2]{false, false};

    for (int i = 0; i < 2; ++i) {
        cores[i].step_port_offer(d_req[i], want_d[i], c_req[i], want_c[i]);
        if (want_c[i]) {
            if (cache.try_accept(i, c_req[i])) {
                cores[i].notify_cache_accepted();
            }
        }
    }

    bool p0_acc = false, p1_acc = false, p2_acc = false;
    std::array<vp::DramResp, 3> next_dram_resps{};
    mem.tick(cycle,
             want_d[0] ? d_req[0] : vp::DramReq{}, p0_acc,
             want_d[1] ? d_req[1] : vp::DramReq{}, p1_acc,
             p2_acc,
             next_dram_resps);

    if (want_d[0] && p0_acc) cores[0].notify_direct_accepted();
    if (want_d[1] && p1_acc) cores[1].notify_direct_accepted();

    pending_cache_resps = next_cache_resps;
    pending_dram_resps = next_dram_resps;
    pending_p2_refill_accepted = p2_acc;

    cycle++;

    if (cores[0].is_halted() && cores[1].is_halted() &&
        cores[0].is_port_idle() && cores[1].is_port_idle() &&
        cache.is_idle() && mem.is_idle()) {
        done = true;
        running = false;
        return;
    }

    if (cycle >= 200000) {
        timeout = true;
        done = true;
        running = false;
        return;
    }
}

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    uint64_t addr = tx.get_address();
    if (tx.get_data_length() != 4 || tx.get_streaming_width() != 4 ||
        tx.get_byte_enable_ptr() != nullptr || (addr & 3u) != 0 ||
        tx.get_data_ptr() == nullptr) {
        tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
        return;
    }

    unsigned char* ptr = tx.get_data_ptr();
    auto read_val = [&]() -> uint32_t {
        return static_cast<uint32_t>(ptr[0]) |
               (static_cast<uint32_t>(ptr[1]) << 8) |
               (static_cast<uint32_t>(ptr[2]) << 16) |
               (static_cast<uint32_t>(ptr[3]) << 24);
    };
    auto write_val = [&](uint32_t v) {
        ptr[0] = static_cast<unsigned char>(v & 0xffu);
        ptr[1] = static_cast<unsigned char>((v >> 8) & 0xffu);
        ptr[2] = static_cast<unsigned char>((v >> 16) & 0xffu);
        ptr[3] = static_cast<unsigned char>((v >> 24) & 0xffu);
    };

    if (tx.get_command() == tlm::TLM_WRITE_COMMAND) {
        uint32_t val = read_val();
        if (addr < 0x4000u) {
            cores[0].imem[addr >> 2] = val;
        } else if (addr < 0x8000u) {
            cores[1].imem[(addr - 0x4000u) >> 2] = val;
        } else if (addr >= 0x10000000u && addr <= 0x1003fffcu) {
            mem.preload_word((addr >> 2) & 0xffffu, val);
        } else if (addr >= 0x20000000u && addr <= 0x2003fffcu) {
            mem.preload_word(0x10000u | ((addr >> 2) & 0xffffu), val);
        } else if (addr == 0x40000000u) {
            if (val & 2u) reset_all();
            if (val & 1u) {
                running = true;
            }
        } else if (addr == 0x40000004u) {
            // Writes ignored
        } else {
            tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
            return;
        }
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
    } else if (tx.get_command() == tlm::TLM_READ_COMMAND) {
        if (addr == 0x40000004u) {
            write_val(200000u);
        } else if (addr == 0x40000008u) {
            uint32_t n = static_cast<uint32_t>(records.size());
            if (n > 64u) n = 64u;
            uint32_t status = (done ? 1u : 0u) | (timeout ? 2u : 0u) | (n << 8);
            write_val(status);
        } else if (addr >= 0x40000100u && addr < 0x40000100u + 64u * 16u) {
            uint32_t off = static_cast<uint32_t>(addr - 0x40000100u);
            uint32_t idx = off >> 4;
            uint32_t field = (off >> 2) & 3u;
            uint32_t val = 0;
            if (idx < records.size()) {
                const auto& r = records[idx];
                if (field == 0) val = static_cast<uint32_t>(r.core & 1u) | (static_cast<uint32_t>(r.idx) << 1);
                else if (field == 1) val = r.delta;
                else if (field == 2) val = r.crc;
                else val = 0;
            }
            write_val(val);
        } else {
            tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
            return;
        }
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
    } else {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
    }
}
