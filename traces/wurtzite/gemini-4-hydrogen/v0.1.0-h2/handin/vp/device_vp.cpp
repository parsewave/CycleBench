#include "device_vp.h"
#include "sim_core.h"
#include "sim_mem.h"
#include <algorithm>
#include <array>
#include <vector>

struct DeviceVP::Impl {
    static constexpr uint32_t kMaxCycles = 200000u;

    sc_core::sc_clock clk{"clk", sc_core::sc_time(1, sc_core::SC_NS), 0.5, sc_core::sc_time(0.5, sc_core::SC_NS), true};
    std::array<vp::Core, 2> cores{};
    vp::MemorySystem mem{};
    std::vector<vp::CheckpointRecord> records{};

    bool running = false;
    bool done = false;
    bool timeout = false;
    uint32_t cycle = 0;

    void reset_all() {
        running = false;
        done = false;
        timeout = false;
        cycle = 0;
        records.clear();
        mem.reset();
        cores[0].reset(0);
        cores[1].reset(1);
    }

    void start_run() {
        if (!done) {
            running = true;
        }
    }

    void step_cycle() {
        if (!running || done) return;
        cycle++;
        // Resolve combinational direct port admission grants for this cycle
        mem.prepare_port_grants(cores[0].peek_wants_direct(), cores[1].peek_wants_direct());
        // Core ticks run first (polling responses ready from previous cycle's memory tick)
        cores[0].tick(cycle, mem, records);
        cores[1].tick(cycle, mem, records);

        if (cores[0].timeout_hit || cores[1].timeout_hit) {
            timeout = true;
            done = true;
            running = false;
            return;
        }

        mem.tick(cycle);

        bool all_done = !cores[0].has_pending_work() &&
                        !cores[1].has_pending_work() &&
                        !mem.has_pending_work();
        if (all_done) {
            done = true;
            running = false;
        } else if (cycle >= kMaxCycles) {
            timeout = true;
            done = true;
            running = false;
        }
    }
};

DeviceVP::DeviceVP(sc_core::sc_module_name name)
    : sc_module(name), impl(std::make_unique<Impl>()) {
    target.register_b_transport(this, &DeviceVP::transport);
    impl->reset_all();
    SC_METHOD(tick_cb);
    sensitive << impl->clk.posedge_event();
    dont_initialize();
}

DeviceVP::~DeviceVP() = default;

void DeviceVP::tick_cb() {
    impl->step_cycle();
}

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    (void)delay;
    if (tx.get_data_length() != 4 || tx.get_streaming_width() != 4 ||
        tx.get_byte_enable_ptr() != nullptr || tx.get_data_ptr() == nullptr) {
        tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
        return;
    }

    uint64_t addr64 = tx.get_address();
    if ((addr64 & 3ULL) != 0 || addr64 > 0xffffffffULL) {
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }

    uint32_t addr = static_cast<uint32_t>(addr64);
    unsigned char* ptr = tx.get_data_ptr();
    auto cmd = tx.get_command();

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

    if (cmd == tlm::TLM_WRITE_COMMAND) {
        uint32_t val = read_word();
        if (addr < 0x4000u) {
            impl->cores[0].imem[addr >> 2] = val;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else if (addr < 0x8000u) {
            impl->cores[1].imem[(addr - 0x4000u) >> 2] = val;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else if (addr >= 0x10000000u && addr <= 0x1003fffcu) {
            uint32_t p = (addr >> 2) & 0xffffu;
            impl->mem.mem_array[p] = val;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else if (addr >= 0x20000000u && addr <= 0x2003fffcu) {
            uint32_t p = 0x10000u | ((addr >> 2) & 0xffffu);
            impl->mem.mem_array[p] = val;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else if (addr == 0x40000000u) {
            if (val & 2u) impl->reset_all();
            if (val & 1u) impl->start_run();
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else if (addr == 0x40000004u) {
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else {
            tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        }
        return;
    }

    if (cmd == tlm::TLM_READ_COMMAND) {
        if (addr < 0x4000u) {
            write_word(impl->cores[0].imem[addr >> 2]);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else if (addr < 0x8000u) {
            write_word(impl->cores[1].imem[(addr - 0x4000u) >> 2]);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else if (addr >= 0x10000000u && addr <= 0x1003fffcu) {
            uint32_t p = (addr >> 2) & 0xffffu;
            write_word(impl->mem.mem_array[p]);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else if (addr >= 0x20000000u && addr <= 0x2003fffcu) {
            uint32_t p = 0x10000u | ((addr >> 2) & 0xffffu);
            write_word(impl->mem.mem_array[p]);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else if (addr == 0x40000004u) {
            write_word(Impl::kMaxCycles);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else if (addr == 0x40000008u) {
            uint32_t n = static_cast<uint32_t>(std::min<size_t>(impl->records.size(), 64));
            uint32_t status = (impl->done ? 1u : 0u) | (impl->timeout ? 2u : 0u) | ((n & 0xffu) << 8);
            write_word(status);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else if (addr >= 0x40000100u && addr < 0x40000500u) {
            uint32_t off = addr - 0x40000100u;
            uint32_t idx = off >> 4;
            uint32_t word_off = (off >> 2) & 3u;
            uint32_t val = 0;
            if (idx < impl->records.size()) {
                const auto& r = impl->records[idx];
                if (word_off == 0) val = (r.index << 1) | (r.core & 1u);
                else if (word_off == 1) val = r.delta;
                else if (word_off == 2) val = r.crc;
                else val = 0;
            }
            write_word(val);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
        } else {
            tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        }
        return;
    }

    tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
}
