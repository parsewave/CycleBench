#include "device_vp.h"
#include "sim_core.h"
#include "sim_mem.h"
#include <algorithm>
#include <cstring>

namespace {

inline uint32_t load_le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline void store_le32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

} // namespace

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    socket.register_b_transport(this, &DeviceVp::transport);
    for (auto& im : insn_mem_) im.fill(vp::kInvalidInsn);
    init_mem_.fill(0);
}

DeviceVp::~DeviceVp() = default;

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    // Reject invalid generic payload attributes
    if (tx.get_byte_enable_ptr() != nullptr) {
        tx.set_response_status(tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE);
        return;
    }
    if (tx.get_data_length() != 4 || tx.get_streaming_width() != 4 || tx.get_data_ptr() == nullptr) {
        tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
        return;
    }
    uint64_t addr64 = tx.get_address();
    if ((addr64 & 3ULL) != 0) {
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }
    uint32_t addr = static_cast<uint32_t>(addr64);
    tlm::tlm_command cmd = tx.get_command();

    if (cmd == tlm::TLM_WRITE_COMMAND) {
        uint32_t val = load_le32(tx.get_data_ptr());
        if (addr < 0x3000u) {
            uint32_t c = addr >> 12;
            uint32_t i = (addr & 0xFFFu) >> 2;
            if (c < vp::kNumCores && i < vp::kMaxWordsPerCore) {
                insn_mem_[c][i] = val;
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            }
            tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
            return;
        }
        if (addr >= 0x10000u && addr < 0x20000u) {
            uint32_t off = addr - 0x10000u;
            store_le32(&init_mem_[off], val);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x20000u) {
            target_ops_ = val & 0xFFFFu;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x20004u) {
            if ((val & 1u) != 0) {
                uint32_t elapsed = 0;
                run_simulation(elapsed);
                delay += sc_core::sc_time(static_cast<double>(elapsed) * 10.0, sc_core::SC_NS);
            }
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x2000Cu) {
            run_cap_ = val;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }

    if (cmd == tlm::TLM_READ_COMMAND) {
        uint32_t val = 0;
        if (addr == 0x20008u) {
            val = status_word_;
        } else if (addr == 0x2000Cu) {
            val = run_cap_;
        } else if (addr == 0x20010u) {
            val = frozen_totals_[0];
        } else if (addr == 0x20014u) {
            val = frozen_totals_[1];
        } else if (addr == 0x20018u) {
            val = frozen_totals_[2];
        } else if (addr == 0x2001Cu) {
            val = final_mem_crc_;
        } else if (addr >= 0x30000u && addr < 0x30600u) {
            uint32_t rec_idx = (addr - 0x30000u) >> 4;
            uint32_t field = (addr & 0xFu) >> 2;
            if (rec_idx < ckpts_.size()) {
                const auto& r = ckpts_[rec_idx];
                if (field == 0) val = r.core & 3u;
                else if (field == 1) val = r.idx & 0xFFFFu;
                else if (field == 2) val = r.dt;
                else val = r.digest;
            }
        } else {
            tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
            return;
        }
        store_le32(tx.get_data_ptr(), val);
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
        return;
    }

    tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
}

void DeviceVp::run_simulation(uint32_t& elapsed_cycles) {
    status_word_ = 0;
    frozen_totals_.fill(0);
    final_mem_crc_ = 0;
    ckpts_.clear();

    std::array<uint8_t, vp::kMemBytes> mem = init_mem_;
    std::array<vp::Core, 3> cores;
    for (uint8_t c = 0; c < 3; ++c) {
        cores[c].reset(c, target_ops_, &insn_mem_[c]);
    }
    vp::MemorySystem mem_sys;
    mem_sys.reset(&mem);

    uint32_t cap = (run_cap_ == 0) ? vp::kDefaultCap : run_cap_;
    bool all_done = false;
    bool faulted = false;

    for (uint32_t tick = 0; tick < cap; ++tick) {
        // 1. Shared Divider
        mem_sys.divider.step(cores);

        // 2. Memory Subsystem (LSU/SB/L1D/Prefetch/Xbar/Dir/L2/WBB/ECC/DRAM)
        mem_sys.step(tick, cores);

        // 3. Core Pipelines (M/X2->W, X1->M/X2, D->X1, F->D, Fetch)
        for (int c = 0; c < 3; ++c) {
            bool rdiv = false;
            uint8_t ddur = 0;
            cores[c].step_pipeline(tick, rdiv, ddur);
            if (cores[c].faulted) faulted = true;
        }
        if (faulted) break;

        // 4. Writeback & Checkpoint (retires W_slot at end of tick -> tick+1 elapsed)
        for (int c = 0; c < 3; ++c) {
            cores[c].step_wb(tick, ckpts_);
            if (cores[c].faulted) faulted = true;
        }
        if (faulted) break;
        if (cores[0].finished && cores[1].finished && cores[2].finished) {
            all_done = true;
            break;
        }
    }

    // Sort checkpoints in ascending (core, idx) order
    std::sort(ckpts_.begin(), ckpts_.end(), [](const vp::CkptRecord& a, const vp::CkptRecord& b) {
        if (a.core != b.core) return a.core < b.core;
        return a.idx < b.idx;
    });

    if (all_done) {
        mem_sys.flush_all_dirty(cores);
        final_mem_crc_ = vp::crc32_bytes(mem.data(), mem.size());
        for (int c = 0; c < 3; ++c) {
            frozen_totals_[c] = cores[c].frozen_total;
        }
        elapsed_cycles = std::max({frozen_totals_[0], frozen_totals_[1], frozen_totals_[2]});
        uint32_t n = static_cast<uint32_t>(ckpts_.size()) & 0xFFFFu;
        status_word_ = (1u << 16) | n; // done bit 16
    } else {
        // Timeout or fault: expose complete checkpoints only, bit 17 = timeout
        elapsed_cycles = cap;
        uint32_t n = static_cast<uint32_t>(ckpts_.size()) & 0xFFFFu;
        status_word_ = (2u << 16) | n;
    }
}
