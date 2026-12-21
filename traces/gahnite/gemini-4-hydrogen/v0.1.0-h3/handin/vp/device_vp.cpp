#include "device_vp.h"
#include "sim_core.h"
#include <cstring>

namespace vp {
void step_device(DeviceState& ds);
}

void DeviceState::soft_reset() {
    busy = false;
    done = false;
    limit = false;
    err = false;
    ckpts.clear();
    cycle = 0;

    for (int s = 0; s < 2; ++s) {
        sh[s] = vp::ShaderState{};
        sh[s].sid = static_cast<vp::u8>(s);
        for (int q = 0; q < 8; ++q) {
            sh[s].q_lane_ready[q].fill(true);
        }
        req_skid[s].clear();
        reply_skid[s].clear();
        demand_skid[s].clear();
        demand_fifo[s].clear();
    }

    block_ret_skid.clear();
    prefetch_skid.clear();
    mem_req_skid.clear();
    upgrade_skid.clear();
    fill_ret_skid.clear();
    walk_req_skid.clear();
    walk_ret_skid.clear();

    ingress_sel = 0;
    burst_cnt = 0;
    recirc_credits = 6;
    recirc_fifo.clear();
    exp_pipe.clear();
    split_pipe.clear();
    drain_queue.clear();
    zmask_pipe.clear();
    for (auto& c : comp_table) c = vp::CompSlot{};
    accum_stream_sel = 0;

    for (auto& t : tlb) t = vp::TlbEntry{};
    tlb_plru = 0;
    for (auto& d : dir_cache) d = vp::DirEntry{};
    dir_plru = 0;
    for (auto& w : walkers) w = vp::WalkSlot{};

    for (auto& f : fht) f = vp::FhtEntry{};
    has_parent_staging = false;
    parent_staging = vp::BlockReq{};
    pf_probe_queue.clear();
    pf_spacing = 0;

    l1_stream_sel = 0;
    for (auto& set : l1) {
        for (auto& way : set) way = vp::L1Way{};
    }
    l1_port_busy = 0;
    for (auto& m : mshrs) m = vp::MshrEntry{};
    fill_ret_fifo.clear();
    fill_fanout_active = false;
    fill_fanout_mshr = 0;
    fill_fanout_idx = 0;

    for (auto& b : banks) b = vp::SramBankState{};
    ret_bus = vp::RetBusTransfer{};
    bank_sel_ptr = 0;
    walk_burst_cnt = 0;
    last_ret_was_walk = false;
    last_ret_bank = 0;
}

DeviceVP::DeviceVP(sc_core::sc_module_name name)
    : sc_core::sc_module(name), state_(std::make_unique<DeviceState>()) {
    state_->reset_config();
    state_->soft_reset();
    target_socket.register_b_transport(this, &DeviceVP::transport);
}

DeviceVP::~DeviceVP() = default;

void DeviceVP::run_device() {
    auto& ds = *state_;
    ds.busy = true;
    ds.done = false;
    ds.limit = false;

    while (!ds.done) {
        if (ds.sh[0].halted && ds.sh[1].halted) {
            ds.done = true;
            ds.busy = false;
            break;
        }
        if (ds.cycle >= vp::CYCLE_LIMIT) {
            ds.limit = true;
            ds.done = true;
            ds.busy = false;
            break;
        }
        ++ds.cycle;
        vp::step_device(ds);
    }
}

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    (void)delay;
    auto addr = tx.get_address();
    auto cmd = tx.get_command();
    auto* ptr = tx.get_data_ptr();

    if (tx.get_byte_enable_ptr() != nullptr) {
        tx.set_response_status(tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE);
        return;
    }
    if (tx.get_data_length() != 4 || tx.get_streaming_width() != 4 || ptr == nullptr) {
        tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
        return;
    }
    if ((addr & 3ULL) != 0) {
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }
    if (cmd != tlm::TLM_READ_COMMAND && cmd != tlm::TLM_WRITE_COMMAND) {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        return;
    }

    auto read_le = [ptr]() -> vp::u32 {
        return static_cast<vp::u32>(ptr[0]) |
               (static_cast<vp::u32>(ptr[1]) << 8) |
               (static_cast<vp::u32>(ptr[2]) << 16) |
               (static_cast<vp::u32>(ptr[3]) << 24);
    };
    auto write_le = [ptr](vp::u32 v) {
        ptr[0] = static_cast<unsigned char>(v & 0xffu);
        ptr[1] = static_cast<unsigned char>((v >> 8) & 0xffu);
        ptr[2] = static_cast<unsigned char>((v >> 16) & 0xffu);
        ptr[3] = static_cast<unsigned char>((v >> 24) & 0xffu);
    };

    auto& ds = *state_;
    if (cmd == tlm::TLM_WRITE_COMMAND) {
        vp::u32 val = read_le();
        switch (addr) {
            case 0x0000: {
                if (val & 4u) ds.reset_config();
                if (val & 1u) ds.soft_reset();
                if ((val & 2u) && !(val & 5u)) {
                    if (!ds.busy && !ds.done) {
                        run_device();
                    }
                }
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            }
            case 0x0008:
                if (ds.busy) { ds.err = true; }
                else { ds.sel_stream = val & 1u; }
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            case 0x000c:
                if (ds.busy) { ds.err = true; }
                else { ds.sel_imem_idx = val & 0x3ffu; }
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            case 0x0010:
                if (ds.busy) { ds.err = true; }
                else { ds.imem[ds.sel_stream][ds.sel_imem_idx] = val; }
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            case 0x0014:
                if (ds.busy) { ds.err = true; }
                else { ds.sel_cfg_idx = val & 0x3fffu; }
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            case 0x0018:
                if (ds.busy) {
                    ds.err = true;
                } else {
                    vp::u32 idx = ds.sel_cfg_idx;
                    if (idx < 4u) {
                        ds.cfg.surf[idx].virt = (val & 1u) != 0;
                        ds.cfg.surf[idx].clamp = (val & 2u) != 0;
                    } else if (idx >= 0x10u && idx < 0x30u) {
                        vp::u32 s = (idx - 0x10u) >> 3;
                        vp::u32 w = (idx - 0x10u) & 7u;
                        ds.cfg.zmask[s][w] = val;
                    } else if (idx >= 0x2000u && idx < 0x4000u) {
                        ds.cfg.ptmap[idx - 0x2000u] = static_cast<vp::u16>(val & 0x1fffu);
                    }
                }
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            default:
                tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
                return;
        }
    } else {
        vp::u32 out = 0;
        if (addr == 0x0000) {
            out = (ds.busy ? 1u : 0u) | (ds.done ? 2u : 0u) |
                  (ds.limit ? 4u : 0u) | (ds.err ? 8u : 0u);
        } else if (addr == 0x0004) {
            out = vp::CYCLE_LIMIT;
        } else if (addr == 0x0020) {
            out = ds.sh[0].ops;
        } else if (addr == 0x0024) {
            out = ds.sh[1].ops;
        } else if (addr == 0x0028) {
            out = ds.sh[0].digest;
        } else if (addr == 0x002c) {
            out = ds.sh[1].digest;
        } else if (addr == 0x0030) {
            out = static_cast<vp::u32>(ds.ckpts.size() & 0x7ffu);
        } else if (addr >= 0x1000 && addr <= 0x3fff) {
            vp::u32 off = static_cast<vp::u32>(addr - 0x1000);
            vp::u32 rec = off / 12u;
            vp::u32 word = (off % 12u) / 4u;
            if (rec < ds.ckpts.size()) {
                if (word == 0) out = ds.ckpts[rec].id;
                else if (word == 1) out = ds.ckpts[rec].cyc;
                else out = ds.ckpts[rec].digest;
            }
        } else {
            tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
            return;
        }
        write_le(out);
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
    }
}
