#include "device_vp.h"
#include "engine.h"

namespace {
constexpr int kCycleLimit = 262144;
constexpr std::uint32_t kDigestInit = 0x811c9dc5u;
}  // namespace


DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    target_socket.register_b_transport(this, &DeviceVP::transport);
    config_reset();
    soft_reset();
}

void DeviceVP::config_reset() {
    surf_.fill(0);
    for (auto& row : zmask_) row.fill(0);
    ptmap_.fill(0);
    ptmap_custom_.fill(false);
}

void DeviceVP::soft_reset() {
    busy_ = false;
    done_ = false;
    limit_ = false;
    err_ = false;
    ops_.fill(0);
    digests_.fill(kDigestInit);
    records_.clear();
}

void DeviceVP::write_config(std::uint32_t idx, std::uint32_t value) {
    if (idx < 4) {
        surf_[idx] = value & 3u;
    } else if (idx >= 0x10 && idx < 0x30) {
        std::uint32_t s = (idx - 0x10) / 8;
        std::uint32_t w = (idx - 0x10) % 8;
        zmask_[s][w] = value;
    } else if (idx >= 0x2000 && idx < 0x4000) {
        std::uint32_t v = idx - 0x2000;
        ptmap_[v] = value & 0x1fffu;
        ptmap_custom_[v] = true;
    }
}

void DeviceVP::run_device() {
    vp_engine::Input in;
    in.imem = imem_;
    in.surf = surf_;
    in.zmask = zmask_;
    in.ptmap = ptmap_;
    in.ptmap_custom = ptmap_custom_;
    vp_engine::Output out = vp_engine::run_engine(in);
    ops_ = out.ops;
    digests_ = out.digests;
    records_.clear();
    for (auto& r : out.records) {
        Record rec;
        rec.id = r.id;
        rec.delta = r.delta;
        rec.digest = r.digest;
        records_.push_back(rec);
    }
    busy_ = false;
    done_ = true;
    limit_ = (out.status == 1);
    err_ = (out.status == 2) || err_;
}

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    auto fail = [&]() { tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE); };
    if (tx.get_data_length() != 4 || tx.get_data_ptr() == nullptr ||
        (tx.get_address() & 3u) != 0) {
        fail();
        return;
    }
    std::uint64_t addr = tx.get_address();
    unsigned char* data = tx.get_data_ptr();
    bool is_read = tx.get_command() == tlm::TLM_READ_COMMAND;
    bool is_write = tx.get_command() == tlm::TLM_WRITE_COMMAND;
    if (!is_read && !is_write) {
        fail();
        return;
    }
    auto get_word = [&]() {
        return std::uint32_t(data[0]) | (std::uint32_t(data[1]) << 8) |
               (std::uint32_t(data[2]) << 16) | (std::uint32_t(data[3]) << 24);
    };
    auto put_word = [&](std::uint32_t v) {
        data[0] = static_cast<unsigned char>(v & 255u);
        data[1] = static_cast<unsigned char>((v >> 8) & 255u);
        data[2] = static_cast<unsigned char>((v >> 16) & 255u);
        data[3] = static_cast<unsigned char>((v >> 24) & 255u);
    };
    bool ok = true;
    if (is_write) {
        std::uint32_t v = get_word();
        if (addr == 0x00) {
            if (v & 4u) config_reset();
            if (v & 1u) soft_reset();
            if ((v & 2u) && !busy_) {
                busy_ = true;
                done_ = false;
                run_device();
            }
        } else if (addr == 0x08) {
            sel_ = v & 1u;
        } else if (addr == 0x0c) {
            imem_idx_ = v & 0x3ffu;
        } else if (addr == 0x10) {
            imem_[sel_][imem_idx_] = v;
        } else if (addr == 0x14) {
            cfg_idx_ = v & 0x3fffu;
        } else if (addr == 0x18) {
            if (busy_) err_ = true;
            else write_config(cfg_idx_, v);
        } else {
            ok = false;
        }
    } else {
        std::uint32_t v = 0;
        if (addr == 0x00) {
            v = (busy_ ? 1u : 0u) | (done_ ? 2u : 0u) | (limit_ ? 4u : 0u) | (err_ ? 8u : 0u);
        } else if (addr == 0x04) {
            v = std::uint32_t(kCycleLimit);
        } else if (addr == 0x20) {
            v = ops_[0];
        } else if (addr == 0x24) {
            v = ops_[1];
        } else if (addr == 0x28) {
            v = digests_[0];
        } else if (addr == 0x2c) {
            v = digests_[1];
        } else if (addr == 0x30) {
            v = std::uint32_t(records_.size()) & 0x7ffu;
        } else if (addr >= 0x1000 && addr < 0x1000 + 12u * 1024u) {
            std::uint32_t off = std::uint32_t(addr - 0x1000);
            std::uint32_t rec = off / 12;
            std::uint32_t word = off % 12;
            if (word == 0 || word == 4 || word == 8) {
                if (rec < records_.size()) {
                    v = (word == 0) ? records_[rec].id
                        : (word == 4) ? records_[rec].delta
                                      : records_[rec].digest;
                } else {
                    v = 0;
                }
            } else {
                ok = false;
            }
        } else {
            ok = false;
        }
        if (ok) put_word(v);
    }
    tx.set_response_status(ok ? tlm::TLM_OK_RESPONSE : tlm::TLM_COMMAND_ERROR_RESPONSE);
}
