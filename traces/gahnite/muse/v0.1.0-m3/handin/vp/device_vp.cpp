#include "device_vp.h"
#include "sim.h"

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    target_socket.register_b_transport(this, &DeviceVP::transport);
    config_reset();
}

void DeviceVP::config_reset() {
    surf.fill(0);
    for (auto& row : zmask) row.fill(0);
    ptmap.fill(0);
    ptmap_custom.fill(false);
}
void DeviceVP::soft_reset() {
    busy = false; done = false; limit_flag = false; err_flag = false;
    ops = {0, 0};
    digests = {devsim::kFnvInit, devsim::kFnvInit};
    checkpoints.clear();
}
void DeviceVP::apply_config(std::uint32_t index, std::uint32_t data) {
    if (index < 4) surf[index] = data & 3u;
    else if (index >= 0x10 && index < 0x10 + 32) {
        std::uint32_t o = index - 0x10;
        zmask[o / 8][o % 8] = data;
    } else if (index >= 0x2000 && index < 0x2000 + 8192) {
        std::uint32_t v = index - 0x2000;
        ptmap[v] = std::uint16_t(data & 0x1fffu);
        ptmap_custom[v] = true;
    }
}

void DeviceVP::run_device() {
    devsim::SimOut r = devsim::run_simulation(imem, surf, zmask, ptmap, ptmap_custom);
    ops = r.ops; digests = r.digests;
    limit_flag = r.limit; err_flag = r.err;
    checkpoints.clear();
    for (auto& c : r.ckpts) checkpoints.push_back({c.stream, c.index, c.cyc, c.digest});
    busy = false; done = true;
}

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    std::uint64_t addr = tx.get_address();
    unsigned char* ptr = tx.get_data_ptr();
    bool ok = tx.get_data_length() == 4 && ptr != nullptr && (addr % 4) == 0;
    auto rd32 = [&]() {
        return std::uint32_t(ptr[0]) | std::uint32_t(ptr[1]) << 8 |
               std::uint32_t(ptr[2]) << 16 | std::uint32_t(ptr[3]) << 24;
    };
    auto wr32 = [&](std::uint32_t v) {
        for (int i = 0; i < 4; ++i) ptr[i] = static_cast<unsigned char>((v >> (8 * i)) & 0xffu);
    };
    if (ok && tx.is_write()) {
        std::uint32_t v = rd32();
        switch (addr) {
            case 0x0000:
                if (v & 4u) config_reset();
                if (v & 1u) soft_reset();
                if ((v & 2u) && !(v & 5u)) {
                    soft_reset();
                    busy = true;
                    run_device();
                }
                break;
            case 0x0008: ins_stream = v & 1u; break;
            case 0x000c: ins_index = v & 0x3ffu; break;
            case 0x0010: imem[ins_stream][ins_index] = v; break;
            case 0x0014: cfg_index = v & 0x3fffu; break;
            case 0x0018:
                if (busy) err_flag = true;
                else apply_config(cfg_index, v);
                break;
            default: ok = false; break;
        }
    } else if (ok && tx.is_read()) {
        std::uint32_t v = 0;
        if (addr >= 0x1000 && addr < 0x4000) {
            std::uint32_t off = std::uint32_t(addr - 0x1000);
            std::uint32_t rec = off / 12, word = (off % 12) / 4;
            if ((off % 12) % 4 != 0) ok = false;
            else if (rec < checkpoints.size()) {
                const auto& c = checkpoints[rec];
                v = word == 0 ? ((c.stream << 16) | (c.index & 0xffffu)) : word == 1 ? c.cyc : c.digest;
            }
        } else {
            switch (addr) {
                case 0x0000:
                    v = (busy ? 1u : 0u) | (done ? 2u : 0u) | (limit_flag ? 4u : 0u) | (err_flag ? 8u : 0u);
                    break;
                case 0x0004: v = std::uint32_t(devsim::kCycleLimit); break;
                case 0x0020: v = ops[0]; break;
                case 0x0024: v = ops[1]; break;
                case 0x0028: v = digests[0]; break;
                case 0x002c: v = digests[1]; break;
                case 0x0030: v = std::uint32_t(checkpoints.size()); break;
                default: ok = false; break;
            }
        }
        if (ok) wr32(v);
    } else ok = false;
    tx.set_response_status(ok ? tlm::TLM_OK_RESPONSE : tlm::TLM_COMMAND_ERROR_RESPONSE);
}
