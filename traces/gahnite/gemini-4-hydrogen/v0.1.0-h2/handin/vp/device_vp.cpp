#include "device_vp.h"
#include "hw_types.h"
#include "memory.h"
#include "sampler.h"
#include "shader.h"
#include <cstring>

namespace vp {

struct DeviceImpl {
    ConfigSpace cfg;
    MemorySubsystem mem;
    SamplerSubsystem sampler;
    std::array<ShaderCore, 2> shaders;

    // MMIO state
    bool busy = false;
    bool done = false;
    bool limit_hit = false;
    bool err = false;

    u32 imem_stream = 0;
    u32 imem_addr = 0;
    u32 cfg_addr = 0;

    std::array<Checkpoint, MAX_CKPTS> ckpts{};
    u32 ckpt_count = 0;
    std::array<u32, 2> stream_ckpt_idx{};
    std::array<u32, 2> prev_ckpt_cyc{};

    DeviceImpl() {
        cfg.reset_config();
        for (int s = 0; s < 2; ++s) shaders[s].imem.fill(0);
        soft_reset();
    }

    void soft_reset() {
        busy = false;
        done = false;
        limit_hit = false;
        err = false;
        ckpt_count = 0;
        stream_ckpt_idx = {0, 0};
        prev_ckpt_cyc = {0, 0};
        mem.reset(&cfg);
        sampler.reset(&cfg, &mem);
        for (u8 s = 0; s < 2; ++s) {
            shaders[s].reset(s, &cfg, &sampler, &mem);
        }
    }

    void config_reset() {
        cfg.reset_config();
    }

    void run_simulation() {
        busy = true;
        done = false;
        limit_hit = false;
        err = false;

        for (u32 cyc = 1; cyc <= CYCLE_LIMIT; ++cyc) {
            std::array<ShaderCore::RetireEvent, 2> evs{};

            sampler.begin_cycle();
            mem.begin_cycle();

            // Shaders receive replies, push tex_fifo, retire ROB, execute, decode, fetch
            for (int s = 0; s < 2; ++s) {
                evs[s] = shaders[s].step(cyc);
            }
            // Shared sampler & memory step
            sampler.step();
            mem.step();

            // End-of-cycle skid cleanup
            sampler.end_cycle();
            mem.end_cycle();

            // Checkpoints in stream order (0 then 1)
            for (u32 s = 0; s < 2; ++s) {
                if (evs[s].retired && (evs[s].new_ops % 128U) == 0) {
                    if (ckpt_count >= MAX_CKPTS) {
                        err = true;
                    } else {
                        Checkpoint& ck = ckpts[ckpt_count++];
                        ck.stream = s;
                        ck.stream_idx = stream_ckpt_idx[s]++;
                        ck.delta_cyc = cyc - prev_ckpt_cyc[s];
                        ck.digest = evs[s].digest;
                        prev_ckpt_cyc[s] = cyc;
                    }
                }
            }

            if (err) {
                busy = false;
                done = true;
                return;
            }
            if (shaders[0].halted && shaders[1].halted) {
                busy = false;
                done = true;
                return;
            }
        }
        // Reached CYCLE_LIMIT without both streams halting
        limit_hit = true;
        busy = false;
        done = true;
    }
};

} // namespace vp

DeviceVP::DeviceVP(sc_core::sc_module_name name)
    : sc_core::sc_module(name), impl(std::make_unique<vp::DeviceImpl>()) {
    target_socket.register_b_transport(this, &DeviceVP::transport);
}

DeviceVP::~DeviceVP() = default;

void DeviceVP::simulate(bool) {
    impl->run_simulation();
}

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    (void)delay;
    if (tx.get_data_length() != 4 || tx.get_streaming_width() != 4 ||
        tx.get_byte_enable_ptr() != nullptr || tx.get_data_ptr() == nullptr) {
        tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
        return;
    }
    vp::u64 addr = tx.get_address();
    if (addr & 3ULL) {
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }

    auto read_u32 = [&]() -> vp::u32 {
        const unsigned char* p = tx.get_data_ptr();
        return vp::u32(p[0]) | (vp::u32(p[1]) << 8) |
               (vp::u32(p[2]) << 16) | (vp::u32(p[3]) << 24);
    };
    auto write_u32 = [&](vp::u32 v) {
        unsigned char* p = tx.get_data_ptr();
        p[0] = static_cast<unsigned char>(v & 0xffU);
        p[1] = static_cast<unsigned char>((v >> 8) & 0xffU);
        p[2] = static_cast<unsigned char>((v >> 16) & 0xffU);
        p[3] = static_cast<unsigned char>((v >> 24) & 0xffU);
    };

    if (tx.get_command() == tlm::TLM_WRITE_COMMAND) {
        vp::u32 v = read_u32();
        switch (addr) {
            case 0x0000: {
                bool srst = (v & 1U) != 0;
                bool start = (v & 2U) != 0;
                bool crst = (v & 4U) != 0;
                if (crst) impl->config_reset();
                if (srst) impl->soft_reset();
                if (start && !srst && !crst && !impl->busy) {
                    simulate(true);
                }
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            }
            case 0x0008:
                if (impl->busy) { impl->err = true; }
                else { impl->imem_stream = v & 1U; }
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            case 0x000c:
                if (impl->busy) { impl->err = true; }
                else { impl->imem_addr = v & 0x3ffU; }
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            case 0x0010:
                if (impl->busy) { impl->err = true; }
                else { impl->shaders[impl->imem_stream].imem[impl->imem_addr] = v; }
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            case 0x0014:
                if (impl->busy) { impl->err = true; }
                else { impl->cfg_addr = v & 0x3fffU; }
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            case 0x0018:
                if (impl->busy) {
                    impl->err = true;
                } else {
                    vp::u32 ca = impl->cfg_addr;
                    if (ca < 4U) {
                        impl->cfg.surf[ca] = v & 3U;
                    } else if (ca >= 0x10U && ca < 0x30U) {
                        vp::u32 s = (ca - 0x10U) >> 3;
                        vp::u32 w = (ca - 0x10U) & 7U;
                        impl->cfg.zmask[s][w] = v;
                    } else if (ca >= 0x2000U && ca < 0x4000U) {
                        vp::u32 vt = ca - 0x2000U;
                        impl->cfg.ptmap_custom[vt] = 1;
                        impl->cfg.ptmap_val[vt] = vp::u16(v & 0x1fffU);
                    }
                }
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            default:
                tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
                return;
        }
    } else if (tx.get_command() == tlm::TLM_READ_COMMAND) {
        if (addr >= 0x1000ULL && addr <= 0x3fffULL) {
            vp::u32 off = vp::u32(addr - 0x1000ULL);
            vp::u32 idx = off / 12U;
            vp::u32 word = (off % 12U) / 4U;
            vp::u32 val = 0;
            if (idx < impl->ckpt_count) {
                const auto& ck = impl->ckpts[idx];
                if (word == 0) val = (ck.stream << 16) | (ck.stream_idx & 0xffffU);
                else if (word == 1) val = ck.delta_cyc;
                else val = ck.digest;
            }
            write_u32(val);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        vp::u32 val = 0;
        switch (addr) {
            case 0x0000:
                val = (impl->busy ? 1U : 0U) | (impl->done ? 2U : 0U) |
                      (impl->limit_hit ? 4U : 0U) | (impl->err ? 8U : 0U);
                break;
            case 0x0004:
                val = vp::CYCLE_LIMIT;
                break;
            case 0x0020:
                val = impl->shaders[0].retired_ops;
                break;
            case 0x0024:
                val = impl->shaders[1].retired_ops;
                break;
            case 0x0028:
                val = impl->shaders[0].digest;
                break;
            case 0x002c:
                val = impl->shaders[1].digest;
                break;
            case 0x0030:
                val = impl->ckpt_count & 0x7ffU;
                break;
            default:
                tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
                return;
        }
        write_u32(val);
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
        return;
    }

    tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
}
