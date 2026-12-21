#include "device_vp.h"

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    target_socket.register_b_transport(this, &DeviceVP::transport);
}

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    auto cmd = tx.get_command();
    auto addr = tx.get_address();
    auto len = tx.get_data_length();
    auto sw = tx.get_streaming_width();
    auto* ptr = tx.get_data_ptr();
    auto* be = tx.get_byte_enable_ptr();

    if (cmd != tlm::TLM_READ_COMMAND && cmd != tlm::TLM_WRITE_COMMAND) {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        return;
    }
    if (ptr == nullptr || len != 4 || sw != 4 || be != nullptr || (addr & 3u) != 0) {
        tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
        return;
    }

    auto read_u32 = [&]() -> uint32_t {
        return uint32_t(ptr[0]) | (uint32_t(ptr[1]) << 8) |
               (uint32_t(ptr[2]) << 16) | (uint32_t(ptr[3]) << 24);
    };
    auto write_u32 = [&](uint32_t v) {
        ptr[0] = static_cast<unsigned char>(v & 0xFFu);
        ptr[1] = static_cast<unsigned char>((v >> 8) & 0xFFu);
        ptr[2] = static_cast<unsigned char>((v >> 16) & 0xFFu);
        ptr[3] = static_cast<unsigned char>((v >> 24) & 0xFFu);
    };

    if (cmd == tlm::TLM_WRITE_COMMAND) {
        uint32_t val = read_u32();
        switch (addr) {
            case 0x0000: {
                bool soft_rst = (val & 1u) != 0;
                bool start = (val & 2u) != 0;
                bool cfg_rst = (val & 4u) != 0;
                if (cfg_rst) {
                    sim_.reset_config();
                }
                if (soft_rst) {
                    sim_.reset_runtime();
                }
                if (start && !soft_rst && !cfg_rst && !sim_.busy) {
                    sim_.run_to_completion();
                }
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            }
            case 0x0008:
                imem_stream_ = val & 1u;
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            case 0x000c:
                imem_addr_ = val & 1023u;
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            case 0x0010:
                sim_.sh[imem_stream_].imem[imem_addr_] = val;
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            case 0x0014:
                cfg_addr_ = val & 0x3FFFu;
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            case 0x0018:
                if (sim_.busy) {
                    sim_.err = true;
                } else {
                    if (cfg_addr_ < 4u) {
                        sim_.surf[cfg_addr_].virt = (val & 1u) != 0;
                        sim_.surf[cfg_addr_].clamp = (val & 2u) != 0;
                    } else if (cfg_addr_ >= 0x10u && cfg_addr_ < 0x30u) {
                        uint32_t off = cfg_addr_ - 0x10u;
                        sim_.zmask[off >> 3][off & 7u] = val;
                    } else if (cfg_addr_ >= 0x2000u && cfg_addr_ < 0x4000u) {
                        uint32_t vt = cfg_addr_ - 0x2000u;
                        sim_.ptmap_custom[vt] = true;
                        sim_.ptmap_phys[vt] = uint16_t(val & 0x1FFFu);
                    }
                }
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            default:
                tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
                return;
        }
    } else {
        // READ
        if (addr >= 0x1000u && addr <= 0x3FFCu) {
            uint32_t off = uint32_t(addr - 0x1000u);
            uint32_t idx = off / 12u;
            uint32_t w = (off % 12u) / 4u;
            uint32_t out = 0;
            if (idx < sim_.ckpt_count) {
                if (w == 0) out = sim_.ckpts[idx].word0;
                else if (w == 1) out = sim_.ckpts[idx].cyc;
                else out = sim_.ckpts[idx].digest;
            }
            write_u32(out);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        uint32_t out = 0;
        switch (addr) {
            case 0x0000:
                out = (sim_.busy ? 1u : 0u) | (sim_.done ? 2u : 0u) |
                      (sim_.limit_hit ? 4u : 0u) | (sim_.err ? 8u : 0u);
                break;
            case 0x0004:
                out = texvp::CYCLE_LIMIT;
                break;
            case 0x0020:
                out = sim_.sh[0].ops;
                break;
            case 0x0024:
                out = sim_.sh[1].ops;
                break;
            case 0x0028:
                out = sim_.sh[0].digest;
                break;
            case 0x002c:
                out = sim_.sh[1].digest;
                break;
            case 0x0030:
                out = sim_.ckpt_count & 0x7FFu;
                break;
            default:
                tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
                return;
        }
        write_u32(out);
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
    }
}
