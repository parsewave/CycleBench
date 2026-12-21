#include "device_vp.h"
#include "sim_core.h"

DeviceVP::DeviceVP(sc_core::sc_module_name name)
    : sc_core::sc_module(name), core_(std::make_unique<SimCore>()) {
    target_socket.register_b_transport(this, &DeviceVP::transport);
}

DeviceVP::~DeviceVP() = default;

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    const auto cmd = tx.get_command();
    const u64 addr64 = tx.get_address();
    unsigned char* ptr = tx.get_data_ptr();

    if (ptr == nullptr || tx.get_data_length() != 4 || tx.get_streaming_width() != 4 ||
        tx.get_byte_enable_ptr() != nullptr || (addr64 & 3u) != 0) {
        tx.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
        return;
    }

    auto read_le = [&]() -> u32 {
        return static_cast<u32>(ptr[0]) |
               (static_cast<u32>(ptr[1]) << 8) |
               (static_cast<u32>(ptr[2]) << 16) |
               (static_cast<u32>(ptr[3]) << 24);
    };
    auto write_le = [&](u32 v) {
        ptr[0] = static_cast<unsigned char>(v & 0xffu);
        ptr[1] = static_cast<unsigned char>((v >> 8) & 0xffu);
        ptr[2] = static_cast<unsigned char>((v >> 16) & 0xffu);
        ptr[3] = static_cast<unsigned char>((v >> 24) & 0xffu);
    };

    if (cmd == tlm::TLM_WRITE_COMMAND) {
        u32 val = read_le();
        switch (addr64) {
            case 0x0000: {
                bool cfg_rst = (val & 4u) != 0;
                bool soft_rst = (val & 1u) != 0;
                bool start = (val & 2u) != 0;
                if (cfg_rst) core_->config_reset();
                if (soft_rst) core_->soft_reset();
                if (start && !cfg_rst && !soft_rst) {
                    core_->start_run();
                }
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            }
            case 0x0008:
                imem_stream_ = static_cast<u8>(val & 1u);
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            case 0x000c:
                imem_idx_ = static_cast<u16>(val & 0x3ffu);
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            case 0x0010:
                core_->write_imem(imem_stream_, imem_idx_, val);
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            case 0x0014:
                cfg_idx_ = static_cast<u16>(val & 0x3fffu);
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            case 0x0018:
                core_->write_config(cfg_idx_, val);
                tx.set_response_status(tlm::TLM_OK_RESPONSE);
                return;
            default:
                tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
                return;
        }
    } else if (cmd == tlm::TLM_READ_COMMAND) {
        u32 out = 0;
        if (addr64 == 0x0000) out = core_->status_word();
        else if (addr64 == 0x0004) out = kCycleLimit;
        else if (addr64 == 0x0020) out = core_->ops_count(0);
        else if (addr64 == 0x0024) out = core_->ops_count(1);
        else if (addr64 == 0x0028) out = core_->digest_word(0);
        else if (addr64 == 0x002c) out = core_->digest_word(1);
        else if (addr64 == 0x0030) out = core_->ckpt_count() & 0x7ffu;
        else if (addr64 >= 0x1000 && addr64 < 0x4000) {
            u32 off = static_cast<u32>(addr64 - 0x1000);
            out = core_->read_ckpt_word(off / 12u, (off % 12u) / 4u);
        } else {
            tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
            return;
        }
        write_le(out);
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
        return;
    }

    tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
}
