#include "device_vp.h"
#include "oracle_model.hpp"

static_assert(SC_VERSION_MAJOR == 3 && SC_VERSION_MINOR == 0 && SC_VERSION_PATCH == 3);
static_assert(TLM_VERSION_MAJOR == 2 && TLM_VERSION_MINOR == 0);

using namespace texture;

namespace {
enum Register : u32 {
    Control = 0,
    CycleLimit = 4,
    Select = 8,
    Address = 12,
    Instruction = 16,
    ConfigIndex = 20,
    ConfigData = 24,
    Ops0 = 32,
    Ops1 = 36,
    Digest0 = 40,
    Digest1 = 44,
    Count = 48,
    Records = 0x1000
};
enum Command : u32 { SoftReset = 1, Start = 2, ConfigReset = 4 };
} // namespace

struct DeviceVP::Impl {
    Image image;
    Result result;
    std::unique_ptr<Model> runtime;
    u32 stream = 0, pc = 0, index = 0;
    bool resetting = false;
    const sc_core::sc_time period{1, sc_core::SC_NS};

    bool read(u32 addr, u32 &value) const {
        switch (addr) {
        case Control:
            value = result.status;
            break;
        case CycleLimit:
            value = run_limit;
            break;
        case Ops0:
            value = result.streams[0].ops;
            break;
        case Ops1:
            value = result.streams[1].ops;
            break;
        case Digest0:
            value = result.streams[0].hash;
            break;
        case Digest1:
            value = result.streams[1].hash;
            break;
        case Count:
            value = result.checkpoints.size();
            break;
        default: {
            if (addr < Records) return false;
            const auto offset = addr - Records;
            value = 0;
            if (offset / 12 < result.checkpoints.size()) {
                const auto &c = result.checkpoints[offset / 12];
                switch (offset % 12) {
                case 0:
                    value = (c.stream << 16) | c.index;
                    break;
                case 4:
                    value = c.cycles;
                    break;
                case 8:
                    value = c.digest;
                    break;
                }
            }
        }
        }
        return true;
    }

    bool write(u32 addr, u32 word, sc_core::sc_event &edge) {
        if (addr != Control && (addr < Select || addr > ConfigData)) return false;
        if (resetting) return true;
        const bool running = result.status & Busy;
        if (addr == Control) {
            if (word & ConfigReset) {
                if (running)
                    result.status |= Error;
                else
                    image.clear_config();
            }
            if (word & SoftReset) {
                edge.cancel();
                runtime.reset();
                result = {};
                result.status = Busy;
                resetting = true;
                edge.notify(period);
            } else if ((word & Start) && !(result.status & (Busy | Done))) {
                runtime = std::make_unique<Model>(image);
                result.status = Busy;
                edge.notify(period);
            }
        } else if (running) {
            if (addr == ConfigIndex || addr == ConfigData) result.status |= Error;
        } else {
            switch (addr) {
            case Select:
                stream = word & 1;
                break;
            case Address:
                pc = word & 1023;
                break;
            case Instruction:
                image.imem[stream][pc] = word;
                break;
            case ConfigIndex:
                index = word & 0x3fff;
                break;
            case ConfigData:
                image.configure(index, word);
                break;
            }
        }
        return true;
    }
};

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_module(name), impl(std::make_unique<Impl>()) {
    target_socket.register_b_transport(this, &DeviceVP::transport);
    SC_METHOD(advance);
    sensitive << edge;
    dont_initialize();
}

DeviceVP::~DeviceVP() = default;

// Only an active device schedules edges. Polling, setup writes and result
// reads never advance a shader or add time to a retirement interval.
void DeviceVP::advance() {
    if (impl->resetting) {
        impl->resetting = false;
        impl->result.status = 0;
    } else if (impl->runtime) {
        impl->runtime->tick(impl->result);
        if (impl->result.status & Busy)
            edge.notify(impl->period);
        else
            impl->runtime.reset();
    }
}

void DeviceVP::transport(tlm::tlm_generic_payload &tx, sc_core::sc_time &) {
    auto *bytes = tx.get_data_ptr();
    tx.set_dmi_allowed(false);
    if (!tx.is_read() && !tx.is_write())
        return tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
    if (tx.get_address() >= Records + capacity * 12 || (tx.get_address() & 3))
        return tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
    if (tx.get_byte_enable_ptr())
        return tx.set_response_status(tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE);
    if (!bytes || tx.get_data_length() != 4 || tx.get_streaming_width() != 4)
        return tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);

    const u32 addr = tx.get_address();
    u32 word = 0;
    if (tx.is_read()) {
        if (!impl->read(addr, word)) return tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        for (int i = 0; i < 4; ++i)
            bytes[i] = word >> (8 * i);
    } else {
        for (int i = 0; i < 4; ++i)
            word |= u32(bytes[i]) << (8 * i);
        if (!impl->write(addr, word, edge))
            return tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
    }
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
}
