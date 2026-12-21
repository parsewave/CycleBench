#include "device_vp.h"
#include "model.h"

DeviceVP::DeviceVP(sc_core::sc_module_name name)
    : sc_module(name), model(std::make_unique<DeviceModel>()) {
    target.register_b_transport(this, &DeviceVP::transport);
}

DeviceVP::~DeviceVP() = default;

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    const uint64_t address = tx.get_address();
    auto* data = tx.get_data_ptr();
    uint32_t value = 0;
    if (tx.get_data_length() == 4 && data) {
        for (unsigned lane = 0; lane < 4; ++lane) {
            value |= static_cast<uint32_t>(data[lane]) << (8 * lane);
        }
    }
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
    if (tx.get_command() == tlm::TLM_WRITE_COMMAND) {
        model->write(static_cast<uint32_t>(address), value);
        return;
    }
    value = model->read(static_cast<uint32_t>(address));
    if (data && tx.get_data_length() == 4) {
        for (unsigned lane = 0; lane < 4; ++lane) {
            data[lane] = static_cast<unsigned char>(value >> (8 * lane));
        }
    }
}
