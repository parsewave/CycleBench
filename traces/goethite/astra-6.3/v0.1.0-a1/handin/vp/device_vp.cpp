#include "device_vp.h"
#include "model.h"

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_module(name), model(new DeviceModel) {
    target_sock.register_b_transport(this, &DeviceVp::transport);
}
DeviceVp::~DeviceVp() = default;

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    const auto addr = tx.get_address();
    const unsigned size = tx.get_data_length();
    auto data = tx.get_data_ptr();
    constexpr Word ctrl = 0x10000000;
    tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
    if (!data || !size || tx.get_byte_enable_ptr() || tx.get_streaming_width()!=size) {
        tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
        return;
    }
    if (tx.is_write()) {
        if (addr < DeviceModel::memorySize && size <= DeviceModel::memorySize-addr) {
            std::memcpy(model->memory.data()+addr, data, size);
        } else if (addr==ctrl && size==4) {
            Word value=readWord(data);
            if (value&2) model.reset(new DeviceModel);
            else if (value&1) {
                model->run();
                delay += sc_core::sc_time(model->status[1],sc_core::SC_NS);
            } else return;
        } else if (addr==ctrl+4 && size==4) {
            Word value=readWord(data);
            model->limit=value && value<DeviceModel::cap ? int(value) : DeviceModel::cap;
        } else if (((addr==ctrl+32 || addr==ctrl+64) && size==32)
                    || (addr==ctrl+96 && size==20)) {
            unsigned e=(addr-ctrl)/32-1;
            if (model->programs[e].size()>=(e==2 ? 32u : 64u)) return;
            Descriptor d{};
            for (unsigned j=0;j<size/4;j++) d[j]=readWord(data+4*j);
            model->programs[e].push_back(d);
        } else return;
    } else if (tx.is_read()) {
        const Word* block;
        if (addr==ctrl+256 && size==48) block=model->status.data();
        else if (addr>=ctrl+4096 && !(addr%16) && size==16
                 && (addr-ctrl-4096)/16 < model->records.size())
            block=model->records[(addr-ctrl-4096)/16].data();
        else return;
        for (unsigned i=0;i<size;i++) data[i]=Byte(block[i/4]>>(8*(i%4)));
    } else {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        return;
    }
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
}
