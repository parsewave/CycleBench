#include "device_vp.h"
#include "machine.h"

static_assert(SC_VERSION_MAJOR==3 && SC_VERSION_MINOR==0 && SC_VERSION_PATCH==3);

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_module(name) {
    target_sock.register_b_transport(this, &DeviceVp::transport);
}

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    using namespace conv;
    constexpr U control=0x10000000, results=control+0x100, records=control+0x1000;
    auto addr=tx.get_address();
    U n=tx.get_data_length();
    auto data=tx.get_data_ptr();
    tx.set_dmi_allowed(false);
    if (tx.get_byte_enable_ptr()) {
        tx.set_response_status(tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE);
        return;
    }
    if (!data || !n || n!=tx.get_streaming_width()) {
        tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
        return;
    }
    tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
    auto reply=[&](const auto& words) {
        for (U j=0; j<words.size(); ++j) encode(data+4*j,words[j]);
    };
    if (tx.is_write()) {
        if (addr==control && n==4 && little(data)==2) {
            std::fill(memory.bytes.begin(),memory.bytes.end(),0);
            descriptors=Work{};
            totals=Totals{};
            limit=cycleCap;
        } else if (totals.status) return;
        else if (addr<memoryBytes && n<=memoryBytes-addr) {
            std::copy_n(data,n,memory.bytes.begin()+addr);
        } else if (addr==control+4 && n==4) {
            U value=little(data);
            limit=value ? std::min(value,cycleCap) : cycleCap;
        } else if (((addr==control+32 || addr==control+64) && n==32) ||
                   (addr==control+96 && n==20)) {
            if (!descriptors.append((addr-control)/32-1,data)) return;
        } else if (addr==control && n==4 && little(data)==1) {
            Machine machine(memory,std::move(descriptors),Timing{});
            totals=machine.run(limit);
            delay+=sc_core::sc_time(totals.cycle,sc_core::SC_NS);
        } else return;
    } else if (tx.is_read()) {
        if (addr==results && n==48) reply(totals.header());
        else if (addr>=records && (addr-records)%16==0 && n==16 &&
                 (addr-records)/16<totals.records.size())
            reply(totals.records[(addr-records)/16]);
        else return;
    } else {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        return;
    }
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
}
