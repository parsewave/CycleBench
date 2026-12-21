#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <array>
#include <cstdint>
#include <vector>

struct DeviceVP : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVP> target{"target"};
    explicit DeviceVP(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);
private:
    using U32=uint32_t;
    struct Record { uint32_t core,index,delta,crc; uint64_t when; };
    struct CacheLine { bool valid=false,dirty=false,pending=false; uint32_t tag=0; uint64_t ready=0,used=0; std::array<U32,4> data{}; };
    struct CacheSet { std::array<CacheLine,4> way{}; };
    std::array<std::array<U32,4096>,2> imem{};
    std::array<U32,131072> dmem{};
    std::array<CacheSet,8> cache{};
    uint64_t cache_busy=0,cache_tick=1;
    bool started=false,done=false,timeout=false;
    std::vector<Record> records;
    void reset_state(); void run_device();
    uint32_t read_word(const unsigned char*) const; void write_word(unsigned char*,uint32_t) const;
};
