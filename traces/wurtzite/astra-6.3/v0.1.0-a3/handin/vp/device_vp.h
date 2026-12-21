#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <array>
#include <cstdint>
#include <map>
#include <vector>

struct DeviceVP : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVP> target{"target"};
    explicit DeviceVP(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);

private:
    using u32 = uint32_t;
    std::array<std::array<uint8_t,16384>,2> imem{};
    std::array<uint32_t,131072> memory{};
    std::map<u32,u32> initial_memory;
    bool started = false, done = false, timeout = false;
    struct Record { uint32_t core, index, delta, crc, mem_ops, cache_ops, cache_loads, direct_loads; uint64_t at; };
    std::vector<Record> records;
    std::array<uint32_t,2> direct_last_bank{{99,99}}, direct_last_row{{99,99}}, direct_count{{0,0}};
    struct CacheLine { bool valid=false; bool dirty=false; uint32_t tag=0; std::array<uint32_t,4> data{}; };
    std::array<std::array<CacheLine,4>,8> cache_lines{};
    std::array<uint8_t,8> cache_rr{};
    bool cache_seen=false;
    uint32_t cache_prev_line=0, cache_miss_count=0;
    struct Decoded {
        enum Kind { ALU, ALUI, SHIFTI, MUL, DIV, BRANCH, JAL, JALR,
                   LOAD, STORE, FENCE, BREAK, ILLEGAL } kind = ILLEGAL;
        uint32_t pc = 0, next = 0, encoding = 0;
        int rd = 0, a = 0, b = 0, imm = 0, size = 0;
        bool sign = false;
        uint32_t length = 4;
        uint8_t aluop = 0;
    };
    struct CoreRun {
        std::array<u32,32> r{};
        uint32_t pc = 0, retired = 0, checkpoint = 0, crc = 0xffffffffu;
        uint64_t clock = 3, prior = 0;
        bool halted = false, trapped = false;
        uint32_t direct_easy_stores = 0, interval_store_count = 0, interval_store_added = 0;
        uint32_t direct_loads = 0, direct_stores = 0, interval_direct_loads = 0, interval_direct_stores = 0, direct_ops = 0, direct_switches = 0, direct_row_changes = 0, interval_direct_ops = 0;
        uint32_t cached_loads = 0, cached_stores = 0, interval_cached_loads = 0, interval_cached_stores = 0, cached_ops = 0, cached_line_changes = 0, cached_stride16 = 0, interval_cached_ops = 0;
        uint32_t first_cached_line = 99, first_cached_row = 99, last_cached_line = 99;
        uint32_t first_direct_bank = 99, first_direct_row = 99, last_direct_bank = 99, last_direct_row = 99;
        bool last_store_valid = false;
        uint32_t last_store_addr = 0, last_store_value = 0, last_store_cost = 0;
        int last_store_size = 0;
        std::array<uint8_t,16> bp_valid{};
        std::array<uint8_t,16> bp_dir{};
        std::array<uint32_t,16> bp_tag{};
    };
    static uint32_t signext(uint32_t, unsigned);
    static int32_t sext(uint32_t, unsigned);
    static uint32_t crc_word(uint32_t, uint32_t);
    uint32_t fetch16(int, uint32_t) const;
    uint32_t fetch32(int, uint32_t) const;
    Decoded decode(int, uint32_t) const;
    void run_device();
    void run_core(int, CoreRun&, std::vector<Record>&);
    uint32_t load_word(uint32_t) const;
    void store_word(uint32_t, uint32_t, uint32_t);
    uint32_t load_value(uint32_t, int, bool) const;
    void store_value(uint32_t, uint32_t, int);
    uint32_t effective_physical(uint32_t) const;
    uint64_t memory_latency(uint32_t, bool, int);
    void reset_state();
};
