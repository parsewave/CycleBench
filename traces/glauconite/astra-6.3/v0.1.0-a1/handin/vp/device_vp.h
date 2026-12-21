#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <array>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>

struct DeviceVp : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVp> socket{"socket"};
    explicit DeviceVp(sc_core::sc_module_name name);
    void transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay);

private:
    struct Insn {
        uint8_t op = 0;
        uint8_t d = 0;
        uint8_t a = 0;
        uint8_t b = 0;
        int32_t imm = 0;
        uint16_t target = 0;
    };

    struct Record {
        uint32_t dt = 0;
        uint32_t digest = 0;
    };

    struct CoreRun {
        std::array<uint32_t, 16> r{};
        std::array<uint64_t, 16> ready{};
        uint16_t pc = 0;
        uint32_t retired = 0;
        uint64_t issue_ready = 0;
        uint64_t load_ready = 0;
        uint64_t last_retire = 0;
        uint64_t last_checkpoint = 0;
        std::vector<Record> records;
        std::array<uint8_t, 64> bp{};
        std::array<uint8_t, 256> gshare{};
        std::array<uint8_t, 64> chooser{};
        std::array<uint16_t, 16> btb_tag{};
        std::array<uint16_t, 16> btb_target{};
        std::array<uint8_t, 16> btb_type{};
        std::array<uint16_t, 4> ret_stack{};
        uint8_t ret_top = 0;
        uint8_t ret_depth = 0;
        uint8_t history = 0;
        std::unordered_map<uint32_t, uint8_t> cache_lines;
        std::deque<uint64_t> stores;
        uint32_t reservation = 0xffffffffu;
        uint8_t reservation_valid = 0;
        uint32_t conditional_failures = 0;
        uint32_t scw_attempts = 0;
        bool last_store = false;
        bool last_load = false;
        bool divider_seen = false;
        uint32_t divider_correction = 0;
    };

    std::array<std::array<uint32_t, 1024>, 3> imem{};
    std::array<uint8_t, 65536> initial_mem{};
    std::array<uint8_t, 65536> mem{};
    uint16_t target_n_ = 128;
    uint32_t run_cap_ = 300000;
    uint8_t started_ = 0;
    uint8_t done_ = 0;
    uint8_t timeout_ = 0;
    uint32_t total_records_ = 0;
    std::array<uint32_t, 3> totals_{};
    uint32_t memory_crc_ = 0;
    std::array<std::vector<Record>, 3> records_;

    struct LineInfo {
        uint64_t fill_block = 0;
        int first_core = -1;
        uint8_t sharers = 0;
        int owner = -1;
        uint64_t last_use = 0;
        bool demand_loaded = false;
    };
    std::unordered_map<uint32_t, LineInfo> lines_;
    uint64_t next_miss_slot_ = 0;
    uint64_t divider_free_ = 0;
    int divider_cursor_ = 0;
    std::array<int, 4> open_rows_{};
    std::array<bool, 3> has_scw_{};
    std::array<bool, 3> has_divider_{};

    static uint32_t crc32(const uint8_t* p, size_t n);
    static Insn decode(uint32_t w);
    static uint32_t reg_value(const CoreRun& c, unsigned reg, unsigned core);
    static void write_reg(CoreRun& c, unsigned reg, uint32_t v);
    uint32_t digest(const CoreRun& c) const;
    uint32_t read_word(uint32_t addr) const;
    void write_word(uint32_t addr, uint32_t value, uint32_t mask = 0xffffffffu);
    void reset_run();
    void run_device();
    void execute_one(unsigned core, CoreRun& c, uint64_t issue_time);
    void make_checkpoint(CoreRun& c, uint64_t retire_time);
    bool valid_payload(tlm::tlm_generic_payload& tx) const;
};
