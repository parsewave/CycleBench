#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <array>
#include <cstdint>
#include <vector>

struct DeviceVP : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVP> target_socket{"target_socket"};
    explicit DeviceVP(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);

private:
    static constexpr uint32_t LIMIT = 262144;
    std::array<std::array<uint32_t,1024>,2> imem_{};
    std::array<uint32_t,4> surface_{};
    std::array<std::array<uint32_t,8>,4> zmask_{};
    struct MapEntry { uint32_t phys = 0; bool custom = false; };
    std::array<MapEntry,8192> ptmap_{};

    std::array<std::array<uint32_t,16>,2> r_{};
    std::array<std::array<uint64_t,8>,2> q_{};
    std::array<uint16_t,2> gradient_{};
    std::array<uint32_t,2> pc_{};
    std::array<bool,2> halted_{};
    std::array<uint64_t,2> retire_count_{};
    std::array<uint32_t,2> digest_{};
    std::array<std::vector<uint64_t>,2> checkpoint_cycles_{};
    std::array<std::vector<uint64_t>,2> checkpoint_clock_{};
    std::array<std::vector<uint32_t>,2> checkpoint_digests_{};

    uint32_t status_ = 0;
    bool busy_ = false;
    uint32_t write_stream_ = 0, write_index_ = 0, cfg_index_ = 0, config_value_ = 0;
    uint64_t cycle_ = 0;
    uint32_t sample_raw_sum_ = 0;

    void reset_config();
    void soft_reset();
    void apply_config();
    void run();
    void step_stream(uint32_t s);
    void execute_instruction(uint32_t s, uint32_t insn, uint32_t pc);
    void retire(uint32_t s, uint32_t tag, uint32_t value);
    uint32_t sample(uint32_t s, uint32_t uv, uint32_t surf, uint32_t bias, uint32_t mode, uint32_t lane);
    uint32_t texel(uint32_t surf, uint32_t mip, int x, int y);
    uint32_t bilinear(uint32_t surf, uint32_t mip, int x, int y, uint32_t fu, uint32_t fv);
    int coord(int c, int dim, uint32_t surf) const;
    uint16_t qlane(uint64_t q, int k) const;
    uint64_t setqlane(uint64_t q, int k, uint16_t v) const;
};
