#pragma once
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <array>
#include <cstdint>
#include <vector>
#include <set>

struct DeviceVp : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVp> target_sock{"target_sock"};
    explicit DeviceVp(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);
private:
    struct Tile {
        uint32_t act{}, wt{}, idx{}, out{}, shape{}, strides{}, flags{};
    };
    struct Dma {
        uint32_t src{}, dst{}, shape{}, strides{};
    };
    struct Commit {
        uint32_t cycle{}, crc{}, ops{};
    };
    struct Checkpoint {
        uint32_t eng{}, idx{}, delta{}, crc{};
    };
    std::vector<unsigned char> memory_;
    std::array<std::vector<Tile>, 2> tiles_;
    std::vector<Dma> dmas_;
    std::array<std::vector<Commit>, 3> commits_;
    std::vector<Checkpoint> checkpoints_;
    std::array<uint32_t, 3> counts_{};
    std::array<uint32_t, 3> crcs_{0xffffffffu, 0xffffffffu, 0xffffffffu};
    std::array<uint32_t, 3> last_checkpoint_{};
    std::array<uint32_t, 3> engine_cycle_{};
    std::array<uint32_t, 3> drain_{};
    std::array<std::array<int, 16>, 2> palettes_{};
    struct CacheWay { uint32_t tag{}; unsigned age{}; bool valid{}; };
    std::array<std::array<std::array<CacheWay, 4>, 64>, 2> cache_{};
    uint32_t total_{};
    uint32_t limit_{2000000};
    bool terminal_{};
    bool timeout_{};
    void reset();
    void execute();
    void run_tile(unsigned eng, const Tile& tile, uint32_t total_taps);
    bool cache_access(uint32_t address, std::array<uint32_t, 2>& misses);
    void run_dma(const Dma& dma);
    uint32_t read_word(uint32_t address) const;
    void write_word(uint32_t address, uint32_t value);
    static void crc_byte(uint32_t& state, unsigned char value);
    static void crc_word(uint32_t& state, uint32_t value);
    void retire(unsigned eng, uint32_t cycle, uint32_t ops, uint32_t value);
    void retire_line(uint32_t cycle, const unsigned char* data);
    void finish();
};
