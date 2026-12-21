#pragma once
#include <array>
#include <cstdint>
#include <vector>
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>

struct DeviceVp : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVp> target_sock{"target_sock"};
    explicit DeviceVp(sc_core::sc_module_name);
    void transport(tlm::tlm_generic_payload&, sc_core::sc_time&);

private:
    using U = uint32_t;
    struct Tile {
        U act{}, wt{}, idx{}, out{}, h{}, w{}, k{}, group{};
        U act_stride{}, out_stride{}, flags{};
    };
    struct Dma {
        U src{}, dst{}, lines{}, rows{}, src_stride{}, dst_stride{};
    };
    struct Commit { U cycle{}, count{}, crc{}; };
    struct Checkpoint { U eng{}, idx{}, cycle{}, crc{}; };

    std::vector<unsigned char> memory_ = std::vector<unsigned char>(1u << 24);
    std::array<std::vector<Tile>, 2> tiles_;
    std::vector<Dma> dmas_;
    std::array<std::vector<Commit>, 3> commits_;
    std::vector<Checkpoint> checkpoints_;
    std::array<U, 3> final_crc_{};
    U limit_ = 2000000;
    U total_ = 0;
    U dma_done_ = 0;
    bool done_ = false;
    bool started_ = false;

    U word(U address) const;
    void write_memory(U address, const unsigned char* data, std::size_t size);
    void execute();
    void run_tile(int eng);
    void run_dma();
    void make_checkpoints();
    static U crc_byte(U state, unsigned char value);
    static U crc_word(U state, U value);
};
