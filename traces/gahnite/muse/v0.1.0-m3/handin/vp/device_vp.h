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
    struct Checkpoint {
        std::uint32_t stream = 0;
        std::uint32_t index = 0;
        std::uint32_t cyc = 0;
        std::uint32_t digest = 0;
    };

    std::array<std::array<std::uint32_t, 1024>, 2> imem{};
    // Configuration state.
    std::array<std::uint32_t, 4> surf{};                    // bit0 virt, bit1 clamp
    std::array<std::array<std::uint32_t, 8>, 4> zmask{};
    std::array<std::uint16_t, 8192> ptmap{};
    std::array<bool, 8192> ptmap_custom{};

    std::uint32_t ins_stream = 0;
    std::uint32_t ins_index = 0;
    std::uint32_t cfg_index = 0;

    bool busy = false;
    bool done = false;
    bool limit_flag = false;
    bool err_flag = false;
    std::array<std::uint32_t, 2> ops{};
    std::array<std::uint32_t, 2> digests{0x811c9dc5u, 0x811c9dc5u};
    std::vector<Checkpoint> checkpoints;

    void config_reset();
    void soft_reset();
    void apply_config(std::uint32_t index, std::uint32_t data);
    void run_device();
};
