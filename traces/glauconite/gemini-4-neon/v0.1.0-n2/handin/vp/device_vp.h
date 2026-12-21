#pragma once
#include <array>
#include <cstdint>
#include <vector>
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>

struct DeviceVp : sc_core::sc_module {
    tlm_utils::simple_target_socket<DeviceVp> socket{"socket"};

    struct CkptRecord {
        uint32_t core = 0;
        uint32_t idx = 0;
        uint32_t dt = 0;
        uint32_t digest = 0;
    };

    // Preloaded images preserved across runs
    std::array<std::array<uint32_t, 1024>, 3> imem{};
    std::array<uint32_t, 3> imem_len{};
    std::array<uint8_t, 65536> init_mem{};

    // Control / status registers
    uint32_t target_ops = 0;
    uint32_t run_cap = 300000;
    uint32_t status_reg = 0;
    std::array<uint32_t, 3> totals{};
    uint32_t mem_crc = 0;
    std::vector<CkptRecord> records;

    explicit DeviceVp(sc_core::sc_module_name name);
    void transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay);

private:
    uint32_t run_simulation();
};
