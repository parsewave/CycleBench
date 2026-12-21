#pragma once
#include <array>
#include <cstdint>
#include <vector>
#include <string>

struct SimResult {
    std::vector<std::array<uint32_t,4>> records;
    bool timeout=false;
    std::string error;
};

class Simulator {
public:
    Simulator();
    void write_word(uint32_t addr, uint32_t value);
    uint32_t read_word(uint32_t addr);
    // true if this write starts execution and results become ready
    bool handle_write(uint32_t addr, uint32_t value, SimResult& out);
private:
    void reset();
    void run(SimResult& out);
    std::array<std::array<uint32_t,4096>,2> imem{};
    std::array<uint32_t,131072> dmem{};
    bool done=false;
    SimResult result;
};
