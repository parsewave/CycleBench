#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace vp_engine {

struct Input {
    std::array<std::array<std::uint32_t, 1024>, 2> imem{};
    std::array<std::uint32_t, 4> surf{};
    std::array<std::array<std::uint32_t, 8>, 4> zmask{};
    std::array<std::uint32_t, 8192> ptmap{};
    std::array<bool, 8192> ptmap_custom{};
};

struct Record {
    std::uint32_t id = 0;
    std::uint32_t delta = 0;
    std::uint32_t digest = 0;
};

struct Output {
    std::array<std::uint32_t, 2> ops{};
    std::array<std::uint32_t, 2> digests{};
    std::vector<Record> records;
    int status = 0;
};

Output run_engine(const Input& in);

}  // namespace vp_engine
