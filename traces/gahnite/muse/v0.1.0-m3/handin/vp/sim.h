#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace devsim {
constexpr int kCycleLimit = 262144;
constexpr std::uint32_t kFnvInit = 0x811c9dc5u;

struct SimCkpt {
    std::uint32_t stream = 0;
    std::uint32_t index = 0;
    std::uint32_t cyc = 0;
    std::uint32_t digest = 0;
};
struct SimOut {
    std::array<std::uint32_t, 2> ops{};
    std::array<std::uint32_t, 2> digests{kFnvInit, kFnvInit};
    std::vector<SimCkpt> ckpts;
    bool limit = false;
    bool err = false;
};

SimOut run_simulation(const std::array<std::array<std::uint32_t, 1024>, 2>& imem,
                      const std::array<std::uint32_t, 4>& surf,
                      const std::array<std::array<std::uint32_t, 8>, 4>& zmask,
                      const std::array<std::uint16_t, 8192>& ptmap,
                      const std::array<bool, 8192>& custom);
} // namespace devsim
