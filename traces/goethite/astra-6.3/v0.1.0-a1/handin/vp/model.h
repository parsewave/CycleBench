#pragma once
#include <array>
#include <cstdint>
#include <vector>
#include <cstring>

using Word = uint32_t;
using Byte = unsigned char;
using Descriptor = std::array<Word,8>;
inline Word readWord(const Byte *p) {
    return Word(p[0]) | Word(p[1]) << 8 | Word(p[2]) << 16 | Word(p[3]) << 24;
}
class DeviceModel {
public:
    static constexpr int memorySize = 1<<24, cap = 2000000;
    std::vector<Byte> memory = std::vector<Byte>(memorySize);
    std::array<std::vector<Descriptor>,3> programs;
    std::array<Word,12> status{};
    std::vector<std::array<Word,4>> records;
    int limit = cap;
    void run();
};
