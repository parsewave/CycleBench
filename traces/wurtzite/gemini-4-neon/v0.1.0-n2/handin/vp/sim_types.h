#pragma once
#include <array>
#include <cstdint>
#include <cstring>

namespace vp {

constexpr uint32_t MAX_CYCLES = 200000;
constexpr uint32_t MAX_RETIRE = 8192;
constexpr uint32_t CKPT_INTERVAL = 256;
constexpr uint32_t IMEM_WORDS = 4096;
constexpr uint32_t DRAM_WORDS = 131072; // 512 KiB = 4 banks * 512 rows * 64 cols

enum class MemPath : uint8_t {
    UNMAPPED = 0,
    CACHED = 1,
    DIRECT = 2,
};

inline MemPath decode_path(uint32_t addr) {
    uint32_t hi = addr >> 28;
    if (hi == 1) return MemPath::CACHED;
    if (hi == 2) return MemPath::DIRECT;
    return MemPath::UNMAPPED;
}

inline uint32_t decode_phys_word(uint32_t addr) {
    uint32_t hi = addr >> 28;
    uint32_t low = (addr >> 2) & 0xffffu;
    if (hi == 2) return 0x10000u | low;
    return low;
}

inline uint32_t crc32_word(uint32_t crc, uint32_t w) {
    for (int i = 0; i < 4; ++i) {
        crc ^= (w >> (8 * i)) & 0xffu;
        for (int b = 0; b < 8; ++b) {
            if (crc & 1u) crc = (crc >> 1) ^ 0xedb88320u;
            else crc >>= 1;
        }
    }
    return crc;
}

struct CheckpointRecord {
    uint32_t core = 0;
    uint32_t idx = 0;
    uint32_t delta = 0;
    uint32_t crc = 0;
};

// Request offered on a core's data port (or cache port / direct port)
struct PortReq {
    bool valid = false;
    bool is_write = false;
    uint32_t word_addr = 0; // byte address with low 2 bits = 0
    uint32_t phys_word = 0; // 17-bit physical word p
    MemPath path = MemPath::UNMAPPED;
    uint8_t byte_mask = 0;
    uint32_t wdata = 0;
};

struct PortResp {
    bool valid = false;
    bool is_write = false;
    uint32_t rdata = 0;
};

// DRAM Controller Port 2 (Cache <-> Controller) interface
struct CacheRefillReq {
    bool valid = false;
    uint32_t line_phys = 0; // phys_word with low 2 bits = 0 (4-word aligned)
};

struct CacheWbBeat {
    bool valid = false;
    uint32_t line_phys = 0;
    uint8_t word_idx = 0;
    uint32_t data = 0;
};

struct CacheRefillBeat {
    bool valid = false;
    uint8_t word_idx = 0;
    uint32_t data = 0;
};

} // namespace vp
