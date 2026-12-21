#pragma once
#include <cstdint>

namespace vp {

enum class InsnKind : uint8_t {
    ILLEGAL = 0,
    ALU,
    MUL,
    DIV,
    BRANCH,
    JAL,
    JALR,
    LOAD,
    STORE,
    FENCE,
    FENCE_I,
    EBREAK
};

struct DecodedInsn {
    InsnKind kind = InsnKind::ILLEGAL;
    uint32_t expanded = 0; // 32-bit encoding for CRC
    uint8_t width = 4;     // 2 or 4
    uint8_t rd = 0;
    uint8_t rs1 = 0;
    uint8_t rs2 = 0;
    uint8_t funct3 = 0;
    uint8_t funct7 = 0;
    uint8_t opcode = 0;
    int32_t imm = 0;
};

inline int32_t sext(uint32_t v, int bits) {
    uint32_t mask = 1u << (bits - 1);
    return static_cast<int32_t>((v ^ mask) - mask);
}

inline uint32_t crc32_word(uint32_t crc, uint32_t word) {
    for (int i = 0; i < 4; ++i) {
        crc ^= (word >> (8 * i)) & 0xffu;
        for (int b = 0; b < 8; ++b) {
            if (crc & 1u) {
                crc = (crc >> 1) ^ 0xedb88320u;
            } else {
                crc >>= 1;
            }
        }
    }
    return crc;
}

inline uint32_t expand_compact(uint16_t w, bool& ok) {
    ok = true;
    uint32_t op = w & 3u;
    uint32_t f3 = (w >> 13) & 7u;
    if (op == 0u) {
        if (f3 == 2u || f3 == 6u) {
            uint32_t rd_rs2 = 8u + ((w >> 2) & 7u);
            uint32_t base = 8u + ((w >> 7) & 7u);
            uint32_t imm = (((w >> 10) & 7u) << 3) |
                           (((w >> 6) & 1u) << 2) |
                           (((w >> 5) & 1u) << 6);
            if (f3 == 2u) {
                return (imm << 20) | (base << 15) | (2u << 12) | (rd_rs2 << 7) | 0x03u;
            } else {
                return ((imm >> 5) << 25) | (rd_rs2 << 20) | (base << 15) |
                       (2u << 12) | ((imm & 31u) << 7) | 0x23u;
            }
        }
        ok = false;
        return 0;
    }
    if (op == 1u) {
        if (f3 == 0u || f3 == 2u) {
            uint32_t rd = (w >> 7) & 31u;
            uint32_t imm6 = ((w >> 2) & 31u) | (((w >> 12) & 1u) << 5);
            int32_t simm = sext(imm6, 6);
            if (rd == 0u || (f3 == 0u && simm == 0)) {
                return 0x00000013u;
            }
            uint32_t src = (f3 == 2u) ? 0u : rd;
            uint32_t uimm = static_cast<uint32_t>(simm) & 0xfffu;
            return (uimm << 20) | (src << 15) | (rd << 7) | 0x13u;
        }
        if (f3 == 5u) {
            uint32_t d = (((w >> 12) & 1u) << 11) |
                         (((w >> 11) & 1u) << 4) |
                         (((w >> 9) & 3u) << 8) |
                         (((w >> 8) & 1u) << 10) |
                         (((w >> 7) & 1u) << 6) |
                         (((w >> 6) & 1u) << 7) |
                         (((w >> 3) & 7u) << 1) |
                         (((w >> 2) & 1u) << 5);
            int32_t sd = sext(d, 12);
            uint32_t ud = static_cast<uint32_t>(sd);
            return ((ud & 0x100000u) << 11) | ((ud & 2046u) << 20) |
                   ((ud & 2048u) << 9) | (ud & 0xff000u) | 0x6fu;
        }
        if (f3 == 6u || f3 == 7u) {
            uint32_t rs1 = 8u + ((w >> 7) & 7u);
            uint32_t d = (((w >> 12) & 1u) << 8) |
                         (((w >> 10) & 3u) << 3) |
                         (((w >> 5) & 3u) << 6) |
                         (((w >> 3) & 3u) << 1) |
                         (((w >> 2) & 1u) << 5);
            int32_t sd = sext(d, 9);
            uint32_t ud = static_cast<uint32_t>(sd);
            uint32_t bf3 = (f3 == 6u) ? 0u : 1u;
            return ((ud & 4096u) << 19) | ((ud & 2016u) << 20) |
                   (rs1 << 15) | (bf3 << 12) | ((ud & 30u) << 7) |
                   ((ud & 2048u) >> 4) | 0x63u;
        }
        ok = false;
        return 0;
    }
    if (op == 2u) {
        if (f3 == 4u) {
            uint32_t bit12 = (w >> 12) & 1u;
            uint32_t rd = (w >> 7) & 31u;
            uint32_t rs2 = (w >> 2) & 31u;
            if (rs2 == 0u) {
                ok = false;
                return 0;
            }
            if (rd == 0u) {
                return 0x00000013u;
            }
            uint32_t src1 = bit12 ? rd : 0u;
            return (rs2 << 20) | (src1 << 15) | (rd << 7) | 0x33u;
        }
        ok = false;
        return 0;
    }
    ok = false;
    return 0;
}

inline DecodedInsn decode_insn(uint32_t raw, uint8_t width) {
    DecodedInsn d{};
    d.width = width;
    uint32_t w = raw;
    if (width == 2) {
        bool ok = false;
        w = expand_compact(static_cast<uint16_t>(raw & 0xffffu), ok);
        if (!ok) {
            d.kind = InsnKind::ILLEGAL;
            return d;
        }
    }
    d.expanded = w;
    uint32_t opcode = w & 0x7fu;
    uint32_t rd = (w >> 7) & 31u;
    uint32_t f3 = (w >> 12) & 7u;
    uint32_t rs1 = (w >> 15) & 31u;
    uint32_t rs2 = (w >> 20) & 31u;
    uint32_t f7 = (w >> 25) & 127u;

    d.opcode = static_cast<uint8_t>(opcode);
    d.rd = static_cast<uint8_t>(rd);
    d.funct3 = static_cast<uint8_t>(f3);
    d.rs1 = static_cast<uint8_t>(rs1);
    d.rs2 = static_cast<uint8_t>(rs2);
    d.funct7 = static_cast<uint8_t>(f7);

    switch (opcode) {
    case 0x37: // lui
    case 0x17: // auipc
        d.kind = InsnKind::ALU;
        d.imm = static_cast<int32_t>(w & 0xfffff000u);
        return d;
    case 0x6f: { // jal
        d.kind = InsnKind::JAL;
        uint32_t imm = (((w >> 31) & 1u) << 20) |
                       (((w >> 12) & 255u) << 12) |
                       (((w >> 20) & 1u) << 11) |
                       (((w >> 21) & 1023u) << 1);
        d.imm = sext(imm, 21);
        return d;
    }
    case 0x67: // jalr
        if (f3 != 0u) return d;
        d.kind = InsnKind::JALR;
        d.imm = sext(w >> 20, 12);
        return d;
    case 0x63: { // branch
        if (f3 == 2u || f3 == 3u) return d;
        d.kind = InsnKind::BRANCH;
        uint32_t imm = (((w >> 31) & 1u) << 12) |
                       (((w >> 7) & 1u) << 11) |
                       (((w >> 25) & 63u) << 5) |
                       (((w >> 8) & 15u) << 1);
        d.imm = sext(imm, 13);
        return d;
    }
    case 0x03: // load
        if (f3 == 3u || f3 == 6u || f3 == 7u) return d;
        d.kind = InsnKind::LOAD;
        d.imm = sext(w >> 20, 12);
        return d;
    case 0x23: { // store
        if (f3 > 2u) return d;
        d.kind = InsnKind::STORE;
        uint32_t imm = (((w >> 25) & 127u) << 5) | ((w >> 7) & 31u);
        d.imm = sext(imm, 12);
        return d;
    }
    case 0x13: // OP-IMM
        if (f3 == 1u) {
            if (f7 != 0u) return d;
            d.imm = static_cast<int32_t>(rs2);
        } else if (f3 == 5u) {
            if (f7 != 0u && f7 != 0x20u) return d;
            d.imm = static_cast<int32_t>(rs2);
        } else {
            d.imm = sext(w >> 20, 12);
        }
        d.kind = InsnKind::ALU;
        return d;
    case 0x33: // OP
        if (f7 == 0x01u) {
            d.kind = (f3 < 4u) ? InsnKind::MUL : InsnKind::DIV;
            return d;
        }
        if (f7 == 0x00u || (f7 == 0x20u && (f3 == 0u || f3 == 5u))) {
            d.kind = InsnKind::ALU;
            return d;
        }
        return d;
    case 0x0f: // fence / fence.i
        if (w == 0x0ff0000fu || f3 == 0u) {
            d.kind = InsnKind::FENCE;
            return d;
        }
        if (w == 0x0000100fu || f3 == 1u) {
            d.kind = InsnKind::FENCE_I;
            return d;
        }
        return d;
    case 0x73:
        if (w == 0x00100073u) {
            d.kind = InsnKind::EBREAK;
            return d;
        }
        return d;
    default:
        return d;
    }
}

inline int mul_extra_cycles(uint8_t f3, uint32_t rs2_val) {
    uint64_t mag = 0;
    if (f3 == 1u) { // mulh: signed rs2
        int64_t s = static_cast<int32_t>(rs2_val);
        mag = static_cast<uint64_t>(s < 0 ? -s : s);
    } else { // mul, mulhsu, mulhu: unsigned rs2
        mag = rs2_val;
    }
    if (mag <= 1u) return 1;
    int bits = 0;
    while (mag != 0u) {
        mag >>= 1;
        ++bits;
    }
    return bits;
}

} // namespace vp
