#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

namespace vp {

constexpr uint32_t kInvalidInsn = 0xFFFFFFFFu;
constexpr uint32_t kMemBytes = 65536u;
constexpr uint32_t kNumCores = 3u;
constexpr uint32_t kMaxWordsPerCore = 1024u;
constexpr uint32_t kDefaultCap = 300000u;

enum Opcode : uint32_t {
    OP_ADD    = 0x00,
    OP_SUB    = 0x01,
    OP_AND    = 0x02,
    OP_OR     = 0x03,
    OP_XOR    = 0x04,
    OP_SLT    = 0x05,
    OP_SHADD  = 0x06,
    OP_ROTXOR = 0x07,
    OP_MUL16  = 0x08,
    OP_SRLV   = 0x09,
    OP_DIVU   = 0x0A,
    OP_REMU   = 0x0B,
    OP_ADDI   = 0x0C,
    OP_LDW    = 0x0D,
    OP_LDH    = 0x0E,
    OP_LRW    = 0x0F,
    OP_LUI    = 0x10,
    OP_STW    = 0x11,
    OP_STH    = 0x12,
    OP_FENCE  = 0x13,
    OP_SCW    = 0x14,
    OP_BEQ    = 0x15,
    OP_BNE    = 0x16,
    OP_BLTU   = 0x17,
    OP_JMP    = 0x18,
    OP_CALL   = 0x19,
    OP_RET    = 0x1A,
};

struct DecodedInsn {
    uint32_t raw = 0;
    uint32_t op = 0x3F;
    uint32_t rd = 0;   // destination reg (0 if none)
    uint32_t ra = 0;   // source A reg
    uint32_t rb = 0;   // source B reg
    int32_t simm = 0;  // sign-extended 12-bit imm
    uint32_t uimm = 0; // 16-bit upper imm or 10-bit target
    bool valid = false;
    bool writes_rd = false;
    bool reads_ra = false;
    bool reads_rb = false;
    bool is_complex = false; // X2 ops: SHADD, ROTXOR, MUL16, SRLV
    bool is_div = false;     // DIVU, REMU
    bool is_mem = false;     // LDW, LDH, LRW, STW, STH, FENCE, SCW
    bool is_load = false;    // LDW, LDH, LRW, SCW (SCW writes status to rd)
    bool is_store = false;   // STW, STH
    bool is_ctrl = false;    // BEQ, BNE, BLTU, JMP, CALL, RET
    bool is_cond = false;    // BEQ, BNE, BLTU
};

inline DecodedInsn decode_word(uint32_t w) {
    DecodedInsn d{};
    d.raw = w;
    d.op = (w >> 26) & 0x3Fu;
    if (d.op > OP_RET) {
        d.valid = false;
        return d;
    }
    d.valid = true;
    uint32_t f25 = (w >> 22) & 0xFu;
    uint32_t f21 = (w >> 18) & 0xFu;
    uint32_t f17 = (w >> 14) & 0xFu;
    uint32_t imm12 = w & 0xFFFu;
    int32_t simm12 = (imm12 & 0x800u) ? static_cast<int32_t>(imm12 | 0xFFFFF000u)
                                      : static_cast<int32_t>(imm12);

    if (d.op <= OP_REMU) {
        d.rd = f25;
        d.ra = f21;
        d.rb = f17;
        d.writes_rd = (d.rd >= 1 && d.rd <= 14);
        d.reads_ra = true;
        d.reads_rb = true;
        d.is_complex = (d.op >= OP_SHADD && d.op <= OP_SRLV);
        d.is_div = (d.op == OP_DIVU || d.op == OP_REMU);
    } else if (d.op == OP_ADDI) {
        d.rd = f25;
        d.ra = f21;
        d.simm = simm12;
        d.writes_rd = (d.rd >= 1 && d.rd <= 14);
        d.reads_ra = true;
    } else if (d.op == OP_LDW || d.op == OP_LDH || d.op == OP_LRW) {
        d.rd = f25;
        d.ra = f21;
        d.simm = simm12;
        d.writes_rd = (d.rd >= 1 && d.rd <= 14);
        d.reads_ra = true;
        d.is_mem = true;
        d.is_load = true;
    } else if (d.op == OP_LUI) {
        d.rd = f25;
        d.uimm = w & 0xFFFFu;
        d.writes_rd = (d.rd >= 1 && d.rd <= 14);
    } else if (d.op == OP_STW || d.op == OP_STH) {
        d.rb = f25; // value stored
        d.ra = f21; // base addr
        d.simm = simm12;
        d.reads_ra = true;
        d.reads_rb = true;
        d.is_mem = true;
        d.is_store = true;
    } else if (d.op == OP_FENCE) {
        d.is_mem = true;
    } else if (d.op == OP_SCW) {
        d.rd = f25;
        d.ra = f21;
        d.rb = f17;
        d.simm = simm12;
        d.writes_rd = (d.rd >= 1 && d.rd <= 14);
        d.reads_ra = true;
        d.reads_rb = true;
        d.is_mem = true;
        d.is_load = true;
    } else if (d.op >= OP_BEQ && d.op <= OP_BLTU) {
        d.ra = f25;
        d.rb = f21;
        d.uimm = w & 0x3FFu;
        d.reads_ra = true;
        d.reads_rb = true;
        d.is_ctrl = true;
        d.is_cond = true;
    } else if (d.op == OP_JMP) {
        d.uimm = w & 0x3FFu;
        d.is_ctrl = true;
    } else if (d.op == OP_CALL) {
        d.rd = 14;
        d.uimm = w & 0x3FFu;
        d.writes_rd = true;
        d.is_ctrl = true;
    } else if (d.op == OP_RET) {
        d.ra = 14;
        d.reads_ra = true;
        d.is_ctrl = true;
    }
    return d;
}

inline uint32_t crc32_bytes(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            if (crc & 1u)
                crc = (crc >> 1) ^ 0xEDB88320u;
            else
                crc >>= 1;
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

inline uint32_t compute_reg_digest(const std::array<uint32_t, 16>& regs, uint32_t next_pc) {
    uint8_t buf[60];
    for (int r = 1; r <= 14; ++r) {
        uint32_t v = regs[r];
        int off = (r - 1) * 4;
        buf[off + 0] = static_cast<uint8_t>(v & 0xFFu);
        buf[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        buf[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        buf[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    }
    uint32_t pc = next_pc & 0x3FFu;
    buf[56] = static_cast<uint8_t>(pc & 0xFFu);
    buf[57] = static_cast<uint8_t>((pc >> 8) & 0xFFu);
    buf[58] = static_cast<uint8_t>((pc >> 16) & 0xFFu);
    buf[59] = static_cast<uint8_t>((pc >> 24) & 0xFFu);
    return crc32_bytes(buf, 60);
}

// Coherent memory messages over the 4-port, 3-VC interconnect
enum class MsgKind : uint8_t {
    NONE = 0,
    // VC 0: Requests (Core -> Dir)
    GETS,       // demand read miss (E/S)
    GETM,       // demand write miss / upgrade (M)
    PREF_GETS,  // prefetch shared read (S/E)
    LRW_REQ,    // LRW miss OR hit directory registration
    SCW_REQ,    // SCW upgrade / miss at directory
    WB_PUTM,    // dirty victim write-back from L1D/victim latch
    // VC 1: Forwards / Invalidations (Dir -> Core)
    FWD_GETS,   // forward read to E/M owner (target_core = orig req core)
    FWD_GETM,   // forward write/ownership transfer to E/M owner
    INV,        // invalidate copy in S (and notify broken res)
    // VC 2: Responses & Acks (Dir <-> Core)
    DATA_E,     // fill line in E state (or upgrade grant)
    DATA_S,     // fill line in S state
    DATA_M,     // fill / upgrade to M state
    SCW_RES,    // SCW success/failure result
    LRW_ACK,    // LRW hit dir registration ack
    WB_ACK,     // dirty WB ack to free L1D victim latch
    INV_ACK,    // core -> dir invalidation ack
    FWD_DATA,   // peer owner -> dir/req data (with dirty flag)
    FWD_MISS,   // peer silent eviction notice -> dir falls back to L2
};

struct NetMsg {
    bool valid = false;
    uint32_t avail_tick = 0;
    uint8_t src = 0;        // 0,1,2=core, 3=dir
    uint8_t dst = 0;        // 0,1,2=core, 3=dir
    uint8_t vc = 0;         // 0=req, 1=fwd/inv, 2=resp
    MsgKind kind = MsgKind::NONE;
    uint16_t line = 0;      // 12-bit line address [15:4]
    uint8_t orig_core = 0;  // requesting core for forwards/miss_rec
    uint8_t rec_id = 0;     // directory active miss record id or pending id
    bool is_pref = false;
    bool is_lrw = false;
    bool is_scw = false;
    bool scw_ok = false;
    bool dirty = false;
    bool was_hit_reg = false; // true for LRW on L1D hit
    uint32_t store_addr = 0;  // for SCW/STW direct word tracking
    uint32_t store_val = 0;
    uint8_t store_mask = 0;
    std::array<uint8_t, 16> data{};
};

struct CkptRecord {
    uint32_t core = 0;
    uint32_t idx = 0;
    uint32_t dt = 0;
    uint32_t digest = 0;
};

} // namespace vp
