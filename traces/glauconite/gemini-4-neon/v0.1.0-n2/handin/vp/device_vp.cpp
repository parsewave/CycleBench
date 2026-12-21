#include "device_vp.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <vector>

namespace {

// -----------------------------------------------------------------------------
// CRC-32 (reflected, poly 0xEDB88320, init 0xFFFFFFFF, final XOR 0xFFFFFFFF)
// -----------------------------------------------------------------------------
uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            if (crc & 1u) {
                crc = (crc >> 1) ^ 0xEDB88320u;
            } else {
                crc >>= 1;
            }
        }
    }
    return crc;
}

uint32_t crc32_bytes(const uint8_t* data, size_t len) {
    return crc32_update(0xFFFFFFFFu, data, len) ^ 0xFFFFFFFFu;
}

inline uint32_t rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

inline int32_t sext12(uint32_t imm) {
    imm &= 0xFFFu;
    if (imm & 0x800u) return static_cast<int32_t>(imm | 0xFFFFF000u);
    return static_cast<int32_t>(imm);
}

inline int msb32(uint32_t v) {
    return 31 - __builtin_clz(v);
}

// -----------------------------------------------------------------------------
// ISA opcodes
// -----------------------------------------------------------------------------
enum Opcode : uint8_t {
    OP_ADD = 0x00,
    OP_SUB = 0x01,
    OP_AND = 0x02,
    OP_OR = 0x03,
    OP_XOR = 0x04,
    OP_SLT = 0x05,
    OP_SHADD = 0x06,
    OP_ROTXOR = 0x07,
    OP_MUL16 = 0x08,
    OP_SRLV = 0x09,
    OP_DIVU = 0x0A,
    OP_REMU = 0x0B,
    OP_ADDI = 0x0C,
    OP_LDW = 0x0D,
    OP_LDH = 0x0E,
    OP_LRW = 0x0F,
    OP_LUI = 0x10,
    OP_STW = 0x11,
    OP_STH = 0x12,
    OP_FENCE = 0x13,
    OP_SCW = 0x14,
    OP_BEQ = 0x15,
    OP_BNE = 0x16,
    OP_BLTU = 0x17,
    OP_JMP = 0x18,
    OP_CALL = 0x19,
    OP_RET = 0x1A
};

struct Decoded {
    uint8_t op = 0;
    uint8_t f1 = 0; // [25:22]
    uint8_t f2 = 0; // [21:18]
    uint8_t f3 = 0; // [17:14]
    uint32_t imm16 = 0;
    int32_t imm12 = 0;
    uint16_t target = 0;
    uint8_t rd = 0; // 0 if no register write (note: r0/r15 ignored on write)
    bool is_alu2 = false;
    bool is_div = false;
    bool is_mem = false;
    bool is_load = false;
    bool is_store = false;
    bool is_cond_br = false;
    bool is_ctrl = false;
    uint8_t src1 = 0;
    uint8_t src2 = 0;
};

Decoded decode_word(uint32_t w) {
    Decoded d{};
    d.op = static_cast<uint8_t>((w >> 26) & 0x3Fu);
    d.f1 = static_cast<uint8_t>((w >> 22) & 0xFu);
    d.f2 = static_cast<uint8_t>((w >> 18) & 0xFu);
    d.f3 = static_cast<uint8_t>((w >> 14) & 0xFu);
    d.imm16 = w & 0xFFFFu;
    d.imm12 = sext12(w & 0xFFFu);
    d.target = static_cast<uint16_t>(w & 0x3FFu);

    switch (d.op) {
        case OP_ADD:
        case OP_SUB:
        case OP_AND:
        case OP_OR:
        case OP_XOR:
        case OP_SLT:
            d.rd = d.f1;
            d.src1 = d.f2;
            d.src2 = d.f3;
            break;
        case OP_SHADD:
        case OP_ROTXOR:
        case OP_MUL16:
        case OP_SRLV:
            d.rd = d.f1;
            d.src1 = d.f2;
            d.src2 = d.f3;
            d.is_alu2 = true;
            break;
        case OP_DIVU:
        case OP_REMU:
            d.rd = d.f1;
            d.src1 = d.f2;
            d.src2 = d.f3;
            d.is_div = true;
            break;
        case OP_ADDI:
            d.rd = d.f1;
            d.src1 = d.f2;
            break;
        case OP_LDW:
        case OP_LDH:
        case OP_LRW:
            d.rd = d.f1;
            d.src1 = d.f2;
            d.is_mem = true;
            d.is_load = true;
            break;
        case OP_LUI:
            d.rd = d.f1;
            break;
        case OP_STW:
        case OP_STH:
            d.src1 = d.f2; // base addr
            d.src2 = d.f1; // store data
            d.is_mem = true;
            d.is_store = true;
            break;
        case OP_FENCE:
            d.is_mem = true;
            break;
        case OP_SCW:
            d.rd = d.f1;
            d.src1 = d.f2; // base addr
            d.src2 = d.f3; // store data
            d.is_mem = true;
            break;
        case OP_BEQ:
        case OP_BNE:
        case OP_BLTU:
            d.src1 = d.f1;
            d.src2 = d.f2;
            d.is_cond_br = true;
            d.is_ctrl = true;
            break;
        case OP_JMP:
            d.is_ctrl = true;
            break;
        case OP_CALL:
            d.rd = 14;
            d.is_ctrl = true;
            break;
        case OP_RET:
            d.src1 = 14;
            d.is_ctrl = true;
            break;
        default:
            break;
    }
    return d;
}

// -----------------------------------------------------------------------------
// Coherence & Interconnect Messages (192-bit conceptual)
// -----------------------------------------------------------------------------
enum MsgType : uint8_t {
    MSG_NONE = 0,
    // VC 0: Requests (Core -> Dir)
    MSG_GETS,       // Demand shared/exclusive read
    MSG_GETM,       // Demand exclusive write (miss)
    MSG_UPGRADE,    // S -> M upgrade (store or SCW)
    MSG_LRW_GETS,   // LRW miss (read + reserve)
    MSG_LRW_REG,    // LRW hit async registration at directory
    MSG_SCW_UPGRADE,// SCW upgrade (S -> M with reservation check)
    MSG_PREFETCH,   // Non-binding shared prefetch
    MSG_PUTM,       // Dirty L1 victim writeback to L2
    // VC 1: Forwards / Invalidations (Dir -> Core)
    MSG_FWD_GETS,   // Downgrade E/M -> S, return dirty data if M
    MSG_FWD_GETM,   // Invalidate E/M -> I, return dirty data if M
    MSG_INV,        // Invalidate S (or E/M on eviction) -> I, return dirty data if M
    // VC 2: Responses (Dir <-> Core)
    MSG_DATA_S,     // Fill data in S state
    MSG_DATA_E,     // Fill data in E state
    MSG_DATA_M,     // Fill/upgrade data in M state
    MSG_SCW_FAIL,   // SCW upgrade rejected at directory (reservation lost)
    MSG_WB_ACK,     // PutM writeback acknowledgement
    MSG_SNOOP_CLEAN,// Snoop ack (clean / no data)
    MSG_SNOOP_DATA  // Snoop ack with dirty 16B data
};

struct FabricMsg {
    MsgType type = MSG_NONE;
    uint8_t src = 0; // 0..2 core, 3 dir
    uint8_t dst = 0; // 0..2 core, 3 dir
    uint8_t vc = 0;  // 0=req, 1=fwd/inv, 2=resp
    uint16_t line = 0; // 12-bit line address (addr >> 4)
    uint8_t mshr_id = 0;
    bool is_prefetch = false;
    bool is_scw = false;
    bool is_lrw = false;
    std::array<uint8_t, 16> data{};
};

// -----------------------------------------------------------------------------
// LSU <-> L1 operation & response
// -----------------------------------------------------------------------------
enum LsuOpType : uint8_t {
    LSU_NONE = 0,
    LSU_LDW,
    LSU_LDH,
    LSU_LRW,
    LSU_STW,
    LSU_STH,
    LSU_SCW,
    LSU_FENCE
};

struct LsuReq {
    bool valid = false;
    LsuOpType op = LSU_NONE;
    uint16_t addr = 0;
    uint32_t data = 0;
};

struct LsuResp {
    bool valid = false;
    uint32_t data = 0;
};

// -----------------------------------------------------------------------------
// Cache states
// -----------------------------------------------------------------------------
enum Mesi : uint8_t {
    MESI_I = 0,
    MESI_S = 1,
    MESI_E = 2,
    MESI_M = 3
};

// -----------------------------------------------------------------------------
// Complete 3-core Device Simulation Engine
// -----------------------------------------------------------------------------
struct Simulator {
    const std::array<std::array<uint32_t, 1024>, 3>& imem;
    const std::array<uint32_t, 3>& imem_len;
    uint32_t target_ops = 0;
    uint32_t cap = 300000;

    uint32_t tick = 0; // 0-indexed current tick

    // Backing 64 KiB DRAM
    std::array<uint8_t, 65536> dram{};

    // =========================================================================
    // 1. Core Pipeline + Branch Predictor
    // =========================================================================
    struct BtbEntry {
        bool valid = false;
        uint8_t tag = 0;      // PC[9:4]
        uint16_t target = 0;  // 10-bit
        uint8_t type = 0;     // 0=cond, 1=jmp, 2=call, 3=ret
    };

    struct PipeSlot {
        bool valid = false;
        uint16_t pc = 0;
        uint16_t next_pc = 0;
        Decoded dec{};
        // Branch predictor snapshot
        uint16_t pred_next = 0;
        bool pred_taken = false;
        uint8_t snap_ghr = 0;
        uint8_t snap_ras_top = 0;
        uint8_t snap_ras_depth = 0;
        std::array<uint16_t, 4> snap_ras{};
        // Execution / Memory values
        uint32_t val = 0;
        uint32_t store_val = 0;
        uint16_t eff_addr = 0;
        bool ready = false;
        bool lsu_sent = false;
        bool div_sent = false;
    };

    struct Core {
        uint8_t cid = 0;
        std::array<uint32_t, 16> regs{};
        uint16_t fetch_pc = 0;
        bool stopped = false;
        bool fault = false;
        uint32_t retired = 0;
        uint32_t last_ckpt_tick = 0;
        uint32_t total_ticks = 0;
        std::vector<DeviceVp::CkptRecord> ckpts;

        // Branch predictor
        uint8_t ghr = 0;
        std::array<uint8_t, 64> bimodal{};
        std::array<uint8_t, 256> gshare{};
        std::array<uint8_t, 64> chooser{};
        std::array<BtbEntry, 16> btb{};
        std::array<uint16_t, 4> ras{};
        uint8_t ras_top = 0;
        uint8_t ras_depth = 0;

        // Pipeline registers
        PipeSlot if_id{};
        PipeSlot id_ex{};
        PipeSlot ex_mem{};
        PipeSlot mem_wb{};

        // LSU <-> L1 interface (2-entry skid buffer + 1-entry response latch)
        std::deque<LsuReq> lsu_skid;
        LsuResp lsu_resp{};

        void reset(uint8_t id) {
            cid = id;
            regs.fill(0);
            fetch_pc = 0;
            stopped = false;
            fault = false;
            retired = 0;
            last_ckpt_tick = 0;
            total_ticks = 0;
            ckpts.clear();
            ghr = 0;
            bimodal.fill(1);
            gshare.fill(1);
            chooser.fill(2);
            btb.fill(BtbEntry{});
            ras.fill(0);
            ras_top = 0;
            ras_depth = 0;
            if_id = PipeSlot{};
            id_ex = PipeSlot{};
            ex_mem = PipeSlot{};
            mem_wb = PipeSlot{};
            lsu_skid.clear();
            lsu_resp = LsuResp{};
        }

        uint32_t read_arch_reg(uint8_t r) const {
            if (r == 0) return 0;
            if (r == 15) return cid;
            return regs[r];
        }
    };
    std::array<Core, 3> cores{};

    // =========================================================================
    // 2. Shared Non-Pipelined Radix-4 Early-Out Divider
    // =========================================================================
    struct DivReq {
        bool valid = false;
        bool is_rem = false;
        uint32_t x = 0;
        uint32_t y = 0;
        uint32_t result = 0;
        uint8_t dur = 0;
        uint8_t iters = 0;
        uint32_t avail_tick = 0;
    };

    struct Divider {
        std::array<DivReq, 3> req{};
        std::array<uint8_t, 3> deficit{}; // 6-bit (0..63)
        std::array<bool, 3> resp_valid{};
        std::array<uint32_t, 3> resp_val{};
        bool busy = false;
        uint8_t owner = 0;
        uint8_t countdown = 0; // 5-bit
        uint8_t cursor = 1;    // starts at 1 (1 -> 2 -> 0)

        void reset() {
            req.fill(DivReq{});
            deficit.fill(0);
            resp_valid.fill(false);
            resp_val.fill(0);
            busy = false;
            owner = 0;
            countdown = 0;
            cursor = 1;
        }
    } divider{};

    // =========================================================================
    // 3. Private L1 Data Cache + Store Buffer + Victim Latch + Stride Prefetcher + Reservations
    // =========================================================================
    struct SbEntry {
        uint16_t addr = 0; // aligned word addr (addr & 0xFFFC)
        uint32_t data = 0; // positioned in word lanes
        uint8_t mask = 0;  // 4-bit byte mask (0xF, 0x3, 0xC)
        uint32_t enter_tick = 0;
    };

    struct L1Line {
        bool valid = false;
        Mesi state = MESI_I;
        uint8_t tag = 0; // addr[15:8]
        uint8_t rrpv = 3; // 2-bit
        bool pf_unused = false; // filled by prefetch and not yet used by demand
        std::array<uint8_t, 16> data{};
    };

    struct L1DemandMshr {
        bool valid = false;
        bool req_sent = false;
        bool is_store = false;
        bool is_lrw = false;
        bool is_scw = false;
        bool is_upgrade = false;
        bool merged_from_pf = false;
        LsuOpType op = LSU_NONE;
        uint16_t addr = 0;
        uint16_t line = 0;
        int8_t victim_way = -1;
        uint32_t store_data = 0;
        uint8_t store_mask = 0;
        bool waiting_fill = false;
    };

    struct L1PfMshr {
        bool valid = false;
        bool req_sent = false;
        uint16_t line = 0;
        uint32_t ready_tick = 0;
    };

    struct StrideEntry {
        bool valid = false;
        uint16_t line = 0; // 12-bit
        int8_t stride = 0; // signed 4-bit (-4..+4)
        uint8_t conf = 0;  // 2-bit (0..3)
        uint8_t repl = 0;  // 2-bit LRU rank (0=MRU..3=LRU)
    };

    struct VictimLatch {
        bool valid = false;
        bool sent = false;
        uint16_t line = 0;
        std::array<uint8_t, 16> data{};
    };

    struct L1Cache {
        uint8_t cid = 0;
        std::array<std::array<L1Line, 4>, 16> sets{};
        std::deque<SbEntry> sb; // max 6 entries
        bool sb_urgent = false; // hysteresis: H=4, L=1
        bool sb_draining_miss = false;

        L1DemandMshr dmshr{};
        L1PfMshr pmshr{};
        VictimLatch victim{};

        // Pending LSU op currently being serviced by L1 (stalled on partial overlap, miss, FENCE, backoff, etc.)
        LsuReq active_req{};
        bool active_from_skid = false;

        // Pending async LRW hit registration message to directory
        bool lrw_reg_pending = false;
        uint16_t lrw_reg_line = 0;
        // Pending 2nd-cycle dirty snoop data response (single-port L1 data read)
        bool snoop_resp_pending = false;
        FabricMsg snoop_resp_msg{};

        // Stride prefetcher
        std::array<StrideEntry, 4> stride_tbl{};
        bool pending_pf2_valid = false;
        uint16_t pending_pf2_line = 0;
        uint32_t pending_pf2_ready = 0;
        uint8_t pf_win_issued = 0;
        uint8_t pf_win_used = 0;
        uint8_t pf_degree = 1;   // 0, 1, or 2
        uint8_t pf_cooldown = 0; // 5-bit timer

        // Local reservation & exponential backoff
        bool res_valid = false;
        uint16_t res_line = 0;
        uint8_t scw_fail_cnt = 0; // 4-bit (0..15)
        uint8_t backoff_timer = 0; // 6-bit (0..63)

        // Queued response to LSU (delivered next tick)
        LsuResp next_lsu_resp{};

        void reset(uint8_t id) {
            cid = id;
            for (auto& s : sets) s.fill(L1Line{});
            sb.clear();
            sb_urgent = false;
            sb_draining_miss = false;
            dmshr = L1DemandMshr{};
            pmshr = L1PfMshr{};
            victim = VictimLatch{};
            active_req = LsuReq{};
            active_from_skid = false;
            lrw_reg_pending = false;
            lrw_reg_line = 0;
            snoop_resp_pending = false;
            snoop_resp_msg = FabricMsg{};
            stride_tbl.fill(StrideEntry{});
            pending_pf2_valid = false;
            pending_pf2_line = 0;
            pending_pf2_ready = 0;
            pf_win_issued = 0;
            pf_win_used = 0;
            pf_degree = 1;
            pf_cooldown = 0;
            res_valid = false;
            res_line = 0;
            scw_fail_cnt = 0;
            backoff_timer = 0;
            next_lsu_resp = LsuResp{};
        }

        int find_way(uint16_t line) const {
            uint8_t set = line & 0xFu;
            uint8_t tag = (line >> 4) & 0xFFu;
            for (int w = 0; w < 4; ++w) {
                if (sets[set][w].valid && sets[set][w].tag == tag && sets[set][w].state != MESI_I) {
                    return w;
                }
            }
            return -1;
        }

        int pick_victim_way(uint8_t set) {
            for (int w = 0; w < 4; ++w) {
                if (!sets[set][w].valid || sets[set][w].state == MESI_I) return w;
            }
            while (true) {
                for (int w = 0; w < 4; ++w) {
                    if (sets[set][w].rrpv == 3) return w;
                }
                for (int w = 0; w < 4; ++w) {
                    if (sets[set][w].rrpv < 3) ++sets[set][w].rrpv;
                }
            }
        }
    };
    std::array<L1Cache, 3> l1s{};

    // =========================================================================
    // 4. Interconnect Fabric (4 ports x 3 VCs, depth-2 queues, depth-2 rx FIFOs)
    // =========================================================================
    struct TimedMsg {
        FabricMsg msg{};
        uint32_t avail_tick = 0;
    };

    struct Fabric {
        // Per (src, dst, vc) fabric queue (depth 2)
        std::array<std::array<std::array<std::deque<TimedMsg>, 3>, 4>, 4> q{};
        // Per (dst, vc) receive FIFO (depth 2, 2 credits each)
        std::array<std::array<std::deque<TimedMsg>, 3>, 4> rx{};
        // Per dst arbitration cursor
        std::array<uint8_t, 4> dst_cursor{};
        // Per src sent-this-tick flag (max 1 offered per tick per src)
        std::array<bool, 4> src_offered{};

        void reset() {
            for (auto& a : q) for (auto& b : a) for (auto& c : b) c.clear();
            for (auto& a : rx) for (auto& b : a) b.clear();
            dst_cursor.fill(0);
            src_offered.fill(false);
        }

        bool can_offer(uint8_t src, uint8_t dst, uint8_t vc) const {
            return !src_offered[src] && q[src][dst][vc].size() < 2;
        }

        void offer(const FabricMsg& m, uint32_t cur_tick) {
            src_offered[m.src] = true;
            q[m.src][m.dst][m.vc].push_back(TimedMsg{m, cur_tick + 1});
        }
    } fabric{};

    // =========================================================================
    // 5. Shared Inclusive L2 Cache + Directory + WB Buffer + ECC Scrub Patrol
    // =========================================================================
    enum DirState : uint8_t {
        DIR_I = 0,
        DIR_UNSHARED = 1,
        DIR_S = 2,
        DIR_E = 3, // exclusive owner (clean or dirty in owner's L1)
        DIR_M = 4
    };

    struct L2Line {
        bool valid = false;
        bool dirty = false;
        bool ref = false;
        bool pinned = false;
        uint8_t tag = 0;      // addr[15:10]
        uint8_t rrpv = 3;     // 2-bit
        DirState dstate = DIR_I;
        uint8_t sharers = 0;  // 3-bit mask
        uint8_t owner = 0;    // 2-bit core id
        std::array<uint8_t, 16> data{};
    };

    struct DirPending {
        bool valid = false;
        FabricMsg msg{};
        uint8_t age = 0; // 5-bit (0..31)
        uint32_t enter_tick = 0;
    };

    enum MshrPhase : uint8_t {
        MSHR_FREE = 0,
        MSHR_HIT_PIPE,      // L2 hit countdown (no snoop needed)
        MSHR_WAIT_SNOOP,    // Waiting for peer snoop / inv acks
        MSHR_HIT_FINALIZE,  // Post-snoop L2 update before response
        MSHR_WAIT_MEM,      // Waiting for DRAM read (+ optional victim back-inv)
        MSHR_MEM_FILL,      // DRAM data arrived, installing in L2
        MSHR_SEND_RESP      // Ready to send response on Fabric VC2
    };

    struct DirMshr {
        MshrPhase phase = MSHR_FREE;
        FabricMsg req{};
        uint16_t line = 0;
        uint8_t set = 0;
        int8_t way = -1;
        uint8_t timer = 0;
        // Snoop tracking (for hit downgrades/upgrades OR victim evictions)
        uint8_t snoop_to_send = 0; // bitmask of cores still needing Fwd/Inv sent
        uint8_t snoop_delay = 0;   // L2 tag lookup ticks before issuing snoop/inv on VC1
        MsgType snoop_msg_type = MSG_NONE;
        uint16_t snoop_line = 0;
        uint8_t acks_needed = 0;
        bool got_dirty_snoop = false;
        std::array<uint8_t, 16> snoop_data{};
        // Victim tracking (for L2 misses)
        bool has_victim = false;
        uint16_t victim_line = 0;
        bool victim_dirty = false;
        int8_t wb_slot = -1;
        bool victim_inv_done = true;
        // Memory read tracking
        bool mem_req_sent = false;
        bool mem_data_ready = false;
        bool wb_fwd_hit = false;
        bool from_mem = false;
        std::array<uint8_t, 16> fill_data{};
        // Response to send
        MsgType resp_type = MSG_NONE;
    };

    struct WbEntry {
        bool valid = false;
        bool data_ready = false; // false while reserved awaiting dirty owner snoop
        bool sent_to_mc = false;
        uint16_t line = 0;
        std::array<uint8_t, 16> data{};
    };

    struct DirRes {
        bool valid = false;
        uint16_t line = 0;
        uint8_t starvation = 0; // 4-bit (0..15)
        uint8_t lease = 0;      // 5-bit (0..31)
    };

    struct DirectoryL2 {
        std::array<std::array<L2Line, 4>, 64> sets{};
        // DRRIP
        uint16_t psel = 512;   // 10-bit (0..1023)
        uint8_t bip_ctr = 0;   // mod 16 (0..15)
        // Pending queue (8 entries) + 4 MSHRs
        std::array<DirPending, 8> pending{};
        std::array<DirMshr, 4> mshrs{};
        std::array<uint8_t, 3> deficit{}; // 6-bit per core
        uint8_t arb_cursor = 0;
        uint8_t arb_busy = 0; // L2 single-port tag/dir busy timer (DRAM=1, SNOOP=2, CLEAN=3)
        // 4-entry snoopable write-back buffer
        std::array<WbEntry, 4> wb{};
        bool wb_urgent = false;
        // Authoritative reservations (1 per core)
        std::array<DirRes, 3> res{};
        // ECC scrub patrol
        uint8_t scrub_timer = 0;   // 7-bit free-running (period 64)
        uint8_t scrub_pending = 0; // 3-bit (0..7)
        uint8_t scrub_busy = 0;    // 2 ticks when active
        uint8_t scrub_set = 0;     // 0..63
        uint8_t scrub_way = 0;     // 0..3

        void reset() {
            for (auto& s : sets) s.fill(L2Line{});
            psel = 512;
            bip_ctr = 0;
            pending.fill(DirPending{});
            mshrs.fill(DirMshr{});
            deficit.fill(0);
            arb_cursor = 0;
            arb_busy = 0;
            wb.fill(WbEntry{});
            wb_urgent = false;
            res.fill(DirRes{});
            scrub_timer = 0;
            scrub_pending = 0;
            scrub_busy = 0;
            scrub_set = 0;
            scrub_way = 0;
        }

        static bool is_srrip_leader(uint8_t s) { return s < 32 && (s & 7u) == 0u; }
        static bool is_brrip_leader(uint8_t s) { return s < 32 && (s & 7u) == 4u; }

        bool use_brrip(uint8_t s) const {
            if (is_srrip_leader(s)) return false;
            if (is_brrip_leader(s)) return true;
            return psel < 512;
        }

        int find_way(uint16_t line) const {
            uint8_t s = line & 0x3Fu;
            uint8_t tag = (line >> 6) & 0x3Fu;
            for (int w = 0; w < 4; ++w) {
                if (sets[s][w].valid && sets[s][w].tag == tag) return w;
            }
            return -1;
        }

        int pick_victim_way(uint8_t s) {
            for (int w = 0; w < 4; ++w) {
                if (!sets[s][w].valid && !sets[s][w].pinned) return w;
            }
            while (true) {
                for (int w = 0; w < 4; ++w) {
                    if (!sets[s][w].pinned && sets[s][w].rrpv == 3) return w;
                }
                bool any_unpinned = false;
                for (int w = 0; w < 4; ++w) {
                    if (!sets[s][w].pinned) {
                        any_unpinned = true;
                        if (sets[s][w].rrpv < 3) ++sets[s][w].rrpv;
                    }
                }
                if (!any_unpinned) return -1;
            }
        }

        uint8_t insert_rrpv(uint8_t s) {
            if (use_brrip(s)) {
                uint8_t r = (bip_ctr == 0) ? 2 : 3;
                bip_ctr = (bip_ctr + 1) & 15u;
                return r;
            }
            return 2;
        }

        void update_psel_on_miss(uint8_t s) {
            if (is_srrip_leader(s)) {
                if (psel > 0) --psel;
            } else if (is_brrip_leader(s)) {
                if (psel < 1023) ++psel;
            }
        }

        int wb_count() const {
            int n = 0;
            for (const auto& e : wb) if (e.valid) ++n;
            return n;
        }

        int alloc_wb_slot() const {
            for (int i = 0; i < 4; ++i) if (!wb[i].valid) return i;
            return -1;
        }

        int find_wb(uint16_t line) const {
            for (int i = 0; i < 4; ++i) {
                if (wb[i].valid && wb[i].line == line) return i;
            }
            return -1;
        }
    } l2{};

    // =========================================================================
    // 6. Shared Memory Controller & 4-Bank Open-Row DRAM with Staggered Refresh
    // =========================================================================
    struct McReq {
        bool valid = false;
        bool is_write = false;
        uint8_t src_core = 0; // 0..2
        uint8_t dst_rec = 0;  // MSHR id (read) or WB slot (write)
        uint16_t line = 0;
        std::array<uint8_t, 16> data{};
        bool marked = false;
        uint32_t avail_tick = 0;
    };

    struct McResp {
        bool is_write = false;
        uint8_t dst_rec = 0;
        uint16_t line = 0;
        std::array<uint8_t, 16> data{};
        uint32_t avail_tick = 0;
    };

    struct DramBank {
        bool row_open = false;
        uint8_t open_row = 0; // 6-bit (addr[15:10])
        uint8_t cmd_timer = 0; // 5-bit
    };

    struct MemCtrl {
        std::deque<McReq> req_skid; // depth 2
        std::array<McReq, 6> queue{}; // 6-entry marked batching queue
        std::array<uint8_t, 3> batch_load{};
        bool write_drain = false;
        uint8_t bank_cursor = 0;

        // Shared data bus
        uint8_t bus_busy = 0;
        uint8_t bus_dir = 0; // 0=none, 1=read, 2=write
        uint8_t turnaround = 0; // 4-bit timer

        // tFAW activation history (4 timestamps)
        std::array<uint32_t, 4> act_hist{};
        uint8_t act_count = 0;

        // 4 open-row banks + staggered refresh
        std::array<DramBank, 4> banks{};
        uint8_t ref_timer = 0;     // 8-bit (period 128)
        uint8_t ref_bank_ptr = 0;  // 0..3
        std::array<uint8_t, 4> ref_debt{}; // 3-bit (0..7)
        std::array<bool, 4> ref_in_progress{};

        // In-flight DRAM data completions -> 8-entry response FIFO -> 2-entry resp skid
        std::deque<McResp> dram_pipe;
        std::deque<McResp> resp_fifo; // depth 8
        std::deque<McResp> resp_skid; // depth 2

        void reset() {
            req_skid.clear();
            queue.fill(McReq{});
            batch_load.fill(0);
            write_drain = false;
            bank_cursor = 0;
            bus_busy = 0;
            bus_dir = 0;
            turnaround = 0;
            act_hist.fill(0);
            act_count = 0;
            banks.fill(DramBank{});
            ref_timer = 0;
            ref_bank_ptr = 0;
            ref_debt.fill(0);
            ref_in_progress.fill(false);
            dram_pipe.clear();
            resp_fifo.clear();
            resp_skid.clear();
        }
    } mc{};

    Simulator(const std::array<std::array<uint32_t, 1024>, 3>& im,
              const std::array<uint32_t, 3>& ilen,
              const std::array<uint8_t, 65536>& init_m,
              uint32_t ops,
              uint32_t run_cap)
        : imem(im), imem_len(ilen), target_ops(ops), cap(run_cap), dram(init_m) {
        for (uint8_t c = 0; c < 3; ++c) {
            cores[c].reset(c);
            l1s[c].reset(c);
        }
        divider.reset();
        fabric.reset();
        l2.reset();
        mc.reset();
    }

    bool l1_alloc_victim(L1Cache& l1, uint8_t set, int& out_way) {
        int vw = l1.pick_victim_way(set);
        auto& vln = l1.sets[set][vw];
        if (vln.valid && vln.state == MESI_M) {
            if (l1.victim.valid) return false; // dirty victim latch full!
            uint16_t vline = static_cast<uint16_t>((static_cast<uint16_t>(vln.tag) << 4) | set);
            if (l1.res_valid && l1.res_line == vline) l1.res_valid = false;
            l1.victim.valid = true;
            l1.victim.sent = false;
            l1.victim.line = vline;
            l1.victim.data = vln.data;
            vln.valid = false;
            vln.state = MESI_I;
        }
        out_way = vw;
        return true;
    }

    // -------------------------------------------------------------------------
    // Helper: Read/Write word or halfword in 16B cache line
    // -------------------------------------------------------------------------
    static uint32_t read_line_word(const std::array<uint8_t, 16>& line, uint16_t addr) {
        uint8_t off = addr & 0xCu;
        return static_cast<uint32_t>(line[off]) |
               (static_cast<uint32_t>(line[off + 1]) << 8) |
               (static_cast<uint32_t>(line[off + 2]) << 16) |
               (static_cast<uint32_t>(line[off + 3]) << 24);
    }

    static uint32_t read_line_half(const std::array<uint8_t, 16>& line, uint16_t addr) {
        uint8_t off = addr & 0xEu;
        return static_cast<uint32_t>(line[off]) |
               (static_cast<uint32_t>(line[off + 1]) << 8);
    }

    static void write_line_bytes(std::array<uint8_t, 16>& line, uint16_t aligned_word_addr, uint32_t data, uint8_t mask) {
        uint8_t off = aligned_word_addr & 0xCu;
        for (int b = 0; b < 4; ++b) {
            if (mask & (1u << b)) {
                line[off + b] = static_cast<uint8_t>((data >> (8 * b)) & 0xFFu);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Helper: Core register digest CRC
    // -------------------------------------------------------------------------
    static uint32_t compute_core_digest(const Core& c, uint16_t next_pc) {
        uint8_t buf[60];
        for (int r = 1; r <= 14; ++r) {
            uint32_t v = c.regs[r];
            buf[(r - 1) * 4 + 0] = static_cast<uint8_t>(v & 0xFFu);
            buf[(r - 1) * 4 + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
            buf[(r - 1) * 4 + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
            buf[(r - 1) * 4 + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
        }
        uint32_t npc = next_pc & 0x3FFu;
        buf[56] = static_cast<uint8_t>(npc & 0xFFu);
        buf[57] = static_cast<uint8_t>((npc >> 8) & 0xFFu);
        buf[58] = static_cast<uint8_t>((npc >> 16) & 0xFFu);
        buf[59] = static_cast<uint8_t>((npc >> 24) & 0xFFu);
        return crc32_bytes(buf, 60);
    }

    // -------------------------------------------------------------------------
    // Helper: Stride Prefetcher training & accuracy window
    // -------------------------------------------------------------------------
    void pf_record_issue(L1Cache& l1) {
        ++l1.pf_win_issued;
        if (l1.pf_win_issued >= 16) {
            // Accuracy evaluation at 16 prefetches
            if (l1.pf_win_used >= 11) {
                l1.pf_degree = 2;
                l1.pf_cooldown = 0;
            } else if (l1.pf_win_used >= 4) {
                l1.pf_degree = 1;
                l1.pf_cooldown = 0;
            } else {
                l1.pf_degree = 0;
                l1.pf_cooldown = 31; // 5-bit cooldown
            }
            l1.pf_win_issued = 0;
            l1.pf_win_used = 0;
        }
    }

    void pf_record_use(L1Cache& l1) {
        if (l1.pf_win_used < 16) ++l1.pf_win_used;
    }

    void pf_touch_repl(L1Cache& l1, int idx) {
        uint8_t old = l1.stride_tbl[idx].repl;
        for (int i = 0; i < 4; ++i) {
            if (l1.stride_tbl[i].valid && l1.stride_tbl[i].repl < old) {
                ++l1.stride_tbl[i].repl;
            }
        }
        l1.stride_tbl[idx].repl = 0;
    }

    void pf_schedule_line(L1Cache& l1, uint16_t pf_line, bool is_second) {
        if (l1.find_way(pf_line) >= 0) return;
        if (l1.dmshr.valid && l1.dmshr.line == pf_line) return;
        if (l1.pmshr.valid && l1.pmshr.line == pf_line) return;
        if (l1.victim.valid && l1.victim.line == pf_line) return;
        if (!is_second) {
            if (!l1.pmshr.valid) {
                l1.pmshr.valid = true;
                l1.pmshr.req_sent = false;
                l1.pmshr.line = pf_line;
                l1.pmshr.ready_tick = tick + 2;
            }
        } else {
            l1.pending_pf2_valid = true;
            l1.pending_pf2_line = pf_line;
            l1.pending_pf2_ready = 0;
        }
    }

    void pf_train_on_demand_miss(L1Cache& l1, uint16_t line) {
        // Search 4-entry stride table for matching entry within [-4..+4]
        int match = -1;
        for (int i = 0; i < 4; ++i) {
            if (!l1.stride_tbl[i].valid) continue;
            int diff = static_cast<int>(line) - static_cast<int>(l1.stride_tbl[i].line);
            if (diff != 0 && diff >= -4 && diff <= 4) {
                if (l1.stride_tbl[i].stride != 0 && diff == l1.stride_tbl[i].stride) {
                    match = i;
                    break;
                }
                if (match < 0) match = i;
            }
        }

        if (match >= 0) {
            auto& e = l1.stride_tbl[match];
            int diff = static_cast<int>(line) - static_cast<int>(e.line);
            if (e.stride == 0) {
                e.stride = static_cast<int8_t>(diff);
                e.line = line;
                e.conf = 1;
            } else if (diff == e.stride) {
                e.line = line;
                if (e.conf < 3) ++e.conf;
                if (e.conf >= 2 && l1.pf_cooldown == 0 && l1.pf_degree > 0) {
                    int p1 = static_cast<int>(line) + e.stride;
                    if (p1 >= 0 && p1 < 4096) {
                        pf_schedule_line(l1, static_cast<uint16_t>(p1), false);
                        if (l1.pf_degree >= 2) {
                            int p2 = p1 + e.stride;
                            if (p2 >= 0 && p2 < 4096) {
                                pf_schedule_line(l1, static_cast<uint16_t>(p2), true);
                            }
                        }
                    }
                }
            } else {
                // Mismatch: reset confidence to 0
                e.line = line;
                e.stride = 0;
                e.conf = 0;
            }
            pf_touch_repl(l1, match);
        } else {
            // Allocate invalid or LRU entry
            int victim = -1;
            for (int i = 0; i < 4; ++i) {
                if (!l1.stride_tbl[i].valid) { victim = i; break; }
            }
            if (victim < 0) {
                victim = 0;
                for (int i = 1; i < 4; ++i) {
                    if (l1.stride_tbl[i].repl > l1.stride_tbl[victim].repl) victim = i;
                }
            }
            l1.stride_tbl[victim].valid = true;
            l1.stride_tbl[victim].line = line;
            l1.stride_tbl[victim].stride = 0;
            l1.stride_tbl[victim].conf = 0;
            l1.stride_tbl[victim].repl = 3;
            pf_touch_repl(l1, victim);
        }
    }

    // -------------------------------------------------------------------------
    // Helper: Break authoritative directory reservation on line
    // -------------------------------------------------------------------------
    void dir_break_res(uint16_t line, int except_core) {
        for (int c = 0; c < 3; ++c) {
            if (c == except_core) continue;
            if (l2.res[c].valid && l2.res[c].line == line) {
                l2.res[c].valid = false;
                l2.res[c].lease = 0;
                if (l2.res[c].starvation < 15) ++l2.res[c].starvation;
            }
        }
    }

    void dir_register_res(uint8_t c, uint16_t line) {
        l2.res[c].valid = true;
        l2.res[c].line = line;
        if (l2.res[c].starvation >= 3) {
            l2.res[c].lease = 22; // 5-bit progress lease timer
        } else {
            l2.res[c].lease = 0;
        }
    }

    bool dir_blocked_by_lease(uint16_t line, uint8_t req_core, MsgType mtype) const {
        if (mtype != MSG_GETM && mtype != MSG_UPGRADE && mtype != MSG_SCW_UPGRADE) return false;
        for (int c = 0; c < 3; ++c) {
            if (c == req_core) continue;
            if (l2.res[c].valid && l2.res[c].line == line && l2.res[c].lease > 0) {
                return true;
            }
        }
        return false;
    }

    // -------------------------------------------------------------------------
    // Step 1: Shared Divider Tick
    // -------------------------------------------------------------------------
    void step_divider() {
        // Two-phase FSM: launch on idle tick (no waiter increment), then (iters+2) busy ticks
        // where waiters accrue +1/tick and owner debits (iters+2) total (same as -1/busy tick).
        if (!divider.busy) {
            int best = -1;
            for (int i = 0; i < 3; ++i) {
                int c = (divider.cursor + i) % 3;
                if (divider.req[c].valid && divider.req[c].avail_tick <= tick) {
                    if (best < 0 || divider.deficit[c] > divider.deficit[best]) {
                        best = c;
                    }
                }
            }
            if (best >= 0) {
                divider.busy = true;
                divider.owner = static_cast<uint8_t>(best);
                uint8_t cost = static_cast<uint8_t>(divider.req[best].iters + 2);
                divider.countdown = cost;
                divider.deficit[best] = (divider.deficit[best] > cost) ? (divider.deficit[best] - cost) : 0;
                divider.cursor = static_cast<uint8_t>((best + 1) % 3);
            }
        } else {
            // Waiting cores accrue +1 deficit per busy tick (6-bit saturating)
            for (int c = 0; c < 3; ++c) {
                if (c != divider.owner && divider.req[c].valid && divider.req[c].avail_tick <= tick) {
                    if (divider.deficit[c] < 63) ++divider.deficit[c];
                }
            }
            --divider.countdown;
            if (divider.countdown == 0) {
                uint8_t c = divider.owner;
                divider.resp_valid[c] = true;
                divider.resp_val[c] = divider.req[c].result;
                divider.req[c].valid = false;
                divider.busy = false;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Step 2: Memory Controller & 4-Bank Open-Row DRAM Tick
    // -------------------------------------------------------------------------
    void step_memory_controller() {
        // 2a. Deliver DRAM pipe completions into 8-entry response FIFO
        while (!mc.dram_pipe.empty() && mc.dram_pipe.front().avail_tick <= tick && mc.resp_fifo.size() < 8) {
            auto r = mc.dram_pipe.front();
            mc.dram_pipe.pop_front();
            r.avail_tick = tick + 1;
            mc.resp_fifo.push_back(r);
        }

        // 2b. Move 1 entry from resp_fifo -> resp_skid (depth 2)
        if (!mc.resp_fifo.empty() && mc.resp_fifo.front().avail_tick <= tick && mc.resp_skid.size() < 2) {
            auto r = mc.resp_fifo.front();
            mc.resp_fifo.pop_front();
            r.avail_tick = tick + 1;
            mc.resp_skid.push_back(r);
        }

        // 2c. Decrement bank command timers, bus busy & turnaround
        for (int b = 0; b < 4; ++b) {
            if (mc.banks[b].cmd_timer > 0) --mc.banks[b].cmd_timer;
        }
        if (mc.bus_busy > 0) --mc.bus_busy;
        if (mc.turnaround > 0) --mc.turnaround;

        // 2d. Staggered refresh timer (period 128 ticks: fires on tick 128, 256, 384, ...)
        if (tick > 0 && (tick % 128u) == 0u) {
            uint8_t b = mc.ref_bank_ptr;
            if (mc.ref_debt[b] < 7) ++mc.ref_debt[b];
            mc.ref_bank_ptr = (mc.ref_bank_ptr + 1) & 3u;
        }

        // 2e. Move 1 request from req_skid -> 6-entry batching queue
        if (!mc.req_skid.empty() && mc.req_skid.front().avail_tick <= tick) {
            int free_slot = -1;
            for (int i = 0; i < 6; ++i) {
                if (!mc.queue[i].valid) { free_slot = i; break; }
            }
            if (free_slot >= 0) {
                mc.queue[free_slot] = mc.req_skid.front();
                mc.queue[free_slot].avail_tick = tick + 3; // total +9 ticks from MEM to DRAM cmd!
                mc.req_skid.pop_front();
            }
        }

        // 2f. PAR-BS batch formation: if no marked read exists, mark all ready reads
        bool any_marked = false;
        int ready_reads = 0;
        int ready_writes = 0;
        for (const auto& e : mc.queue) {
            if (!e.valid || e.avail_tick > tick) continue;
            if (e.is_write) {
                ++ready_writes;
            } else {
                ++ready_reads;
                if (e.marked) any_marked = true;
            }
        }
        if (!any_marked && ready_reads > 0) {
            mc.batch_load.fill(0);
            for (auto& e : mc.queue) {
                if (e.valid && !e.is_write && e.avail_tick <= tick) {
                    e.marked = true;
                    if (e.src_core < 3) ++mc.batch_load[e.src_core];
                }
            }
        }

        // Write drain hysteresis at MC (urgent if L2 WB urgent or >=4 writes or no reads)
        if (ready_writes >= 4 || l2.wb_urgent) mc.write_drain = true;
        else if (ready_writes <= 1 && !l2.wb_urgent) mc.write_drain = false;
        bool prefer_writes = (ready_reads == 0 && ready_writes > 0) || (mc.write_drain && ready_writes > 0);

        // 2g. Issue at most ONE command on the single DRAM command port!
        // Priority: Urgent refresh (debt >= 4) > Demand commands > Opportunistic refresh (debt >= 1)
        bool cmd_issued = false;

        auto try_refresh = [&](uint8_t min_debt) -> bool {
            for (int i = 0; i < 4; ++i) {
                uint8_t b = (mc.bank_cursor + i) & 3u;
                if (mc.ref_debt[b] >= min_debt && mc.banks[b].cmd_timer == 0) {
                    if (min_debt < 4) {
                        bool block_ref = false;
                        for (const auto& qe : mc.queue) {
                            if (qe.valid && qe.avail_tick <= tick && (qe.line & 3u) == b) {
                                block_ref = true;
                                break;
                            }
                        }
                        if (block_ref) continue;
                    }
                    if (mc.banks[b].row_open) {
                        // PRECHARGE to close open row for refresh (tRP = 5)
                        mc.banks[b].row_open = false;
                        mc.banks[b].cmd_timer = 5;
                        mc.ref_in_progress[b] = true;
                    } else {
                        // REFRESH (tRFC = 14)
                        mc.banks[b].cmd_timer = 14;
                        --mc.ref_debt[b];
                        mc.ref_in_progress[b] = false;
                    }
                    mc.bank_cursor = (b + 1) & 3u;
                    return true;
                }
            }
            return false;
        };

        // Urgent refresh first (debt >= 4), OR finishing REF on a bank precharged for refresh!
        cmd_issued = try_refresh(4);
        if (!cmd_issued) {
            for (int i = 0; i < 4; ++i) {
                uint8_t b = (mc.bank_cursor + i) & 3u;
                if (mc.ref_in_progress[b] && mc.ref_debt[b] > 0 && !mc.banks[b].row_open && mc.banks[b].cmd_timer == 0) {
                    mc.banks[b].cmd_timer = 14;
                    --mc.ref_debt[b];
                    mc.ref_in_progress[b] = false;
                    mc.bank_cursor = (b + 1) & 3u;
                    cmd_issued = true;
                    break;
                }
            }
        }

        // Helper: check tFAW (4 activates in window; e.g. 20 ticks)
        auto faw_ok = [&]() -> bool {
            if (mc.act_count < 4) return true;
            return (tick - mc.act_hist[0]) >= 20;
        };
        auto record_act = [&]() {
            if (mc.act_count < 4) {
                mc.act_hist[mc.act_count++] = tick;
            } else {
                mc.act_hist[0] = mc.act_hist[1];
                mc.act_hist[1] = mc.act_hist[2];
                mc.act_hist[2] = mc.act_hist[3];
                mc.act_hist[3] = tick;
            }
        };

        if (!cmd_issued) {
            // Schedule CAS (row hit) or ACT/PRE among eligible requests
            // Priority: (prefer_writes match) -> marked -> row hit -> shorter batch_load -> bank cursor
            int best_idx = -1;
            int best_score = -1;
            uint8_t best_cmd = 0; // 1=CAS, 2=ACT, 3=PRE

            for (int i = 0; i < 6; ++i) {
                const auto& e = mc.queue[i];
                if (!e.valid || e.avail_tick > tick) continue;
                uint8_t b = e.line & 3u;
                uint8_t row = (e.line >> 6) & 0x3Fu;
                if (mc.banks[b].cmd_timer > 0) continue;
                if (mc.ref_debt[b] >= 4) continue; // bank awaiting urgent refresh

                uint8_t cmd = 0;
                if (mc.banks[b].row_open && mc.banks[b].open_row == row) {
                    // Row hit -> CAS (needs bus free + turnaround ok)
                    uint8_t want_dir = e.is_write ? 2 : 1;
                    if (mc.bus_busy > 0) continue;
                    if (mc.bus_dir != 0 && mc.bus_dir != want_dir && mc.turnaround > 0) continue;
                    cmd = 1;
                } else if (!mc.banks[b].row_open) {
                    if (!faw_ok()) continue;
                    cmd = 2; // ACT
                } else {
                    cmd = 3; // PRE
                }

                // Compute priority score
                int dir_pri = ((e.is_write == prefer_writes) ? 1 : 0);
                int mark_pri = (!e.is_write && e.marked) ? 1 : 0;
                int hit_pri = (cmd == 1) ? 1 : 0;
                int bload_pri = (e.src_core < 3) ? (15 - std::min<int>(15, mc.batch_load[e.src_core])) : 0;
                int bank_dist = (b + 4 - mc.bank_cursor) & 3u;
                int bank_pri = 3 - bank_dist;
                int score = (dir_pri << 16) | (mark_pri << 12) | (hit_pri << 10) | (bload_pri << 4) | bank_pri;
                if (score > best_score) {
                    best_score = score;
                    best_idx = i;
                    best_cmd = cmd;
                }
            }

            if (best_idx >= 0) {
                auto& e = mc.queue[best_idx];
                uint8_t b = e.line & 3u;
                uint8_t row = (e.line >> 6) & 0x3Fu;
                if (best_cmd == 1) {
                    // CAS READ or WRITE
                    mc.banks[b].cmd_timer = 4; // tCCD / tBURST / tRTP = 4
                    mc.bus_busy = 4;
                    if (!e.is_write) {
                        mc.bus_dir = 1;
                        mc.turnaround = 4; // tRTW = 4 after read burst
                        McResp resp{};
                        resp.is_write = false;
                        resp.dst_rec = e.dst_rec;
                        resp.line = e.line;
                        std::memcpy(resp.data.data(), &dram[static_cast<size_t>(e.line) * 16], 16);
                        resp.avail_tick = tick + 4; // CAS latency + burst -> enters resp_fifo at tick+4 (balances +9 MC arrival!)
                        mc.dram_pipe.push_back(resp);
                        if (e.marked && e.src_core < 3 && mc.batch_load[e.src_core] > 0) {
                            --mc.batch_load[e.src_core];
                        }
                    } else {
                        mc.bus_dir = 2;
                        mc.turnaround = 4; // tWTR = 4 after write burst
                        std::memcpy(&dram[static_cast<size_t>(e.line) * 16], e.data.data(), 16);
                        McResp resp{};
                        resp.is_write = true;
                        resp.dst_rec = e.dst_rec;
                        resp.line = e.line;
                        resp.avail_tick = tick + 8; // write completion + ack latency -> WB still valid at delay=3, gone by delay=8!
                        mc.dram_pipe.push_back(resp);
                    }
                    e.valid = false;
                } else if (best_cmd == 2) {
                    // ACT
                    mc.banks[b].row_open = true;
                    mc.banks[b].open_row = row;
                    mc.banks[b].cmd_timer = 5; // tRCD = 5
                    record_act();
                } else if (best_cmd == 3) {
                    // PRE
                    mc.banks[b].row_open = false;
                    mc.banks[b].cmd_timer = 5; // tRP = 5
                }
                mc.bank_cursor = (b + 1) & 3u;
                cmd_issued = true;
            }
        }

        // Opportunistic refresh if no demand command was issued
        if (!cmd_issued) {
            try_refresh(1);
        }
    }

    // -------------------------------------------------------------------------
    // Step 3: Shared Inclusive L2 Cache & Directory Tick
    // -------------------------------------------------------------------------
    void step_directory_l2() {
        // 3a. Tick progress lease timers
        for (int c = 0; c < 3; ++c) {
            if (l2.res[c].lease > 0) --l2.res[c].lease;
        }

        // 3b. ECC scrub patrol timer (free-running 7-bit, period 64 ticks: 63, 127, 191, ...)
        if (l2.arb_busy > 0) --l2.arb_busy;
        if (l2.scrub_busy > 0) --l2.scrub_busy;
        if (((tick + 1u) % 64u) == 0u) {
            if (l2.scrub_pending < 7) ++l2.scrub_pending;
        }
        auto run_scrub = [&]() {
            l2.scrub_busy = 3; // occupies ticks t, t+1, t+2 (free at t+3)
            --l2.scrub_pending;
            // Perform scrub action on (scrub_set, scrub_way)
            auto& line = l2.sets[l2.scrub_set][l2.scrub_way];
            if (line.valid && !line.pinned) {
                if (line.ref) {
                    line.ref = false;
                } else if (line.rrpv < 3) {
                    ++line.rrpv; // cold-line aging
                }
                // Proactive cleaning of unshared dirty data into WB buffer
                if (line.dirty && line.dstate == DIR_UNSHARED && line.sharers == 0) {
                    uint16_t line_addr = static_cast<uint16_t>((static_cast<uint16_t>(line.tag) << 6) | l2.scrub_set);
                    if (l2.find_wb(line_addr) < 0) {
                        int ws = l2.alloc_wb_slot();
                        if (ws >= 0) {
                            l2.wb[ws].valid = true;
                            l2.wb[ws].data_ready = true;
                            l2.wb[ws].sent_to_mc = false;
                            l2.wb[ws].line = line_addr;
                            l2.wb[ws].data = line.data;
                            line.dirty = false;
                        }
                    }
                }
            }
            ++l2.scrub_way;
            if (l2.scrub_way == 4) {
                l2.scrub_way = 0;
                l2.scrub_set = (l2.scrub_set + 1) & 63u;
            }
        };

        // 3c. Process MC response skid buffer (1 per tick)
        if (!mc.resp_skid.empty() && mc.resp_skid.front().avail_tick <= tick) {
            auto r = mc.resp_skid.front();
            mc.resp_skid.pop_front();
            if (r.is_write) {
                // WB acknowledgement
                if (r.dst_rec < 4 && l2.wb[r.dst_rec].valid && l2.wb[r.dst_rec].line == r.line) {
                    l2.wb[r.dst_rec] = WbEntry{};
                }
            } else {
                // DRAM read response for MSHR
                auto& m = l2.mshrs[r.dst_rec];
                if (m.phase == MSHR_WAIT_MEM) {
                    m.fill_data = r.data;
                    m.mem_data_ready = true;
                }
            }
        }

        // 3d. Process Directory Rx FIFO VC2 (Snoop responses from cores)
        if (!fabric.rx[3][2].empty() && fabric.rx[3][2].front().avail_tick <= tick) {
            auto msg = fabric.rx[3][2].front().msg;
            fabric.rx[3][2].pop_front();
            if (msg.mshr_id < 4) {
                auto& m = l2.mshrs[msg.mshr_id];
                if (m.phase == MSHR_WAIT_SNOOP || m.phase == MSHR_WAIT_MEM) {
                    if (msg.type == MSG_SNOOP_DATA) {
                        m.got_dirty_snoop = true;
                        m.snoop_data = msg.data;
                        if (l2.arb_busy < 2) l2.arb_busy = 2;
                    }
                    if (m.acks_needed > 0) --m.acks_needed;
                    if (m.phase == MSHR_WAIT_SNOOP && m.acks_needed == 0 && m.snoop_to_send == 0) {
                        m.phase = MSHR_HIT_FINALIZE;
                        m.timer = m.got_dirty_snoop ? 3 : 4;
                    } else if (m.phase == MSHR_WAIT_MEM && m.acks_needed == 0 && m.snoop_to_send == 0) {
                        m.victim_inv_done = true;
                        if (m.wb_slot >= 0) {
                            if (m.got_dirty_snoop) {
                                l2.wb[m.wb_slot].data = m.snoop_data;
                                l2.wb[m.wb_slot].data_ready = true;
                            } else if (m.victim_dirty) {
                                l2.wb[m.wb_slot].data_ready = true;
                            } else {
                                // Victim was E (clean) in owner L1, no dirty data -> cancel WB reservation!
                                l2.wb[m.wb_slot] = WbEntry{};
                                m.wb_slot = -1;
                            }
                        }
                    }
                }
            }
        }

        // 3e. Advance active MSHRs (snoop sends, mem req sends, hits, fills, responses)
        // Check if another MSHR is using the L2 data/dir T+2 pipeline slot (stalls MSHR_HIT_FINALIZE 1 tick)
        bool l2_fin_stall = false;
        for (int i = 0; i < 4; ++i) {
            const auto& m = l2.mshrs[i];
            if ((m.phase == MSHR_HIT_PIPE && m.timer == 3 && m.resp_type != MSG_SCW_FAIL) ||
                (m.phase == MSHR_WAIT_SNOOP && m.snoop_delay == 1)) {
                l2_fin_stall = true;
                break;
            }
        }

        bool fill_entered_this_tick = false;
        // Pass 1: advance timers and state transitions (no fabric offers yet)
        for (int i = 0; i < 4; ++i) {
            auto& m = l2.mshrs[i];
            if (m.phase == MSHR_FREE) continue;

            if (m.phase == MSHR_HIT_PIPE) {
                if (m.timer > 0) --m.timer;
                if (m.timer == 0) {
                    if (m.req.type == MSG_LRW_GETS) {
                        dir_register_res(m.req.src, m.line);
                    }
                    m.phase = MSHR_SEND_RESP;
                }
            } else if (m.phase == MSHR_HIT_FINALIZE) {
                if (!(l2_fin_stall && (m.got_dirty_snoop ? m.timer <= 2 : m.timer <= 3))) {
                    if (m.timer > 0) --m.timer;
                    if (m.timer == 0) {
                        // Apply snoop results to L2 line
                        auto& ln = l2.sets[m.set][m.way];
                        if (m.got_dirty_snoop) {
                            ln.data = m.snoop_data;
                            ln.dirty = true;
                        }
                        uint8_t rc = m.req.src;
                        if (m.req.type == MSG_GETS || m.req.type == MSG_LRW_GETS || m.req.type == MSG_PREFETCH) {
                            ln.dstate = DIR_S;
                            ln.sharers |= static_cast<uint8_t>(1u << rc);
                            m.fill_data = ln.data;
                            m.resp_type = MSG_DATA_S;
                            if (m.req.type == MSG_LRW_GETS) {
                                dir_register_res(rc, m.line);
                            }
                        } else if (m.req.type == MSG_GETM || m.req.type == MSG_UPGRADE || m.req.type == MSG_SCW_UPGRADE) {
                            ln.dstate = DIR_M;
                            ln.sharers = static_cast<uint8_t>(1u << rc);
                            ln.owner = rc;
                            m.fill_data = ln.data;
                            m.resp_type = MSG_DATA_M;
                            dir_break_res(m.line, rc);
                            if (m.req.type == MSG_SCW_UPGRADE) {
                                // SCW succeeded at directory: clear reservation & reset starvation
                                l2.res[rc].valid = false;
                                l2.res[rc].lease = 0;
                                l2.res[rc].starvation = 0;
                            }
                        }
                        m.phase = MSHR_SEND_RESP;
                    }
                }
            } else if (m.phase == MSHR_WAIT_MEM) {
                // Send read request to MC skid buffer if not sent and not WB-forwarded
                if (!m.mem_req_sent && !m.wb_fwd_hit && mc.req_skid.size() < 2) {
                    McReq mr{};
                    mr.valid = true;
                    mr.is_write = false;
                    mr.src_core = m.req.src;
                    mr.dst_rec = static_cast<uint8_t>(i);
                    mr.line = m.line;
                    mr.avail_tick = tick + 1;
                    mc.req_skid.push_back(mr);
                    m.mem_req_sent = true;
                }
                if (m.mem_data_ready && m.victim_inv_done && l2.scrub_busy == 0 && !fill_entered_this_tick) {
                    m.phase = MSHR_MEM_FILL;
                    m.from_mem = true;
                    m.timer = m.wb_fwd_hit ? 3 : 2; // WB forward finalize = 3 (with snoop_delay=2 -> exact 17 extra in P162!); DRAM fill = 2!
                    if (l2.arb_busy < 1) l2.arb_busy = 1;
                    fill_entered_this_tick = true;
                }
            } else if (m.phase == MSHR_MEM_FILL) {
                if (m.timer > 0) --m.timer;
                if (m.timer == 0) {
                    // Install line into L2 pinned way
                    auto& ln = l2.sets[m.set][m.way];
                    ln.valid = true;
                    ln.pinned = false;
                    ln.dirty = m.wb_fwd_hit; // if forwarded from dirty WB, still dirty in L2!
                    ln.ref = true;
                    ln.tag = static_cast<uint8_t>((m.line >> 6) & 0x3Fu);
                    ln.rrpv = l2.insert_rrpv(m.set);
                    ln.data = m.fill_data;
                    uint8_t rc = m.req.src;
                    if (m.req.type == MSG_PREFETCH) {
                        ln.dstate = DIR_S;
                        ln.sharers = static_cast<uint8_t>(1u << rc);
                        m.resp_type = MSG_DATA_S;
                    } else if (m.req.type == MSG_GETM) {
                        ln.dstate = DIR_M;
                        ln.sharers = static_cast<uint8_t>(1u << rc);
                        ln.owner = rc;
                        m.resp_type = MSG_DATA_M;
                        dir_break_res(m.line, rc);
                    } else {
                        // GETS or LRW_GETS on cold miss -> Exclusive!
                        ln.dstate = DIR_E;
                        ln.sharers = static_cast<uint8_t>(1u << rc);
                        ln.owner = rc;
                        m.resp_type = MSG_DATA_E;
                        if (m.req.type == MSG_LRW_GETS) {
                            dir_register_res(rc, m.line);
                        }
                    }
                    m.phase = MSHR_SEND_RESP;
                }
            }
        }

        // Urgent ECC scrub (pending >= 2): runs after FILL_ENTER (if L2 port is free), before DIR_ARB
        if (l2.scrub_busy == 0 && l2.scrub_pending >= 2 && !fill_entered_this_tick && l2.arb_busy == 0) {
            run_scrub();
        }

        // Pass 2: send VC2 responses (VC2 > VC1; hit/snoop responses before mem-fill responses, each in MSHR order 0..3)
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < 4; ++i) {
                auto& m = l2.mshrs[i];
                if (m.phase == MSHR_SEND_RESP && (m.from_mem ? 1 : 0) == pass) {
                    uint8_t rc = m.req.src;
                    if (fabric.can_offer(3, rc, 2)) {
                        FabricMsg resp{};
                        resp.type = m.resp_type;
                        resp.src = 3;
                        resp.dst = rc;
                        resp.vc = 2;
                        resp.line = m.line;
                        resp.is_prefetch = (m.req.type == MSG_PREFETCH);
                        resp.is_scw = (m.req.type == MSG_SCW_UPGRADE);
                        resp.is_lrw = (m.req.type == MSG_LRW_GETS);
                        resp.data = m.fill_data;
                        fabric.offer(resp, tick);
                        if (m.way >= 0) l2.sets[m.set][m.way].pinned = false;
                        m = DirMshr{};
                    }
                }
            }
        }

        // Pass 3: decrement snoop_delay and send VC1 forwards/invalidations
        for (int i = 0; i < 4; ++i) {
            auto& m = l2.mshrs[i];
            if (m.phase == MSHR_FREE) continue;
            if (m.snoop_delay > 0) {
                --m.snoop_delay;
            } else if (m.snoop_to_send != 0) {
                for (uint8_t c = 0; c < 3; ++c) {
                    if (m.snoop_to_send & (1u << c)) {
                        if (fabric.can_offer(3, c, 1)) {
                            FabricMsg fwd{};
                            fwd.type = m.snoop_msg_type;
                            fwd.src = 3;
                            fwd.dst = c;
                            fwd.vc = 1;
                            fwd.line = m.snoop_line;
                            fwd.mshr_id = static_cast<uint8_t>(i);
                            fabric.offer(fwd, tick);
                            m.snoop_to_send &= ~(1u << c);
                            break;
                        }
                    }
                }
            }
        }

        // 3f. WB Buffer drain hysteresis & issue ready writebacks to MC skid buffer
        int wbc = l2.wb_count();
        if (wbc >= 3) l2.wb_urgent = true;
        else if (wbc <= 1) l2.wb_urgent = false;

        if (mc.req_skid.size() < 2) {
            for (int i = 0; i < 4; ++i) {
                if (l2.wb[i].valid && l2.wb[i].data_ready && !l2.wb[i].sent_to_mc) {
                    McReq mr{};
                    mr.valid = true;
                    mr.is_write = true;
                    mr.src_core = 3;
                    mr.dst_rec = static_cast<uint8_t>(i);
                    mr.line = l2.wb[i].line;
                    mr.data = l2.wb[i].data;
                    mr.avail_tick = tick + 1;
                    mc.req_skid.push_back(mr);
                    l2.wb[i].sent_to_mc = true;
                    break;
                }
            }
        }

        // 3g. Dequeue 1 request from Dir Rx FIFO VC0 into 8-entry Pending Queue
        if (!fabric.rx[3][0].empty() && fabric.rx[3][0].front().avail_tick <= tick) {
            auto msg = fabric.rx[3][0].front().msg;
            int slot = -1;
            for (int i = 0; i < 8; ++i) {
                if (!l2.pending[i].valid) { slot = i; break; }
            }
            if (slot >= 0) {
                fabric.rx[3][0].pop_front();
                l2.pending[slot].valid = true;
                l2.pending[slot].msg = msg;
                l2.pending[slot].age = 0;
                l2.pending[slot].enter_tick = tick + 1;
            }
        }

        // 3h. Age pending entries & arbitrate 1 request from Pending Queue into an MSHR
        // Blocked when ECC scrub or L2 tag/dir port is busy!
        int active_mshrs = 0;
        for (const auto& m : l2.mshrs) if (m.phase != MSHR_FREE) ++active_mshrs;

        bool arb_did_work = false;
        if (l2.scrub_busy == 0 && l2.arb_busy == 0) {
            // Find free MSHR
            int free_mshr = -1;
            for (int i = 0; i < 4; ++i) {
                if (l2.mshrs[i].phase == MSHR_FREE) { free_mshr = i; break; }
            }

            // First handle PutM (L1 dirty writeback) cleanly without needing full MSHR or using MSHR?
            // Let's check: PutM updates L2 line if still owner (overtaken write-backs cannot overwrite newer data!) and sends WB_ACK!
            int best_p = -1;
            int best_tier = 99;
            int best_def = -1;
            int best_dist = 99;

            for (int i = 0; i < 8; ++i) {
                const auto& p = l2.pending[i];
                if (!p.valid || p.enter_tick > tick) continue;

                // Check line conflict with active MSHRs (both request line and victim line!)
                bool conflict = false;
                for (const auto& m : l2.mshrs) {
                    if (m.phase == MSHR_FREE) continue;
                    if (m.line == p.msg.line || (m.has_victim && m.victim_line == p.msg.line)) {
                        conflict = true;
                        break;
                    }
                }
                if (conflict) continue;

                // PutM / LRW_REG do not allocate an MSHR
                if (p.msg.type == MSG_LRW_REG) {
                    // Needs directory port only (no fabric response or MSHR)
                } else if (p.msg.type == MSG_PUTM) {
                    if (!fabric.can_offer(3, p.msg.src, 2)) continue;
                } else {
                    if (free_mshr < 0) continue;
                    // Check lease blocking
                    if (dir_blocked_by_lease(p.msg.line, p.msg.src, p.msg.type)) continue;
                    // Prefetch admission gating: require >=2 free MSHRs and WB occ < 3
                    if (p.msg.type == MSG_PREFETCH) {
                        if (active_mshrs >= 3 || l2.wb_count() >= 3) continue;
                    }
                    // Check if miss needs victim way & WB slot
                    int w = l2.find_way(p.msg.line);
                    if (w < 0) {
                        uint8_t s = p.msg.line & 0x3Fu;
                        // Check if any unpinned way exists
                        bool has_unpinned = false;
                        for (int k = 0; k < 4; ++k) if (!l2.sets[s][k].pinned) { has_unpinned = true; break; }
                        if (!has_unpinned) continue;
                        // If victim might need WB slot, require free WB slot (unless line is in WB buffer)
                        if (l2.find_wb(p.msg.line) < 0 && l2.alloc_wb_slot() < 0) continue;
                    }
                }

                // 4-tier priority + dynamic promotion (age >= 16 -> tier 0)
                int tier = 2;
                if (p.msg.type == MSG_PUTM || p.msg.type == MSG_LRW_REG || p.age >= 16) tier = 0;
                else if (p.msg.type == MSG_SCW_UPGRADE) tier = 1;
                else if (p.msg.type == MSG_PREFETCH) tier = 3;
                else tier = 2;

                int def = (p.msg.src < 3) ? l2.deficit[p.msg.src] : 0;
                int dist = (p.msg.src + 3 - l2.arb_cursor) % 3;
                if (best_p < 0 || tier < best_tier ||
                    (tier == best_tier && def > best_def) ||
                    (tier == best_tier && def == best_def && dist < best_dist)) {
                    best_p = i;
                    best_tier = tier;
                    best_def = def;
                    best_dist = dist;
                }
            }

            if (best_p >= 0) {
                arb_did_work = true;
                auto p = l2.pending[best_p];
                l2.pending[best_p].valid = false;
                uint8_t rc = p.msg.src;

                if (rc < 3) {
                    l2.arb_cursor = (rc + 1) % 3;
                    if (l2.deficit[rc] > 0) l2.deficit[rc] = 0;
                }

                if (p.msg.type == MSG_LRW_REG) {
                    dir_register_res(rc, p.msg.line);
                    l2.arb_busy = 1;
                } else if (p.msg.type == MSG_PUTM) {
                    // Overtaken write-backs cannot overwrite newer data
                    int w = l2.find_way(p.msg.line);
                    if (w >= 0) {
                        auto& ln = l2.sets[p.msg.line & 0x3Fu][w];
                        if ((ln.dstate == DIR_E || ln.dstate == DIR_M) && ln.owner == rc) {
                            ln.data = p.msg.data;
                            ln.dirty = true;
                            ln.dstate = DIR_UNSHARED;
                            ln.sharers = 0;
                        }
                    }
                    dir_break_res(p.msg.line, -1); // local eviction broke rc's res too
                    FabricMsg ack{};
                    ack.type = MSG_WB_ACK;
                    ack.src = 3;
                    ack.dst = rc;
                    ack.vc = 2;
                    ack.line = p.msg.line;
                    fabric.offer(ack, tick);
                } else {
                    // Allocate MSHR
                    auto& m = l2.mshrs[free_mshr];
                    m = DirMshr{};
                    m.req = p.msg;
                    m.line = p.msg.line;
                    m.set = p.msg.line & 0x3Fu;

                    // Special case: SCW_UPGRADE checks authoritative reservation FIRST!
                    if (p.msg.type == MSG_SCW_UPGRADE && (!l2.res[rc].valid || l2.res[rc].line != m.line)) {
                        m.phase = MSHR_HIT_PIPE;
                        m.timer = 2;
                        m.resp_type = MSG_SCW_FAIL;
                        m.way = -1;
                        l2.arb_busy = 1;
                    } else {
                        int w = l2.find_way(m.line);
                    if (w >= 0) {
                        // L2 HIT!
                        auto& ln = l2.sets[m.set][w];
                        ln.pinned = true;
                        ln.rrpv = 0; // L2 HP hit promotion!
                        ln.ref = true;
                        m.way = static_cast<int8_t>(w);
                        m.fill_data = ln.data;

                        if (p.msg.type == MSG_GETS || p.msg.type == MSG_LRW_GETS || p.msg.type == MSG_PREFETCH) {
                            if ((ln.dstate == DIR_E || ln.dstate == DIR_M) && ln.owner != rc) {
                                // Need downgrade snoop to owner
                                m.phase = MSHR_WAIT_SNOOP;
                                m.snoop_delay = 2;
                                m.snoop_to_send = static_cast<uint8_t>(1u << ln.owner);
                                m.snoop_msg_type = MSG_FWD_GETS;
                                m.snoop_line = m.line;
                                m.acks_needed = 1;
                                l2.arb_busy = 2;
                            } else {
                                // Clean hit (UNSHARED, S, or same owner)
                                if (ln.dstate == DIR_UNSHARED && p.msg.type != MSG_PREFETCH) {
                                    ln.dstate = DIR_E;
                                    ln.sharers = static_cast<uint8_t>(1u << rc);
                                    ln.owner = rc;
                                    m.resp_type = MSG_DATA_E;
                                } else {
                                    if (ln.dstate == DIR_UNSHARED) {
                                        ln.dstate = DIR_S;
                                        ln.sharers = static_cast<uint8_t>(1u << rc);
                                    } else if (ln.dstate == DIR_S) {
                                        ln.sharers |= static_cast<uint8_t>(1u << rc);
                                    }
                                    m.resp_type = (ln.dstate == DIR_E || ln.dstate == DIR_M) ? MSG_DATA_E : MSG_DATA_S;
                                }
                                m.phase = MSHR_HIT_PIPE;
                                m.timer = 4; // extra = 11!
                                l2.arb_busy = 3;
                            }
                        } else {
                            // GETM, UPGRADE, SCW_UPGRADE
                            uint8_t peers = ln.sharers & ~static_cast<uint8_t>(1u << rc);
                            if (peers != 0) {
                                m.phase = MSHR_WAIT_SNOOP;
                                m.snoop_delay = 2;
                                m.snoop_to_send = peers;
                                m.snoop_msg_type = (ln.dstate == DIR_E || ln.dstate == DIR_M) ? MSG_FWD_GETM : MSG_INV;
                                m.snoop_line = m.line;
                                m.acks_needed = static_cast<uint8_t>(__builtin_popcount(peers));
                                l2.arb_busy = 2;
                            } else {
                                // No peer sharers -> immediate exclusive grant!
                                ln.dstate = DIR_M;
                                ln.sharers = static_cast<uint8_t>(1u << rc);
                                ln.owner = rc;
                                m.resp_type = MSG_DATA_M;
                                dir_break_res(m.line, rc);
                                if (p.msg.type == MSG_SCW_UPGRADE) {
                                    l2.res[rc].valid = false;
                                    l2.res[rc].lease = 0;
                                    l2.res[rc].starvation = 0;
                                }
                                m.phase = MSHR_HIT_PIPE;
                                m.timer = 4;
                                l2.arb_busy = 3;
                            }
                        }
                    } else {
                        // L2 MISS!
                        l2.arb_busy = 1;
                        l2.update_psel_on_miss(m.set);
                        int vw = l2.pick_victim_way(m.set);
                        auto& vln = l2.sets[m.set][vw];
                        vln.pinned = true;
                        m.way = static_cast<int8_t>(vw);

                        // Handle victim eviction if valid
                        if (vln.valid) {
                            m.has_victim = true;
                            m.victim_line = static_cast<uint16_t>((static_cast<uint16_t>(vln.tag) << 6) | m.set);
                            m.victim_dirty = vln.dirty;
                            dir_break_res(m.victim_line, -1); // inclusive eviction breaks all reservations on victim

                            bool may_be_dirty = vln.dirty || vln.dstate == DIR_E || vln.dstate == DIR_M;
                            if (may_be_dirty) {
                                int ws = l2.alloc_wb_slot();
                                if (ws >= 0) {
                                    m.wb_slot = static_cast<int8_t>(ws);
                                    l2.wb[ws].valid = true;
                                    l2.wb[ws].line = m.victim_line;
                                    l2.wb[ws].data = vln.data;
                                    l2.wb[ws].sent_to_mc = false;
                                    l2.wb[ws].data_ready = (vln.sharers == 0 && vln.dirty);
                                }
                            }
                            if (vln.sharers != 0) {
                                m.victim_inv_done = false;
                                m.snoop_delay = 2;
                                m.snoop_to_send = vln.sharers;
                                m.snoop_msg_type = MSG_INV;
                                m.snoop_line = m.victim_line;
                                m.acks_needed = static_cast<uint8_t>(__builtin_popcount(vln.sharers));
                            } else {
                                m.victim_inv_done = true;
                            }
                        } else {
                            m.victim_inv_done = true;
                        }

                        // Check snoopable write-back buffer forwarding!
                        int wbh = l2.find_wb(m.line);
                        if (wbh >= 0 && l2.wb[wbh].data_ready) {
                            m.wb_fwd_hit = true;
                            m.fill_data = l2.wb[wbh].data;
                            m.mem_data_ready = true;
                            // Wait for victim inv if any, else fast forward!
                            m.phase = MSHR_WAIT_MEM;
                        } else {
                            m.phase = MSHR_WAIT_MEM;
                            m.mem_req_sent = false;
                            m.mem_data_ready = false;
                        }
                    }
                    }
                }
            }
        }

        // Opportunistic ECC scrub: runs when directory & L2 port are completely idle
        int post_active_mshrs = 0;
        for (const auto& m : l2.mshrs) if (m.phase != MSHR_FREE) ++post_active_mshrs;
        if (l2.scrub_busy == 0 && l2.scrub_pending > 0 && !arb_did_work && post_active_mshrs == 0 && !fill_entered_this_tick && l2.arb_busy == 0) {
            run_scrub();
        }

        // Increment age & per-core deficit for waiting pending entries
        std::array<bool, 3> core_waiting{};
        for (auto& p : l2.pending) {
            if (p.valid && p.enter_tick <= tick) {
                if (p.age < 31) ++p.age;
                if (p.msg.src < 3) core_waiting[p.msg.src] = true;
            }
        }
        for (int c = 0; c < 3; ++c) {
            if (core_waiting[c] && l2.deficit[c] < 63) ++l2.deficit[c];
        }
    }

    // -------------------------------------------------------------------------
    // Step 4: Interconnect Fabric Arbitration Tick
    // -------------------------------------------------------------------------
    void step_fabric_dir() {
        // Directory destination (dst=3): accept at most 1 message per tick into rx[3][vc] (depth 2).
        uint8_t dst = 3;
        for (int i = 0; i < 12; ++i) {
            uint8_t slot = static_cast<uint8_t>((fabric.dst_cursor[dst] + i) % 12u);
            uint8_t src = static_cast<uint8_t>(slot / 3u);
            uint8_t vc = static_cast<uint8_t>(slot % 3u);
            if (fabric.rx[dst][vc].size() >= 2) continue;
            auto& sq = fabric.q[src][dst][vc];
            if (!sq.empty() && sq.front().avail_tick <= tick) {
                auto tm = sq.front();
                sq.pop_front();
                tm.avail_tick = tick;
                fabric.rx[dst][vc].push_back(tm);
                fabric.dst_cursor[dst] = static_cast<uint8_t>((slot + 1u) % 12u);
                break;
            }
        }
    }

    void step_fabric() {
        // For each core destination (0..2), accept at most 1 message per tick into its rx[dst][vc] (depth 2).
        // 12-slot (src*3 + vc) round-robin selection cursor per destination.
        for (uint8_t dst = 0; dst < 3; ++dst) {
            for (int i = 0; i < 12; ++i) {
                uint8_t slot = static_cast<uint8_t>((fabric.dst_cursor[dst] + i) % 12u);
                uint8_t src = static_cast<uint8_t>(slot / 3u);
                uint8_t vc = static_cast<uint8_t>(slot % 3u);
                if (fabric.rx[dst][vc].size() >= 2) continue;
                auto& sq = fabric.q[src][dst][vc];
                if (!sq.empty() && sq.front().avail_tick <= tick) {
                    auto tm = sq.front();
                    sq.pop_front();
                    tm.avail_tick = tick + 1;
                    fabric.rx[dst][vc].push_back(tm);
                    fabric.dst_cursor[dst] = static_cast<uint8_t>((slot + 1u) % 12u);
                    break;
                }
            }
        }
        fabric.src_offered.fill(false);
    }

    // -------------------------------------------------------------------------
    // Step 5: Private L1 Data Cache + Store Buffer + Victim Latch + Prefetcher Tick
    // -------------------------------------------------------------------------
    void step_l1(uint8_t cid) {
        auto& l1 = l1s[cid];
        auto& core = cores[cid];

        // 5a. Deliver previous tick's L1 response to core LSU response latch
        if (l1.next_lsu_resp.valid) {
            core.lsu_resp = l1.next_lsu_resp;
            l1.next_lsu_resp = LsuResp{};
        }

        // 5b. Decrement prefetch cooldown (backoff decremented at end of tick after LRW check!)
        if (l1.pf_cooldown > 0) {
            --l1.pf_cooldown;
            if (l1.pf_cooldown == 0) l1.pf_degree = 1;
        }
        bool backoff_armed_this_tick = false;
        bool sb_popped_this_tick = false;

        // 5c. Send pending snoop data, victim writeback, async LRW registration or MSHR requests on Fabric (1/tick/core!)
        bool snoop_data_port_busy = false;
        if (l1.snoop_resp_pending && fabric.can_offer(cid, 3, 2)) {
            fabric.offer(l1.snoop_resp_msg, tick);
            l1.snoop_resp_pending = false;
            snoop_data_port_busy = true;
        }
        if (l1.dmshr.valid && !l1.dmshr.req_sent && fabric.can_offer(cid, 3, 0)) {
            FabricMsg m{};
            m.src = cid;
            m.dst = 3;
            m.vc = 0;
            m.line = l1.dmshr.line;
            if (l1.dmshr.is_scw) m.type = MSG_SCW_UPGRADE;
            else if (l1.dmshr.is_upgrade) m.type = MSG_UPGRADE;
            else if (l1.dmshr.is_store) m.type = MSG_GETM;
            else if (l1.dmshr.is_lrw) m.type = MSG_LRW_GETS;
            else m.type = MSG_GETS;
            fabric.offer(m, tick);
            l1.dmshr.req_sent = true;
        }
        if (l1.victim.valid && !l1.victim.sent && fabric.can_offer(cid, 3, 0)) {
            FabricMsg m{};
            m.type = MSG_PUTM;
            m.src = cid;
            m.dst = 3;
            m.vc = 0;
            m.line = l1.victim.line;
            m.data = l1.victim.data;
            fabric.offer(m, tick);
            l1.victim.sent = true;
        }
        if (l1.lrw_reg_pending && fabric.can_offer(cid, 3, 0)) {
            FabricMsg m{};
            m.type = MSG_LRW_REG;
            m.src = cid;
            m.dst = 3;
            m.vc = 0;
            m.line = l1.lrw_reg_line;
            fabric.offer(m, tick);
            l1.lrw_reg_pending = false;
        }
        if (l1.pmshr.valid && !l1.pmshr.req_sent && l1.pmshr.ready_tick <= tick && fabric.can_offer(cid, 3, 0)) {
            FabricMsg m{};
            m.type = MSG_PREFETCH;
            m.src = cid;
            m.dst = 3;
            m.vc = 0;
            m.line = l1.pmshr.line;
            m.is_prefetch = true;
            fabric.offer(m, tick);
            l1.pmshr.req_sent = true;
            pf_record_issue(l1);
        }

        // Single-port L1 cache controller: Priority = Snoop > Fill > Urgent SB Drain > Demand > Background SB Drain > Prefetch2
        bool port_used = snoop_data_port_busy;

        // 5d. Snoop / Invalidation from Fabric Rx VC1
        if (!port_used && !l1.snoop_resp_pending && !fabric.rx[cid][1].empty() && fabric.rx[cid][1].front().avail_tick <= tick) {
            auto fwd = fabric.rx[cid][1].front().msg;
            bool is_dirty_snoop = false;
            if (l1.victim.valid && l1.victim.line == fwd.line) {
                is_dirty_snoop = true;
            } else {
                int tw = l1.find_way(fwd.line);
                if (tw >= 0 && l1.sets[fwd.line & 0xFu][tw].state == MESI_M) is_dirty_snoop = true;
            }
            if (is_dirty_snoop || fabric.can_offer(cid, 3, 2)) {
                fabric.rx[cid][1].pop_front();
                port_used = true;
                FabricMsg resp{};
                resp.src = cid;
                resp.dst = 3;
                resp.vc = 2;
                resp.line = fwd.line;
                resp.mshr_id = fwd.mshr_id;
                resp.type = MSG_SNOOP_CLEAN;

                // Check dirty victim latch first!
                if (l1.victim.valid && l1.victim.line == fwd.line) {
                    resp.type = MSG_SNOOP_DATA;
                    resp.data = l1.victim.data;
                    if (fwd.type == MSG_FWD_GETM || fwd.type == MSG_INV) {
                        if (l1.res_valid && l1.res_line == fwd.line) l1.res_valid = false;
                    }
                } else {
                    int w = l1.find_way(fwd.line);
                    if (w >= 0) {
                        auto& ln = l1.sets[fwd.line & 0xFu][w];
                        if (ln.state == MESI_M) {
                            resp.type = MSG_SNOOP_DATA;
                            resp.data = ln.data;
                        }
                        if (fwd.type == MSG_FWD_GETS) {
                            ln.state = MESI_S;
                        } else {
                            // FWD_GETM or INV -> invalidate
                            ln.state = MESI_I;
                            ln.valid = false;
                            if (l1.res_valid && l1.res_line == fwd.line) l1.res_valid = false;
                        }
                    } else {
                        if (fwd.type == MSG_FWD_GETM || fwd.type == MSG_INV) {
                            if (l1.res_valid && l1.res_line == fwd.line) l1.res_valid = false;
                        }
                    }
                }
                if (resp.type == MSG_SNOOP_DATA) {
                    l1.snoop_resp_pending = true;
                    l1.snoop_resp_msg = resp;
                } else {
                    fabric.offer(resp, tick);
                }
            }
        }

        // 5e. Fill / Response from Fabric Rx VC2
        if (!port_used && !fabric.rx[cid][2].empty() && fabric.rx[cid][2].front().avail_tick <= tick) {
            auto msg = fabric.rx[cid][2].front().msg;
            if (msg.type == MSG_WB_ACK) {
                fabric.rx[cid][2].pop_front();
                if (l1.victim.valid && l1.victim.line == msg.line) {
                    l1.victim = VictimLatch{};
                }
            } else if (msg.type == MSG_SCW_FAIL) {
                fabric.rx[cid][2].pop_front();
                port_used = true;
                l1.res_valid = false;
                if (l1.scw_fail_cnt < 15) ++l1.scw_fail_cnt;
                l1.backoff_timer = static_cast<uint8_t>(1u << std::min<uint8_t>(l1.scw_fail_cnt, 5));
                backoff_armed_this_tick = true;
                l1.dmshr = L1DemandMshr{};
                l1.active_req = LsuReq{};
                l1.next_lsu_resp = LsuResp{true, 1u};
            } else {
                // Fill data (DATA_S, DATA_E, DATA_M)
                uint8_t set = msg.line & 0xFu;
                int existing_w = l1.find_way(msg.line);
                bool can_install = true;
                int target_w = existing_w;
                bool is_demand_resp = (l1.dmshr.valid && l1.dmshr.line == msg.line && (!msg.is_prefetch || l1.dmshr.merged_from_pf));
                if (target_w < 0) {
                    if (is_demand_resp && l1.dmshr.victim_way >= 0) {
                        target_w = l1.dmshr.victim_way;
                    } else {
                        target_w = l1.pick_victim_way(set);
                    }
                    auto& vln = l1.sets[set][target_w];
                    if (vln.valid && vln.state == MESI_M && l1.victim.valid) {
                        can_install = false; // dirty victim latch full!
                    }
                }
                if (can_install) {
                    fabric.rx[cid][2].pop_front();
                    port_used = true;
                    auto& dst_ln = l1.sets[set][target_w];
                    if (existing_w < 0 && dst_ln.valid && dst_ln.state != MESI_I) {
                        uint16_t vline = static_cast<uint16_t>((static_cast<uint16_t>(dst_ln.tag) << 4) | set);
                        if (l1.res_valid && l1.res_line == vline) l1.res_valid = false;
                        if (dst_ln.state == MESI_M) {
                            l1.victim.valid = true;
                            l1.victim.sent = false;
                            l1.victim.line = vline;
                            l1.victim.data = dst_ln.data;
                        }
                    }

                    bool is_pf_fill = msg.is_prefetch && !(l1.dmshr.valid && l1.dmshr.merged_from_pf && l1.dmshr.line == msg.line);
                    dst_ln.valid = true;
                    dst_ln.tag = static_cast<uint8_t>((msg.line >> 4) & 0xFFu);
                    dst_ln.data = msg.data;
                    dst_ln.state = (msg.type == MSG_DATA_M) ? MESI_M : ((msg.type == MSG_DATA_E) ? MESI_E : MESI_S);
                    if (existing_w < 0) {
                        dst_ln.rrpv = is_pf_fill ? 3 : 2; // prefetch-aware SRRIP!
                        dst_ln.pf_unused = is_pf_fill;
                    } else {
                        dst_ln.rrpv = 0;
                    }

                    // Complete prefetch MSHR if matching
                    if (msg.is_prefetch && l1.pmshr.valid && l1.pmshr.line == msg.line) {
                        l1.pmshr = L1PfMshr{};
                        // Arm pending second-line prefetch to launch next tick (after pmshr clears)
                        if (l1.pending_pf2_valid && l1.pending_pf2_ready == 0) {
                            l1.pending_pf2_ready = tick + 1;
                        }
                    }

                    // Complete demand MSHR if matching (only on non-prefetch response, or demand-merged prefetch!)
                    if (l1.dmshr.valid && l1.dmshr.line == msg.line && (!msg.is_prefetch || l1.dmshr.merged_from_pf)) {
                        if (l1.dmshr.is_store) {
                            // Store buffer head drain miss completed!
                            write_line_bytes(dst_ln.data, l1.dmshr.addr, l1.dmshr.store_data, l1.dmshr.store_mask);
                            dst_ln.state = MESI_M;
                            if (existing_w >= 0) dst_ln.rrpv = 0;
                            if (!l1.sb.empty()) { l1.sb.pop_front(); sb_popped_this_tick = true; }
                            if (l1.sb.size() <= 1) l1.sb_urgent = false;
                            l1.sb_draining_miss = false;
                            l1.dmshr = L1DemandMshr{};
                        } else if (l1.dmshr.is_scw) {
                            // SCW upgrade succeeded!
                            write_line_bytes(dst_ln.data, l1.dmshr.addr, l1.dmshr.store_data, 0xFu);
                            dst_ln.state = MESI_M;
                            dst_ln.rrpv = 0;
                            l1.res_valid = false;
                            l1.scw_fail_cnt = 0;
                            l1.backoff_timer = 0;
                            l1.dmshr = L1DemandMshr{};
                            l1.active_req = LsuReq{};
                            l1.next_lsu_resp = LsuResp{true, 0u};
                        } else {
                            // LDW, LDH, or LRW completed!
                            uint32_t res_val = (l1.dmshr.op == LSU_LDH)
                                ? read_line_half(dst_ln.data, l1.dmshr.addr)
                                : read_line_word(dst_ln.data, l1.dmshr.addr);
                            if (l1.dmshr.is_lrw) {
                                l1.res_valid = true;
                                l1.res_line = msg.line;
                            }
                            l1.dmshr = L1DemandMshr{};
                            l1.active_req = LsuReq{};
                            l1.next_lsu_resp = LsuResp{true, res_val};
                        }
                    }
                }
            }
        }

        // Helper: try draining head of Store Buffer
        auto try_drain_sb = [&]() -> bool {
            if (l1.sb.empty() || l1.dmshr.valid) return false;
            const auto& head = l1.sb.front();
            if (head.enter_tick >= tick) return false; // drains starting next tick after posting!
            uint16_t line = head.addr >> 4;
            int w = l1.find_way(line);
            if (w >= 0) {
                auto& ln = l1.sets[line & 0xFu][w];
                if (ln.state == MESI_E || ln.state == MESI_M) {
                    write_line_bytes(ln.data, head.addr, head.data, head.mask);
                    ln.state = MESI_M;
                    ln.rrpv = 0;
                    if (ln.pf_unused) { ln.pf_unused = false; pf_record_use(l1); }
                    l1.sb.pop_front();
                    sb_popped_this_tick = true;
                    if (l1.sb.size() <= 1) l1.sb_urgent = false;
                    return true;
                } else {
                    // Shared hit -> upgrade S->M (offered on next tick in step 5c)
                    if (ln.pf_unused) { ln.pf_unused = false; pf_record_use(l1); }
                    l1.dmshr = L1DemandMshr{};
                    l1.dmshr.valid = true;
                    l1.dmshr.req_sent = false;
                    l1.dmshr.is_store = true;
                    l1.dmshr.is_upgrade = true;
                    l1.dmshr.addr = head.addr;
                    l1.dmshr.line = line;
                    l1.dmshr.victim_way = static_cast<int8_t>(w);
                    l1.dmshr.store_data = head.data;
                    l1.dmshr.store_mask = head.mask;
                    l1.sb_draining_miss = true;
                    return true;
                }
            } else if (l1.pmshr.valid && l1.pmshr.line == line) {
                // Wait for in-flight prefetch of the same line to fill before upgrading
                return false;
            } else {
                // Store miss -> GetM! Also trains stride prefetcher (non-atomic demand miss)!
                int vw = 0;
                if (!l1_alloc_victim(l1, line & 0xFu, vw)) return false;
                l1.dmshr = L1DemandMshr{};
                l1.dmshr.valid = true;
                l1.dmshr.req_sent = false;
                l1.dmshr.is_store = true;
                l1.dmshr.addr = head.addr;
                l1.dmshr.line = line;
                l1.dmshr.victim_way = static_cast<int8_t>(vw);
                l1.dmshr.store_data = head.data;
                l1.dmshr.store_mask = head.mask;
                l1.sb_draining_miss = true;
                pf_train_on_demand_miss(l1, line);
                return true;
            }
        };

        // 5f. Accept new demand op from LSU skid buffer if active_req is idle
        if (!l1.active_req.valid && !core.lsu_skid.empty()) {
            l1.active_req = core.lsu_skid.front();
            core.lsu_skid.pop_front();
        }

        // 5g. Urgent SB drain has priority over new L1 demand accesses (except posting STW? Wait: STW posts to SB!)
        bool urgent_drained = false;
        if (!port_used && l1.sb_urgent && !l1.sb.empty() && !l1.dmshr.valid) {
            // Drain urgent SB entry before demand loads
            bool allow_urgent = true;
            if (l1.active_req.valid && (l1.active_req.op == LSU_STW || l1.active_req.op == LSU_STH)) {
                // Allow SB drain first, freeing a slot!
                allow_urgent = true;
            }
            if (allow_urgent && try_drain_sb()) {
                port_used = true;
                urgent_drained = true;
            }
        }
        (void)urgent_drained;

        // 5h. Process active demand request from LSU
        // Note: STW/STH posting and full-coverage SB forwarding can proceed even while L1 has an active demand miss,
        //       except SB cannot both pop and accept into the newly-freed slot / complete FENCE on the same tick.
        if (l1.active_req.valid) {
            const auto& req = l1.active_req;
            if (req.op == LSU_STW || req.op == LSU_STH) {
                // Post to Store Buffer (does not need L1 cache port or free demand MSHR!)
                if (l1.sb.size() < 6 && !(sb_popped_this_tick && l1.sb.size() == 5)) {
                    SbEntry e{};
                    e.addr = req.addr & 0xFFFCu;
                    if (req.op == LSU_STW) {
                        e.data = req.data;
                        e.mask = 0xFu;
                    } else {
                        if (req.addr & 2u) {
                            e.data = (req.data & 0xFFFFu) << 16;
                            e.mask = 0xCu;
                        } else {
                            e.data = req.data & 0xFFFFu;
                            e.mask = 0x3u;
                        }
                    }
                    e.enter_tick = tick;
                    l1.sb.push_back(e);
                    if (l1.sb.size() >= 4) l1.sb_urgent = true;
                    l1.active_req = LsuReq{};
                    l1.next_lsu_resp = LsuResp{true, 0u};
                }
            } else if (req.op == LSU_FENCE) {
                // FENCE drains posted stores and active data miss (and prefetch miss); waits if fill/snoop used port this tick
                if (!port_used && !sb_popped_this_tick && l1.sb.empty() && !l1.dmshr.valid && !l1.pmshr.valid) {
                    l1.active_req = LsuReq{};
                    l1.next_lsu_resp = LsuResp{true, 0u};
                }
            } else if (req.op == LSU_LDW || req.op == LSU_LDH) {
                // First check Store Buffer (youngest to oldest overlapping bytes)
                uint16_t waddr = req.addr & 0xFFFCu;
                uint8_t load_mask = (req.op == LSU_LDW) ? 0xFu : ((req.addr & 2u) ? 0xCu : 0x3u);
                int sb_status = 0; // 0=no overlap, 1=full coverage, 2=partial overlap
                uint32_t fwd_word = 0;
                for (int idx = static_cast<int>(l1.sb.size()) - 1; idx >= 0; --idx) {
                    const auto& e = l1.sb[idx];
                    if (e.addr == waddr && (e.mask & load_mask) != 0) {
                        if ((e.mask & load_mask) == load_mask) {
                            sb_status = 1;
                            fwd_word = e.data;
                        } else {
                            sb_status = 2;
                        }
                        break;
                    }
                }
                if (sb_status == 1) {
                    // Full-coverage SB forward (proceeds even while L1 has active miss)!
                    uint32_t val = (req.op == LSU_LDW) ? fwd_word : ((req.addr & 2u) ? (fwd_word >> 16) : (fwd_word & 0xFFFFu));
                    l1.active_req = LsuReq{};
                    l1.next_lsu_resp = LsuResp{true, val};
                } else if (sb_status == 2) {
                    // Partial overlap: stall until overlapping SB entries drain
                } else if (!l1.dmshr.valid && !port_used && !l1.sb_urgent) {
                    // Access L1 cache!
                    uint16_t line = req.addr >> 4;
                    int w = l1.find_way(line);
                    if (w >= 0) {
                        port_used = true;
                        auto& ln = l1.sets[line & 0xFu][w];
                        ln.rrpv = 0; // L1 HP hit promotion
                        if (ln.pf_unused) {
                            ln.pf_unused = false;
                            pf_record_use(l1);
                        }
                        uint32_t val = (req.op == LSU_LDH) ? read_line_half(ln.data, req.addr) : read_line_word(ln.data, req.addr);
                        l1.active_req = LsuReq{};
                        l1.next_lsu_resp = LsuResp{true, val};
                    } else if (l1.pmshr.valid && l1.pmshr.line == line) {
                        // Demand merge into in-flight prefetch!
                        port_used = true;
                        l1.dmshr = L1DemandMshr{};
                        l1.dmshr.valid = true;
                        l1.dmshr.req_sent = true; // already in-flight via pmshr!
                        l1.dmshr.merged_from_pf = true;
                        l1.dmshr.op = req.op;
                        l1.dmshr.addr = req.addr;
                        l1.dmshr.line = line;
                        pf_record_use(l1);
                    } else {
                        // Demand miss! Select victim way at miss allocation; offered next tick in step 5c
                        int vw = 0;
                        if (l1_alloc_victim(l1, line & 0xFu, vw)) {
                            port_used = true;
                            l1.dmshr = L1DemandMshr{};
                            l1.dmshr.valid = true;
                            l1.dmshr.req_sent = false;
                            l1.dmshr.op = req.op;
                            l1.dmshr.addr = req.addr;
                            l1.dmshr.line = line;
                            l1.dmshr.victim_way = static_cast<int8_t>(vw);
                            pf_train_on_demand_miss(l1, line);
                        }
                    }
                }
            } else if (req.op == LSU_LRW) {
                // LRW orders prior buffered stores AND waits for backoff_timer == 0!
                if (!l1.dmshr.valid && l1.sb.empty() && l1.backoff_timer == 0 && !port_used) {
                    uint16_t line = req.addr >> 4;
                    int w = l1.find_way(line);
                    if (w >= 0) {
                        port_used = true;
                        auto& ln = l1.sets[line & 0xFu][w];
                        ln.rrpv = 0;
                        if (ln.pf_unused) { ln.pf_unused = false; pf_record_use(l1); }
                        uint32_t val = read_line_word(ln.data, req.addr);
                        l1.res_valid = true;
                        l1.res_line = line;
                        // Async directory registration on hit (offered next tick in step 5c)
                        l1.lrw_reg_pending = true;
                        l1.lrw_reg_line = line;
                        l1.active_req = LsuReq{};
                        l1.next_lsu_resp = LsuResp{true, val};
                    } else {
                        // LRW miss (does NOT train stride prefetcher!; offered next tick in step 5c)
                        int vw = 0;
                        if (l1_alloc_victim(l1, line & 0xFu, vw)) {
                            port_used = true;
                            l1.dmshr = L1DemandMshr{};
                            l1.dmshr.valid = true;
                            l1.dmshr.req_sent = false;
                            l1.dmshr.is_lrw = true;
                            l1.dmshr.op = LSU_LRW;
                            l1.dmshr.addr = req.addr;
                            l1.dmshr.line = line;
                            l1.dmshr.victim_way = static_cast<int8_t>(vw);
                        }
                    }
                }
            } else if (req.op == LSU_SCW) {
                // SCW orders prior buffered stores!
                if (!l1.dmshr.valid && l1.sb.empty() && !port_used) {
                    uint16_t line = req.addr >> 4;
                    int w = l1.find_way(line);
                    if (!l1.res_valid || l1.res_line != line || w < 0) {
                        // Local failure!
                        port_used = true;
                        l1.res_valid = false;
                        if (l1.scw_fail_cnt < 15) ++l1.scw_fail_cnt;
                        l1.backoff_timer = static_cast<uint8_t>(1u << std::min<uint8_t>(l1.scw_fail_cnt, 5));
                        backoff_armed_this_tick = true;
                        l1.active_req = LsuReq{};
                        l1.next_lsu_resp = LsuResp{true, 1u};
                    } else {
                        auto& ln = l1.sets[line & 0xFu][w];
                        if (ln.state == MESI_E || ln.state == MESI_M) {
                            // Local exclusive success!
                            port_used = true;
                            write_line_bytes(ln.data, req.addr & 0xFFFCu, req.data, 0xFu);
                            ln.state = MESI_M;
                            ln.rrpv = 0;
                            l1.res_valid = false;
                            l1.scw_fail_cnt = 0;
                            l1.backoff_timer = 0;
                            // Also clear dir reservation & starvation locally since we hold exclusive!
                            if (l2.res[cid].valid && l2.res[cid].line == line) {
                                l2.res[cid].valid = false;
                                l2.res[cid].lease = 0;
                                l2.res[cid].starvation = 0;
                            }
                            l1.active_req = LsuReq{};
                            l1.next_lsu_resp = LsuResp{true, 0u};
                        } else {
                            // Shared state -> send SCW upgrade to directory (offered next tick in step 5c)
                            port_used = true;
                            l1.dmshr = L1DemandMshr{};
                            l1.dmshr.valid = true;
                            l1.dmshr.req_sent = false;
                            l1.dmshr.is_scw = true;
                            l1.dmshr.is_upgrade = true;
                            l1.dmshr.op = LSU_SCW;
                            l1.dmshr.addr = req.addr & 0xFFFCu;
                            l1.dmshr.line = line;
                            l1.dmshr.store_data = req.data;
                            l1.dmshr.store_mask = 0xFu;
                        }
                    }
                }
            }
        }

        // 5i. Background SB drain if L1 cache port still free!
        if (!port_used && !l1.sb.empty() && !l1.dmshr.valid) {
            if (try_drain_sb()) {
                port_used = true;
            }
        }

        // Launch pending second-line prefetch on next tick after p1 completes
        if (!l1.pmshr.valid && l1.pending_pf2_valid && l1.pending_pf2_ready > 0 && tick >= l1.pending_pf2_ready) {
            uint16_t p2 = l1.pending_pf2_line;
            l1.pending_pf2_valid = false;
            l1.pending_pf2_ready = 0;
            pf_schedule_line(l1, p2, false);
        }

        // 5j. Decrement backoff timer at end of tick (if not freshly armed this tick)
        if (!backoff_armed_this_tick && l1.backoff_timer > 0) {
            --l1.backoff_timer;
        }
    }

    // -------------------------------------------------------------------------
    // Step 6: Core 5-Stage Pipeline Tick
    // -------------------------------------------------------------------------
    void step_core(uint8_t cid) {
        auto& c = cores[cid];
        if (c.stopped) return;

        // 6a. WB stage
        if (c.mem_wb.valid) {
            if (c.mem_wb.dec.rd != 0 && c.mem_wb.dec.rd != 15) {
                c.regs[c.mem_wb.dec.rd] = c.mem_wb.val;
            }
            ++c.retired;
            if ((c.retired % 128u) == 0u) {
                uint32_t now = tick + 1; // 1-indexed completion tick
                DeviceVp::CkptRecord rec{};
                rec.core = cid;
                rec.idx = (c.retired / 128u) - 1u;
                rec.dt = now - c.last_ckpt_tick;
                rec.digest = compute_core_digest(c, c.mem_wb.next_pc);
                c.ckpts.push_back(rec);
                c.last_ckpt_tick = now;
            }
            if (c.retired >= target_ops) {
                c.stopped = true;
                c.total_ticks = tick + 1;
                c.if_id = PipeSlot{};
                c.id_ex = PipeSlot{};
                c.ex_mem = PipeSlot{};
                c.mem_wb = PipeSlot{};
                return;
            }
        }

        // 6b. MEM / EX2 stage
        bool mem_stall = false;
        PipeSlot next_mem_wb{};
        if (c.ex_mem.valid) {
            auto m = c.ex_mem;
            if (m.dec.is_mem) {
                if (!m.lsu_sent) {
                    if (c.lsu_skid.size() < 2) {
                        LsuReq r{};
                        r.valid = true;
                        r.addr = m.eff_addr;
                        r.data = m.store_val;
                        switch (m.dec.op) {
                            case OP_LDW: r.op = LSU_LDW; break;
                            case OP_LDH: r.op = LSU_LDH; break;
                            case OP_LRW: r.op = LSU_LRW; break;
                            case OP_STW: r.op = LSU_STW; break;
                            case OP_STH: r.op = LSU_STH; break;
                            case OP_SCW: r.op = LSU_SCW; break;
                            case OP_FENCE: r.op = LSU_FENCE; break;
                            default: break;
                        }
                        c.lsu_skid.push_back(r);
                        c.ex_mem.lsu_sent = true;
                    }
                    mem_stall = true;
                } else {
                    if (c.lsu_resp.valid) {
                        m.val = c.lsu_resp.data;
                        m.ready = true;
                        c.lsu_resp.valid = false;
                        next_mem_wb = m;
                    } else {
                        mem_stall = true;
                    }
                }
            } else {
                // ALU1 or ALU2 finishing EX2
                m.ready = true;
                next_mem_wb = m;
            }
        }

        // 6c. EX stage
        bool ex_stall = false;
        bool redirect = false;
        uint16_t redirect_pc = 0;
        PipeSlot next_ex_mem = c.ex_mem;

        auto bypass_ex = [&](uint8_t r) -> uint32_t {
            if (r == 0) return 0;
            if (r == 15) return cid;
            if (c.ex_mem.valid && c.ex_mem.dec.rd == r && c.ex_mem.ready) return c.ex_mem.val;
            if (c.mem_wb.valid && c.mem_wb.dec.rd == r) return c.mem_wb.val;
            return c.regs[r];
        };

        if (!mem_stall) {
            next_ex_mem = PipeSlot{};
            if (c.id_ex.valid) {
                auto e = c.id_ex;
                if (e.dec.is_div) {
                    if (!e.div_sent) {
                        uint32_t x = bypass_ex(e.dec.src1);
                        uint32_t y = bypass_ex(e.dec.src2);
                        DivReq dr{};
                        dr.valid = true;
                        dr.is_rem = (e.dec.op == OP_REMU);
                        dr.x = x;
                        dr.y = y;
                        if (y == 0) {
                            dr.result = dr.is_rem ? x : 0xFFFFFFFFu;
                            dr.iters = 0;
                            dr.dur = 3;
                        } else if (x < y) {
                            dr.result = dr.is_rem ? x : 0u;
                            dr.iters = 0;
                            dr.dur = 3;
                        } else {
                            dr.result = dr.is_rem ? (x % y) : (x / y);
                            int d = msb32(x) - msb32(y);
                            dr.iters = static_cast<uint8_t>((d >> 1) + 1);
                            dr.dur = static_cast<uint8_t>(3 + dr.iters);
                        }
                        dr.avail_tick = tick + 1;
                        divider.req[cid] = dr;
                        c.id_ex.div_sent = true;
                        ex_stall = true;
                    } else {
                        if (divider.resp_valid[cid]) {
                            e.val = divider.resp_val[cid];
                            e.ready = true;
                            e.next_pc = (e.pc + 1) & 0x3FFu;
                            divider.resp_valid[cid] = false;
                            next_ex_mem = e;
                        } else {
                            ex_stall = true;
                        }
                    }
                } else {
                    uint32_t x = bypass_ex(e.dec.src1);
                    uint32_t y = bypass_ex(e.dec.src2);
                    e.next_pc = (e.pc + 1) & 0x3FFu;
                    e.ready = true;

                    switch (e.dec.op) {
                        case OP_ADD: e.val = x + y; break;
                        case OP_SUB: e.val = x - y; break;
                        case OP_AND: e.val = x & y; break;
                        case OP_OR:  e.val = x | y; break;
                        case OP_XOR: e.val = x ^ y; break;
                        case OP_SLT: e.val = (static_cast<int32_t>(x) < static_cast<int32_t>(y)) ? 1u : 0u; break;
                        case OP_SHADD:  e.val = (x << 2) + y; e.ready = false; break;
                        case OP_ROTXOR: e.val = rotr32(x, 7) ^ y; e.ready = false; break;
                        case OP_MUL16:  e.val = (x & 0xFFFFu) * (y & 0xFFFFu); e.ready = false; break;
                        case OP_SRLV:   e.val = x >> (y & 31u); e.ready = false; break;
                        case OP_ADDI:   e.val = x + static_cast<uint32_t>(e.dec.imm12); break;
                        case OP_LUI:    e.val = e.dec.imm16 << 16; break;
                        case OP_LDW:
                        case OP_LRW:
                            e.eff_addr = static_cast<uint16_t>((x + static_cast<uint32_t>(e.dec.imm12)) & 0xFFFCu);
                            e.ready = false;
                            break;
                        case OP_LDH:
                            e.eff_addr = static_cast<uint16_t>((x + static_cast<uint32_t>(e.dec.imm12)) & 0xFFFEu);
                            e.ready = false;
                            break;
                        case OP_STW:
                            e.eff_addr = static_cast<uint16_t>((x + static_cast<uint32_t>(e.dec.imm12)) & 0xFFFCu);
                            e.store_val = y;
                            break;
                        case OP_STH:
                            e.eff_addr = static_cast<uint16_t>((x + static_cast<uint32_t>(e.dec.imm12)) & 0xFFFEu);
                            e.store_val = y & 0xFFFFu;
                            break;
                        case OP_SCW:
                            e.eff_addr = static_cast<uint16_t>((x + static_cast<uint32_t>(e.dec.imm12)) & 0xFFFCu);
                            e.store_val = y;
                            e.ready = false;
                            break;
                        case OP_FENCE:
                            break;
                        case OP_BEQ:
                        case OP_BNE:
                        case OP_BLTU: {
                            bool taken = (e.dec.op == OP_BEQ) ? (x == y)
                                       : ((e.dec.op == OP_BNE) ? (x != y) : (x < y));
                            uint16_t actual_next = taken ? e.dec.target : static_cast<uint16_t>((e.pc + 1) & 0x3FFu);
                            e.next_pc = actual_next;
                            // Train tournament predictor using snapshot GHR
                            uint8_t sghr = e.snap_ghr;
                            uint8_t bidx = e.pc & 63u;
                            uint8_t gidx = static_cast<uint8_t>((e.pc & 255u) ^ sghr);
                            uint8_t cidx = sghr & 63u;
                            bool bp = (c.bimodal[bidx] >= 2);
                            bool gp = (c.gshare[gidx] >= 2);
                            if (taken) {
                                if (c.bimodal[bidx] < 3) ++c.bimodal[bidx];
                                if (c.gshare[gidx] < 3) ++c.gshare[gidx];
                            } else {
                                if (c.bimodal[bidx] > 0) --c.bimodal[bidx];
                                if (c.gshare[gidx] > 0) --c.gshare[gidx];
                            }
                            if (bp != gp) {
                                if (gp == taken) {
                                    if (c.chooser[cidx] < 3) ++c.chooser[cidx];
                                } else {
                                    if (c.chooser[cidx] > 0) --c.chooser[cidx];
                                }
                            }
                            if (taken) {
                                c.btb[e.pc & 15u] = BtbEntry{true, static_cast<uint8_t>((e.pc >> 4) & 0x3Fu), e.dec.target, 0};
                            }
                            bool mispred = (e.pred_taken != taken) || (taken && e.pred_next != actual_next);
                            if (mispred) {
                                redirect = true;
                                redirect_pc = actual_next;
                                c.ghr = static_cast<uint8_t>(((sghr << 1) | (taken ? 1u : 0u)) & 0xFFu);
                                c.ras = e.snap_ras;
                                c.ras_top = e.snap_ras_top;
                                c.ras_depth = e.snap_ras_depth;
                            }
                            break;
                        }
                        case OP_JMP: {
                            uint16_t actual_next = e.dec.target;
                            e.next_pc = actual_next;
                            c.btb[e.pc & 15u] = BtbEntry{true, static_cast<uint8_t>((e.pc >> 4) & 0x3Fu), actual_next, 1};
                            if (!e.pred_taken || e.pred_next != actual_next) {
                                redirect = true;
                                redirect_pc = actual_next;
                                c.ghr = e.snap_ghr;
                                c.ras = e.snap_ras;
                                c.ras_top = e.snap_ras_top;
                                c.ras_depth = e.snap_ras_depth;
                            }
                            break;
                        }
                        case OP_CALL: {
                            uint16_t link = static_cast<uint16_t>((e.pc + 1) & 0x3FFu);
                            uint16_t actual_next = e.dec.target;
                            e.val = link;
                            e.next_pc = actual_next;
                            c.btb[e.pc & 15u] = BtbEntry{true, static_cast<uint8_t>((e.pc >> 4) & 0x3Fu), actual_next, 2};
                            if (!e.pred_taken || e.pred_next != actual_next) {
                                redirect = true;
                                redirect_pc = actual_next;
                                c.ghr = e.snap_ghr;
                                c.ras = e.snap_ras;
                                c.ras_top = e.snap_ras_top;
                                c.ras_depth = e.snap_ras_depth;
                                c.ras[c.ras_top] = link;
                                c.ras_top = (c.ras_top + 1) & 3u;
                                if (c.ras_depth < 4) ++c.ras_depth;
                            }
                            break;
                        }
                        case OP_RET: {
                            uint16_t actual_next = static_cast<uint16_t>(x & 0x3FFu);
                            e.next_pc = actual_next;
                            c.btb[e.pc & 15u] = BtbEntry{true, static_cast<uint8_t>((e.pc >> 4) & 0x3Fu), actual_next, 3};
                            if (!e.pred_taken || e.pred_next != actual_next) {
                                redirect = true;
                                redirect_pc = actual_next;
                                c.ghr = e.snap_ghr;
                                c.ras = e.snap_ras;
                                c.ras_top = e.snap_ras_top;
                                c.ras_depth = e.snap_ras_depth;
                                if (c.ras_depth > 0) {
                                    c.ras_top = (c.ras_top - 1) & 3u;
                                    --c.ras_depth;
                                }
                            }
                            break;
                        }
                        default:
                            break;
                    }
                    next_ex_mem = e;
                }
            }
        } else {
            ex_stall = c.id_ex.valid;
        }

        // 6d. ID stage
        bool id_stall = false;
        PipeSlot next_id_ex = c.id_ex;
        if (redirect) {
            next_id_ex = PipeSlot{};
        } else if (!ex_stall) {
            next_id_ex = PipeSlot{};
            if (c.if_id.valid) {
                const auto& d = c.if_id.dec;
                auto hazard = [&](uint8_t s) -> bool {
                    if (s == 0 || s == 15) return false;
                    // Check next_ex_mem (entering MEM/EX2 next tick!) if not ready
                    if (next_ex_mem.valid && next_ex_mem.dec.rd == s && !next_ex_mem.ready) return true;
                    return false;
                };
                if (hazard(d.src1) || hazard(d.src2)) {
                    id_stall = true;
                } else {
                    next_id_ex = c.if_id;
                }
            }
        } else {
            id_stall = c.if_id.valid;
        }

        // 6e. IF stage
        PipeSlot next_if_id = c.if_id;
        if (redirect) {
            c.fetch_pc = redirect_pc;
            next_if_id = PipeSlot{};
        } else if (!id_stall) {
            next_if_id = PipeSlot{};
            if (c.fetch_pc < imem_len[cid]) {
                uint16_t pc = c.fetch_pc;
                uint32_t word = imem[cid][pc];
                PipeSlot s{};
                s.valid = true;
                s.pc = pc;
                s.dec = decode_word(word);
                s.snap_ghr = c.ghr;
                s.snap_ras = c.ras;
                s.snap_ras_top = c.ras_top;
                s.snap_ras_depth = c.ras_depth;
                s.pred_next = static_cast<uint16_t>((pc + 1) & 0x3FFu);
                s.pred_taken = false;

                const auto& be = c.btb[pc & 15u];
                if (be.valid && be.tag == ((pc >> 4) & 0x3Fu)) {
                    if (be.type == 0) {
                        bool use_g = (c.chooser[c.ghr & 63u] >= 2);
                        bool pt = use_g ? (c.gshare[(pc & 255u) ^ c.ghr] >= 2) : (c.bimodal[pc & 63u] >= 2);
                        if (pt) {
                            s.pred_next = be.target;
                            s.pred_taken = true;
                        }
                        c.ghr = static_cast<uint8_t>(((c.ghr << 1) | (pt ? 1u : 0u)) & 0xFFu);
                    } else if (be.type == 1) {
                        s.pred_next = be.target;
                        s.pred_taken = true;
                    } else if (be.type == 2) {
                        s.pred_next = be.target;
                        s.pred_taken = true;
                        c.ras[c.ras_top] = static_cast<uint16_t>((pc + 1) & 0x3FFu);
                        c.ras_top = (c.ras_top + 1) & 3u;
                        if (c.ras_depth < 4) ++c.ras_depth;
                    } else if (be.type == 3) {
                        if (c.ras_depth > 0) {
                            c.ras_top = (c.ras_top - 1) & 3u;
                            --c.ras_depth;
                            s.pred_next = c.ras[c.ras_top];
                            s.pred_taken = true;
                        }
                    }
                } else if (s.dec.is_cond_br) {
                    c.ghr = static_cast<uint8_t>((c.ghr << 1) & 0xFFu);
                }

                next_if_id = s;
                c.fetch_pc = s.pred_next;
            }
        }

        // Commit pipeline registers
        c.mem_wb = next_mem_wb;
        c.ex_mem = next_ex_mem;
        c.id_ex = next_id_ex;
        c.if_id = next_if_id;
    }

    // -------------------------------------------------------------------------
    // Drain all dirty state into coherent DRAM at end of run
    // -------------------------------------------------------------------------
    uint32_t compute_final_mem_crc() {
        auto mem = dram;
        // 1. Dirty L2 lines
        for (int s = 0; s < 64; ++s) {
            for (int w = 0; w < 4; ++w) {
                const auto& ln = l2.sets[s][w];
                if (ln.valid && ln.dirty) {
                    uint16_t line = static_cast<uint16_t>((static_cast<uint16_t>(ln.tag) << 6) | s);
                    std::memcpy(&mem[static_cast<size_t>(line) * 16], ln.data.data(), 16);
                }
            }
        }
        // 2. Ready write-back buffer entries
        for (int i = 0; i < 4; ++i) {
            if (l2.wb[i].valid && l2.wb[i].data_ready) {
                std::memcpy(&mem[static_cast<size_t>(l2.wb[i].line) * 16], l2.wb[i].data.data(), 16);
            }
        }
        // 3. In-flight MC writes
        for (const auto& r : mc.req_skid) {
            if (r.valid && r.is_write) std::memcpy(&mem[static_cast<size_t>(r.line) * 16], r.data.data(), 16);
        }
        for (const auto& r : mc.queue) {
            if (r.valid && r.is_write) std::memcpy(&mem[static_cast<size_t>(r.line) * 16], r.data.data(), 16);
        }
        // 4. In-flight PutM / SnoopData in fabric
        for (int src = 0; src < 4; ++src) {
            for (int dst = 0; dst < 4; ++dst) {
                for (int vc = 0; vc < 3; ++vc) {
                    for (const auto& tm : fabric.q[src][dst][vc]) {
                        if (tm.msg.type == MSG_PUTM || tm.msg.type == MSG_SNOOP_DATA) {
                            std::memcpy(&mem[static_cast<size_t>(tm.msg.line) * 16], tm.msg.data.data(), 16);
                        }
                    }
                }
            }
        }
        for (int dst = 0; dst < 4; ++dst) {
            for (int vc = 0; vc < 3; ++vc) {
                for (const auto& tm : fabric.rx[dst][vc]) {
                    if (tm.msg.type == MSG_PUTM || tm.msg.type == MSG_SNOOP_DATA) {
                        std::memcpy(&mem[static_cast<size_t>(tm.msg.line) * 16], tm.msg.data.data(), 16);
                    }
                }
            }
        }
        for (const auto& p : l2.pending) {
            if (p.valid && p.msg.type == MSG_PUTM) {
                std::memcpy(&mem[static_cast<size_t>(p.msg.line) * 16], p.msg.data.data(), 16);
            }
        }
        // 5. Dirty private L1 lines, pending snoop responses, and dirty victim latches
        for (int c = 0; c < 3; ++c) {
            const auto& l1 = l1s[c];
            if (l1.snoop_resp_pending && l1.snoop_resp_msg.type == MSG_SNOOP_DATA) {
                std::memcpy(&mem[static_cast<size_t>(l1.snoop_resp_msg.line) * 16], l1.snoop_resp_msg.data.data(), 16);
            }
            if (l1.victim.valid) {
                std::memcpy(&mem[static_cast<size_t>(l1.victim.line) * 16], l1.victim.data.data(), 16);
            }
            for (int s = 0; s < 16; ++s) {
                for (int w = 0; w < 4; ++w) {
                    const auto& ln = l1.sets[s][w];
                    if (ln.valid && ln.state == MESI_M) {
                        uint16_t line = static_cast<uint16_t>((static_cast<uint16_t>(ln.tag) << 4) | s);
                        std::memcpy(&mem[static_cast<size_t>(line) * 16], ln.data.data(), 16);
                    }
                }
            }
        }
        // 6. Posted stores still in store buffers (age order)
        // Note: if multiple cores have un-drained stores to the same address, sort by enter_tick!
        struct PendingStore {
            uint32_t tick;
            int core;
            int order;
            SbEntry e;
        };
        std::vector<PendingStore> pstores;
        for (int c = 0; c < 3; ++c) {
            int ord = 0;
            for (const auto& e : l1s[c].sb) {
                pstores.push_back(PendingStore{e.enter_tick, c, ord++, e});
            }
        }
        std::sort(pstores.begin(), pstores.end(), [](const PendingStore& a, const PendingStore& b) {
            if (a.tick != b.tick) return a.tick < b.tick;
            if (a.core != b.core) return a.core < b.core;
            return a.order < b.order;
        });
        for (const auto& ps : pstores) {
            uint16_t a = ps.e.addr;
            for (int b = 0; b < 4; ++b) {
                if (ps.e.mask & (1u << b)) {
                    mem[a + b] = static_cast<uint8_t>((ps.e.data >> (8 * b)) & 0xFFu);
                }
            }
        }
        return crc32_bytes(mem.data(), mem.size());
    }

    // -------------------------------------------------------------------------
    // Main tick loop
    // -------------------------------------------------------------------------
    bool run(uint32_t& out_elapsed, std::array<uint32_t, 3>& out_totals,
             uint32_t& out_mem_crc, std::vector<DeviceVp::CkptRecord>& out_records) {
        bool all_done = false;
        for (tick = 0; tick < cap; ++tick) {
            step_memory_controller();
            step_fabric_dir();
            step_directory_l2();
            for (uint8_t c = 0; c < 3; ++c) step_l1(c);
            step_fabric();
            step_divider();
            for (uint8_t c = 0; c < 3; ++c) step_core(c);

            if (cores[0].stopped && cores[1].stopped && cores[2].stopped) {
                all_done = true;
                break;
            }
        }

        out_records.clear();
        for (int c = 0; c < 3; ++c) {
            for (const auto& r : cores[c].ckpts) out_records.push_back(r);
            out_totals[c] = cores[c].total_ticks;
        }
        if (all_done) {
            out_elapsed = std::max({out_totals[0], out_totals[1], out_totals[2]});
            out_mem_crc = compute_final_mem_crc();
            return true;
        } else {
            out_elapsed = cap;
            out_mem_crc = 0;
            return false;
        }
    }
};

} // namespace

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    socket.register_b_transport(this, &DeviceVp::transport);
}

uint32_t DeviceVp::run_simulation() {
    Simulator sim(imem, imem_len, init_mem, target_ops, run_cap);
    uint32_t elapsed = 0;
    bool done = sim.run(elapsed, totals, mem_crc, records);
    uint32_t count = static_cast<uint32_t>(records.size()) & 0xFFFFu;
    status_reg = (done ? (1u << 16) : (2u << 16)) | count;
    return elapsed;
}

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    auto cmd = tx.get_command();
    uint64_t addr = tx.get_address();
    unsigned char* ptr = tx.get_data_ptr();
    unsigned int len = tx.get_data_length();
    unsigned int sw = tx.get_streaming_width();
    unsigned char* be = tx.get_byte_enable_ptr();

    if (be != nullptr) {
        tx.set_response_status(tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE);
        return;
    }
    if (ptr == nullptr || len != 4 || sw != 4) {
        tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
        return;
    }
    if ((addr & 3u) != 0) {
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }

    auto read_word = [&]() -> uint32_t {
        return static_cast<uint32_t>(ptr[0]) |
               (static_cast<uint32_t>(ptr[1]) << 8) |
               (static_cast<uint32_t>(ptr[2]) << 16) |
               (static_cast<uint32_t>(ptr[3]) << 24);
    };
    auto write_word = [&](uint32_t v) {
        ptr[0] = static_cast<unsigned char>(v & 0xFFu);
        ptr[1] = static_cast<unsigned char>((v >> 8) & 0xFFu);
        ptr[2] = static_cast<unsigned char>((v >> 16) & 0xFFu);
        ptr[3] = static_cast<unsigned char>((v >> 24) & 0xFFu);
    };

    if (cmd == tlm::TLM_WRITE_COMMAND) {
        uint32_t val = read_word();
        if (addr < 0x03000u) {
            uint32_t c = static_cast<uint32_t>(addr >> 12);
            uint32_t idx = static_cast<uint32_t>((addr & 0xFFFu) >> 2);
            imem[c][idx] = val;
            if (idx + 1 > imem_len[c]) imem_len[c] = idx + 1;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr >= 0x10000u && addr < 0x20000u) {
            uint32_t off = static_cast<uint32_t>(addr - 0x10000u);
            init_mem[off + 0] = static_cast<uint8_t>(val & 0xFFu);
            init_mem[off + 1] = static_cast<uint8_t>((val >> 8) & 0xFFu);
            init_mem[off + 2] = static_cast<uint8_t>((val >> 16) & 0xFFu);
            init_mem[off + 3] = static_cast<uint8_t>((val >> 24) & 0xFFu);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x20000u) {
            target_ops = val & 0xFFFFu;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x2000Cu) {
            run_cap = val;
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x20004u) {
            if (val & 1u) {
                uint32_t elapsed = run_simulation();
                delay += sc_core::sc_time(static_cast<double>(elapsed) * 10.0, sc_core::SC_NS);
            }
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }

    if (cmd == tlm::TLM_READ_COMMAND) {
        if (addr == 0x20008u) {
            write_word(status_reg);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x2000Cu) {
            write_word(run_cap);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x20010u || addr == 0x20014u || addr == 0x20018u) {
            uint32_t c = static_cast<uint32_t>((addr - 0x20010u) >> 2);
            write_word(totals[c]);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr == 0x2001Cu) {
            write_word(mem_crc);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr >= 0x30000u && addr < 0x30000u + 16u * 96u) {
            uint32_t idx = static_cast<uint32_t>((addr - 0x30000u) >> 4);
            uint32_t field = static_cast<uint32_t>((addr & 0xFu) >> 2);
            uint32_t v = 0;
            if (idx < records.size()) {
                const auto& r = records[idx];
                if (field == 0) v = r.core & 3u;
                else if (field == 1) v = r.idx & 0xFFFFu;
                else if (field == 2) v = r.dt;
                else v = r.digest;
            }
            write_word(v);
            tx.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }

    tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
}
