#pragma once
#include "sim_types.h"
#include <algorithm>
#include <deque>
#include <vector>

namespace vp {

enum class OpKind : uint8_t {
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
    EBREAK,
};

struct DecodedInst {
    OpKind kind = OpKind::ILLEGAL;
    uint32_t expanded = 0;
    uint8_t rd = 0;
    uint8_t rs1 = 0;
    uint8_t rs2 = 0;
    uint8_t funct3 = 0;
    uint8_t funct7 = 0;
    int32_t imm = 0;
    uint8_t width = 4; // 2 or 4
};

inline int32_t sext(uint32_t v, int bits) {
    uint32_t shift = 32 - bits;
    return static_cast<int32_t>(v << shift) >> shift;
}

inline DecodedInst decode_rv32(uint32_t w, uint8_t orig_width) {
    DecodedInst d;
    d.expanded = w;
    d.width = orig_width;
    uint32_t op = w & 0x7fu;
    d.rd = (w >> 7) & 0x1fu;
    d.funct3 = (w >> 12) & 0x7u;
    d.rs1 = (w >> 15) & 0x1fu;
    d.rs2 = (w >> 20) & 0x1fu;
    d.funct7 = (w >> 25) & 0x7fu;

    switch (op) {
        case 0x37: // lui
        case 0x17: // auipc
            d.kind = OpKind::ALU;
            d.imm = static_cast<int32_t>(w & 0xfffff000u);
            return d;
        case 0x6f: { // jal
            d.kind = OpKind::JAL;
            uint32_t u = ((w >> 31) & 1u) << 20 |
                         ((w >> 21) & 0x3ffu) << 1 |
                         ((w >> 20) & 1u) << 11 |
                         ((w >> 12) & 0xffu) << 12;
            d.imm = sext(u, 21);
            return d;
        }
        case 0x67: // jalr
            if (d.funct3 != 0) { d.kind = OpKind::ILLEGAL; return d; }
            d.kind = OpKind::JALR;
            d.imm = sext(w >> 20, 12);
            return d;
        case 0x63: { // branches
            if (d.funct3 == 2 || d.funct3 == 3) { d.kind = OpKind::ILLEGAL; return d; }
            d.kind = OpKind::BRANCH;
            uint32_t u = ((w >> 31) & 1u) << 12 |
                         ((w >> 25) & 0x3fu) << 5 |
                         ((w >> 8) & 0xfu) << 1 |
                         ((w >> 7) & 1u) << 11;
            d.imm = sext(u, 13);
            return d;
        }
        case 0x03: // loads
            if (d.funct3 == 3 || d.funct3 == 6 || d.funct3 == 7) { d.kind = OpKind::ILLEGAL; return d; }
            d.kind = OpKind::LOAD;
            d.imm = sext(w >> 20, 12);
            return d;
        case 0x23: { // stores
            if (d.funct3 > 2) { d.kind = OpKind::ILLEGAL; return d; }
            d.kind = OpKind::STORE;
            uint32_t u = ((w >> 25) << 5) | ((w >> 7) & 0x1fu);
            d.imm = sext(u, 12);
            return d;
        }
        case 0x13: // OP-IMM
            d.imm = sext(w >> 20, 12);
            if (d.funct3 == 1) {
                if (d.funct7 != 0) { d.kind = OpKind::ILLEGAL; return d; }
            } else if (d.funct3 == 5) {
                if (d.funct7 != 0 && d.funct7 != 0x20) { d.kind = OpKind::ILLEGAL; return d; }
            }
            d.kind = OpKind::ALU;
            return d;
        case 0x33: // OP
            if (d.funct7 == 0x01) {
                d.kind = (d.funct3 < 4) ? OpKind::MUL : OpKind::DIV;
                return d;
            }
            if (d.funct7 == 0x00 || (d.funct7 == 0x20 && (d.funct3 == 0 || d.funct3 == 5))) {
                d.kind = OpKind::ALU;
                return d;
            }
            d.kind = OpKind::ILLEGAL;
            return d;
        case 0x0f: // FENCE / FENCE.I
            if (d.funct3 == 0) { d.kind = OpKind::FENCE; return d; }
            if (d.funct3 == 1) { d.kind = OpKind::FENCE_I; return d; }
            d.kind = OpKind::ILLEGAL;
            return d;
        case 0x73:
            if (w == 0x00100073u) { d.kind = OpKind::EBREAK; return d; }
            d.kind = OpKind::ILLEGAL;
            return d;
        default:
            d.kind = OpKind::ILLEGAL;
            return d;
    }
}

inline uint32_t encode_addi(uint32_t rd, uint32_t rs1, int32_t imm) {
    return ((static_cast<uint32_t>(imm) & 0xfffu) << 20) | (rs1 << 15) | (rd << 7) | 0x13u;
}
inline uint32_t encode_add(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return (rs2 << 20) | (rs1 << 15) | (rd << 7) | 0x33u;
}
inline uint32_t encode_lw(uint32_t rd, uint32_t rs1, uint32_t off) {
    return ((off & 0xfffu) << 20) | (rs1 << 15) | (2u << 12) | (rd << 7) | 0x03u;
}
inline uint32_t encode_sw(uint32_t rs2, uint32_t rs1, uint32_t off) {
    return (((off >> 5) & 0x7fu) << 25) | (rs2 << 20) | (rs1 << 15) | (2u << 12) | ((off & 0x1fu) << 7) | 0x23u;
}
inline uint32_t encode_jal(uint32_t rd, int32_t d) {
    uint32_t u = static_cast<uint32_t>(d);
    return ((u & 0x100000u) << 11) | ((u & 0x7feu) << 20) | ((u & 0x800u) << 9) |
           (u & 0xff000u) | (rd << 7) | 0x6fu;
}
inline uint32_t encode_branch(uint32_t funct3, uint32_t rs1, uint32_t rs2, int32_t d) {
    uint32_t u = static_cast<uint32_t>(d);
    return ((u & 0x1000u) << 19) | ((u & 0x7e0u) << 20) | (rs2 << 20) | (rs1 << 15) |
           (funct3 << 12) | ((u & 0x1eu) << 7) | ((u & 0x800u) >> 4) | 0x63u;
}

inline DecodedInst decode_compact(uint16_t h) {
    uint32_t op = h & 3u;
    uint32_t f3 = (h >> 13) & 7u;
    if (op == 0) {
        if (f3 == 2 || f3 == 6) { // c.lw / c.sw
            uint32_t r2 = 8u + ((h >> 2) & 7u);
            uint32_t r1 = 8u + ((h >> 7) & 7u);
            uint32_t off = (((h >> 6) & 1u) << 2) | (((h >> 10) & 7u) << 3) | (((h >> 5) & 1u) << 6);
            uint32_t exp = (f3 == 2) ? encode_lw(r2, r1, off) : encode_sw(r2, r1, off);
            return decode_rv32(exp, 2);
        }
    } else if (op == 1) {
        if (f3 == 0) { // c.nop / c.addi
            uint32_t rd = (h >> 7) & 31u;
            int32_t imm = sext(((h >> 2) & 31u) | (((h >> 12) & 1u) << 5), 6);
            uint32_t exp = (rd == 0 || imm == 0) ? 0x00000013u : encode_addi(rd, rd, imm);
            return decode_rv32(exp, 2);
        } else if (f3 == 2) { // c.li
            uint32_t rd = (h >> 7) & 31u;
            int32_t imm = sext(((h >> 2) & 31u) | (((h >> 12) & 1u) << 5), 6);
            uint32_t exp = (rd == 0) ? 0x00000013u : encode_addi(rd, 0, imm);
            return decode_rv32(exp, 2);
        } else if (f3 == 5) { // c.j
            uint32_t u = (((h >> 3) & 7u) << 1) | (((h >> 11) & 1u) << 4) |
                         (((h >> 2) & 1u) << 5) | (((h >> 7) & 1u) << 6) |
                         (((h >> 6) & 1u) << 7) | (((h >> 9) & 3u) << 8) |
                         (((h >> 8) & 1u) << 10) | (((h >> 12) & 1u) << 11);
            int32_t d = sext(u, 12);
            return decode_rv32(encode_jal(0, d), 2);
        } else if (f3 == 6 || f3 == 7) { // c.beqz / c.bnez
            uint32_t rs1 = 8u + ((h >> 7) & 7u);
            uint32_t u = (((h >> 3) & 3u) << 1) | (((h >> 10) & 3u) << 3) |
                         (((h >> 2) & 1u) << 5) | (((h >> 5) & 3u) << 6) |
                         (((h >> 12) & 1u) << 8);
            int32_t d = sext(u, 9);
            uint32_t exp = encode_branch(f3 == 6 ? 0u : 1u, rs1, 0, d);
            return decode_rv32(exp, 2);
        }
    } else if (op == 2) {
        if (f3 == 4) { // c.mv / c.add
            uint32_t rd = (h >> 7) & 31u;
            uint32_t rs2 = (h >> 2) & 31u;
            if (rs2 != 0) {
                bool is_add = ((h >> 12) & 1u) != 0;
                uint32_t exp = (rd == 0) ? 0x00000013u : encode_add(rd, is_add ? rd : 0u, rs2);
                return decode_rv32(exp, 2);
            }
        }
    }
    DecodedInst bad;
    bad.kind = OpKind::ILLEGAL;
    bad.width = 2;
    return bad;
}

struct Core {
    uint32_t core_id = 0;
    std::array<uint32_t, IMEM_WORDS> imem{};
    std::array<uint32_t, 32> regs{};

    // Accounting
    uint32_t retired = 0;
    uint32_t ckpt_idx = 0;
    uint32_t last_ckpt_cycle = 0;
    uint32_t crc = 0xffffffffu;
    bool halted = false;
    bool timeout_cap = false;

    // Fetch unit
    struct FetchEntry {
        uint32_t pc = 0;
        uint32_t pred_next_pc = 0;
        DecodedInst dec{};
    };
    std::deque<FetchEntry> fetch_fifo; // max 4
    uint32_t fetch_pc = 0;
    bool split_valid = false;
    uint32_t split_pc = 0;
    uint16_t split_lo = 0;

    bool fetch_pending = false;
    bool fetch_pending_stale = false;
    bool fetch_pending_is_hi = false;
    uint32_t fetch_pending_pc = 0;
    uint32_t fetch_pending_word = 0;

    // 16-entry direct-mapped conditional branch predictor
    struct BpEntry {
        bool valid = false;
        uint32_t tag = 0;
        uint32_t target = 0;
        bool dir = false;
    };
    std::array<BpEntry, 16> bp{};

    // Execute unit
    bool ex_valid = false;
    FetchEntry ex_fe{};
    uint32_t ex_a = 0;
    uint32_t ex_b = 0;
    uint32_t ex_eff_addr = 0;
    uint32_t ex_result = 0;
    uint32_t ex_next_pc = 0;
    bool ex_taken = false;
    bool ex_misaligned = false;
    bool ex_is_branch = false;
    bool ex_has_data = false;
    uint32_t ex_data_val = 0;

    // Iterative mul / div state
    bool mul_busy = false;
    uint32_t mul_rem_b = 0;
    uint64_t mul_acc = 0;
    uint64_t mul_shifted_a = 0;
    bool mul_negate = false;

    bool div_busy = false;
    uint32_t div_iter = 0;

    // Load wait state inside EX
    bool ex_load_waiting = false;
    bool ex_load_issued = false;
    uint8_t ex_load_fwd_mask = 0;
    uint32_t ex_load_fwd_data = 0;

    // Instruction Event Slot (Retire stage)
    struct EventSlot {
        bool valid = false;
        uint32_t pc = 0;
        uint32_t next_pc = 0;
        uint32_t expanded = 0;
        bool is_branch = false;
        bool branch_taken = false;
        uint32_t branch_target = 0;
        bool has_rd = false;
        uint8_t rd = 0;
        uint32_t rd_val = 0;
        bool is_store = false;
        bool has_data = false;
        uint32_t data_addr = 0;
        uint32_t data_val = 0;
        // Store FIFO payload
        uint32_t st_word_addr = 0;
        uint8_t st_mask = 0;
        uint32_t st_wdata = 0;
    };
    EventSlot ev{};

    // 4-entry Posted Store FIFO
    struct StoreEntry {
        uint32_t word_addr = 0;
        uint8_t mask = 0;
        uint32_t data = 0;
    };
    std::deque<StoreEntry> store_fifo; // max 4

    // Data port state
    bool held_store_valid = false;
    PortReq held_store_req{};
    bool read_in_flight = false;
    uint8_t read_src = 0; // 0=none, 1=cached, 2=direct, 3=unmapped
    bool cached_write_resp = false;

    // Combinational outputs for current cycle
    PortReq offer_req{};
    bool offer_is_store = false;

    void reset(uint32_t id, bool clear_imem = true) {
        core_id = id;
        if (clear_imem) imem.fill(0);
        regs.fill(0);
        retired = 0;
        ckpt_idx = 0;
        last_ckpt_cycle = 0;
        crc = 0xffffffffu;
        halted = false;
        timeout_cap = false;

        fetch_fifo.clear();
        fetch_pc = 0;
        split_valid = false;
        split_pc = 0;
        split_lo = 0;
        fetch_pending = false;
        fetch_pending_stale = false;
        fetch_pending_is_hi = false;
        fetch_pending_pc = 0;
        fetch_pending_word = 0;
        bp.fill(BpEntry{});

        ex_valid = false;
        mul_busy = false;
        div_busy = false;
        ex_load_waiting = false;
        ex_load_issued = false;
        ev = EventSlot{};
        store_fifo.clear();

        held_store_valid = false;
        held_store_req = PortReq{};
        read_in_flight = false;
        read_src = 0;
        cached_write_resp = false;
        offer_req = PortReq{};
        offer_is_store = false;
    }

    bool is_drained() const {
        return halted && !ev.valid && store_fifo.empty() && !held_store_valid && !read_in_flight;
    }

    // Lookup store FIFO for forwarding on word_addr (newest byte wins)
    void lookup_store_fifo(uint32_t word_addr, uint8_t& out_mask, uint32_t& out_data) const {
        out_mask = 0;
        out_data = 0;
        // Oldest to newest: newer overwrites older
        for (const auto& e : store_fifo) {
            if (e.word_addr == word_addr) {
                for (int i = 0; i < 4; ++i) {
                    if (e.mask & (1u << i)) {
                        out_mask |= (1u << i);
                        out_data = (out_data & ~(0xffu << (8 * i))) | (e.data & (0xffu << (8 * i)));
                    }
                }
            }
        }
        // Note: if ev.valid && ev.is_store (store retiring THIS cycle into FIFO), is it visible to EX?
        // Wait: EX started on THIS cycle, while retiring store is ALREADY in ev (will enter FIFO at end of this cycle!).
        // Check: in `sw; lw`, `sw` retires at cycle 7 (in `ev` during cycle 7!), while `lw` pops from fetch_fifo at cycle 7 and starts EX at cycle 8!
        // So by cycle 8, `sw` is ALREADY in `store_fifo`! Thus checking `store_fifo` alone covers `sw; lw`!
    }

    static uint32_t extract_load(uint32_t word, uint32_t byte_off, uint8_t funct3) {
        uint32_t shifted = word >> (8 * byte_off);
        switch (funct3) {
            case 0: return static_cast<uint32_t>(sext(shifted & 0xffu, 8));   // lb
            case 1: return static_cast<uint32_t>(sext(shifted & 0xffffu, 16)); // lh
            case 2: return word;                                               // lw
            case 4: return shifted & 0xffu;                                    // lbu
            case 5: return shifted & 0xffffu;                                  // lhu
            default: return 0;
        }
    }

    // Phase 1 of cycle: prepare data port offer (before arbitration with cache/dram)
    void prepare_offer() {
        offer_req = PortReq{};
        offer_is_store = false;

        // Priority 1: Held refused store offer keeps its fields until accepted!
        if (held_store_valid) {
            offer_req = held_store_req;
            offer_is_store = true;
            return;
        }

        // Priority 2: Load in EX needing memory access (not yet issued and no read in flight)
        bool want_load = false;
        if (ex_valid && ex_fe.dec.kind == OpKind::LOAD && !ex_misaligned && !ex_load_issued && !read_in_flight) {
            uint8_t fmask = 0;
            uint32_t fdata = 0;
            lookup_store_fifo(ex_eff_addr & ~3u, fmask, fdata);
            if (fmask != 0xfu) {
                want_load = true;
                offer_req.valid = true;
                offer_req.is_write = false;
                offer_req.word_addr = ex_eff_addr & ~3u;
                offer_req.path = decode_path(ex_eff_addr);
                offer_req.phys_word = decode_phys_word(ex_eff_addr);
                offer_req.byte_mask = 0xfu;
                offer_req.wdata = 0;
                offer_is_store = false;
            }
        }
        if (want_load) return;

        // Priority 3: Head of store FIFO (only if no read is in flight on this core's port)
        if (!read_in_flight && !store_fifo.empty()) {
            const auto& h = store_fifo.front();
            offer_req.valid = true;
            offer_req.is_write = true;
            offer_req.word_addr = h.word_addr;
            offer_req.path = decode_path(h.word_addr);
            offer_req.phys_word = decode_phys_word(h.word_addr);
            offer_req.byte_mask = h.mask;
            offer_req.wdata = h.data;
            offer_is_store = true;
        }
    }

    // Phase 2 of cycle: advance core state given port acceptance and responses
    void step(uint32_t cycle,
              bool offer_accepted,
              const PortResp& cached_resp,
              const PortResp& direct_resp,
              std::vector<CheckpointRecord>& records) {
        // Unmapped read completes in 1 cycle
        bool unmapped_resp_valid = (read_in_flight && read_src == 3);
        uint32_t unmapped_rdata = 0;

        bool got_read_resp = false;
        uint32_t resp_rdata = 0;
        if (read_in_flight) {
            if (read_src == 1 && cached_resp.valid && !cached_resp.is_write) {
                got_read_resp = true;
                resp_rdata = cached_resp.rdata;
            } else if (read_src == 2 && direct_resp.valid && !direct_resp.is_write) {
                got_read_resp = true;
                resp_rdata = direct_resp.rdata;
            } else if (unmapped_resp_valid) {
                got_read_resp = true;
                resp_rdata = unmapped_rdata;
            }
        }
        if (cached_resp.valid && cached_resp.is_write) {
            cached_write_resp = true;
        } else {
            cached_write_resp = false;
        }

        // Snapshot current states for RTL-style update
        auto next_fetch_fifo = fetch_fifo;
        uint32_t next_fetch_pc = fetch_pc;
        bool next_split_valid = split_valid;
        uint32_t next_split_pc = split_pc;
        uint16_t next_split_lo = split_lo;
        bool next_fetch_pending = fetch_pending;
        bool next_fetch_pending_stale = fetch_pending_stale;
        bool next_fetch_pending_is_hi = fetch_pending_is_hi;
        uint32_t next_fetch_pending_pc = fetch_pending_pc;
        uint32_t next_fetch_pending_word = fetch_pending_word;

        auto next_store_fifo = store_fifo;
        bool next_held_store_valid = held_store_valid;
        PortReq next_held_store_req = held_store_req;
        bool next_read_in_flight = read_in_flight;
        uint8_t next_read_src = read_src;

        // Handle port offer result
        bool load_just_issued = false;
        if (offer_req.valid) {
            if (offer_is_store) {
                if (offer_req.path == MemPath::UNMAPPED) {
                    // Unmapped store discarded immediately!
                    next_held_store_valid = false;
                    if (!next_store_fifo.empty()) next_store_fifo.pop_front();
                } else if (offer_accepted) {
                    next_held_store_valid = false;
                    if (!next_store_fifo.empty()) next_store_fifo.pop_front();
                } else {
                    // Refused store offer keeps its fields until accepted!
                    next_held_store_valid = true;
                    next_held_store_req = offer_req;
                }
            } else {
                // Load offer
                if (offer_req.path == MemPath::UNMAPPED || offer_accepted) {
                    load_just_issued = true;
                    next_read_in_flight = true;
                    if (offer_req.path == MemPath::CACHED) next_read_src = 1;
                    else if (offer_req.path == MemPath::DIRECT) next_read_src = 2;
                    else next_read_src = 3;
                }
            }
        }
        if (got_read_resp) {
            next_read_in_flight = false;
            next_read_src = 0;
        }

        // --- Stage 4: Retire (Event Slot) ---
        EventSlot next_ev = ev;
        if (ev.valid) {
            // Check store FIFO space if this is a store
            bool can_retire = true;
            if (ev.is_store && store_fifo.size() >= 4) {
                can_retire = false;
            }
            if (can_retire) {
                if (retired >= MAX_RETIRE) {
                    timeout_cap = true;
                    return;
                }
                if (ev.has_rd && ev.rd != 0) {
                    regs[ev.rd] = ev.rd_val;
                }
                if (ev.is_store) {
                    next_store_fifo.push_back(StoreEntry{ev.st_word_addr, ev.st_mask, ev.st_wdata});
                }
                if (ev.is_branch) {
                    uint32_t idx = (ev.pc >> 1) & 0xfu;
                    bp[idx].valid = true;
                    bp[idx].tag = ev.pc;
                    bp[idx].target = ev.branch_target;
                    bp[idx].dir = ev.branch_taken;
                }
                // Update CRC
                crc = crc32_word(crc, ev.pc);
                crc = crc32_word(crc, ev.next_pc);
                crc = crc32_word(crc, ev.expanded);
                if (ev.has_data) {
                    crc = crc32_word(crc, ev.data_addr);
                    crc = crc32_word(crc, ev.data_val);
                }
                retired += 1;
                if (retired % CKPT_INTERVAL == 0) {
                    CheckpointRecord rec;
                    rec.core = core_id;
                    rec.idx = ckpt_idx++;
                    rec.delta = cycle - last_ckpt_cycle;
                    rec.crc = crc ^ 0xffffffffu;
                    last_ckpt_cycle = cycle;
                    records.push_back(rec);
                }
                next_ev = EventSlot{};
            }
        }

        // --- Stage 3: Execute & Issue ---
        bool redirect_now = false;
        uint32_t redirect_pc = 0;

        bool next_ex_valid = ex_valid;
        FetchEntry next_ex_fe = ex_fe;
        uint32_t next_ex_a = ex_a;
        uint32_t next_ex_b = ex_b;
        uint32_t next_ex_eff_addr = ex_eff_addr;
        bool next_ex_misaligned = ex_misaligned;
        bool next_mul_busy = mul_busy;
        uint32_t next_mul_rem_b = mul_rem_b;
        uint64_t next_mul_acc = mul_acc;
        uint64_t next_mul_shifted_a = mul_shifted_a;
        bool next_mul_negate = mul_negate;
        bool next_div_busy = div_busy;
        uint32_t next_div_iter = div_iter;
        bool next_ex_load_waiting = ex_load_waiting;
        bool next_ex_load_issued = ex_load_issued;
        uint8_t next_ex_load_fwd_mask = ex_load_fwd_mask;
        uint32_t next_ex_load_fwd_data = ex_load_fwd_data;

        bool ev_free_for_ex = !ev.valid;

        if (!halted) {
            if (ex_valid) {
                const auto& dec = ex_fe.dec;
                uint32_t pc = ex_fe.pc;
                uint32_t seq_pc = pc + dec.width;

                if (dec.kind == OpKind::ILLEGAL || ex_misaligned) {
                    // Trap -> redirect to PC 0, no retirement
                    next_ex_valid = false;
                    redirect_now = true;
                    redirect_pc = 0;
                } else if (dec.kind == OpKind::EBREAK) {
                    next_ex_valid = false;
                    halted = true;
                    redirect_now = true;
                    redirect_pc = 0;
                } else if (dec.kind == OpKind::MUL) {
                    if (mul_busy) {
                        // One shift-add step per cycle
                        if (mul_rem_b & 1u) next_mul_acc += mul_shifted_a;
                        next_mul_shifted_a <<= 1;
                        next_mul_rem_b >>= 1;
                        if (next_mul_rem_b == 0) {
                            next_mul_busy = false;
                        }
                    } else if (ev_free_for_ex) {
                        uint64_t prod = mul_negate ? (~mul_acc + 1ull) : mul_acc;
                        uint32_t res = (dec.funct3 == 0) ? static_cast<uint32_t>(prod)
                                                         : static_cast<uint32_t>(prod >> 32);
                        next_ev = EventSlot{};
                        next_ev.valid = true;
                        next_ev.pc = pc;
                        next_ev.next_pc = seq_pc;
                        next_ev.expanded = dec.expanded;
                        next_ev.has_rd = true;
                        next_ev.rd = dec.rd;
                        next_ev.rd_val = res;
                        next_ex_valid = false;
                    }
                } else if (dec.kind == OpKind::DIV) {
                    if (div_busy) {
                        next_div_iter -= 1;
                        if (next_div_iter == 0) next_div_busy = false;
                    } else if (ev_free_for_ex) {
                        uint32_t res = compute_div(dec.funct3, ex_a, ex_b);
                        next_ev = EventSlot{};
                        next_ev.valid = true;
                        next_ev.pc = pc;
                        next_ev.next_pc = seq_pc;
                        next_ev.expanded = dec.expanded;
                        next_ev.has_rd = true;
                        next_ev.rd = dec.rd;
                        next_ev.rd_val = res;
                        next_ex_valid = false;
                    }
                } else if (dec.kind == OpKind::FENCE || dec.kind == OpKind::FENCE_I) {
                    // Requires empty local store FIFO (and no held store)
                    if (next_store_fifo.empty() && !next_held_store_valid && ev_free_for_ex) {
                        next_ev = EventSlot{};
                        next_ev.valid = true;
                        next_ev.pc = pc;
                        next_ev.next_pc = seq_pc;
                        next_ev.expanded = dec.expanded;
                        next_ex_valid = false;
                        if (dec.kind == OpKind::FENCE_I) {
                            redirect_now = true;
                            redirect_pc = seq_pc;
                        }
                    }
                } else if (dec.kind == OpKind::LOAD) {
                    if (!ex_load_issued) {
                        uint8_t fmask = 0;
                        uint32_t fdata = 0;
                        lookup_store_fifo(ex_eff_addr & ~3u, fmask, fdata);
                        if (fmask == 0xfu) {
                            // Full-word local forwarding! Completes in 1 cycle!
                            if (ev_free_for_ex) {
                                uint32_t val = extract_load(fdata, ex_eff_addr & 3u, dec.funct3);
                                next_ev = EventSlot{};
                                next_ev.valid = true;
                                next_ev.pc = pc;
                                next_ev.next_pc = seq_pc;
                                next_ev.expanded = dec.expanded;
                                next_ev.has_rd = true;
                                next_ev.rd = dec.rd;
                                next_ev.rd_val = val;
                                next_ev.has_data = true;
                                next_ev.data_addr = ex_eff_addr;
                                next_ev.data_val = val;
                                next_ex_valid = false;
                            }
                        } else if (load_just_issued) {
                            next_ex_load_issued = true;
                            next_ex_load_waiting = true;
                            next_ex_load_fwd_mask = fmask;
                            next_ex_load_fwd_data = fdata;
                        }
                    } else if (got_read_resp && ev_free_for_ex) {
                        // Merge saved bytes over returned memory word
                        uint32_t merged = resp_rdata;
                        for (int i = 0; i < 4; ++i) {
                            if (ex_load_fwd_mask & (1u << i)) {
                                merged = (merged & ~(0xffu << (8 * i))) | (ex_load_fwd_data & (0xffu << (8 * i)));
                            }
                        }
                        uint32_t val = extract_load(merged, ex_eff_addr & 3u, dec.funct3);
                        next_ev = EventSlot{};
                        next_ev.valid = true;
                        next_ev.pc = pc;
                        next_ev.next_pc = seq_pc;
                        next_ev.expanded = dec.expanded;
                        next_ev.has_rd = true;
                        next_ev.rd = dec.rd;
                        next_ev.rd_val = val;
                        next_ev.has_data = true;
                        next_ev.data_addr = ex_eff_addr;
                        next_ev.data_val = val;
                        next_ex_valid = false;
                        next_ex_load_issued = false;
                        next_ex_load_waiting = false;
                    }
                } else if (dec.kind == OpKind::STORE) {
                    // Store enters event slot (then enters store_fifo at retire if space!)
                    if (ev_free_for_ex) {
                        uint32_t boff = ex_eff_addr & 3u;
                        uint8_t mask = 0;
                        uint32_t dval = 0;
                        if (dec.funct3 == 0) { mask = 0x1u << boff; dval = ex_b & 0xffu; }
                        else if (dec.funct3 == 1) { mask = 0x3u << boff; dval = ex_b & 0xffffu; }
                        else { mask = 0xfu; dval = ex_b; }
                        uint32_t wdata = dval << (8 * boff);
                        next_ev = EventSlot{};
                        next_ev.valid = true;
                        next_ev.pc = pc;
                        next_ev.next_pc = seq_pc;
                        next_ev.expanded = dec.expanded;
                        next_ev.is_store = true;
                        next_ev.has_data = true;
                        next_ev.data_addr = ex_eff_addr;
                        next_ev.data_val = dval;
                        next_ev.st_word_addr = ex_eff_addr & ~3u;
                        next_ev.st_mask = mask;
                        next_ev.st_wdata = wdata;
                        next_ex_valid = false;
                    }
                } else if (ev_free_for_ex) {
                    // ALU, BRANCH, JAL, JALR
                    next_ev = EventSlot{};
                    next_ev.valid = true;
                    next_ev.pc = pc;
                    next_ev.expanded = dec.expanded;
                    uint32_t actual_next = seq_pc;

                    if (dec.kind == OpKind::ALU) {
                        uint32_t res = compute_alu(dec, pc, ex_a, ex_b);
                        next_ev.has_rd = true;
                        next_ev.rd = dec.rd;
                        next_ev.rd_val = res;
                    } else if (dec.kind == OpKind::JAL) {
                        actual_next = pc + static_cast<uint32_t>(dec.imm);
                        next_ev.has_rd = true;
                        next_ev.rd = dec.rd;
                        next_ev.rd_val = seq_pc;
                    } else if (dec.kind == OpKind::JALR) {
                        actual_next = (ex_a + static_cast<uint32_t>(dec.imm)) & ~1u;
                        next_ev.has_rd = true;
                        next_ev.rd = dec.rd;
                        next_ev.rd_val = seq_pc;
                    } else if (dec.kind == OpKind::BRANCH) {
                        bool taken = compute_branch(dec.funct3, ex_a, ex_b);
                        uint32_t target = pc + static_cast<uint32_t>(dec.imm);
                        actual_next = taken ? target : seq_pc;
                        next_ev.is_branch = true;
                        next_ev.branch_taken = taken;
                        next_ev.branch_target = target;
                    }
                    next_ev.next_pc = actual_next;
                    if (actual_next != ex_fe.pred_next_pc) {
                        redirect_now = true;
                        redirect_pc = actual_next;
                    }
                    next_ex_valid = false;
                }
            } else {
                // Issue stage: pop from fetch_fifo into EX (when !ex_valid and !next_ev.valid)
                // Note: if ev retired this cycle, next_ev.valid is false and regs[] was ALREADY updated above so RAW forwarding works with 0 stall!
                // If ev stalled (e.g. store FIFO full), do not issue next instruction until ev retires!
                if (!next_ev.valid && !fetch_fifo.empty()) {
                    FetchEntry fe = next_fetch_fifo.front();
                    next_fetch_fifo.pop_front();
                    next_ex_valid = true;
                    next_ex_fe = fe;
                    next_ex_a = (fe.dec.rs1 == 0) ? 0u : regs[fe.dec.rs1];
                    next_ex_b = (fe.dec.rs2 == 0) ? 0u : regs[fe.dec.rs2];
                    next_ex_eff_addr = next_ex_a + static_cast<uint32_t>(fe.dec.imm);
                    next_ex_misaligned = false;
                    if (fe.dec.kind == OpKind::LOAD || fe.dec.kind == OpKind::STORE) {
                        if ((fe.dec.funct3 == 1 || fe.dec.funct3 == 5) && (next_ex_eff_addr & 1u)) {
                            next_ex_misaligned = true;
                        } else if (fe.dec.funct3 == 2 && (next_ex_eff_addr & 3u)) {
                            next_ex_misaligned = true;
                        }
                    }
                    next_ex_load_issued = false;
                    next_ex_load_waiting = false;
                    next_mul_busy = false;
                    next_div_busy = false;
                    if (fe.dec.kind == OpKind::MUL) {
                        next_mul_busy = true;
                        next_mul_acc = 0;
                        bool sa = (fe.dec.funct3 == 1 || fe.dec.funct3 == 2); // mulh, mulhsu
                        bool sb = (fe.dec.funct3 == 1);                       // mulh only!
                        int64_t va = sa ? static_cast<int64_t>(static_cast<int32_t>(next_ex_a))
                                        : static_cast<int64_t>(next_ex_a);
                        int64_t vb = sb ? static_cast<int64_t>(static_cast<int32_t>(next_ex_b))
                                        : static_cast<int64_t>(next_ex_b);
                        next_mul_negate = (va < 0) ^ (vb < 0);
                        uint64_t ua = (va < 0) ? static_cast<uint64_t>(-va) : static_cast<uint64_t>(va);
                        uint64_t ub = (vb < 0) ? static_cast<uint64_t>(-vb) : static_cast<uint64_t>(vb);
                        next_mul_shifted_a = ua;
                        next_mul_rem_b = static_cast<uint32_t>(ub);
                    } else if (fe.dec.kind == OpKind::DIV) {
                        next_div_busy = true;
                        next_div_iter = 32;
                    }
                }
            }
        }

        // --- Stage 1 & 2: Fetch ---
        if (!halted) {
            if (fetch_pending) {
                next_fetch_pending = false;
                next_fetch_pending_stale = false;
                if (!fetch_pending_stale && !redirect_now) {
                    if (fetch_pending_is_hi) {
                        uint16_t hi = static_cast<uint16_t>(fetch_pending_word & 0xffffu);
                        uint32_t inst32 = static_cast<uint32_t>(split_lo) | (static_cast<uint32_t>(hi) << 16);
                        FetchEntry fe;
                        fe.pc = split_pc;
                        fe.dec = decode_rv32(inst32, 4);
                        fe.pred_next_pc = predict_next_pc(fe.pc, fe.dec);
                        next_fetch_fifo.push_back(fe);
                        next_split_valid = false;
                        next_fetch_pc = fe.pred_next_pc;
                    } else {
                        uint16_t hw = (fetch_pending_pc & 2u)
                                          ? static_cast<uint16_t>(fetch_pending_word >> 16)
                                          : static_cast<uint16_t>(fetch_pending_word & 0xffffu);
                        if ((hw & 3u) != 3u) {
                            // Compact 2-byte instruction
                            FetchEntry fe;
                            fe.pc = fetch_pending_pc;
                            fe.dec = decode_compact(hw);
                            fe.pred_next_pc = predict_next_pc(fe.pc, fe.dec);
                            next_fetch_fifo.push_back(fe);
                            next_fetch_pc = fe.pred_next_pc;
                        } else if ((fetch_pending_pc & 2u) == 0u) {
                            // Aligned 4-byte instruction
                            FetchEntry fe;
                            fe.pc = fetch_pending_pc;
                            fe.dec = decode_rv32(fetch_pending_word, 4);
                            fe.pred_next_pc = predict_next_pc(fe.pc, fe.dec);
                            next_fetch_fifo.push_back(fe);
                            next_fetch_pc = fe.pred_next_pc;
                        } else {
                            // Unaligned 4-byte instruction: latch low halfword
                            next_split_valid = true;
                            next_split_pc = fetch_pending_pc;
                            next_split_lo = hw;
                        }
                    }
                }
            } else {
                // Independent fetch request launch (checked against pre-cycle fetch_fifo.size() < 4!)
                if (fetch_fifo.size() < 4) {
                    next_fetch_pending = true;
                    next_fetch_pending_stale = false;
                    if (split_valid) {
                        uint32_t next_word_pc = (split_pc + 2u);
                        next_fetch_pending_is_hi = true;
                        next_fetch_pending_pc = next_word_pc;
                        next_fetch_pending_word = imem[(next_word_pc >> 2) & (IMEM_WORDS - 1u)];
                    } else {
                        next_fetch_pending_is_hi = false;
                        next_fetch_pending_pc = fetch_pc;
                        next_fetch_pending_word = imem[(fetch_pc >> 2) & (IMEM_WORDS - 1u)];
                    }
                }
            }
        }

        if (redirect_now) {
            next_fetch_fifo.clear();
            next_split_valid = false;
            if (next_fetch_pending) next_fetch_pending_stale = true;
            next_fetch_pc = redirect_pc;
        }

        // Commit state
        fetch_fifo = std::move(next_fetch_fifo);
        fetch_pc = next_fetch_pc;
        split_valid = next_split_valid;
        split_pc = next_split_pc;
        split_lo = next_split_lo;
        fetch_pending = next_fetch_pending;
        fetch_pending_stale = next_fetch_pending_stale;
        fetch_pending_is_hi = next_fetch_pending_is_hi;
        fetch_pending_pc = next_fetch_pending_pc;
        fetch_pending_word = next_fetch_pending_word;

        ex_valid = next_ex_valid;
        ex_fe = next_ex_fe;
        ex_a = next_ex_a;
        ex_b = next_ex_b;
        ex_eff_addr = next_ex_eff_addr;
        ex_misaligned = next_ex_misaligned;
        mul_busy = next_mul_busy;
        mul_rem_b = next_mul_rem_b;
        mul_acc = next_mul_acc;
        mul_shifted_a = next_mul_shifted_a;
        mul_negate = next_mul_negate;
        div_busy = next_div_busy;
        div_iter = next_div_iter;
        ex_load_waiting = next_ex_load_waiting;
        ex_load_issued = next_ex_load_issued;
        ex_load_fwd_mask = next_ex_load_fwd_mask;
        ex_load_fwd_data = next_ex_load_fwd_data;

        ev = next_ev;
        store_fifo = std::move(next_store_fifo);
        held_store_valid = next_held_store_valid;
        held_store_req = next_held_store_req;
        read_in_flight = next_read_in_flight;
        read_src = next_read_src;
    }

    uint32_t predict_next_pc(uint32_t pc, const DecodedInst& dec) const {
        if (dec.kind == OpKind::BRANCH) {
            uint32_t idx = (pc >> 1) & 0xfu;
            const auto& e = bp[idx];
            if (e.valid && e.tag == pc && e.dir) {
                return e.target;
            }
        }
        return pc + dec.width;
    }

    static uint32_t compute_alu(const DecodedInst& d, uint32_t pc, uint32_t a, uint32_t b) {
        uint32_t op = d.expanded & 0x7fu;
        if (op == 0x37) return static_cast<uint32_t>(d.imm);
        if (op == 0x17) return pc + static_cast<uint32_t>(d.imm);
        uint32_t rhs = (op == 0x13) ? static_cast<uint32_t>(d.imm) : b;
        uint32_t sh = rhs & 31u;
        switch (d.funct3) {
            case 0: return (op == 0x33 && d.funct7 == 0x20) ? (a - rhs) : (a + rhs);
            case 1: return a << sh;
            case 2: return (static_cast<int32_t>(a) < static_cast<int32_t>(rhs)) ? 1u : 0u;
            case 3: return (a < rhs) ? 1u : 0u;
            case 4: return a ^ rhs;
            case 5: return (d.funct7 == 0x20) ? static_cast<uint32_t>(static_cast<int32_t>(a) >> sh) : (a >> sh);
            case 6: return a | rhs;
            case 7: return a & rhs;
            default: return 0;
        }
    }

    static bool compute_branch(uint8_t funct3, uint32_t a, uint32_t b) {
        switch (funct3) {
            case 0: return a == b;
            case 1: return a != b;
            case 4: return static_cast<int32_t>(a) < static_cast<int32_t>(b);
            case 5: return static_cast<int32_t>(a) >= static_cast<int32_t>(b);
            case 6: return a < b;
            case 7: return a >= b;
            default: return false;
        }
    }

    static uint32_t compute_div(uint8_t funct3, uint32_t a, uint32_t b) {
        if (funct3 == 4) { // div
            if (b == 0) return 0xffffffffu;
            int32_t sa = static_cast<int32_t>(a);
            int32_t sb = static_cast<int32_t>(b);
            if (sa == INT32_MIN && sb == -1) return static_cast<uint32_t>(INT32_MIN);
            return static_cast<uint32_t>(sa / sb);
        } else if (funct3 == 5) { // divu
            return (b == 0) ? 0xffffffffu : (a / b);
        } else if (funct3 == 6) { // rem
            if (b == 0) return a;
            int32_t sa = static_cast<int32_t>(a);
            int32_t sb = static_cast<int32_t>(b);
            if (sa == INT32_MIN && sb == -1) return 0u;
            return static_cast<uint32_t>(sa % sb);
        } else { // remu
            return (b == 0) ? a : (a % b);
        }
    }
};

} // namespace vp
