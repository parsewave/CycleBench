#include "sim_core.h"
#include <algorithm>
#include <cstdlib>

namespace vp {

static inline int32_t sext(uint32_t val, int bits) {
    uint32_t m = 1u << (bits - 1);
    return static_cast<int32_t>((val ^ m) - m);
}

static inline uint32_t bit_length_u32(uint32_t v) {
    if (v == 0) return 0;
    return 32u - static_cast<uint32_t>(__builtin_clz(v));
}

void Core::reset(int core_id) {
    id = core_id;
    imem.fill(0);
    regs.fill(0);
    retired = 0;
    ckpt_index = 0;
    last_ckpt_cycle = 0;
    crc_state = 0xffffffffu;
    halted = false;
    timeout_hit = false;

    fetch_pc = 0;
    imem_wait = false;
    imem_stale = false;
    imem_req_word_idx = 0;
    imem_resp_word = 0;
    split_valid = false;
    split_pc = 0;
    split_low_half = 0;
    decode_valid = false;
    decode_insn = DecodedInsn{};
    fifo.clear();
    bht.fill(BhtEntry{});

    exec_active = false;
    exec_insn = DecodedInsn{};
    exec_rem = 0;
    exec_wait_mem_resp = false;
    exec_wait_mem_send = false;
    exec_wait_fence = false;
    exec_eff_addr = 0;
    exec_word_addr = 0;
    exec_saved_mask = 0;
    exec_saved_data = 0;
    exec_result = 0;
    exec_actual_succ = 0;
    exec_cond_taken = false;
    exec_cond_target = 0;
    exec_trap = false;

    retire_valid = false;
    retire_insn = DecodedInsn{};
    retire_eff_addr = 0;
    retire_mem_operand = 0;
    retire_result = 0;
    retire_actual_succ = 0;
    retire_cond_taken = false;
    retire_cond_target = 0;
    retire_trap = false;
    retire_push_store = false;
    retire_store_entry = StoreFifoEntry{};

    store_fifo.clear();
    held_store_offer = false;
    held_store = StoreFifoEntry{};
    read_in_flight = false;
    read_resp_source = 0;
    read_resp_ready = false;
    read_resp_word = 0;
}

bool Core::has_pending_work() const {
    return !halted || !store_fifo.empty() || held_store_offer || read_in_flight;
}

bool Core::peek_wants_direct() const {
    // Halted core can still drain pending stores
    if (halted) {
        if (held_store_offer) return (held_store.word_addr >> 28) == 2u;
        if (!store_fifo.empty()) return (store_fifo.front().word_addr >> 28) == 2u;
        return false;
    }
    // Note: if retire_valid and !retire_trap and !ebreak and (push_store && size>=4), retire stalls (retired_this_cycle=false).
    // Even if retire_valid causes a retirement on this cycle, load won't execute from fifo on this cycle,
    // and newly pushed store isn't offered until next cycle.
    bool will_retire = retire_valid && !retire_trap && !retire_insn.ebreak && !(retire_push_store && store_fifo.size() >= 4);
    bool will_trap_or_halt = retire_valid && (retire_trap || retire_insn.ebreak);
    if (!will_retire && !will_trap_or_halt && !exec_active && !fifo.empty()) {
        const auto& insn = fifo.front();
        if (insn.is_load) {
            uint32_t addr = regs[insn.rs1] + static_cast<uint32_t>(insn.imm);
            if ((addr & (insn.mem_size - 1u)) == 0 && (addr >> 28) == 2u) {
                // Check full Store FIFO forwarding
                uint32_t waddr = addr & ~3u;
                uint8_t cov = 0;
                for (int idx = static_cast<int>(store_fifo.size()) - 1; idx >= 0; --idx) {
                    if (store_fifo[static_cast<size_t>(idx)].word_addr == waddr) {
                        cov |= store_fifo[static_cast<size_t>(idx)].mask;
                    }
                }
                if (cov != 0xfu && !held_store_offer) return true;
            }
        }
    }
    if (exec_active && exec_wait_mem_send) {
        if (!held_store_offer && (exec_eff_addr >> 28) == 2u) return true;
    }
    if (held_store_offer) {
        return (held_store.word_addr >> 28) == 2u;
    }
    if (!store_fifo.empty() && !(exec_active && exec_wait_mem_send)) {
        return (store_fifo.front().word_addr >> 28) == 2u;
    }
    return false;
}

void Core::crc_feed(uint32_t w) {
    uint32_t s = crc_state;
    for (int b = 0; b < 4; ++b) {
        s ^= (w >> (8 * b)) & 0xffu;
        for (int k = 0; k < 8; ++k) {
            if (s & 1u) s = (s >> 1) ^ 0xedb88320u;
            else s >>= 1;
        }
    }
    crc_state = s;
}

DecodedInsn Core::decode_half(uint32_t pc, uint16_t hw) {
    uint32_t q = hw & 3u;
    uint32_t f3 = (hw >> 13) & 7u;
    uint32_t expanded = 0;
    bool ok = false;

    if (q == 1u) {
        if (f3 == 0u) { // c.addi / c.nop
            uint32_t d = (hw >> 7) & 0x1fu;
            uint32_t u = ((hw >> 7) & 0x20u) | ((hw >> 2) & 0x1fu);
            int32_t imm = sext(u, 6);
            if (d == 0 || imm == 0) {
                expanded = 0x00000013u; // hint / c.nop
            } else {
                expanded = ((static_cast<uint32_t>(imm) & 0xfffu) << 20) | (d << 15) | (d << 7) | 0x13u;
            }
            ok = true;
        } else if (f3 == 2u) { // c.li
            uint32_t d = (hw >> 7) & 0x1fu;
            uint32_t u = ((hw >> 7) & 0x20u) | ((hw >> 2) & 0x1fu);
            int32_t imm = sext(u, 6);
            if (d == 0) {
                expanded = 0x00000013u; // hint
            } else {
                expanded = ((static_cast<uint32_t>(imm) & 0xfffu) << 20) | (d << 7) | 0x13u;
            }
            ok = true;
        } else if (f3 == 5u) { // c.j
            uint32_t u = ((hw >> 1) & 0x800u) | ((hw << 2) & 0x400u) |
                         ((hw >> 1) & 0x300u) | ((hw << 1) & 0x80u) |
                         ((hw >> 1) & 0x40u)  | ((hw << 3) & 0x20u) |
                         ((hw >> 7) & 0x10u)  | ((hw >> 2) & 0xeu);
            int32_t imm = sext(u, 12);
            uint32_t d = static_cast<uint32_t>(imm);
            expanded = ((d & 0x100000u) << 11) | ((d & 0x7feu) << 20) |
                       ((d & 0x800u) << 9) | (d & 0xff000u) | 0x6fu;
            ok = true;
        } else if (f3 == 6u || f3 == 7u) { // c.beqz / c.bnez
            uint32_t rs1 = 8u + ((hw >> 7) & 7u);
            uint32_t u = ((hw >> 4) & 0x100u) | ((hw << 1) & 0xc0u) |
                         ((hw << 3) & 0x20u)  | ((hw >> 7) & 0x18u) |
                         ((hw >> 2) & 0x6u);
            int32_t imm = sext(u, 9);
            uint32_t d = static_cast<uint32_t>(imm);
            uint32_t bf3 = (f3 == 6u) ? 0u : 1u;
            expanded = ((d & 0x1000u) << 19) | ((d & 0x7e0u) << 20) |
                       (rs1 << 15) | (bf3 << 12) | ((d & 0x1eu) << 7) |
                       ((d & 0x800u) >> 4) | 0x63u;
            ok = true;
        }
    } else if (q == 2u) {
        if (f3 == 4u && ((hw >> 12) & 1u) == 0u) { // c.mv
            uint32_t d = (hw >> 7) & 0x1fu;
            uint32_t b = (hw >> 2) & 0x1fu;
            if (b != 0) {
                expanded = (d == 0) ? 0x00000013u : ((b << 20) | (d << 7) | 0x33u);
                ok = true;
            }
        } else if (f3 == 4u && ((hw >> 12) & 1u) == 1u) { // c.add
            uint32_t d = (hw >> 7) & 0x1fu;
            uint32_t b = (hw >> 2) & 0x1fu;
            if (b != 0) {
                expanded = (d == 0) ? 0x00000013u : ((b << 20) | (d << 15) | (d << 7) | 0x33u);
                ok = true;
            }
        }
    } else if (q == 0u) {
        if (f3 == 2u) { // c.lw
            uint32_t d = 8u + ((hw >> 2) & 7u);
            uint32_t a = 8u + ((hw >> 7) & 7u);
            uint32_t off = ((hw >> 7) & 0x38u) | ((hw >> 4) & 0x4u) | ((hw << 1) & 0x40u);
            expanded = (off << 20) | (a << 15) | (2u << 12) | (d << 7) | 0x03u;
            ok = true;
        } else if (f3 == 6u) { // c.sw
            uint32_t b = 8u + ((hw >> 2) & 7u);
            uint32_t a = 8u + ((hw >> 7) & 7u);
            uint32_t off = ((hw >> 7) & 0x38u) | ((hw >> 4) & 0x4u) | ((hw << 1) & 0x40u);
            expanded = ((off >> 5) << 25) | (b << 20) | (a << 15) | (2u << 12) | ((off & 0x1fu) << 7) | 0x23u;
            ok = true;
        }
    }

    if (!ok) {
        DecodedInsn ins{};
        ins.pc = pc;
        ins.width = 2;
        ins.raw_encoding = hw;
        ins.illegal = true;
        return ins;
    }

    DecodedInsn ins = decode_full(pc, expanded);
    ins.width = 2;
    return ins;
}

DecodedInsn Core::decode_full(uint32_t pc, uint32_t raw) {
    DecodedInsn ins{};
    ins.pc = pc;
    ins.width = 4;
    ins.raw_encoding = raw;
    ins.opcode = raw & 0x7fu;
    ins.rd = (raw >> 7) & 0x1fu;
    ins.funct3 = (raw >> 12) & 7u;
    ins.rs1 = (raw >> 15) & 0x1fu;
    ins.rs2 = (raw >> 20) & 0x1fu;
    ins.funct7 = (raw >> 25) & 0x7fu;

    switch (ins.opcode) {
        case 0x37: // lui
        case 0x17: // auipc
            ins.imm = static_cast<int32_t>(raw & 0xfffff000u);
            return ins;
        case 0x6f: { // jal
            uint32_t u = ((raw >> 11) & 0x100000u) | (raw & 0xff000u) |
                         ((raw >> 9) & 0x800u) | ((raw >> 20) & 0x7feu);
            ins.imm = sext(u, 21);
            ins.is_jal = true;
            return ins;
        }
        case 0x67: // jalr
            if (ins.funct3 != 0) { ins.illegal = true; return ins; }
            ins.imm = sext(raw >> 20, 12);
            ins.is_jalr = true;
            return ins;
        case 0x63: { // branch
            if (ins.funct3 == 2 || ins.funct3 == 3) { ins.illegal = true; return ins; }
            uint32_t u = ((raw >> 19) & 0x1000u) | ((raw << 4) & 0x800u) |
                         ((raw >> 20) & 0x7e0u) | ((raw >> 7) & 0x1eu);
            ins.imm = sext(u, 13);
            ins.is_cond = true;
            return ins;
        }
        case 0x03: // load
            if (ins.funct3 == 3 || ins.funct3 > 5) { ins.illegal = true; return ins; }
            ins.imm = sext(raw >> 20, 12);
            ins.is_load = true;
            ins.mem_size = static_cast<uint8_t>(1u << (ins.funct3 & 3u));
            ins.mem_unsigned = (ins.funct3 & 4u) != 0;
            return ins;
        case 0x23: { // store
            if (ins.funct3 > 2) { ins.illegal = true; return ins; }
            uint32_t u = ((raw >> 25) << 5) | ((raw >> 7) & 0x1fu);
            ins.imm = sext(u, 12);
            ins.is_store = true;
            ins.mem_size = static_cast<uint8_t>(1u << ins.funct3);
            return ins;
        }
        case 0x13: // OP-IMM
            if (ins.funct3 == 1) {
                if (ins.funct7 != 0) { ins.illegal = true; return ins; }
                ins.imm = static_cast<int32_t>(ins.rs2);
            } else if (ins.funct3 == 5) {
                if (ins.funct7 != 0 && ins.funct7 != 0x20) { ins.illegal = true; return ins; }
                ins.imm = static_cast<int32_t>(ins.rs2);
            } else {
                ins.imm = sext(raw >> 20, 12);
            }
            return ins;
        case 0x33: // OP
            if (ins.funct7 != 0 && ins.funct7 != 0x01 &&
                !(ins.funct7 == 0x20 && (ins.funct3 == 0 || ins.funct3 == 5))) {
                ins.illegal = true;
            }
            return ins;
        case 0x0f: // FENCE / FENCE.I
            if (raw == 0x0ff0000fu || (ins.funct3 == 0 && ins.rd == 0 && ins.rs1 == 0)) {
                ins.fence = true;
            } else if (raw == 0x0000100fu || (ins.funct3 == 1 && ins.rd == 0 && ins.rs1 == 0)) {
                ins.fence_i = true;
            } else {
                ins.illegal = true;
            }
            return ins;
        case 0x73: // EBREAK
            if (raw == 0x00100073u) {
                ins.ebreak = true;
            } else {
                ins.illegal = true;
            }
            return ins;
        default:
            ins.illegal = true;
            return ins;
    }
}

void Core::finish_load(uint32_t mem_word) {
    // Merge saved bytes from Store FIFO over mem_word
    uint32_t merged = mem_word;
    for (int b = 0; b < 4; ++b) {
        if ((exec_saved_mask >> b) & 1u) {
            uint32_t shift = static_cast<uint32_t>(b * 8);
            merged = (merged & ~(0xffu << shift)) | (exec_saved_data & (0xffu << shift));
        }
    }
    uint32_t boff = exec_eff_addr & 3u;
    uint32_t raw_val = merged >> (boff * 8);
    uint32_t ext_val = 0;
    if (exec_insn.mem_size == 1) {
        uint32_t v = raw_val & 0xffu;
        ext_val = exec_insn.mem_unsigned ? v : static_cast<uint32_t>(sext(v, 8));
    } else if (exec_insn.mem_size == 2) {
        uint32_t v = raw_val & 0xffffu;
        ext_val = exec_insn.mem_unsigned ? v : static_cast<uint32_t>(sext(v, 16));
    } else {
        ext_val = raw_val;
    }
    exec_result = ext_val;
    retire_mem_operand = ext_val;
}

void Core::start_execute(const DecodedInsn& insn, MemSystemIf& mem) {
    exec_active = true;
    exec_insn = insn;
    exec_rem = 1;
    exec_wait_mem_resp = false;
    exec_wait_mem_send = false;
    exec_wait_fence = false;
    exec_eff_addr = 0;
    exec_word_addr = 0;
    exec_saved_mask = 0;
    exec_saved_data = 0;
    exec_result = 0;
    exec_actual_succ = insn.pc + insn.width;
    exec_cond_taken = false;
    exec_cond_target = 0;
    exec_trap = false;

    if (insn.illegal) {
        exec_trap = true;
        return;
    }
    if (insn.ebreak) {
        return;
    }

    uint32_t a = regs[insn.rs1];
    uint32_t b = regs[insn.rs2];

    if (insn.fence || insn.fence_i) {
        if (!store_fifo.empty() || held_store_offer) {
            exec_wait_fence = true;
            exec_rem = 0;
        }
        return;
    }

    if (insn.opcode == 0x37) { // lui
        exec_result = static_cast<uint32_t>(insn.imm);
    } else if (insn.opcode == 0x17) { // auipc
        exec_result = insn.pc + static_cast<uint32_t>(insn.imm);
    } else if (insn.is_jal) {
        exec_result = insn.pc + insn.width;
        exec_actual_succ = insn.pc + static_cast<uint32_t>(insn.imm);
    } else if (insn.is_jalr) {
        exec_result = insn.pc + insn.width;
        exec_actual_succ = (a + static_cast<uint32_t>(insn.imm)) & ~1u;
    } else if (insn.is_cond) {
        bool taken = false;
        int32_t sa = static_cast<int32_t>(a);
        int32_t sb = static_cast<int32_t>(b);
        switch (insn.funct3) {
            case 0: taken = (a == b); break;
            case 1: taken = (a != b); break;
            case 4: taken = (sa < sb); break;
            case 5: taken = (sa >= sb); break;
            case 6: taken = (a < b); break;
            case 7: taken = (a >= b); break;
        }
        exec_cond_taken = taken;
        exec_cond_target = insn.pc + static_cast<uint32_t>(insn.imm);
        exec_actual_succ = taken ? exec_cond_target : (insn.pc + insn.width);
    } else if (insn.opcode == 0x13) {
        uint32_t uimm = static_cast<uint32_t>(insn.imm);
        int32_t sa = static_cast<int32_t>(a);
        switch (insn.funct3) {
            case 0: exec_result = a + uimm; break;
            case 1: exec_result = a << (uimm & 31u); break;
            case 2: exec_result = (sa < insn.imm) ? 1u : 0u; break;
            case 3: exec_result = (a < uimm) ? 1u : 0u; break;
            case 4: exec_result = a ^ uimm; break;
            case 5: exec_result = (insn.funct7 == 0x20) ? static_cast<uint32_t>(sa >> (uimm & 31u)) : (a >> (uimm & 31u)); break;
            case 6: exec_result = a | uimm; break;
            case 7: exec_result = a & uimm; break;
        }
    } else if (insn.opcode == 0x33) {
        if (insn.funct7 == 0x01) {
            if (insn.funct3 < 4) { // MUL*
                uint32_t mag = 0;
                if (insn.funct3 == 1) { // mulh: signed magnitude of rs2
                    int64_t sb = static_cast<int32_t>(b);
                    mag = static_cast<uint32_t>(sb < 0 ? -sb : sb);
                } else {
                    mag = b;
                }
                uint32_t bl = bit_length_u32(mag);
                exec_rem = 1u + (bl > 1u ? bl : 1u);
                int64_t sa = static_cast<int32_t>(a);
                int64_t sb = static_cast<int32_t>(b);
                uint64_t ua = a;
                uint64_t ub = b;
                switch (insn.funct3) {
                    case 0: exec_result = static_cast<uint32_t>(ua * ub); break;
                    case 1: exec_result = static_cast<uint32_t>(static_cast<uint64_t>(sa * sb) >> 32); break;
                    case 2: exec_result = static_cast<uint32_t>(static_cast<uint64_t>(sa * static_cast<int64_t>(ub)) >> 32); break;
                    case 3: exec_result = static_cast<uint32_t>((ua * ub) >> 32); break;
                }
            } else { // DIV / REM
                exec_rem = 33;
                int32_t sa = static_cast<int32_t>(a);
                int32_t sb = static_cast<int32_t>(b);
                switch (insn.funct3) {
                    case 4:
                        if (b == 0) exec_result = 0xffffffffu;
                        else if (sa == INT32_MIN && sb == -1) exec_result = static_cast<uint32_t>(INT32_MIN);
                        else exec_result = static_cast<uint32_t>(sa / sb);
                        break;
                    case 5:
                        exec_result = (b == 0) ? 0xffffffffu : (a / b);
                        break;
                    case 6:
                        if (b == 0) exec_result = a;
                        else if (sa == INT32_MIN && sb == -1) exec_result = 0u;
                        else exec_result = static_cast<uint32_t>(sa % sb);
                        break;
                    case 7:
                        exec_result = (b == 0) ? a : (a % b);
                        break;
                }
            }
        } else {
            int32_t sa = static_cast<int32_t>(a);
            int32_t sb = static_cast<int32_t>(b);
            switch (insn.funct3) {
                case 0: exec_result = (insn.funct7 == 0x20) ? (a - b) : (a + b); break;
                case 1: exec_result = a << (b & 31u); break;
                case 2: exec_result = (sa < sb) ? 1u : 0u; break;
                case 3: exec_result = (a < b) ? 1u : 0u; break;
                case 4: exec_result = a ^ b; break;
                case 5: exec_result = (insn.funct7 == 0x20) ? static_cast<uint32_t>(sa >> (b & 31u)) : (a >> (b & 31u)); break;
                case 6: exec_result = a | b; break;
                case 7: exec_result = a & b; break;
            }
        }
    } else if (insn.is_load || insn.is_store) {
        uint32_t addr = a + static_cast<uint32_t>(insn.imm);
        if ((addr & (insn.mem_size - 1u)) != 0) {
            exec_trap = true;
            return;
        }
        exec_eff_addr = addr;
        exec_word_addr = addr & ~3u;
        uint32_t region = addr >> 28;
        if (insn.is_store) {
            uint32_t val = b;
            uint32_t boff = addr & 3u;
            uint8_t mask = 0;
            uint32_t masked_val = 0;
            if (insn.mem_size == 1) {
                masked_val = val & 0xffu;
                mask = static_cast<uint8_t>(1u << boff);
            } else if (insn.mem_size == 2) {
                masked_val = val & 0xffffu;
                mask = static_cast<uint8_t>(3u << boff);
            } else {
                masked_val = val;
                mask = 0xfu;
            }
            retire_eff_addr = addr;
            retire_mem_operand = masked_val;
            if (region == 1u || region == 2u) {
                retire_push_store = true;
                retire_store_entry = StoreFifoEntry{exec_word_addr, mask, masked_val << (boff * 8)};
            } else {
                retire_push_store = false;
            }
        } else { // LOAD
            retire_eff_addr = addr;
            if (region != 1u && region != 2u) {
                exec_result = 0;
                retire_mem_operand = 0;
                return;
            }
            // Check local Store FIFO newest to oldest for matching word_addr
            uint8_t cov_mask = 0;
            uint32_t cov_data = 0;
            for (int idx = static_cast<int>(store_fifo.size()) - 1; idx >= 0; --idx) {
                const auto& e = store_fifo[static_cast<size_t>(idx)];
                if (e.word_addr == exec_word_addr) {
                    uint8_t new_bits = static_cast<uint8_t>(e.mask & ~cov_mask);
                    for (int lane = 0; lane < 4; ++lane) {
                        if ((new_bits >> lane) & 1u) {
                            uint32_t sh = static_cast<uint32_t>(lane * 8);
                            cov_data |= e.data & (0xffu << sh);
                        }
                    }
                    cov_mask |= new_bits;
                }
            }
            exec_saved_mask = cov_mask;
            exec_saved_data = cov_data;
            if (cov_mask == 0xfu) {
                // Local forwarding of full aligned word!
                finish_load(0);
                return;
            }
            // Need downstream read!
            exec_rem = 0;
            if (!held_store_offer && mem.can_accept_req(id, exec_word_addr) && mem.send_read(id, exec_word_addr)) {
                read_in_flight = true;
                read_resp_source = static_cast<uint8_t>(region);
                exec_wait_mem_resp = true;
            } else {
                exec_wait_mem_send = true;
            }
        }
    }
}

void Core::tick(uint32_t cycle, MemSystemIf& mem, std::vector<CheckpointRecord>& records) {
    if (halted && store_fifo.empty() && !held_store_offer && !read_in_flight) {
        return;
    }

    // Poll downstream read response first so it's visible this cycle
    bool read_freed_cache_port = false;
    if (read_in_flight) {
        uint32_t w = 0;
        if (mem.poll_read_resp(id, w)) {
            if (read_resp_source == 1u) {
                read_freed_cache_port = true;
            }
            read_in_flight = false;
            read_resp_ready = true;
            read_resp_word = w;
        }
    }

    // 1. Retire stage
    bool retired_this_cycle = false;
    bool stalled_retire_store = false;
    bool pushed_store_this_cycle = false;
    if (retire_valid && !halted) {
        if (retire_trap) {
            retire_valid = false;
            retired_this_cycle = true;
            fifo.clear();
            decode_valid = false;
            split_valid = false;
            if (imem_wait) imem_stale = true;
            fetch_pc = 0;
        } else if (retire_insn.ebreak) {
            retire_valid = false;
            retired_this_cycle = true;
            halted = true;
            fifo.clear();
            decode_valid = false;
            split_valid = false;
            if (imem_wait) imem_stale = true;
        } else if (retire_push_store && store_fifo.size() >= 4) {
            // Stall retirement until space in Store FIFO!
            stalled_retire_store = true;
        } else {
            // Normal retirement
            if (retired >= 8192) {
                timeout_hit = true;
                halted = true;
                retire_valid = false;
                return;
            }
            retired++;
            if (retire_insn.rd != 0 && !retire_insn.is_store && !retire_insn.is_cond &&
                !retire_insn.fence && !retire_insn.fence_i) {
                regs[retire_insn.rd] = retire_result;
            }
            if (retire_push_store) {
                store_fifo.push_back(retire_store_entry);
                retire_push_store = false;
                pushed_store_this_cycle = true;
            }

            // Update CRC
            crc_feed(retire_insn.pc);
            crc_feed(retire_actual_succ);
            crc_feed(retire_insn.raw_encoding);
            if (retire_insn.is_load || retire_insn.is_store) {
                crc_feed(retire_eff_addr);
                crc_feed(retire_mem_operand);
            }

            if ((retired & 255u) == 0) {
                CheckpointRecord rec{};
                rec.core = static_cast<uint32_t>(id);
                rec.index = ckpt_index++;
                rec.delta = cycle - last_ckpt_cycle;
                rec.crc = crc_state ^ 0xffffffffu;
                last_ckpt_cycle = cycle;
                records.push_back(rec);
            }

            // Train conditional BHT
            if (retire_insn.is_cond) {
                uint32_t idx = (retire_insn.pc >> 1) & 0xfu;
                bht[idx] = BhtEntry{true, retire_insn.pc, retire_cond_target, retire_cond_taken};
            }

            // Redirect on fence.i or successor mismatch
            if (retire_insn.fence_i || retire_actual_succ != retire_insn.pred_succ) {
                fifo.clear();
                decode_valid = false;
                split_valid = false;
                if (imem_wait) imem_stale = true;
                fetch_pc = retire_actual_succ;
            }

            retire_valid = false;
            retired_this_cycle = true;
        }
    }

    if (halted) {
        // Still drain posted stores even after ebreak!
        if (held_store_offer) {
            if (mem.can_accept_req(id, held_store.word_addr) && mem.send_write(id, held_store.word_addr, held_store.mask, held_store.data)) {
                held_store_offer = false;
                store_fifo.erase(store_fifo.begin());
            }
        } else if (!store_fifo.empty()) {
            const auto& front = store_fifo.front();
            if (mem.can_accept_req(id, front.word_addr) && mem.send_write(id, front.word_addr, front.mask, front.data)) {
                store_fifo.erase(store_fifo.begin());
            } else {
                held_store_offer = true;
                held_store = front;
            }
        }
        return;
    }

    // 2. Data port arbitration & Execute advance
    bool data_port_used_by_load = false;

    if (!retired_this_cycle && !stalled_retire_store && !exec_active && !retire_valid) {
        if (!fifo.empty()) {
            DecodedInsn insn = fifo.front();
            fifo.erase(fifo.begin());
            start_execute(insn, mem);
            if (exec_wait_mem_resp && !exec_wait_mem_send) {
                data_port_used_by_load = true;
            }
        }
    } else if (exec_active) {
        if (exec_wait_fence) {
            if (store_fifo.empty() && !held_store_offer) {
                exec_wait_fence = false;
                exec_rem = 1; // retires next cycle
            }
        } else if (exec_wait_mem_send) {
            if (!held_store_offer && mem.can_accept_req(id, exec_word_addr) && mem.send_read(id, exec_word_addr)) {
                exec_wait_mem_send = false;
                exec_wait_mem_resp = true;
                read_in_flight = true;
                read_resp_source = static_cast<uint8_t>(exec_eff_addr >> 28);
                data_port_used_by_load = true;
            }
        } else if (exec_wait_mem_resp) {
            if (read_resp_ready) {
                read_resp_ready = false;
                exec_wait_mem_resp = false;
                finish_load(read_resp_word);
                exec_rem = 1; // moves to retire at end of this cycle!
            }
        }
    }

    // Drain Store FIFO head if Data Port was not used by a load
    // Do not offer an entry pushed on this exact cycle (it becomes available next cycle)
    // Also do not immediately send a cached store on the same cycle a cached read freed cache_port[id]
    bool can_offer_new_store = !store_fifo.empty() && !(pushed_store_this_cycle && store_fifo.size() == 1);
    if (!data_port_used_by_load) {
        if (held_store_offer) {
            bool blocked_by_freed_cache = read_freed_cache_port && ((held_store.word_addr >> 28) == 1u);
            if (!blocked_by_freed_cache && mem.can_accept_req(id, held_store.word_addr) && mem.send_write(id, held_store.word_addr, held_store.mask, held_store.data)) {
                held_store_offer = false;
                store_fifo.erase(store_fifo.begin());
            }
        } else if (can_offer_new_store && !(exec_active && exec_wait_mem_send)) {
            const auto& front = store_fifo.front();
            bool blocked_by_freed_cache = read_freed_cache_port && ((front.word_addr >> 28) == 1u);
            if (!blocked_by_freed_cache && mem.can_accept_req(id, front.word_addr) && mem.send_write(id, front.word_addr, front.mask, front.data)) {
                store_fifo.erase(store_fifo.begin());
            } else {
                held_store_offer = true;
                held_store = front;
            }
        }
    }

    // Re-check fence after Store FIFO drain on the same cycle
    if (exec_active && exec_wait_fence) {
        if (store_fifo.empty() && !held_store_offer) {
            exec_wait_fence = false;
            exec_rem = 0;
        }
    }

    // Decrement exec_rem and move to Retire
    if (exec_active && !exec_wait_fence && !exec_wait_mem_send && !exec_wait_mem_resp) {
        if (exec_rem > 0) exec_rem--;
        if (exec_rem == 0) {
            retire_valid = true;
            retire_insn = exec_insn;
            retire_result = exec_result;
            retire_actual_succ = exec_actual_succ;
            retire_cond_taken = exec_cond_taken;
            retire_cond_target = exec_cond_target;
            retire_trap = exec_trap;
            exec_active = false;
        }
    }

    // 3. Decode -> FIFO
    if (decode_valid) {
        fifo.push_back(decode_insn);
        decode_valid = false;
    }

    // 4. IMEM response arrival
    bool imem_just_finished = false;
    if (imem_wait) {
        imem_wait = false;
        imem_just_finished = true;
        if (imem_stale) {
            imem_stale = false;
        } else {
            uint32_t word = imem[imem_req_word_idx];
            if (split_valid) {
                uint32_t raw = static_cast<uint32_t>(split_low_half) | ((word & 0xffffu) << 16);
                DecodedInsn insn = decode_full(split_pc, raw);
                split_valid = false;
                uint32_t pred = split_pc + 4u;
                if (insn.is_cond) {
                    uint32_t idx = (split_pc >> 1) & 0xfu;
                    if (bht[idx].valid && bht[idx].tag == split_pc && bht[idx].taken) {
                        pred = bht[idx].target;
                    }
                }
                insn.pred_succ = pred;
                decode_insn = insn;
                decode_valid = true;
                fetch_pc = pred;
            } else {
                uint16_t hw = ((fetch_pc & 2u) != 0)
                                  ? static_cast<uint16_t>(word >> 16)
                                  : static_cast<uint16_t>(word & 0xffffu);
                if ((hw & 3u) == 3u) {
                    if ((fetch_pc & 2u) != 0) {
                        split_valid = true;
                        split_pc = fetch_pc;
                        split_low_half = hw;
                        fetch_pc = (fetch_pc & ~3u) + 4u;
                    } else {
                        DecodedInsn insn = decode_full(fetch_pc, word);
                        uint32_t pred = fetch_pc + 4u;
                        if (insn.is_cond) {
                            uint32_t idx = (fetch_pc >> 1) & 0xfu;
                            if (bht[idx].valid && bht[idx].tag == fetch_pc && bht[idx].taken) {
                                pred = bht[idx].target;
                            }
                        }
                        insn.pred_succ = pred;
                        decode_insn = insn;
                        decode_valid = true;
                        fetch_pc = pred;
                    }
                } else {
                    DecodedInsn insn = decode_half(fetch_pc, hw);
                    uint32_t pred = fetch_pc + 2u;
                    if (insn.is_cond) {
                        uint32_t idx = (fetch_pc >> 1) & 0xfu;
                        if (bht[idx].valid && bht[idx].tag == fetch_pc && bht[idx].taken) {
                            pred = bht[idx].target;
                        }
                    }
                    insn.pred_succ = pred;
                    decode_insn = insn;
                    decode_valid = true;
                    fetch_pc = pred;
                }
            }
        }
    }

    // 5. Fetch issue
    if (!imem_just_finished && !imem_wait && !decode_valid && fifo.size() < 4) {
        imem_req_word_idx = (fetch_pc >> 2) & 0xfffu;
        imem_wait = true;
    }
}

} // namespace vp
