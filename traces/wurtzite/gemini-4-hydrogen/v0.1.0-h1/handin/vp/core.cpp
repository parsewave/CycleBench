#include "core.h"

namespace vp {

void Core::reset(int core_id) {
    id = core_id;
    imem.fill(0);
    regs.fill(0);
    crc = 0xffffffffu;
    retired = 0;
    ckpt_idx = 0;
    last_ckpt_cycle = 0;
    halted = false;

    fetch_pc = 0;
    pending_fetch = false;
    fetch_stale = false;
    fetch_resp_word = 0;
    split_valid = false;
    split_half = 0;
    split_pc = 0;
    fifo.clear();
    for (auto& e : bht) e = BhtEntry{};

    exec_active = false;
    exec_item = FifoItem{};
    exec_rem = 0;
    exec_rs1_val = 0;
    exec_rs2_val = 0;
    exec_eff_addr = 0;
    exec_result = 0;
    exec_npc = 0;
    exec_misaligned = false;
    exec_mem_started = false;

    store_fifo.clear();
    held_store_valid = false;
    held_store = StoreEntry{};
    held_store_offered_cache = false;
    held_store_offered_direct = false;

    load_waiting_port = false;
    load_waiting_cache = false;
    load_waiting_direct = false;
    load_word_addr = 0;
    load_fwd_mask = 0;
    load_fwd_data = 0;

    read_in_flight = false;
    read_source = 0;
    read_data_ready = false;
    read_mem_word = 0;

    cached_write_resp = false;
}

uint32_t Core::execute_alu(const DecodedInsn& d, uint32_t pc, uint32_t a, uint32_t b) {
    uint32_t imm = static_cast<uint32_t>(d.imm);
    switch (d.opcode) {
    case 0x37: return imm; // lui
    case 0x17: return pc + imm; // auipc
    case 0x13: // OP-IMM
        switch (d.funct3) {
        case 0: return a + imm;
        case 1: return a << (imm & 31u);
        case 2: return (static_cast<int32_t>(a) < d.imm) ? 1u : 0u;
        case 3: return (a < imm) ? 1u : 0u;
        case 4: return a ^ imm;
        case 5:
            if (d.funct7 == 0x20u) return static_cast<uint32_t>(static_cast<int32_t>(a) >> (imm & 31u));
            return a >> (imm & 31u);
        case 6: return a | imm;
        case 7: return a & imm;
        default: return 0;
        }
    case 0x33: // OP
        switch (d.funct3) {
        case 0: return (d.funct7 == 0x20u) ? (a - b) : (a + b);
        case 1: return a << (b & 31u);
        case 2: return (static_cast<int32_t>(a) < static_cast<int32_t>(b)) ? 1u : 0u;
        case 3: return (a < b) ? 1u : 0u;
        case 4: return a ^ b;
        case 5:
            if (d.funct7 == 0x20u) return static_cast<uint32_t>(static_cast<int32_t>(a) >> (b & 31u));
            return a >> (b & 31u);
        case 6: return a | b;
        case 7: return a & b;
        default: return 0;
        }
    default: return 0;
    }
}

uint32_t Core::execute_mul(const DecodedInsn& d, uint32_t a, uint32_t b) {
    switch (d.funct3) {
    case 0: return static_cast<uint32_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
    case 1: {
        int64_t p = static_cast<int64_t>(static_cast<int32_t>(a)) *
                    static_cast<int64_t>(static_cast<int32_t>(b));
        return static_cast<uint32_t>(static_cast<uint64_t>(p) >> 32);
    }
    case 2: {
        int64_t sa = static_cast<int64_t>(static_cast<int32_t>(a));
        // Signed x Unsigned 64-bit product high half
        uint64_t ua = static_cast<uint64_t>(sa);
        uint64_t ub = static_cast<uint64_t>(b);
        uint64_t p = ua * ub;
        if (sa < 0) p -= (ub << 32);
        return static_cast<uint32_t>(p >> 32);
    }
    case 3: {
        uint64_t p = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
        return static_cast<uint32_t>(p >> 32);
    }
    default: return 0;
    }
}

uint32_t Core::execute_div(const DecodedInsn& d, uint32_t a, uint32_t b) {
    switch (d.funct3) {
    case 4: { // div
        int32_t sa = static_cast<int32_t>(a);
        int32_t sb = static_cast<int32_t>(b);
        if (sb == 0) return 0xffffffffu;
        if (sa == INT32_MIN && sb == -1) return static_cast<uint32_t>(INT32_MIN);
        return static_cast<uint32_t>(sa / sb);
    }
    case 5: { // divu
        if (b == 0) return 0xffffffffu;
        return a / b;
    }
    case 6: { // rem
        int32_t sa = static_cast<int32_t>(a);
        int32_t sb = static_cast<int32_t>(b);
        if (sb == 0) return a;
        if (sa == INT32_MIN && sb == -1) return 0u;
        return static_cast<uint32_t>(sa % sb);
    }
    case 7: { // remu
        if (b == 0) return a;
        return a % b;
    }
    default: return 0;
    }
}

bool Core::evaluate_branch(const DecodedInsn& d, uint32_t a, uint32_t b) {
    switch (d.funct3) {
    case 0: return a == b;
    case 1: return a != b;
    case 4: return static_cast<int32_t>(a) < static_cast<int32_t>(b);
    case 5: return static_cast<int32_t>(a) >= static_cast<int32_t>(b);
    case 6: return a < b;
    case 7: return a >= b;
    default: return false;
    }
}

uint32_t Core::extract_load(uint8_t f3, uint8_t byte_off, uint32_t word) {
    uint32_t shifted = word >> (8 * byte_off);
    switch (f3) {
    case 0: return static_cast<uint32_t>(sext(shifted & 0xffu, 8));
    case 1: return static_cast<uint32_t>(sext(shifted & 0xffffu, 16));
    case 2: return word;
    case 4: return shifted & 0xffu;
    case 5: return shifted & 0xffffu;
    default: return 0;
    }
}

void Core::compute_forwarding(uint32_t word_addr, uint8_t& out_mask, uint32_t& out_data) const {
    out_mask = 0;
    out_data = 0;
    auto apply = [&](const StoreEntry& e) {
        if (e.word_addr != word_addr) return;
        for (int b = 0; b < 4; ++b) {
            if (e.mask & (1u << b)) {
                uint32_t bm = 0xffu << (8 * b);
                out_data = (out_data & ~bm) | (e.data & bm);
                out_mask |= (1u << b);
            }
        }
    };
    for (const auto& e : store_fifo) apply(e);
}

void Core::step_before_downstream(uint32_t cycle,
                                  const DramResp& direct_resp,
                                  const CachePortResp& cache_resp,
                                  bool& out_timeout,
                                  std::vector<Checkpoint>& out_ckpts) {
    out_timeout = false;

    // 1. Handle responses from Direct DRAM and Shared Cache
    if (direct_resp.valid && read_in_flight && read_source == 1) {
        read_in_flight = false;
        read_source = 0;
        read_data_ready = true;
        read_mem_word = direct_resp.data;
    }
    if (cache_resp.valid) {
        if (cache_resp.is_write) {
            cached_write_resp = false;
        } else if (read_in_flight && read_source == 2) {
            read_in_flight = false;
            read_source = 0;
            read_data_ready = true;
            read_mem_word = cache_resp.data;
        }
    }

    if (halted) return;

    bool redirect_this_cycle = false;
    uint32_t redirect_pc = 0;

    // 2. Step Execute / Retire
    if (exec_active) {
        const auto& ins = exec_item.insn;
        auto is_exec_stalled = [&]() -> bool {
            if (exec_misaligned) return false;
            if (ins.kind == InsnKind::STORE) {
                uint8_t nib = exec_eff_addr >> 28;
                return (nib == 1u || nib == 2u) && store_fifo.size() >= 4;
            }
            if (ins.kind == InsnKind::FENCE || ins.kind == InsnKind::FENCE_I) {
                return !store_fifo.empty() || held_store_valid;
            }
            return false;
        };

        if (exec_mem_started) {
            // Waiting on load response
            if (read_data_ready) {
                read_data_ready = false;
                uint32_t merged = read_mem_word;
                for (int b = 0; b < 4; ++b) {
                    if (load_fwd_mask & (1u << b)) {
                        uint32_t bm = 0xffu << (8 * b);
                        merged = (merged & ~bm) | (load_fwd_data & bm);
                    }
                }
                exec_result = extract_load(ins.funct3, exec_eff_addr & 3u, merged);
                exec_mem_started = false;
                exec_rem = 1; // 1 cycle to writeback/retire after data arrives
            }
        } else if (exec_rem == 2 && is_exec_stalled()) {
            // Stay stalled before decrementing 2 -> 1 -> 0
        } else if (exec_rem > 0) {
            exec_rem--;
        }

        if (!exec_mem_started && exec_rem == 0) {
            // Check retirement blocking conditions
            bool stalled = is_exec_stalled();

            if (!stalled) {
                if (ins.kind == InsnKind::EBREAK) {
                    halted = true;
                    exec_active = false;
                    fifo.clear();
                    split_valid = false;
                    if (pending_fetch) fetch_stale = true;
                    return;
                } else if (ins.kind == InsnKind::ILLEGAL || exec_misaligned) {
                    // Trap without retirement -> redirect to 0
                    redirect_this_cycle = true;
                    redirect_pc = 0;
                    exec_active = false;
                } else {
                    // Normal retirement!
                    if (retired >= 8192) {
                        out_timeout = true;
                        halted = true;
                        exec_active = false;
                        return;
                    }

                    uint32_t pc = exec_item.pc;
                    uint32_t actual_npc = exec_npc;
                    uint32_t op_crc_val = 0;
                    bool has_mem_crc = false;

                    if (ins.kind == InsnKind::ALU || ins.kind == InsnKind::MUL || ins.kind == InsnKind::DIV) {
                        if (ins.rd != 0) regs[ins.rd] = exec_result;
                    } else if (ins.kind == InsnKind::JAL || ins.kind == InsnKind::JALR) {
                        if (ins.rd != 0) regs[ins.rd] = pc + ins.width;
                    } else if (ins.kind == InsnKind::BRANCH) {
                        uint8_t idx = (pc >> 1) & 0xfu;
                        uint32_t target = pc + static_cast<uint32_t>(ins.imm);
                        bool taken = (actual_npc == target) && (ins.imm != ins.width);
                        // Actually evaluate condition cleanly
                        taken = evaluate_branch(ins, exec_rs1_val, exec_rs2_val);
                        bht[idx] = {true, pc, target, taken};
                    } else if (ins.kind == InsnKind::LOAD) {
                        if (ins.rd != 0) regs[ins.rd] = exec_result;
                        has_mem_crc = true;
                        op_crc_val = exec_result;
                    } else if (ins.kind == InsnKind::STORE) {
                        has_mem_crc = true;
                        uint8_t nib = exec_eff_addr >> 28;
                        uint8_t off = exec_eff_addr & 3u;
                        uint8_t mask = 0;
                        uint32_t raw_val = exec_rs2_val;
                        if (ins.funct3 == 0) {
                            op_crc_val = raw_val & 0xffu;
                            mask = static_cast<uint8_t>(0x1u << off);
                        } else if (ins.funct3 == 1) {
                            op_crc_val = raw_val & 0xffffu;
                            mask = static_cast<uint8_t>(0x3u << off);
                        } else {
                            op_crc_val = raw_val;
                            mask = 0xfu;
                        }
                        if (nib == 1u || nib == 2u) {
                            uint32_t aligned_data = (op_crc_val << (8 * off));
                            store_fifo.push_back({exec_eff_addr & ~3u, mask, aligned_data, (nib == 1u)});
                        }
                    }

                    // Update CRC
                    crc = crc32_word(crc, pc);
                    crc = crc32_word(crc, actual_npc);
                    crc = crc32_word(crc, ins.expanded);
                    if (has_mem_crc) {
                        crc = crc32_word(crc, exec_eff_addr);
                        crc = crc32_word(crc, op_crc_val);
                    }

                    retired++;
                    if ((retired & 255u) == 0u) {
                        uint32_t now = cycle + 1;
                        out_ckpts.push_back({
                            static_cast<uint8_t>(id),
                            ckpt_idx++,
                            now - last_ckpt_cycle,
                            crc ^ 0xffffffffu
                        });
                        last_ckpt_cycle = now;
                    }

                    // Check redirect
                    uint32_t pred_npc = exec_item.pred_taken
                                            ? exec_item.pred_target
                                            : (pc + ins.width);
                    if (ins.kind == InsnKind::FENCE_I) {
                        redirect_this_cycle = true;
                        redirect_pc = actual_npc;
                    } else if ((ins.kind == InsnKind::BRANCH || ins.kind == InsnKind::JAL || ins.kind == InsnKind::JALR) &&
                               pred_npc != actual_npc) {
                        redirect_this_cycle = true;
                        redirect_pc = actual_npc;
                    }

                    exec_active = false;
                }
            }
        }
    }

    if (redirect_this_cycle) {
        fifo.clear();
        split_valid = false;
        fetch_pc = redirect_pc;
        if (pending_fetch) fetch_stale = true;
    }

    size_t fifo_len_before_pop = fifo.size();

    // 3. Issue next instruction from FIFO if Execute is free
    if (!exec_active && !fifo.empty()) {
        exec_item = fifo.front();
        fifo.pop_front();
        exec_active = true;
        exec_misaligned = false;
        exec_mem_started = false;

        const auto& d = exec_item.insn;
        uint32_t pc = exec_item.pc;
        exec_rs1_val = (d.rs1 == 0) ? 0 : regs[d.rs1];
        exec_rs2_val = (d.rs2 == 0) ? 0 : regs[d.rs2];
        exec_npc = pc + d.width;

        switch (d.kind) {
        case InsnKind::ILLEGAL:
        case InsnKind::EBREAK:
        case InsnKind::FENCE:
        case InsnKind::FENCE_I:
            exec_rem = 2;
            break;
        case InsnKind::ALU:
            exec_result = execute_alu(d, pc, exec_rs1_val, exec_rs2_val);
            exec_rem = 2;
            break;
        case InsnKind::MUL:
            exec_result = execute_mul(d, exec_rs1_val, exec_rs2_val);
            exec_rem = 2 + mul_extra_cycles(d.funct3, exec_rs2_val);
            break;
        case InsnKind::DIV:
            exec_result = execute_div(d, exec_rs1_val, exec_rs2_val);
            exec_rem = 2 + 32;
            break;
        case InsnKind::JAL:
            exec_npc = pc + static_cast<uint32_t>(d.imm);
            exec_rem = 2;
            break;
        case InsnKind::JALR:
            exec_npc = (exec_rs1_val + static_cast<uint32_t>(d.imm)) & ~1u;
            exec_rem = 2;
            break;
        case InsnKind::BRANCH:
            if (evaluate_branch(d, exec_rs1_val, exec_rs2_val)) {
                exec_npc = pc + static_cast<uint32_t>(d.imm);
            }
            exec_rem = 2;
            break;
        case InsnKind::LOAD: {
            exec_eff_addr = exec_rs1_val + static_cast<uint32_t>(d.imm);
            uint8_t f3 = d.funct3;
            if (((f3 == 1 || f3 == 5) && (exec_eff_addr & 1u)) ||
                (f3 == 2 && (exec_eff_addr & 3u))) {
                exec_misaligned = true;
                exec_rem = 2;
                break;
            }
            uint8_t nib = exec_eff_addr >> 28;
            if (nib != 1u && nib != 2u) {
                exec_result = 0;
                exec_rem = 3;
                break;
            }
            uint32_t waddr = exec_eff_addr & ~3u;
            uint8_t fmask = 0;
            uint32_t fdata = 0;
            compute_forwarding(waddr, fmask, fdata);
            if ((fmask & 0xfu) == 0xfu) {
                exec_result = extract_load(f3, exec_eff_addr & 3u, fdata);
                exec_rem = 2;
            } else {
                exec_mem_started = true;
                load_waiting_port = true;
                load_waiting_cache = (nib == 1u);
                load_waiting_direct = (nib == 2u);
                load_word_addr = waddr;
                load_fwd_mask = fmask;
                load_fwd_data = fdata;
            }
            break;
        }
        case InsnKind::STORE: {
            exec_eff_addr = exec_rs1_val + static_cast<uint32_t>(d.imm);
            uint8_t f3 = d.funct3;
            if ((f3 == 1 && (exec_eff_addr & 1u)) ||
                (f3 == 2 && (exec_eff_addr & 3u))) {
                exec_misaligned = true;
            }
            exec_rem = 2;
            break;
        }
        }
    }

    // 4. Process pending IMEM fetch response
    bool just_finished_fetch = false;
    if (pending_fetch) {
        pending_fetch = false;
        just_finished_fetch = true;
        if (fetch_stale) {
            fetch_stale = false;
        } else {
            uint16_t hw = (fetch_pc & 2u)
                              ? static_cast<uint16_t>(fetch_resp_word >> 16)
                              : static_cast<uint16_t>(fetch_resp_word & 0xffffu);
            if (split_valid) {
                uint32_t full = static_cast<uint32_t>(split_half) |
                                (static_cast<uint32_t>(hw) << 16);
                split_valid = false;
                DecodedInsn d = decode_insn(full, 4);
                uint32_t pc_ins = split_pc;
                uint32_t fallthrough = pc_ins + 4u;
                bool pt = false;
                uint32_t ptarget = fallthrough;
                if (d.kind == InsnKind::BRANCH) {
                    uint8_t idx = (pc_ins >> 1) & 0xfu;
                    if (bht[idx].valid && bht[idx].tag == pc_ins && bht[idx].dir) {
                        pt = true;
                        ptarget = bht[idx].target;
                    }
                }
                fifo.push_back({pc_ins, d, pt, ptarget});
                fetch_pc = pt ? ptarget : fallthrough;
            } else {
                if ((hw & 3u) != 3u) {
                    // Compressed 16-bit instruction
                    DecodedInsn d = decode_insn(hw, 2);
                    uint32_t pc_ins = fetch_pc;
                    uint32_t fallthrough = pc_ins + 2u;
                    bool pt = false;
                    uint32_t ptarget = fallthrough;
                    if (d.kind == InsnKind::BRANCH) {
                        uint8_t idx = (pc_ins >> 1) & 0xfu;
                        if (bht[idx].valid && bht[idx].tag == pc_ins && bht[idx].dir) {
                            pt = true;
                            ptarget = bht[idx].target;
                        }
                    }
                    fifo.push_back({pc_ins, d, pt, ptarget});
                    fetch_pc = pt ? ptarget : fallthrough;
                } else if ((fetch_pc & 2u) == 0u) {
                    // Aligned 32-bit instruction
                    DecodedInsn d = decode_insn(fetch_resp_word, 4);
                    uint32_t pc_ins = fetch_pc;
                    uint32_t fallthrough = pc_ins + 4u;
                    bool pt = false;
                    uint32_t ptarget = fallthrough;
                    if (d.kind == InsnKind::BRANCH) {
                        uint8_t idx = (pc_ins >> 1) & 0xfu;
                        if (bht[idx].valid && bht[idx].tag == pc_ins && bht[idx].dir) {
                            pt = true;
                            ptarget = bht[idx].target;
                        }
                    }
                    fifo.push_back({pc_ins, d, pt, ptarget});
                    fetch_pc = pt ? ptarget : fallthrough;
                } else {
                    // Unaligned 32-bit: save low half and fetch next aligned word!
                    split_valid = true;
                    split_half = hw;
                    split_pc = fetch_pc;
                    fetch_pc += 2u;
                }
            }
        }
    }

    // 5. Launch new IMEM fetch
    if (!pending_fetch && !just_finished_fetch && fifo_len_before_pop < 4) {
        uint32_t word_idx = (fetch_pc >> 2) & 0xfffu;
        fetch_resp_word = imem[word_idx];
        pending_fetch = true;
        fetch_stale = false;
    }
}

void Core::step_port_offer(DramReq& out_direct_req, bool& want_direct,
                           CachePortReq& out_cache_req, bool& want_cache) {
    want_direct = false;
    want_cache = false;
    out_direct_req = DramReq{};
    out_cache_req = CachePortReq{};

    if (read_in_flight) return;

    // Held store offer keeps its fields until accepted!
    if (held_store_valid) {
        if (held_store.is_cached) {
            want_cache = true;
            out_cache_req.valid = true;
            out_cache_req.p_addr = (held_store.word_addr >> 2) & 0xffffu;
            out_cache_req.is_write = true;
            out_cache_req.mask = held_store.mask;
            out_cache_req.wdata = held_store.data;
        } else {
            want_direct = true;
            out_direct_req.valid = true;
            out_direct_req.source = static_cast<uint8_t>(id);
            out_direct_req.p_base = 0x10000u | ((held_store.word_addr >> 2) & 0xffffu);
            out_direct_req.is_write = true;
            out_direct_req.is_burst = false;
            out_direct_req.mask[0] = held_store.mask;
            out_direct_req.data[0] = held_store.data;
        }
        return;
    }

    // No held store offer -> Load in Execute beats Store FIFO!
    if (load_waiting_port && !read_in_flight) {
        if (load_waiting_cache) {
            want_cache = true;
            out_cache_req.valid = true;
            out_cache_req.p_addr = (load_word_addr >> 2) & 0xffffu;
            out_cache_req.is_write = false;
        } else if (load_waiting_direct) {
            want_direct = true;
            out_direct_req.valid = true;
            out_direct_req.source = static_cast<uint8_t>(id);
            out_direct_req.p_base = 0x10000u | ((load_word_addr >> 2) & 0xffffu);
            out_direct_req.is_write = false;
            out_direct_req.is_burst = false;
        }
        return;
    }

    // Otherwise promote Store FIFO head to held_store_offer and offer it!
    if (!store_fifo.empty()) {
        held_store = store_fifo.front();
        held_store_valid = true;
        if (held_store.is_cached) {
            want_cache = true;
            out_cache_req.valid = true;
            out_cache_req.p_addr = (held_store.word_addr >> 2) & 0xffffu;
            out_cache_req.is_write = true;
            out_cache_req.mask = held_store.mask;
            out_cache_req.wdata = held_store.data;
        } else {
            want_direct = true;
            out_direct_req.valid = true;
            out_direct_req.source = static_cast<uint8_t>(id);
            out_direct_req.p_base = 0x10000u | ((held_store.word_addr >> 2) & 0xffffu);
            out_direct_req.is_write = true;
            out_direct_req.is_burst = false;
            out_direct_req.mask[0] = held_store.mask;
            out_direct_req.data[0] = held_store.data;
        }
    }
}

void Core::notify_direct_accepted() {
    if (held_store_valid && !held_store.is_cached) {
        held_store_valid = false;
        if (!store_fifo.empty()) store_fifo.pop_front();
    } else if (load_waiting_port && load_waiting_direct) {
        load_waiting_port = false;
        load_waiting_direct = false;
        read_in_flight = true;
        read_source = 1;
    }
}

void Core::notify_cache_accepted() {
    if (held_store_valid && held_store.is_cached) {
        held_store_valid = false;
        if (!store_fifo.empty()) store_fifo.pop_front();
        cached_write_resp = true;
    } else if (load_waiting_port && load_waiting_cache) {
        load_waiting_port = false;
        load_waiting_cache = false;
        read_in_flight = true;
        read_source = 2;
    }
}

} // namespace vp
