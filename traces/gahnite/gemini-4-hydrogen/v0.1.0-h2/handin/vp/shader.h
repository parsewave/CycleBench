#pragma once
#include "hw_types.h"
#include "sampler.h"

namespace vp {

struct RobEntry {
    u32 inst = 0;
    u32 pc = 0;
    u8 op = 0;
    u8 rd = 0;
    bool writes_scalar = false;
    bool writes_quad = false;
    bool is_branch = false;
    bool branch_taken = false;
    u32 next_pc = 0;
    u32 s_res = 0;
    u64 q_res = 0;
    bool ready = false;
    u32 ready_cycle = 0;
    bool is_sample = false;
    u8 sample_slot = 0;
    bool is_halt = false;
    bool pending_qreduce = false;
    u8 pending_qa = 0;
};

struct SampleSlot {
    bool valid = false;
    int rob_idx = -1; // sequence id matching ROB entry
    bool is_quad = false;
    u8 rd = 0;
    u8 lanes_mask = 0;
    u64 q_val = 0;
    u32 s_val = 0;
    bool done = false;
};

struct ShaderCore {
    u8 id = 0;
    const ConfigSpace* cfg = nullptr;
    SamplerSubsystem* sampler = nullptr;
    MemorySubsystem* mem = nullptr;
    std::array<u32, 1024> imem{};

    // Architectural state
    std::array<u32, 16> sreg{};
    std::array<u64, 8> qreg{};
    u32 grad_reg = 0x0800; // reset: taps=1, dir=0, lod=0, lf=0
    u32 retired_ops = 0;
    u32 digest = FNV_INIT;
    bool halted = false;

    // Pipeline state
    u32 pc = 0;
    bool fd_valid = false;
    u32 fd_inst = 0;
    u32 fd_pc = 0;
    bool fetch_halt = false;

    // Execute stage (only 1-cycle branch resolution & ALU/QPACK tracking)
    bool ex_valid = false;
    u32 ex_inst = 0;
    u32 ex_pc = 0;
    u8 ex_op = 0;
    bool ex_taken = false;
    u32 ex_target = 0;

    // ROB (16 entries, monotonically tagged by seq_id)
    Fifo<RobEntry, 16> rob;
    u32 next_seq = 0;

    // Scalar scoreboard (16 bits)
    // Track ready cycle and whether writer is 1-cycle ALU
    std::array<u32, 16> s_avail_cyc{};       // cycle when scalar RAW/WAW clears for multi-cycle / general readers
    std::array<u32, 16> s_alu_avail_cyc{};   // cycle when 1-cycle ALU bypasses
    std::array<bool, 16> s_busy_sample{};    // active sample writes this reg
    std::array<u32, 16> s_writer_type{};     // 0=none, 1=ALU, 2=MUL, 3=LODCALC, 4=QREDUCE, 5=SAMPLE

    // Quad scoreboard (8 busy bits, 4 lane-ready cycles)
    std::array<u32, 8> q_busy_until{};       // cycle when qbusy clears
    std::array<std::array<u32, 4>, 8> q_lane_ready{};
    std::array<bool, 8> q_busy_sample{};

    // Execution unit busy timers (cycle when free)
    u32 grad_unit_free = 0;
    u32 grad_reg_ready = 0;
    u32 vec_alu_free = 0;
    u32 red_unit_free = 0;
    std::array<bool, 64> wb_slot{}; // rolling 64-cycle scalar writeback port reservation

    // Sample slots & issue FIFO
    std::array<SampleSlot, 6> slots{};
    u32 sample_spacing_free = 0;
    Fifo<SampleReq, 2> tex_fifo;

    // Registered pressure bit
    bool reg_pressure = false;

    void reset(u8 sid, const ConfigSpace* c, SamplerSubsystem* smp, MemorySubsystem* m) {
        id = sid;
        cfg = c;
        sampler = smp;
        mem = m;
        sreg.fill(0);
        qreg.fill(0);
        grad_reg = 0x0800;
        retired_ops = 0;
        digest = FNV_INIT;
        halted = false;

        pc = 0;
        fd_valid = false;
        fd_inst = 0;
        fd_pc = 0;
        fetch_halt = false;

        ex_valid = false;
        rob.reset();
        next_seq = 0;

        s_avail_cyc.fill(0);
        s_alu_avail_cyc.fill(0);
        s_busy_sample.fill(false);
        s_writer_type.fill(0);

        q_busy_until.fill(0);
        for (auto& ql : q_lane_ready) ql.fill(0);
        q_busy_sample.fill(false);

        grad_unit_free = 0;
        grad_reg_ready = 0;
        vec_alu_free = 0;
        red_unit_free = 0;
        wb_slot.fill(false);

        for (auto& sl : slots) sl = SampleSlot{};
        slot_free_cyc.fill(0);
        sample_spacing_free = 0;
        tex_fifo.reset();
        reg_pressure = false;
    }

    int alloc_sample_slot(u32 cyc) const {
        for (int i = 0; i < 6; ++i) {
            if (!slots[i].valid && cyc >= slot_free_cyc[i]) return i;
        }
        return -1;
    }

    bool any_sample_active() const {
        for (int i = 0; i < 6; ++i) {
            if (slots[i].valid) return true;
        }
        return false;
    }

    // Check scalar read readiness in Decode at cycle `cyc`
    bool scalar_read_ready(u8 r, u32 cyc, bool reader_is_bypass_ok) const {
        if (r == 0) return true;
        if (s_busy_sample[r]) return false;
        if (s_writer_type[r] == 1 && reader_is_bypass_ok) {
            return cyc >= s_alu_avail_cyc[r];
        }
        return cyc >= s_avail_cyc[r];
    }

    // Check scalar WAW readiness in Decode at cycle `cyc`
    bool scalar_write_ready(u8 rd, u32 cyc, bool writer_is_alu) const {
        if (rd == 0) return true;
        if (s_busy_sample[rd]) return false;
        if (s_writer_type[rd] == 1 && writer_is_alu) {
            return true; // 1-cycle ALU -> ALU ignores WAW
        }
        return cyc >= s_avail_cyc[rd];
    }

    std::array<u32, 6> slot_free_cyc{};

    // Execute functional value immediately at decode/execute using architectural state
    u32 read_s(u8 r) const { return (r == 0) ? 0U : sreg[r & 0xfU]; }
    void write_s(u8 r, u32 v) { if (r != 0) sreg[r & 0xfU] = v; }

    struct RetireEvent {
        bool retired = false;
        u32 new_ops = 0;
        u32 digest = 0;
    };

    // Single clock step: returns whether a retirement occurred on this clock edge
    RetireEvent step(u32 cyc) {
        RetireEvent ev{};
        wb_slot[(cyc - 1) & 63U] = false;
        if (halted) return ev;
        tex_fifo.begin_cycle();

        // 0. Expose registered pressure from previous cycle to memory/sampler
        mem->pressure[id] = reg_pressure;

        // 1. Receive sample replies from sampler->skid_sh_rep[id]
        if (sampler->skid_sh_rep[id].has_data()) {
            const SampleReply& rep = sampler->skid_sh_rep[id].front();
            SampleSlot& sl = slots[rep.slot_id];
            if (sl.valid) {
                if (rep.is_quad) {
                    u64 mask = 0xffffULL << (16 * rep.lane);
                    sl.q_val = (sl.q_val & ~mask) | (u64(rep.qdata) << (16 * rep.lane));
                    sl.lanes_mask |= (1U << rep.lane);
                    q_lane_ready[sl.rd][rep.lane] = cyc;
                    if (rep.lane == 1) {
                        q_lane_ready[sl.rd][2] = cyc + 1;
                        q_lane_ready[sl.rd][3] = cyc + 2;
                    }
                    if (sl.lanes_mask == 0xfU) {
                        sl.done = true;
                        qreg[sl.rd] = sl.q_val;
                        q_busy_until[sl.rd] = cyc + 1;
                        q_busy_sample[sl.rd] = false;
                        for (int i = 0; i < rob.size(); ++i) {
                            RobEntry& re = rob.at_mut(i);
                            if (re.pending_qreduce && re.pending_qa == sl.rd) {
                                u64 vq = sl.q_val;
                                u16 l0 = u16(vq & 0xffffU);
                                u16 l1 = u16((vq >> 16) & 0xffffU);
                                u16 l2 = u16((vq >> 32) & 0xffffU);
                                u16 l3 = u16((vq >> 48) & 0xffffU);
                                u32 qres = (u32(l3 ^ l2) << 16) | u32(u16(l1 + l0));
                                write_s(re.rd, qres);
                                re.s_res = (re.rd == 0) ? 0U : qres;
                                re.pending_qreduce = false;
                            }
                        }
                    }
                } else {
                    sl.s_val = rep.sdata;
                    sl.done = true;
                    write_s(sl.rd, sl.s_val);
                    if (sl.rd != 0) {
                        s_busy_sample[sl.rd] = false;
                        s_avail_cyc[sl.rd] = cyc + 1;
                        s_writer_type[sl.rd] = 5;
                    }
                }
                if (sl.done) {
                    // Free sample slot upon reply completion; mark ROB entry ready
                    slots[rep.slot_id].valid = false;
                    slot_free_cyc[rep.slot_id] = cyc + 1;
                    for (int i = 0; i < rob.size(); ++i) {
                        RobEntry& re = rob.at_mut(i);
                        if (re.is_sample && !re.ready && re.sample_slot == rep.slot_id) {
                            if (re.writes_quad) re.q_res = sl.q_val;
                            else re.s_res = sl.s_val;
                            re.ready = true;
                            re.ready_cycle = cyc;
                            break;
                        }
                    }
                }
            }
            sampler->skid_sh_rep[id].pop();
        }

        // 2. Push tex_fifo head into sampler->skid_sh_req[id]
        if (tex_fifo.has_data() && sampler->skid_sh_req[id].can_push()) {
            sampler->skid_sh_req[id].push(tex_fifo.front());
            tex_fifo.pop();
        }

        // 3. In-order ROB retirement (1 per cycle)
        if (!rob.empty()) {
            RobEntry& head = rob.front_mut();
            if (!head.ready && !head.is_sample && cyc >= head.ready_cycle) {
                head.ready = true;
            }
            if (head.ready && cyc >= head.ready_cycle) {
                if (head.is_halt) {
                    // HALT drains everything before retiring; does NOT contribute ops/digest
                    if (rob.size() == 1 && !any_sample_active() && tex_fifo.empty()) {
                        rob.pop();
                        halted = true;
                        reg_pressure = false;
                        return ev;
                    }
                } else {
                    // Commit FNV-1a digest
                    u8 tag = 0;
                    u32 val = 0;
                    if (head.writes_quad) {
                        tag = u8(0xc0U | (head.rd & 7U));
                        val = u32(head.q_res >> 32) ^ u32(head.q_res & 0xffffffffU);
                    } else if (head.writes_scalar) {
                        if (head.rd != 0) tag = u8(0x40U | (head.rd & 0xfU));
                        val = head.s_res;
                    } else if (head.is_branch) {
                        tag = 0;
                        val = ((head.branch_taken ? 1U : 0U) << 10) | (head.next_pc & 0x3ffU);
                    } else { // FENCE
                        tag = 0;
                        val = 0;
                    }
                    digest = fnv_step(digest, tag, val);
                    ++retired_ops;
                    rob.pop();
                    ev.retired = true;
                    ev.new_ops = retired_ops;
                    ev.digest = digest;
                }
            }
        }

        // 4. Execute stage (branch resolution happens in E!)
        bool branch_redirect = false;
        u32 redirect_pc = 0;
        if (ex_valid) {
            if (ex_taken) {
                branch_redirect = true;
                redirect_pc = ex_target;
            }
            ex_valid = false;
        }

        // 5. Decode stage
        bool decode_stalled = false;
        bool sample_stall_pressure = false;

        if (branch_redirect) {
            // Discard younger instruction in FD and redirect PC
            fd_valid = false;
            fetch_halt = false;
            pc = redirect_pc;
        } else if (fd_valid) {
            u32 inst = fd_inst;
            u32 ipc = fd_pc;
            u8 op = u8((inst >> 26) & 0x3fU);
            u8 rd = u8((inst >> 22) & 0xfU);
            u8 ra = u8((inst >> 18) & 0xfU);
            u8 rb = u8((inst >> 14) & 0xfU);

            if (op == OP_HALT) {
                if (!rob.full()) {
                    RobEntry re{};
                    re.inst = inst;
                    re.pc = ipc;
                    re.op = op;
                    re.is_halt = true;
                    re.ready = true;
                    re.ready_cycle = cyc;
                    rob.push(re);
                    fd_valid = false;
                    fetch_halt = true;
                } else {
                    decode_stalled = true;
                }
            } else {
                bool can_issue = !rob.full();

                // Check operand & resource eligibility
                if (can_issue) {
                    if (op <= OP_LUI) {
                        // Scalar ALU: ADDI, SHLI, SHRI, LUI don't use rb
                        bool uses_ra = (op != OP_LUI);
                        bool uses_rb = (op <= OP_XOR);
                        if (uses_ra && !scalar_read_ready(ra, cyc, true)) {
                            can_issue = false;
                            if (s_busy_sample[ra]) sample_stall_pressure = true;
                        }
                        if (uses_rb && !scalar_read_ready(rb, cyc, true)) {
                            can_issue = false;
                            if (s_busy_sample[rb]) sample_stall_pressure = true;
                        }
                        if (!scalar_write_ready(rd, cyc, true)) {
                            can_issue = false;
                            if (s_busy_sample[rd]) sample_stall_pressure = true;
                        }
                        if (rd != 0 && wb_slot[(cyc + 3) & 63U]) {
                            can_issue = false;
                        }
                    } else if (op == OP_MUL) {
                        if (!scalar_read_ready(ra, cyc, true) || !scalar_read_ready(rb, cyc, true)) {
                            can_issue = false;
                            if (s_busy_sample[ra] || s_busy_sample[rb]) sample_stall_pressure = true;
                        }
                        if (!scalar_write_ready(rd, cyc, false)) {
                            can_issue = false;
                            if (s_busy_sample[rd]) sample_stall_pressure = true;
                        }
                        if (rd != 0 && wb_slot[(cyc + 3) & 63U]) {
                            can_issue = false;
                        }
                    } else if (op == OP_LODCALC) {
                        if (cyc < grad_unit_free) can_issue = false;
                        if (!scalar_read_ready(ra, cyc, true) || !scalar_read_ready(rb, cyc, true)) {
                            can_issue = false;
                            if (s_busy_sample[ra] || s_busy_sample[rb]) sample_stall_pressure = true;
                        }
                        if (!scalar_write_ready(rd, cyc, false)) {
                            can_issue = false;
                            if (s_busy_sample[rd]) sample_stall_pressure = true;
                        }
                    } else if (op >= OP_BEQ && op <= OP_BLT) {
                        if (!scalar_read_ready(ra, cyc, true) || !scalar_read_ready(rb, cyc, true)) {
                            can_issue = false;
                            if (s_busy_sample[ra] || s_busy_sample[rb]) sample_stall_pressure = true;
                        }
                    } else if (op == OP_JMP) {
                        // Always ready
                    } else if (op == OP_QPACK) {
                        u8 qd = rd & 7U;
                        if (cyc < vec_alu_free) can_issue = false;
                        if (!scalar_read_ready(ra, cyc, true) || !scalar_read_ready(rb, cyc, true)) {
                            can_issue = false;
                            if (s_busy_sample[ra] || s_busy_sample[rb]) sample_stall_pressure = true;
                        }
                        if (q_busy_sample[qd] || cyc < q_busy_until[qd]) {
                            can_issue = false;
                            if (q_busy_sample[qd]) sample_stall_pressure = true;
                        }
                    } else if (op >= OP_QADD && op <= OP_QMAD) {
                        u8 qd = rd & 7U, qa = ra & 7U, qb = rb & 7U;
                        if (cyc < vec_alu_free) can_issue = false;
                        // WAW on qd
                        if (q_busy_sample[qd] || cyc < q_busy_until[qd]) {
                            can_issue = false;
                            if (q_busy_sample[qd]) sample_stall_pressure = true;
                        }
                        // Lane-chained RAW on qa, qb (lane k must be ready by cyc + 1 + k)
                        for (int k = 0; k < 4; ++k) {
                            if (q_busy_sample[qa] && q_lane_ready[qa][k] == 0xdeadbeefU) { can_issue = false; sample_stall_pressure = true; }
                            if (cyc + 1 + k < q_lane_ready[qa][k]) {
                                can_issue = false;
                                if (q_busy_sample[qa]) sample_stall_pressure = true;
                            }
                            if (cyc + 1 + k < q_lane_ready[qb][k]) {
                                can_issue = false;
                                if (q_busy_sample[qb]) sample_stall_pressure = true;
                            }
                            if (op == OP_QMAD && (cyc + 1 + k < q_lane_ready[qd][k])) {
                                can_issue = false;
                                if (q_busy_sample[qd]) sample_stall_pressure = true;
                            }
                        }
                    } else if (op == OP_QREDUCE) {
                        u8 qa = ra & 7U;
                        if (cyc < red_unit_free || cyc < vec_alu_free) can_issue = false;
                        // Need lane 0/1 ready by cyc (chaining into QREDUCE!) and lane 2/3 by cyc+2
                        if (cyc < q_lane_ready[qa][0] || cyc < q_lane_ready[qa][1] ||
                            cyc + 2 < q_lane_ready[qa][2] || cyc + 2 < q_lane_ready[qa][3]) {
                            can_issue = false;
                            if (q_busy_sample[qa]) sample_stall_pressure = true;
                        }
                        if (!scalar_write_ready(rd, cyc, false)) {
                            can_issue = false;
                            if (s_busy_sample[rd]) sample_stall_pressure = true;
                        }
                    } else if (op == OP_SAMPLE || op == OP_QSAMPLE) {
                        bool is_quad = (op == OP_QSAMPLE);
                        if (cyc < sample_spacing_free) can_issue = false;
                        if (cyc < grad_reg_ready) can_issue = false;
                        if (tex_fifo.full()) can_issue = false;
                        if (alloc_sample_slot(cyc) < 0) can_issue = false;
                        if (!scalar_read_ready(ra, cyc, true)) {
                            can_issue = false;
                            if (s_busy_sample[ra]) sample_stall_pressure = true;
                        }
                        if (is_quad) {
                            u8 qd = rd & 7U;
                            if (q_busy_sample[qd] || cyc < q_busy_until[qd]) can_issue = false;
                        } else {
                            if (!scalar_write_ready(rd, cyc, false)) can_issue = false;
                        }
                    } else if (op == OP_FENCE) {
                        // Drain earlier samples, vector, mul, reduction, grad
                        if (any_sample_active() || !tex_fifo.empty()) {
                            can_issue = false;
                            sample_stall_pressure = true;
                        }
                        if (cyc < grad_unit_free || cyc < vec_alu_free || cyc < red_unit_free) can_issue = false;
                        for (int r = 1; r < 16; ++r) {
                            if (s_writer_type[r] >= 2 && cyc < s_avail_cyc[r]) can_issue = false;
                        }
                        for (int q = 0; q < 8; ++q) {
                            if (cyc < q_busy_until[q]) can_issue = false;
                        }
                    }
                }

                if (!can_issue) {
                    decode_stalled = true;
                } else {
                    // Issue instruction!
                    RobEntry re{};
                    re.inst = inst;
                    re.pc = ipc;
                    re.op = op;
                    re.rd = rd;

                    if (op <= OP_LUI) {
                        u32 a = read_s(ra), b = read_s(rb), res = 0;
                        if (op == OP_ADD) res = a + b;
                        else if (op == OP_SUB) res = a - b;
                        else if (op == OP_AND) res = a & b;
                        else if (op == OP_OR) res = a | b;
                        else if (op == OP_XOR) res = a ^ b;
                        else if (op == OP_ADDI) res = a + u32(sign_extend(inst >> 6, 12));
                        else if (op == OP_SHLI) res = a << ((inst >> 6) & 31U);
                        else if (op == OP_SHRI) res = a >> ((inst >> 6) & 31U);
                        else if (op == OP_LUI) res = ((inst >> 6) & 0xffffU) << 16;
                        write_s(rd, res);
                        re.writes_scalar = true;
                        re.s_res = (rd == 0) ? 0U : res;
                        u32 wb_c = cyc + 3;
                        if (rd != 0) {
                            while (wb_slot[wb_c & 63U]) ++wb_c;
                            wb_slot[wb_c & 63U] = true;
                        }
                        re.ready_cycle = wb_c;
                        if (rd != 0) {
                            s_alu_avail_cyc[rd] = cyc + 1;
                            s_avail_cyc[rd] = wb_c;
                            s_writer_type[rd] = 1;
                        }
                    } else if (op == OP_MUL) {
                        u32 res = read_s(ra) * read_s(rb);
                        write_s(rd, res);
                        re.writes_scalar = true;
                        re.s_res = (rd == 0) ? 0U : res;
                        u32 wb_c = cyc + 3;
                        if (rd != 0) {
                            while (wb_slot[wb_c & 63U]) ++wb_c;
                            wb_slot[wb_c & 63U] = true;
                        }
                        re.ready_cycle = wb_c;
                        if (rd != 0) {
                            s_avail_cyc[rd] = wb_c + 1;
                            s_writer_type[rd] = 2;
                        }
                    } else if (op == OP_LODCALC) {
                        grad_reg = compute_lodcalc(read_s(ra), read_s(rb));
                        u32 res = grad_reg << 17;
                        write_s(rd, res);
                        re.writes_scalar = true;
                        re.s_res = (rd == 0) ? 0U : res;
                        u32 wb_c = cyc + 2;
                        if (rd != 0) {
                            wb_slot[wb_c & 63U] = true;
                        }
                        re.ready_cycle = wb_c;
                        grad_unit_free = cyc + 3;
                        grad_reg_ready = cyc + 2;
                        if (rd != 0) {
                            s_avail_cyc[rd] = cyc + 3;
                            s_writer_type[rd] = 3;
                        }
                    } else if (op >= OP_BEQ && op <= OP_BLT) {
                        u32 a = read_s(ra), b = read_s(rb);
                        bool tk = (op == OP_BEQ) ? (a == b) : (op == OP_BNE ? (a != b) : (a < b));
                        u32 tgt = (ipc + u32(sign_extend(inst >> 4, 10))) & 0x3ffU;
                        u32 npc = tk ? tgt : ((ipc + 1U) & 0x3ffU);
                        re.is_branch = true;
                        re.branch_taken = tk;
                        re.next_pc = npc;
                        re.ready_cycle = cyc + 3;
                        ex_valid = true;
                        ex_taken = tk;
                        ex_target = tgt;
                    } else if (op == OP_JMP) {
                        u32 tgt = inst & 0x3ffU;
                        re.is_branch = true;
                        re.branch_taken = true;
                        re.next_pc = tgt;
                        re.ready_cycle = cyc + 3;
                        ex_valid = true;
                        ex_taken = true;
                        ex_target = tgt;
                    } else if (op == OP_QPACK) {
                        u8 qd = rd & 7U;
                        u64 res = (u64(read_s(rb)) << 32) | u64(read_s(ra));
                        qreg[qd] = res;
                        re.writes_quad = true;
                        re.q_res = res;
                        re.ready_cycle = cyc + 3;
                        q_busy_until[qd] = cyc + 2;
                        for (int k = 0; k < 4; ++k) q_lane_ready[qd][k] = cyc + 3;
                    } else if (op >= OP_QADD && op <= OP_QMAD) {
                        u8 qd = rd & 7U, qa = ra & 7U, qb = rb & 7U;
                        u64 va = qreg[qa], vb = qreg[qb], vd = qreg[qd], res = 0;
                        for (int k = 0; k < 4; ++k) {
                            u16 la = u16((va >> (16 * k)) & 0xffffU);
                            u16 lb = u16((vb >> (16 * k)) & 0xffffU);
                            u16 ld = u16((vd >> (16 * k)) & 0xffffU);
                            u16 lr = (op == OP_QADD) ? u16(la + lb)
                                   : (op == OP_QMUL ? u16(la * lb) : u16(la * lb + ld));
                            res |= u64(lr) << (16 * k);
                        }
                        qreg[qd] = res;
                        re.writes_quad = true;
                        re.q_res = res;
                        u32 extra = (op == OP_QADD) ? 0U : 1U;
                        re.ready_cycle = cyc + 5 + extra;
                        vec_alu_free = cyc + 5;
                        q_busy_until[qd] = cyc + 6 + extra;
                        for (int k = 0; k < 4; ++k) q_lane_ready[qd][k] = cyc + 2 + extra + k;
                    } else if (op == OP_QREDUCE) {
                        u8 qa = ra & 7U;
                        if (q_busy_sample[qa]) {
                            re.pending_qreduce = true;
                            re.pending_qa = qa;
                        }
                        u64 vq = qreg[qa];
                        u16 l0 = u16(vq & 0xffffU);
                        u16 l1 = u16((vq >> 16) & 0xffffU);
                        u16 l2 = u16((vq >> 32) & 0xffffU);
                        u16 l3 = u16((vq >> 48) & 0xffffU);
                        u32 res = (u32(l3 ^ l2) << 16) | u32(u16(l1 + l0));
                        write_s(rd, res);
                        re.writes_scalar = true;
                        re.s_res = (rd == 0) ? 0U : res;
                        u32 wb_c = cyc + 6;
                        if (rd != 0) {
                            while (wb_slot[wb_c & 63U]) ++wb_c;
                            wb_slot[wb_c & 63U] = true;
                        }
                        re.ready_cycle = wb_c;
                        red_unit_free = cyc + 7;
                        vec_alu_free = std::max(vec_alu_free, cyc + 5);
                        if (rd != 0) {
                            s_avail_cyc[rd] = wb_c + 1;
                            s_writer_type[rd] = 4;
                        }
                    } else if (op == OP_SAMPLE || op == OP_QSAMPLE) {
                        bool is_quad = (op == OP_QSAMPLE);
                        int slot_id = alloc_sample_slot(cyc);
                        u32 uv = read_s(ra);
                        SampleReq sreq{};
                        sreq.stream = id;
                        sreq.slot_id = u8(slot_id);
                        sreq.is_quad = is_quad;
                        sreq.surf = u8((inst >> 16) & 3U);
                        sreq.bias = u8((inst >> 13) & 7U);
                        sreq.mode = u8((inst >> 11) & 3U);
                        sreq.u = u16(uv & 0xfffU);
                        sreq.v = u16((uv >> 16) & 0xfffU);
                        sreq.grad = u16(grad_reg);

                        slots[slot_id] = SampleSlot{};
                        slots[slot_id].valid = true;
                        slots[slot_id].is_quad = is_quad;
                        slots[slot_id].rd = is_quad ? (rd & 7U) : rd;

                        tex_fifo.push(sreq);
                        sample_spacing_free = cyc + 2;

                        re.is_sample = true;
                        re.sample_slot = u8(slot_id);
                        re.writes_quad = is_quad;
                        re.writes_scalar = !is_quad;
                        re.ready = false;

                        if (is_quad) {
                            u8 qd = rd & 7U;
                            q_busy_sample[qd] = true;
                            for (int k = 0; k < 4; ++k) q_lane_ready[qd][k] = 0xdeadbeefU;
                        } else if (rd != 0) {
                            s_busy_sample[rd] = true;
                        }
                    } else if (op == OP_FENCE) {
                        re.ready_cycle = cyc + 3;
                    }

                    rob.push(re);
                    fd_valid = false;
                }
            }
        }

        // Update registered pressure bit for next cycle
        reg_pressure = sample_stall_pressure;

        // 6. Fetch stage (fills FD if FD empty and not halted/redirected)
        if (branch_redirect) {
            // Combinational IMEM read on target feeds FD at clock edge
            fd_valid = true;
            fd_pc = pc;
            fd_inst = imem[pc];
            pc = (pc + 1U) & 0x3ffU;
        } else if (!fd_valid && !decode_stalled && !fetch_halt) {
            fd_valid = true;
            fd_pc = pc;
            fd_inst = imem[pc];
            pc = (pc + 1U) & 0x3ffU;
        }

        return ev;
    }
};

} // namespace vp
