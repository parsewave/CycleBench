#include "device_vp.h"
#include "tex_system.h"
#include <algorithm>
#include <deque>
#include <optional>

namespace {

using namespace texvp;

struct RobEntry {
    std::uint32_t id = 0;
    std::uint8_t op = 0;
    bool ready = false;
    std::uint8_t tag = 0;
    std::uint32_t digest_val = 0;
};

struct IfIdReg {
    DecodedInst d{};
};

struct IdExReg {
    std::uint32_t rob_id = 0;
    DecodedInst d{};
    std::uint8_t sample_slot = 0;
};

struct ExTxReg {
    std::uint32_t rob_id = 0;
    bool wb_scalar = false;
    std::uint8_t rd = 0;
    std::uint32_t val = 0;
    bool completes_at_wb = false;
    std::uint8_t tag = 0;
    std::uint32_t digest_val = 0;
    bool is_sample = false;
    TexReq tex_req{};
};

struct ScalarPending {
    std::uint32_t rob_id = 0;
    std::uint8_t rd = 0;
    std::uint32_t val = 0;
    int rem = 0;
    bool is_sample = false;
    std::uint8_t sample_slot = 0;
};

struct VecIssueState {
    std::uint32_t rob_id = 0;
    std::uint8_t op = 0;
    std::uint8_t qd = 0;
    std::uint8_t rd = 0;
    std::uint8_t qa = 0;
    std::uint8_t qb = 0;
    std::uint8_t lane = 0;
    std::array<std::uint16_t, 4> red_lanes{};
};

struct VecPipeItem {
    std::uint32_t rob_id = 0;
    std::uint8_t op = 0;
    std::uint8_t qd = 0;
    std::uint8_t lane = 0;
    std::uint16_t lval = 0;
};

struct SampleSlot {
    bool active = false;
    std::uint32_t rob_id = 0;
    bool is_quad = false;
    std::uint8_t dst = 0;  // rd (0..15) or qd (0..7)
    std::uint8_t lanes_done = 0;
};

struct ShaderCore {
    std::uint8_t sid = 0;
    const std::array<std::uint32_t, 1024>* imem = nullptr;

    std::uint16_t pc = 0;
    bool halted_fetch = false;
    bool finished = false;

    std::array<std::uint32_t, 16> r{};
    std::array<std::array<std::uint16_t, 4>, 8> q{};
    std::array<bool, 16> s_busy{};
    std::array<bool, 16> s_busy_sample{};
    std::array<bool, 8> q_busy{};
    std::array<bool, 8> q_busy_sample{};
    std::array<std::array<bool, 4>, 8> q_lane_ready{};
    std::uint16_t grad_reg = 0x0800u;

    std::optional<IfIdReg> if_id;
    std::optional<IdExReg> id_ex;
    std::optional<ExTxReg> ex_tx;
    std::optional<ExTxReg> tx_wb;

    std::deque<RobEntry> rob;
    std::uint32_t next_rob_id = 1;

    std::optional<ScalarPending> mul_s1;
    std::optional<ScalarPending> mul_s2;
    std::optional<ScalarPending> grad_res;
    std::optional<ScalarPending> red_active;
    std::optional<ScalarPending> red_res;
    std::optional<ScalarPending> sample_wb_slot;

    std::optional<VecIssueState> vec_issue;
    std::optional<VecPipeItem> vec_s1;
    std::optional<VecPipeItem> vec_s2;

    std::array<SampleSlot, 6> sample_slots{};
    int issue_spacing_cnt = 0;
    std::deque<TexReq> tex_issue_fifo;  // 2 entries
    bool scoreboard_pressure = false;   // registered pressure bit!

    std::uint32_t ops_retired = 0;
    std::uint32_t digest = kInitDigest;
    std::uint32_t last_ckpt_cyc = 0;
    std::uint16_t ckpt_idx = 0;

    void reset(std::uint8_t stream_id, const std::array<std::uint32_t, 1024>* code) {
        sid = stream_id;
        imem = code;
        pc = 0;
        halted_fetch = false;
        finished = false;
        r.fill(0);
        for (auto& qr : q) qr.fill(0);
        s_busy.fill(false);
        s_busy_sample.fill(false);
        q_busy.fill(false);
        q_busy_sample.fill(false);
        for (auto& lr : q_lane_ready) lr.fill(true);
        grad_reg = 0x0800u;
        if_id.reset();
        id_ex.reset();
        ex_tx.reset();
        tx_wb.reset();
        rob.clear();
        next_rob_id = 1;
        mul_s1.reset();
        mul_s2.reset();
        grad_res.reset();
        red_active.reset();
        red_res.reset();
        sample_wb_slot.reset();
        vec_issue.reset();
        vec_s1.reset();
        vec_s2.reset();
        for (auto& ss : sample_slots) ss = SampleSlot{};
        issue_spacing_cnt = 0;
        tex_issue_fifo.clear();
        scoreboard_pressure = false;
        ops_retired = 0;
        digest = kInitDigest;
        last_ckpt_cyc = 0;
        ckpt_idx = 0;

        // Pre-fetch instruction at PC 0 so Cycle 1 is ID (WB = Cycle 4, Retire = Cycle 5 -> 128 ops = 132!)
        std::uint32_t w = (*imem)[0];
        DecodedInst d = decode_inst(w, 0);
        if_id = IfIdReg{d};
        if (d.op == OP_HALT) {
            halted_fetch = true;
        } else {
            pc = 1;
        }
    }

    static std::uint32_t quad_digest_val(const std::array<std::uint16_t, 4>& lanes) {
        std::uint32_t lo = static_cast<std::uint32_t>(lanes[0]) |
                           (static_cast<std::uint32_t>(lanes[1]) << 16);
        std::uint32_t hi = static_cast<std::uint32_t>(lanes[2]) |
                           (static_cast<std::uint32_t>(lanes[3]) << 16);
        return lo ^ hi;
    }

    bool any_sample_active() const {
        for (const auto& s : sample_slots) {
            if (s.active) return true;
        }
        return false;
    }

    int free_sample_slot() const {
        for (int i = 0; i < 6; ++i) {
            if (!sample_slots[i].active) return i;
        }
        return -1;
    }

    int compute_issue_spacing(const DecodedInst&) const {
        return 2;
    }

    void step(std::uint32_t cyc, TexSystem& tex, bool& emit_ckpt, CheckpointRecord& ckpt_out) {
        emit_ckpt = false;
        if (finished) return;

        // 0. ROB Retire (from entries marked ready in PREVIOUS cycle or earlier!)
        bool retired_this_cycle = false;
        if (!rob.empty() && rob.front().ready) {
            RobEntry head = rob.front();
            rob.pop_front();
            retired_this_cycle = true;
            if (head.op == OP_HALT) {
                finished = true;
            } else {
                digest = fnv1a_step(digest, head.tag, head.digest_val);
                ops_retired += 1;
                if ((ops_retired & 127u) == 0u) {
                    emit_ckpt = true;
                    ckpt_out = CheckpointRecord{sid, ckpt_idx++, cyc - last_ckpt_cyc, digest};
                    last_ckpt_cyc = cyc;
                }
            }
        }
        (void)retired_this_cycle;
        if (finished) return;

        // 1. Scalar WB arbitration: SAMPLE > QREDUCE > MUL > LOD > ALU
        enum WbSrc { WB_NONE, WB_SAMPLE, WB_RED, WB_MUL, WB_LOD, WB_ALU };
        bool want_smp = sample_wb_slot.has_value() && sample_wb_slot->rd != 0;
        bool want_red = red_res.has_value() && red_res->rd != 0;
        bool want_mul = mul_s2.has_value() && mul_s2->rd != 0;
        bool want_lod = grad_res.has_value() && grad_res->rd != 0;
        bool want_alu = tx_wb.has_value() && tx_wb->wb_scalar && tx_wb->rd != 0;

        WbSrc winner = WB_NONE;
        if (want_smp) winner = WB_SAMPLE;
        else if (want_red) winner = WB_RED;
        else if (want_mul) winner = WB_MUL;
        else if (want_lod) winner = WB_LOD;
        else if (want_alu) winner = WB_ALU;

        bool smp_stalled = want_smp && winner != WB_SAMPLE;
        bool red_stalled = want_red && winner != WB_RED;
        bool mul_s2_stalled = want_mul && winner != WB_MUL;
        bool grad_stalled = want_lod && winner != WB_LOD;
        bool tx_wb_stalled = want_alu && winner != WB_ALU;

        // Check TX stall if TX has a sample and tex_issue_fifo is full (size >= 2)
        bool tx_sample_stalled = ex_tx.has_value() && ex_tx->is_sample && (tex_issue_fifo.size() >= 2);
        bool pipe_stall_tx = tx_wb_stalled || tx_sample_stalled;
        bool pipe_stall_ex = pipe_stall_tx;

        struct RobDone {
            std::uint32_t id;
            std::uint8_t tag;
            std::uint32_t dval;
        };
        std::array<RobDone, 10> rob_done{};
        int rob_done_n = 0;
        auto push_rob_done = [&](std::uint32_t id, std::uint8_t tag, std::uint32_t dval) {
            rob_done[rob_done_n++] = {id, tag, dval};
        };

        struct ScalarWrite { std::uint8_t rd; std::uint32_t val; bool clr_sb; bool clr_smp; };
        std::array<ScalarWrite, 5> s_writes{};
        int s_writes_n = 0;

        std::array<int, 2> free_sslots{-1, -1};
        int free_sslots_n = 0;

        if (tx_wb.has_value() && !tx_wb_stalled) {
            if (tx_wb->wb_scalar && tx_wb->rd != 0) {
                s_writes[s_writes_n++] = {tx_wb->rd, tx_wb->val, false, false};
            }
            if (tx_wb->completes_at_wb) {
                push_rob_done(tx_wb->rob_id, tx_wb->tag, tx_wb->digest_val);
            }
        }
        if (sample_wb_slot.has_value() && !smp_stalled) {
            std::uint8_t rd = sample_wb_slot->rd;
            std::uint8_t tag = rd ? static_cast<std::uint8_t>(0x40u | rd) : 0u;
            std::uint32_t dval = rd ? sample_wb_slot->val : 0u;
            if (rd != 0) s_writes[s_writes_n++] = {rd, sample_wb_slot->val, true, true};
            push_rob_done(sample_wb_slot->rob_id, tag, dval);
            free_sslots[free_sslots_n++] = sample_wb_slot->sample_slot;
        }
        if (mul_s2.has_value() && !mul_s2_stalled) {
            std::uint8_t tag = mul_s2->rd ? static_cast<std::uint8_t>(0x40u | mul_s2->rd) : 0u;
            std::uint32_t dval = mul_s2->rd ? mul_s2->val : 0u;
            if (mul_s2->rd != 0) s_writes[s_writes_n++] = {mul_s2->rd, mul_s2->val, true, false};
            push_rob_done(mul_s2->rob_id, tag, dval);
        }
        if (grad_res.has_value() && !grad_stalled) {
            std::uint8_t tag = grad_res->rd ? static_cast<std::uint8_t>(0x40u | grad_res->rd) : 0u;
            std::uint32_t dval = grad_res->rd ? grad_res->val : 0u;
            if (grad_res->rd != 0) s_writes[s_writes_n++] = {grad_res->rd, grad_res->val, true, false};
            push_rob_done(grad_res->rob_id, tag, dval);
        }
        if (red_res.has_value() && !red_stalled) {
            std::uint8_t tag = red_res->rd ? static_cast<std::uint8_t>(0x40u | red_res->rd) : 0u;
            std::uint32_t dval = red_res->rd ? red_res->val : 0u;
            if (red_res->rd != 0) s_writes[s_writes_n++] = {red_res->rd, red_res->val, true, false};
            push_rob_done(red_res->rob_id, tag, dval);
        }

        // Vector ALU writeback
        std::optional<VecPipeItem> vec_wb;
        if (vec_s2.has_value()) vec_wb = vec_s2;
        else if (vec_s1.has_value() && vec_s1->op == OP_QADD) vec_wb = vec_s1;

        // Incoming Texture Reply from tex.shader_reply_skid[sid]
        std::optional<ScalarPending> next_sample_wb_slot = smp_stalled ? sample_wb_slot : std::nullopt;
        bool qsample_lane_write = false;
        std::uint8_t qsample_qd = 0;
        std::uint8_t qsample_lane = 0;
        std::uint16_t qsample_val = 0;
        bool qsample_done = false;
        std::uint32_t qsample_rob_id = 0;
        int qsample_free_slot = -1;

        if (!tex.shader_reply_skid[sid].empty()) {
            const auto& rep = tex.shader_reply_skid[sid].front();
            if (rep.is_quad) {
                TexReply rpop = tex.shader_reply_skid[sid].pop();
                auto& ss = sample_slots[rpop.tag];
                qsample_lane_write = true;
                qsample_qd = ss.dst;
                qsample_lane = rpop.lane;
                qsample_val = rpop.lane_val;
                ss.lanes_done |= static_cast<std::uint8_t>(1u << rpop.lane);
                if (ss.lanes_done == 0x0fu) {
                    qsample_done = true;
                    qsample_rob_id = ss.rob_id;
                    qsample_free_slot = rpop.tag;
                }
            } else if (!next_sample_wb_slot.has_value()) {
                TexReply rpop = tex.shader_reply_skid[sid].pop();
                const auto& ss = sample_slots[rpop.tag];
                next_sample_wb_slot = ScalarPending{ss.rob_id, ss.dst, rpop.scalar_val, 0, true, rpop.tag};
            }
        }

        // Drain tex_issue_fifo -> tex.shader_req_skid[sid]
        if (!tex_issue_fifo.empty() && tex.shader_req_skid[sid].can_push()) {
            tex.shader_req_skid[sid].push(tex_issue_fifo.front());
            tex_issue_fifo.pop_front();
        }

        // TX stage: if ex_tx is a sample, push into tex_issue_fifo
        if (ex_tx.has_value() && !pipe_stall_tx && ex_tx->is_sample) {
            tex_issue_fifo.push_back(ex_tx->tex_req);
        }

        auto get_r = [&](std::uint8_t rn) -> std::uint32_t {
            if (rn == 0) return 0;
            if (ex_tx.has_value() && ex_tx->wb_scalar && ex_tx->rd == rn) return ex_tx->val;
            if (tx_wb.has_value() && tx_wb->wb_scalar && tx_wb->rd == rn) return tx_wb->val;
            return r[rn];
        };

        bool branch_taken = false;
        std::uint16_t branch_target = 0;
        std::optional<ExTxReg> next_ex_tx = pipe_stall_ex ? ex_tx : std::nullopt;
        std::optional<ScalarPending> next_mul_s1 = mul_s2_stalled ? mul_s1 : std::nullopt;
        std::optional<ScalarPending> next_mul_s2 = mul_s2_stalled ? mul_s2 : mul_s1;
        std::optional<ScalarPending> next_grad_res = grad_stalled ? grad_res : std::nullopt;
        std::optional<ScalarPending> next_red_res = red_stalled ? red_res : std::nullopt;
        std::optional<ScalarPending> next_red_active = red_active;

        if (red_active.has_value()) {
            if (red_active->rem <= 1) {
                next_red_res = red_active;
                next_red_active.reset();
            } else {
                next_red_active->rem -= 1;
            }
        }

        std::optional<VecPipeItem> next_vec_s2;
        if (vec_s1.has_value() && vec_s1->op != OP_QADD) next_vec_s2 = vec_s1;
        std::optional<VecPipeItem> next_vec_s1;
        std::optional<VecIssueState> next_vec_issue = vec_issue;

        if (vec_issue.has_value()) {
            std::uint8_t lane = vec_issue->lane;
            bool lane_ok = q_lane_ready[vec_issue->qa][lane];
            if (vec_issue->op != OP_QREDUCE) {
                lane_ok = lane_ok && q_lane_ready[vec_issue->qb][lane];
            }
            if (lane_ok) {
                if (vec_issue->op == OP_QREDUCE) {
                    auto lanes = vec_issue->red_lanes;
                    lanes[lane] = q[vec_issue->qa][lane];
                    if (lane == 3) {
                        std::uint32_t val = (static_cast<std::uint32_t>(lanes[3] ^ lanes[2]) << 16) |
                                            static_cast<std::uint32_t>((lanes[1] + lanes[0]) & 0xffffu);
                        next_red_active = ScalarPending{vec_issue->rob_id, vec_issue->rd, val, 1, false, 0};
                        next_vec_issue.reset();
                    } else {
                        next_vec_issue->red_lanes = lanes;
                        next_vec_issue->lane = static_cast<std::uint8_t>(lane + 1);
                    }
                } else {
                    std::uint16_t a = q[vec_issue->qa][lane];
                    std::uint16_t b = q[vec_issue->qb][lane];
                    std::uint16_t dv = q[vec_issue->qd][lane];
                    std::uint16_t lval = 0;
                    if (vec_issue->op == OP_QADD) lval = static_cast<std::uint16_t>(a + b);
                    else if (vec_issue->op == OP_QMUL) lval = static_cast<std::uint16_t>(a * b);
                    else lval = static_cast<std::uint16_t>(a * b + dv);
                    next_vec_s1 = VecPipeItem{vec_issue->rob_id, vec_issue->op, vec_issue->qd, lane, lval};
                    if (lane == 3) next_vec_issue.reset();
                    else next_vec_issue->lane = static_cast<std::uint8_t>(lane + 1);
                }
            }
        }

        bool qpack_write = false;
        std::uint8_t qpack_qd = 0;
        std::array<std::uint16_t, 4> qpack_vals{};
        bool grad_update = false;
        std::uint16_t next_grad_reg = grad_reg;

        if (id_ex.has_value() && !pipe_stall_ex) {
            const DecodedInst& d = id_ex->d;
            std::uint32_t rid = id_ex->rob_id;
            switch (d.op) {
                case OP_ADD: case OP_SUB: case OP_AND: case OP_OR: case OP_XOR:
                case OP_ADDI: case OP_SHLI: case OP_SHRI: case OP_LUI: {
                    std::uint32_t va = get_r(d.ra), vb = get_r(d.rb), val = 0;
                    if (d.op == OP_ADD) val = va + vb;
                    else if (d.op == OP_SUB) val = va - vb;
                    else if (d.op == OP_AND) val = va & vb;
                    else if (d.op == OP_OR) val = va | vb;
                    else if (d.op == OP_XOR) val = va ^ vb;
                    else if (d.op == OP_ADDI) val = va + static_cast<std::uint32_t>(d.imm);
                    else if (d.op == OP_SHLI) val = va << d.uimm;
                    else if (d.op == OP_SHRI) val = va >> d.uimm;
                    else if (d.op == OP_LUI) val = d.uimm << 16;
                    std::uint8_t tag = d.rd ? static_cast<std::uint8_t>(0x40u | d.rd) : 0u;
                    std::uint32_t dval = d.rd ? val : 0u;
                    next_ex_tx = ExTxReg{rid, true, d.rd, val, true, tag, dval, false, {}};
                    break;
                }
                case OP_BEQ: case OP_BNE: case OP_BLT: case OP_JMP: {
                    bool taken = false;
                    if (d.op == OP_JMP) taken = true;
                    else {
                        std::uint32_t va = get_r(d.ra), vb = get_r(d.rb);
                        if (d.op == OP_BEQ) taken = (va == vb);
                        else if (d.op == OP_BNE) taken = (va != vb);
                        else taken = (va < vb);
                    }
                    std::uint16_t npc = taken ? d.target : static_cast<std::uint16_t>((d.pc + 1u) & 1023u);
                    if (taken) {
                        branch_taken = true;
                        branch_target = d.target;
                    }
                    std::uint32_t dval = ((taken ? 1u : 0u) << 10) | npc;
                    next_ex_tx = ExTxReg{rid, false, 0, 0, true, 0, dval, false, {}};
                    break;
                }
                case OP_MUL: {
                    std::uint32_t va = get_r(d.ra), vb = get_r(d.rb);
                    next_mul_s1 = ScalarPending{rid, d.rd, va * vb, 0, false, 0};
                    next_ex_tx = ExTxReg{rid, false, 0, 0, false, 0, 0, false, {}};
                    break;
                }
                case OP_LODCALC: {
                    std::uint32_t va = get_r(d.ra), vb = get_r(d.rb);
                    std::uint16_t gr = compute_lodcalc_grad(va, vb);
                    grad_update = true;
                    next_grad_reg = gr;
                    next_grad_res = ScalarPending{rid, d.rd, static_cast<std::uint32_t>(gr) << 17, 0, false, 0};
                    next_ex_tx = ExTxReg{rid, false, 0, 0, false, 0, 0, false, {}};
                    break;
                }
                case OP_QPACK: {
                    std::uint32_t va = get_r(d.ra), vb = get_r(d.rb);
                    qpack_write = true;
                    qpack_qd = d.rd & 7u;
                    qpack_vals = {
                        static_cast<std::uint16_t>(va & 0xffffu),
                        static_cast<std::uint16_t>((va >> 16) & 0xffffu),
                        static_cast<std::uint16_t>(vb & 0xffffu),
                        static_cast<std::uint16_t>((vb >> 16) & 0xffffu),
                    };
                    std::uint8_t tag = static_cast<std::uint8_t>(0xc0u | qpack_qd);
                    next_ex_tx = ExTxReg{rid, false, 0, 0, true, tag, quad_digest_val(qpack_vals), false, {}};
                    break;
                }
                case OP_QADD: case OP_QMUL: case OP_QMAD: {
                    std::uint8_t qd = d.rd & 7u, qa = d.ra & 7u, qb = d.rb & 7u;
                    std::uint16_t a = q[qa][0], b = q[qb][0], dv = q[qd][0];
                    std::uint16_t lval = 0;
                    if (d.op == OP_QADD) lval = static_cast<std::uint16_t>(a + b);
                    else if (d.op == OP_QMUL) lval = static_cast<std::uint16_t>(a * b);
                    else lval = static_cast<std::uint16_t>(a * b + dv);
                    next_vec_s1 = VecPipeItem{rid, d.op, qd, 0, lval};
                    next_vec_issue = VecIssueState{rid, d.op, qd, 0, qa, qb, 1, {}};
                    next_ex_tx = ExTxReg{rid, false, 0, 0, false, 0, 0, false, {}};
                    break;
                }
                case OP_QREDUCE: {
                    std::uint8_t qa = d.ra & 7u;
                    std::array<std::uint16_t, 4> lanes{};
                    lanes[0] = q[qa][0];
                    next_vec_issue = VecIssueState{rid, OP_QREDUCE, 0, d.rd, qa, 0, 1, lanes};
                    next_ex_tx = ExTxReg{rid, false, 0, 0, false, 0, 0, false, {}};
                    break;
                }
                case OP_SAMPLE: case OP_QSAMPLE: {
                    TexReq tr{};
                    tr.stream = sid;
                    tr.tag = id_ex->sample_slot;
                    tr.is_quad = (d.op == OP_QSAMPLE);
                    tr.uv = get_r(d.ra);
                    tr.surf = d.surf;
                    tr.bias = d.bias;
                    tr.mode = d.mode;
                    tr.grad = grad_reg;
                    next_ex_tx = ExTxReg{rid, false, 0, 0, false, 0, 0, true, tr};
                    break;
                }
                case OP_FENCE: case OP_HALT: {
                    next_ex_tx = ExTxReg{rid, false, 0, 0, true, 0, 0, false, {}};
                    break;
                }
                default: break;
            }
        }

        std::optional<ExTxReg> next_tx_wb = tx_wb_stalled ? tx_wb : (tx_sample_stalled ? std::nullopt : ex_tx);

        // 2. Decode stage (reads CURRENT registers before clock edge)
        // Note: check rob.size() BEFORE the retire above? Wait: we popped head BEFORE decode!
        // Remember our exact derivation from Probe 9 & Probe 10:
        //   At Cycle 36 when Op 4 retires: DURING Cycle 36, rob STILL had 16 entries (Op 20 stalled!),
        //   and at Cycle 37 rob had 15 entries (Op 20 decoded!).
        //   Because we already popped rob.front() at step 0, current rob_occupancy_before_retire = rob.size() + (retired_this_cycle ? 1 : 0)!
        std::size_t rob_occ = rob.size() + (retired_this_cycle ? 1u : 0u);

        std::optional<IdExReg> next_id_ex = pipe_stall_ex ? id_ex : std::nullopt;
        std::optional<IfIdReg> next_if_id = if_id;
        std::uint16_t next_pc = pc;
        bool next_halted_fetch = halted_fetch;
        std::optional<RobEntry> new_rob;
        std::uint8_t s_set = 0;
        bool s_set_sample = false;
        int q_set = -1;
        bool q_set_sample = false;
        int alloc_sslot = -1;
        int new_spacing = (issue_spacing_cnt > 0) ? (issue_spacing_cnt - 1) : 0;
        bool next_pressure = false;

        if (branch_taken) {
            next_if_id.reset();
            next_halted_fetch = false;
            next_pc = branch_target;
        } else if (if_id.has_value() && !pipe_stall_ex) {
            const DecodedInst& d = if_id->d;
            bool can_decode = (rob_occ < 16u);
            bool stalled_on_sample = false;

            bool is_mul = (d.op == OP_MUL);
            bool is_lod = (d.op == OP_LODCALC);
            bool is_vec = (d.op == OP_QADD || d.op == OP_QMUL || d.op == OP_QMAD);
            bool is_qpack = (d.op == OP_QPACK);
            bool is_red = (d.op == OP_QREDUCE);
            bool is_sample = (d.op == OP_SAMPLE || d.op == OP_QSAMPLE);
            bool is_fence = (d.op == OP_FENCE);
            bool is_halt = (d.op == OP_HALT);

            auto check_s = [&](std::uint8_t rn) {
                if (rn != 0 && s_busy[rn]) {
                    can_decode = false;
                    if (s_busy_sample[rn]) stalled_on_sample = true;
                }
            };
            auto check_q_dst = [&](std::uint8_t qn) {
                if (q_busy[qn]) {
                    can_decode = false;
                    if (q_busy_sample[qn]) stalled_on_sample = true;
                }
            };
            auto check_q_src = [&](std::uint8_t qn) {
                if (!q_lane_ready[qn][0]) {
                    can_decode = false;
                    if (q_busy_sample[qn]) stalled_on_sample = true;
                }
            };

            switch (d.op) {
                case OP_ADD: case OP_SUB: case OP_AND: case OP_OR: case OP_XOR:
                case OP_MUL: case OP_LODCALC:
                    check_s(d.rd); check_s(d.ra); check_s(d.rb); break;
                case OP_ADDI: case OP_SHLI: case OP_SHRI:
                    check_s(d.rd); check_s(d.ra); break;
                case OP_LUI:
                    check_s(d.rd); break;
                case OP_BEQ: case OP_BNE: case OP_BLT:
                    check_s(d.ra); check_s(d.rb); break;
                case OP_QPACK:
                    check_s(d.ra); check_s(d.rb);
                    check_q_dst(d.rd & 7u);
                    break;
                case OP_QADD: case OP_QMUL: case OP_QMAD: {
                    std::uint8_t qd = d.rd & 7u, qa = d.ra & 7u, qb = d.rb & 7u;
                    check_q_dst(qd);
                    check_q_src(qa);
                    check_q_src(qb);
                    if (d.op == OP_QMAD) check_q_src(qd);
                    if (vec_issue.has_value() ||
                        (id_ex.has_value() && (id_ex->d.op == OP_QADD || id_ex->d.op == OP_QMUL ||
                                               id_ex->d.op == OP_QMAD || id_ex->d.op == OP_QREDUCE))) {
                        can_decode = false;
                    }
                    break;
                }
                case OP_QREDUCE: {
                    check_s(d.rd);
                    check_q_src(d.ra & 7u);
                    if (vec_issue.has_value() ||
                        (id_ex.has_value() && (id_ex->d.op == OP_QADD || id_ex->d.op == OP_QMUL ||
                                               id_ex->d.op == OP_QMAD || id_ex->d.op == OP_QREDUCE))) {
                        can_decode = false;
                    }
                    if (red_active.has_value() || red_res.has_value()) {
                        can_decode = false;
                    }
                    break;
                }
                case OP_SAMPLE: case OP_QSAMPLE: {
                    check_s(d.ra);
                    if (d.op == OP_SAMPLE) check_s(d.rd);
                    else check_q_dst(d.rd & 7u);
                    // Wait for in-flight LODCALC (gradient unit!)
                    if (grad_res.has_value() || (id_ex.has_value() && id_ex->d.op == OP_LODCALC)) {
                        can_decode = false;
                    }
                    if (issue_spacing_cnt > 0) {
                        can_decode = false;
                    }
                    int slot = free_sample_slot();
                    if (slot < 0) {
                        can_decode = false;
                        stalled_on_sample = true;
                    } else {
                        alloc_sslot = slot;
                    }
                    break;
                }
                default: break;
            }
            if (is_lod) {
                if (grad_res.has_value() || (id_ex.has_value() && id_ex->d.op == OP_LODCALC)) {
                    can_decode = false;
                }
            }
            if (is_fence) {
                bool sample_wait = any_sample_active();
                if (sample_wait) {
                    can_decode = false;
                    stalled_on_sample = true;
                }
                if (mul_s1.has_value() || mul_s2.has_value() ||
                    (id_ex.has_value() && id_ex->d.op == OP_MUL) ||
                    grad_res.has_value() ||
                    (id_ex.has_value() && id_ex->d.op == OP_LODCALC) ||
                    red_active.has_value() || red_res.has_value() ||
                    (id_ex.has_value() && id_ex->d.op == OP_QREDUCE) ||
                    vec_issue.has_value() || vec_s1.has_value() || vec_s2.has_value() ||
                    (id_ex.has_value() && (id_ex->d.op == OP_QPACK || id_ex->d.op == OP_QADD ||
                                           id_ex->d.op == OP_QMUL || id_ex->d.op == OP_QMAD))) {
                    can_decode = false;
                }
            }
            if (is_halt) {
                if (rob_occ > 0u) {
                    can_decode = false;
                    if (any_sample_active()) stalled_on_sample = true;
                }
            }

            if (can_decode) {
                if (is_halt) {
                    // Empty ROB + HALT -> finish immediately!
                    finished = true;
                    next_if_id.reset();
                } else {
                    std::uint32_t rid = next_rob_id++;
                    new_rob = RobEntry{rid, d.op, false, 0, 0};
                    next_id_ex = IdExReg{rid, d, static_cast<std::uint8_t>(alloc_sslot >= 0 ? alloc_sslot : 0)};
                    if ((is_mul || is_lod || is_red || d.op == OP_SAMPLE) && d.rd != 0) {
                        s_set = d.rd;
                        s_set_sample = (d.op == OP_SAMPLE);
                    }
                    if (is_qpack || is_vec || d.op == OP_QSAMPLE) {
                        q_set = d.rd & 7u;
                        q_set_sample = (d.op == OP_QSAMPLE);
                    }
                    if (is_sample) {
                        sample_slots[alloc_sslot] = SampleSlot{
                            true, rid, (d.op == OP_QSAMPLE),
                            static_cast<std::uint8_t>(d.op == OP_QSAMPLE ? (d.rd & 7u) : d.rd), 0
                        };
                        new_spacing = compute_issue_spacing(d) - 1;
                    }
                    next_if_id.reset();
                }
            } else {
                next_pressure = stalled_on_sample;
            }
        }

        // 3. Fetch stage
        if (!finished && !next_if_id.has_value() && !next_halted_fetch) {
            std::uint32_t w = (*imem)[next_pc];
            DecodedInst d = decode_inst(w, next_pc);
            next_if_id = IfIdReg{d};
            if (d.op == OP_HALT) {
                next_halted_fetch = true;
            } else {
                next_pc = static_cast<std::uint16_t>((next_pc + 1u) & 1023u);
            }
        }

        // 4. Clock edge commits
        for (int i = 0; i < s_writes_n; ++i) {
            r[s_writes[i].rd] = s_writes[i].val;
            if (s_writes[i].clr_sb) s_busy[s_writes[i].rd] = false;
            if (s_writes[i].clr_smp) s_busy_sample[s_writes[i].rd] = false;
        }
        for (int i = 0; i < free_sslots_n; ++i) {
            sample_slots[free_sslots[i]].active = false;
        }
        if (vec_wb.has_value()) {
            std::uint8_t qd = vec_wb->qd;
            std::uint8_t lane = vec_wb->lane;
            q[qd][lane] = vec_wb->lval;
            q_lane_ready[qd][lane] = true;
            if (lane == 3) {
                q_busy[qd] = false;
                push_rob_done(vec_wb->rob_id, static_cast<std::uint8_t>(0xc0u | qd),
                              quad_digest_val(q[qd]));
            }
        }
        if (qsample_lane_write) {
            q[qsample_qd][qsample_lane] = qsample_val;
            q_lane_ready[qsample_qd][qsample_lane] = true;
            if (qsample_done) {
                q_busy[qsample_qd] = false;
                q_busy_sample[qsample_qd] = false;
                sample_slots[qsample_free_slot].active = false;
                push_rob_done(qsample_rob_id, static_cast<std::uint8_t>(0xc0u | qsample_qd),
                              quad_digest_val(q[qsample_qd]));
            }
        }
        if (qpack_write) {
            q[qpack_qd] = qpack_vals;
            q_lane_ready[qpack_qd].fill(true);
            q_busy[qpack_qd] = false;
        }
        if (grad_update) grad_reg = next_grad_reg;
        if (s_set != 0) {
            s_busy[s_set] = true;
            s_busy_sample[s_set] = s_set_sample;
        }
        if (q_set >= 0) {
            q_busy[q_set] = true;
            q_busy_sample[q_set] = q_set_sample;
            q_lane_ready[q_set].fill(false);
        }

        for (int i = 0; i < rob_done_n; ++i) {
            for (auto& e : rob) {
                if (e.id == rob_done[i].id) {
                    e.ready = true;
                    e.tag = rob_done[i].tag;
                    e.digest_val = rob_done[i].dval;
                    break;
                }
            }
        }

        if (new_rob.has_value()) rob.push_back(*new_rob);

        pc = next_pc;
        halted_fetch = next_halted_fetch;
        if_id = next_if_id;
        id_ex = next_id_ex;
        ex_tx = next_ex_tx;
        tx_wb = next_tx_wb;
        mul_s1 = next_mul_s1;
        mul_s2 = next_mul_s2;
        grad_res = next_grad_res;
        red_active = next_red_active;
        red_res = next_red_res;
        sample_wb_slot = next_sample_wb_slot;
        vec_issue = next_vec_issue;
        vec_s1 = next_vec_s1;
        vec_s2 = next_vec_s2;
        issue_spacing_cnt = new_spacing;
        scoreboard_pressure = next_pressure;
    }
};

}  // namespace

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    target_socket.register_b_transport(this, &DeviceVP::transport);
    config_reset();
    soft_reset();
}

void DeviceVP::config_reset() {
    cfg_.reset();
}

void DeviceVP::soft_reset() {
    busy_ = false;
    done_ = false;
    limit_hit_ = false;
    err_flag_ = false;
    retired_ops_ = {0, 0};
    digests_ = {texvp::kInitDigest, texvp::kInitDigest};
    ckpt_count_ = 0;
}

void DeviceVP::run_simulation() {
    busy_ = true;
    done_ = false;
    limit_hit_ = false;
    err_flag_ = false;
    retired_ops_ = {0, 0};
    digests_ = {texvp::kInitDigest, texvp::kInitDigest};
    ckpt_count_ = 0;

    std::array<ShaderCore, 2> cores;
    cores[0].reset(0, &imem_[0]);
    cores[1].reset(1, &imem_[1]);

    TexSystem tex;
    tex.reset(&cfg_);

    bool overflow = false;
    for (std::uint32_t cyc = 1; cyc <= texvp::kCycleLimit; ++cyc) {
        std::array<bool, 2> pressure{cores[0].scoreboard_pressure, cores[1].scoreboard_pressure};
        std::array<bool, 2> emit{false, false};
        std::array<texvp::CheckpointRecord, 2> rec{};

        // Step shared texture pipeline first (pops from shader_req_skid, pushes shader_reply_skid)
        // Wait: to ensure 1-cycle latency on shader_req_skid and shader_reply_skid without 0-cycle bypass:
        // If tex.step runs BEFORE cores.step, shader_reply pushed by tex would be popped same cycle by cores!
        // Instead, run cores.step (pops old reply_skid, pushes new req_skid? No, then tex pops new req_skid same cycle!).
        // To have clean 1-cycle latency on BOTH links: snapshot or run cores -> tex and add 1-cycle or let's check exact cycle!
        // Let's trace:
        //   If cores.step runs FIRST, then tex.step runs SECOND:
        //     - cores pushes req into shader_req_skid at cycle T -> tex pops it at cycle T (0 cycles!)
        //     - tex pushes reply into shader_reply_skid at cycle T -> cores pops it at cycle T+1 (1 cycle!)
        //   Earlier we traced t=3 cores pushes shader_req_skid, t=4 tex pops it!
        //   So running tex.step FIRST, then cores.step SECOND gives:
        //     - cores pushes req at T -> tex pops at T+1 (1 cycle!)
        //     - tex pushes reply at T -> cores pops at T (0 cycles -> quad writes at T, scalar at T+1!)
        //   Let's check: with BlendItem.rem = 4, reply pushed at t=14 -> if cores pops at t=14, Quad Lane 0 writes at t=14 (1 cycle early!).
        //   With BlendItem.rem = 5 -> reply pushed at t=15 -> cores pops at t=15 -> Quad Lane 0 at 15, Scalar at 16!!
        tex.step(pressure);
        cores[0].step(cyc, tex, emit[0], rec[0]);
        cores[1].step(cyc, tex, emit[1], rec[1]);

        for (int s = 0; s < 2; ++s) {
            if (emit[s]) {
                if (ckpt_count_ < texvp::kMaxCheckpoints) {
                    ckpts_[ckpt_count_++] = rec[s];
                } else {
                    overflow = true;
                    err_flag_ = true;
                }
            }
        }
        if (overflow) break;
        if (cores[0].finished && cores[1].finished) break;
        if (cyc == texvp::kCycleLimit) {
            limit_hit_ = true;
        }
    }

    for (int s = 0; s < 2; ++s) {
        retired_ops_[s] = cores[s].ops_retired;
        digests_[s] = cores[s].digest;
    }
    busy_ = false;
    done_ = true;
}

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    if (tx.get_byte_enable_ptr() != nullptr) {
        tx.set_response_status(tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE);
        return;
    }
    if (tx.get_data_length() != 4 || tx.get_streaming_width() != 4 || tx.get_data_ptr() == nullptr) {
        tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
        return;
    }
    std::uint64_t addr64 = tx.get_address();
    if ((addr64 & 3u) != 0 || addr64 > 0x3fffu) {
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }
    std::uint32_t addr = static_cast<std::uint32_t>(addr64);
    unsigned char* ptr = tx.get_data_ptr();

    auto read_word = [&]() -> std::uint32_t {
        return static_cast<std::uint32_t>(ptr[0]) |
               (static_cast<std::uint32_t>(ptr[1]) << 8) |
               (static_cast<std::uint32_t>(ptr[2]) << 16) |
               (static_cast<std::uint32_t>(ptr[3]) << 24);
    };
    auto write_word = [&](std::uint32_t v) {
        ptr[0] = static_cast<unsigned char>(v & 0xffu);
        ptr[1] = static_cast<unsigned char>((v >> 8) & 0xffu);
        ptr[2] = static_cast<unsigned char>((v >> 16) & 0xffu);
        ptr[3] = static_cast<unsigned char>((v >> 24) & 0xffu);
    };

    if (tx.get_command() == tlm::TLM_WRITE_COMMAND) {
        std::uint32_t val = read_word();
        switch (addr) {
            case 0x0000: {
                bool soft = (val & 1u) != 0;
                bool start = (val & 2u) != 0;
                bool cfg_rst = (val & 4u) != 0;
                if (cfg_rst) config_reset();
                if (soft) soft_reset();
                if (start && !soft && !cfg_rst && !busy_) {
                    run_simulation();
                }
                break;
            }
            case 0x0008:
                imem_stream_sel_ = val & 1u;
                break;
            case 0x000c:
                imem_addr_sel_ = val & 0x3ffu;
                break;
            case 0x0010:
                if (busy_) {
                    err_flag_ = true;
                } else {
                    imem_[imem_stream_sel_][imem_addr_sel_] = val;
                }
                break;
            case 0x0014:
                cfg_addr_sel_ = val & 0x3fffu;
                break;
            case 0x0018:
                if (busy_) {
                    err_flag_ = true;
                } else {
                    std::uint32_t idx = cfg_addr_sel_;
                    if (idx < 4u) {
                        cfg_.surf[idx].virt = (val & 1u) != 0;
                        cfg_.surf[idx].clamp = (val & 2u) != 0;
                    } else if (idx >= 0x10u && idx < 0x30u) {
                        std::uint32_t s = (idx - 0x10u) >> 3;
                        std::uint32_t w = (idx - 0x10u) & 7u;
                        cfg_.surf[s].zmask[w] = val;
                    } else if (idx >= 0x2000u && idx < 0x4000u) {
                        std::uint32_t vtile = idx - 0x2000u;
                        cfg_.ptmap[vtile] = static_cast<std::uint16_t>(val & 0x1fffu);
                        cfg_.ptmap_custom[vtile] = true;
                    }
                }
                break;
            default:
                tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
                return;
        }
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
    } else if (tx.get_command() == tlm::TLM_READ_COMMAND) {
        std::uint32_t val = 0;
        if (addr >= 0x1000u && addr <= 0x3ffcu) {
            std::uint32_t off_bytes = addr - 0x1000u;
            std::uint32_t idx = off_bytes / 12u;
            std::uint32_t word_off = (off_bytes % 12u) >> 2;
            const auto& rec = ckpts_[idx];
            if (word_off == 0) {
                val = (static_cast<std::uint32_t>(rec.stream) << 16) | rec.idx;
            } else if (word_off == 1) {
                val = rec.cyc;
            } else {
                val = rec.digest;
            }
        } else {
            switch (addr) {
                case 0x0000:
                    val = (busy_ ? 1u : 0u) | (done_ ? 2u : 0u) |
                          (limit_hit_ ? 4u : 0u) | (err_flag_ ? 8u : 0u);
                    break;
                case 0x0004:
                    val = texvp::kCycleLimit;
                    break;
                case 0x0020:
                    val = retired_ops_[0];
                    break;
                case 0x0024:
                    val = retired_ops_[1];
                    break;
                case 0x0028:
                    val = digests_[0];
                    break;
                case 0x002c:
                    val = digests_[1];
                    break;
                case 0x0030:
                    val = ckpt_count_ & 0x7ffu;
                    break;
                default:
                    tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
                    return;
            }
        }
        write_word(val);
        tx.set_response_status(tlm::TLM_OK_RESPONSE);
    } else {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
    }
}
