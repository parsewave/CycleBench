#include "device_vp.h"
#include "sim_state.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <vector>

namespace dvp {

namespace {
constexpr std::array<u32, 9> kAnisoRecip = {0, 256, 128, 85, 64, 51, 42, 36, 32};

inline i32 sign_ext(u32 v, int bits) {
    u32 m = 1u << (bits - 1);
    u32 mask = (1u << bits) - 1;
    v &= mask;
    return static_cast<i32>((v ^ m) - m);
}

inline u32 fnv_step(u32 h, u8 tag, u32 val) {
    u8 bytes[5] = {
        tag,
        static_cast<u8>(val & 0xffu),
        static_cast<u8>((val >> 8) & 0xffu),
        static_cast<u8>((val >> 16) & 0xffu),
        static_cast<u8>((val >> 24) & 0xffu)
    };
    for (u8 b : bytes) {
        h = (h ^ b) * kFnvPrime;
    }
    return h;
}

inline DecodedInstr decode_word(u32 raw, u16 pc) {
    DecodedInstr d;
    d.raw = raw;
    d.pc = pc;
    d.op = static_cast<u8>((raw >> 26) & 0x3fu);
    d.rd = static_cast<u8>((raw >> 22) & 0xfu);
    d.ra = static_cast<u8>((raw >> 18) & 0xfu);
    d.rb = static_cast<u8>((raw >> 14) & 0xfu);
    d.valid = true;
    if (d.op == OP_ADDI) {
        d.imm = sign_ext(raw >> 6, 12);
    } else if (d.op == OP_SHLI || d.op == OP_SHRI) {
        d.imm = static_cast<i32>((raw >> 6) & 0x1fu);
    } else if (d.op == OP_LUI) {
        d.imm = static_cast<i32>((raw >> 6) & 0xffffu);
    } else if (d.op == OP_BEQ || d.op == OP_BNE || d.op == OP_BLT) {
        d.imm = sign_ext(raw >> 4, 10);
    } else if (d.op == OP_JMP) {
        d.imm = static_cast<i32>(raw & 0x3ffu);
    } else if (d.op == OP_SAMPLE || d.op == OP_QSAMPLE) {
        d.surf = static_cast<u8>((raw >> 16) & 0x3u);
        d.bias = static_cast<u8>((raw >> 13) & 0x7u);
        d.mode = static_cast<u8>((raw >> 11) & 0x3u);
        if (d.op == OP_QSAMPLE) d.rd &= 7u;
    }
    if (d.op >= OP_QPACK && d.op <= OP_QMAD) {
        d.rd &= 7u;
        d.ra &= 7u;
        d.rb &= 7u;
    } else if (d.op == OP_QREDUCE) {
        d.ra &= 7u;
    }
    return d;
}

inline u8 l1_set_index(u32 a) {
    u32 lo = (((a >> 8) & 1u) << 5) | (((a >> 2) & 3u) << 3) | (((a >> 4) & 1u) << 2) | (a & 3u);
    u32 hi = (((a >> 12) & 7u) << 3) | (((a >> 15) & 3u) << 1) | ((a >> 9) & 1u);
    return static_cast<u8>((lo ^ hi) & 0x3fu);
}

inline u16 l1_tag(u32 a) {
    return static_cast<u16>((((a >> 9) & 0xffu) << 3) | ((a >> 5) & 7u));
}

inline u8 sram_bank(u32 a) {
    return static_cast<u8>(((a & 3u) ^ ((a >> 4) & 3u)) & 3u);
}

template <int N>
void plru_touch(u32& tree, int way) {
    int node = 1;
    int levels = (N == 16) ? 4 : 3;
    for (int lvl = 0; lvl < levels; ++lvl) {
        int b = (way >> (levels - 1 - lvl)) & 1;
        if (b == 0) {
            tree |= (1u << (node - 1));
        } else {
            tree &= ~(1u << (node - 1));
        }
        node = (node << 1) | b;
    }
}

template <int N>
int plru_victim(u32 tree) {
    int node = 1;
    int levels = (N == 16) ? 4 : 3;
    for (int lvl = 0; lvl < levels; ++lvl) {
        int b = (tree >> (node - 1)) & 1u;
        node = (node << 1) | b;
    }
    return node - N;
}

} // namespace
} // namespace dvp

using namespace dvp;

struct DeviceVP::Impl {
    // MMIO & configuration state
    bool busy = false;
    bool done = false;
    bool limit_hit = false;
    bool err = false;

    u8 stream_sel = 0;
    u16 imem_idx = 0;
    u16 cfg_idx = 0;

    std::array<std::array<u32, 1024>, 2> imem{};

    // Config space
    std::array<bool, 4> surf_virt{};
    std::array<bool, 4> surf_clamp{};
    std::array<std::array<u32, 8>, 4> zmask{};
    std::array<u16, 8192> ptmap{};
    std::array<bool, 8192> ptmap_custom{};

    // Outputs
    std::array<u32, 2> ops{};
    std::array<u32, 2> digest{kFnvInit, kFnvInit};
    std::vector<CkptRecord> ckpts;

    // ---------------------------------------------------------
    // Shader Core State (per stream 0, 1)
    // ---------------------------------------------------------
    struct Shader {
        u8 id = 0;
        std::array<u32, 16> r{};
        std::array<std::array<u16, 4>, 8> q{};

        // Gradient register
        u8 grad_taps = 1;
        i32 grad_du = 0;
        i32 grad_dv = 0;
        u8 grad_lod = 0;
        u8 grad_lf = 0;

        // Fetch & pipeline
        u16 pc = 0;
        bool halted_fetch = false;
        bool finished = false;
        DecodedInstr fetch_hold{};
        DecodedInstr id_reg{};
        DecodedInstr ex_reg{};
        DecodedInstr tex_reg{};
        DecodedInstr wb_reg{};

        // Scoreboards & resource trackers (cycle at which resource becomes free in ID)
        std::array<u32, 16> sb_scalar_free{}; // cycle when scalar reg ready in ID (for RAW/WAW)
        std::array<u32, 16> sb_alu_free{};    // cycle when ALU reg clears WB (for WAW with MUL/LODCALC, or RAW for LODCALC)
        std::array<u8, 16>  sb_writer_kind{}; // 0=none/alu, 1=mul, 2=lod, 3=qred, 4=sample
        u32 grad_free_cycle = 0;
        u32 vec_free_cycle = 0;
        std::array<u32, 8> q_free_cycle{};
        std::array<std::array<u32, 4>, 8> q_lane_ready{};
        u32 fence_free_cycle = 0; // max completion cycle of earlier mul/lod/vec/red/sample
        u32 sample_space_free = 0;

        // Sample slots & issue FIFO
        std::array<SampleSlot, 6> slots{};
        std::deque<ShaderReq> issue_fifo; // cap 2
        bool pressure = false;

        // 16-entry ROB (tracks retire_at cycles in-order)
        std::deque<RobEntry> rob;
        u32 seq_counter = 0;

        // Functional state snapshot for execution at EX
        // (Actually since ID stalls on all true RAW/WAW hazards before EX,
        //  updating functional arch state sequentially at EX/retire works cleanly,
        //  WAIT: branches resolve in EX, and instructions in ROB before EX are already resolved!)
        // Wait: if an instruction is in EX, could a younger instruction behind a stalled SAMPLE
        // already update r/q before an older instruction? NO, in-order ID/EX!
        // Only thing: what if a branch is NOT taken and older SAMPLE was before it?
        // The branch still has accurate values if it waits on RAW!
        // Wait: what about functional state of r/q/grad?
        // If we evaluate functional value when instruction passes ID->EX (or in EX) using
        // a dedicated functional state table updated in EX, since EX is strictly in-order
        // and ID never lets an instruction into EX with unresolved RAW/WAW hazards,
        // the register values at EX are 100% identical to architectural sequential order!
    };

    std::array<Shader, 2> sh{};

    // ---------------------------------------------------------
    // 13 Skid Buffers
    // ---------------------------------------------------------
    std::array<SkidBuf<ShaderReq>, 2> link_shader_req;
    std::array<SkidBuf<ShaderReply>, 2> link_shader_reply;
    std::array<SkidBuf<DemandBlockReq>, 2> link_demand_blk;
    SkidBuf<BlockReturn> link_blk_ret;
    SkidBuf<PrefetchReq> link_prefetch;
    SkidBuf<MemReq> link_mem_req;
    SkidBuf<UpgradeMsg> link_upgrade;
    SkidBuf<FillReturn> link_fill_ret;
    SkidBuf<WalkReq> link_walk_req;
    SkidBuf<WalkReturn> link_walk_ret;

    // ---------------------------------------------------------
    // Shared Sampler & Translation
    // ---------------------------------------------------------
    u8 pass_credits = 6;
    u8 ingress_sel = 0;
    u8 burst_cnt = 0;
    std::deque<u8> recirc_fifo; // stores completion slot_ids, cap 6
    std::array<CompletionSlot, 12> ctable{};

    // Pass expander / splitter / dedup / drain pipeline
    struct ExpanderState {
        bool valid = false;
        u8 slot_id = 0;
        u8 stream = 0;
        u8 surf = 0;
        u8 mip = 0;
        u8 num_blocks = 0;
        struct BlkDesc {
            u8 bx = 0;
            u8 by = 0;
            bool zmask = false;
        };
        BlkDesc blks[4]{};
        u32 split_ready_cycle = 0;
    };
    std::deque<ExpanderState> splitter_q; // pipelined expander/splitter
    std::deque<DemandBlockReq> drain_queue; // cap 4 blocks awaiting drain

    // TLB & Directory Cache & Walker
    std::array<TlbEntry, 16> tlb{};
    u32 tlb_plru = 0;
    std::array<DirEntry, 8> dir_cache{};
    u32 dir_plru = 0;
    std::array<WalkSlot, 4> walk_slots{};
    std::deque<DemandBlockReq> tlb_retry_q; // blocks waiting after walk completion

    // Prefetcher
    std::array<FhtEntry, 16> fht{};
    bool has_parent_slot = false;
    struct PfProbe {
        u8 stream = 0;
        u8 surf = 0;
        u8 mip = 0;
        u8 bx = 0;
        u8 by = 0;
        bool is_parent = false;
    };
    PfProbe parent_slot{};
    std::deque<PfProbe> pf_queue; // cap 4
    u32 pf_space_free = 0;

    // ---------------------------------------------------------
    // Shared L1 Cache, MSHRs, Memory Banks, Return Bus
    // ---------------------------------------------------------
    std::array<std::deque<DemandBlockReq>, 2> demand_fifo; // cap 4 each
    u8 cache_stream_sel = 0;
    std::array<std::array<L1Way, 4>, 64> l1{};
    std::array<MshrEntry, 8> mshrs{};
    std::array<MemRecord, 8> mem_recs{};
    std::deque<FillReturn> fill_ret_fifo; // cap 4

    struct FillFanoutState {
        bool active = false;
        u8 mshr_id = 0;
        u8 waiter_idx = 0;
        bool l1_written = false;
    } fill_fanout{};

    // 4 SRAM Banks
    std::array<BankState, 4> banks{};

    // 64-bit Split Return Bus
    struct ReturnBus {
        bool active = false;
        bool is_walk = false;
        u8 beats_left = 0;
        u8 cooldown = 0;
        u8 bank = 0;
        u8 walk_burst_cnt = 0;
        u8 bank_ptr = 0;
        u8 last_bank = 0;
        bool last_was_walk = false;
        MemReq req{};
    } rbus{};

    u32 cycle = 0;

    Impl() {
        config_reset();
        soft_reset();
    }

    void config_reset() {
        surf_virt.fill(false);
        surf_clamp.fill(false);
        for (auto& z : zmask) z.fill(0);
        for (u32 v = 0; v < 8192; ++v) {
            u32 ty = (v >> 4) & 0xfu;
            ptmap[v] = static_cast<u16>((v ^ ty) & 0x1fffu);
            ptmap_custom[v] = false;
        }
    }

    void soft_reset() {
        busy = false;
        done = false;
        limit_hit = false;
        err = false;
        ops.fill(0);
        digest.fill(kFnvInit);
        ckpts.clear();
        cycle = 0;

        for (u8 s = 0; s < 2; ++s) {
            sh[s] = Shader{};
            sh[s].id = s;
            link_shader_req[s].reset();
            link_shader_reply[s].reset();
            link_demand_blk[s].reset();
            demand_fifo[s].clear();
        }
        link_blk_ret.reset();
        link_prefetch.reset();
        link_mem_req.reset();
        link_upgrade.reset();
        link_fill_ret.reset();
        link_walk_req.reset();
        link_walk_ret.reset();

        pass_credits = 6;
        ingress_sel = 0;
        burst_cnt = 0;
        recirc_fifo.clear();
        for (auto& c : ctable) c = CompletionSlot{};
        splitter_q.clear();
        drain_queue.clear();

        for (auto& e : tlb) e = TlbEntry{};
        tlb_plru = 0;
        for (auto& e : dir_cache) e = DirEntry{};
        dir_plru = 0;
        for (auto& w : walk_slots) w = WalkSlot{};
        tlb_retry_q.clear();

        for (auto& f : fht) f = FhtEntry{};
        has_parent_slot = false;
        pf_queue.clear();
        pf_space_free = 0;

        for (auto& set : l1)
            for (auto& w : set)
                w = L1Way{};
        for (auto& m : mshrs) m = MshrEntry{};
        for (auto& r : mem_recs) r = MemRecord{};
        fill_ret_fifo.clear();
        fill_fanout = FillFanoutState{};
        for (auto& b : banks) b = BankState{};
        rbus = ReturnBus{};
    }

    // ---------------------------------------------------------
    // Texture Helper Functions
    // ---------------------------------------------------------
    i32 bound_coord(u8 s, u8 m, i32 c) const {
        i32 dim = 256 >> m;
        if (surf_clamp[s]) {
            if (c < 0) return 0;
            if (c >= dim) return dim - 1;
            return c;
        }
        return c & (dim - 1);
    }

    bool is_zmasked(u8 s, u8 tx, u8 ty) const {
        return ((zmask[s][ty >> 1] >> (16u * (ty & 1u) + tx)) & 1u) != 0;
    }

    u16 map_tile(u8 s, u16 vtile) const {
        if (!surf_virt[s]) return vtile;
        return ptmap[vtile];
    }

    u8 fetch_texel(u8 s, u8 m, i32 x, i32 y) const {
        x = bound_coord(s, m, x);
        y = bound_coord(s, m, y);
        u8 tx = static_cast<u8>(x >> 4);
        u8 ty = static_cast<u8>(y >> 4);
        if (is_zmasked(s, tx, ty)) return 0;
        u8 bx = static_cast<u8>(x >> 2);
        u8 by = static_cast<u8>(y >> 2);
        u16 vtile = static_cast<u16>(((s & 3u) << 11) | ((m & 7u) << 8) | ((ty & 0xfu) << 4) | (tx & 0xfu));
        u16 phys = map_tile(s, vtile);
        u32 a = (static_cast<u32>(phys) << 4) | ((by & 3u) << 2) | (bx & 3u);
        u32 p = static_cast<u32>(4 * (y & 3) + (x & 3));
        u32 w = p >> 2;
        u32 word = ((((a << 2) | w) * 0x04010201u) + 0x13572468u);
        return static_cast<u8>((word >> (8u * (p & 3u))) & 0xffu);
    }

    u32 eval_bilin(u8 s, u8 h, i32 x, i32 y, u32 fu, u32 fv) const {
        u32 t00 = fetch_texel(s, h, x, y);
        u32 t10 = fetch_texel(s, h, x + 1, y);
        u32 t01 = fetch_texel(s, h, x, y + 1);
        u32 t11 = fetch_texel(s, h, x + 1, y + 1);
        return (16u - fu) * (16u - fv) * t00 +
               fu * (16u - fv) * t10 +
               (16u - fu) * fv * t01 +
               fu * fv * t11;
    }

    void compute_sample_functional(Shader& shd, const DecodedInstr& ins, ShaderReq& req) const {
        u32 uv = shd.r[ins.ra];
        u16 u = static_cast<u16>(uv & 0xfffu);
        u16 v = static_cast<u16>((uv >> 16) & 0xfffu);
        u8 m = static_cast<u8>(std::min<u32>(7u, static_cast<u32>(shd.grad_lod) + ins.bias));
        req.stream = shd.id;
        req.is_quad = (ins.op == OP_QSAMPLE);
        req.surf = ins.surf;
        req.mode = ins.mode;
        req.mip = m;
        req.lf = shd.grad_lf;
        req.taps = shd.grad_taps;
        req.dir_u = shd.grad_du;
        req.dir_v = shd.grad_dv;
        req.u = u;
        req.v = v;

        u32 U = u >> m;
        u32 V = v >> m;
        u32 fu = U & 15u;
        u32 fv = V & 15u;
        u32 taps_used = 1;
        u32 raw_sum = 0;

        int nlanes = req.is_quad ? 4 : 1;
        for (int k = 0; k < nlanes; ++k) {
            i32 ix = static_cast<i32>(U >> 4) + (k & 1);
            i32 iy = static_cast<i32>(V >> 4) + (k >> 1);
            u32 pix = 0;
            if (ins.mode == 0) { // NEAR
                pix = static_cast<u32>(fetch_texel(ins.surf, m, ix, iy)) << 8;
            } else if (ins.mode == 1) { // BILIN
                pix = eval_bilin(ins.surf, m, ix, iy, fu, fv);
            } else if (ins.mode == 2) { // TRILIN
                u32 p0 = eval_bilin(ins.surf, m, ix, iy, fu, fv);
                if (shd.grad_lf == 0 || m == 7) {
                    pix = p0;
                } else {
                    u32 U1 = u >> (m + 1);
                    u32 V1 = v >> (m + 1);
                    i32 ix1 = static_cast<i32>(U1 >> 4) + (k & 1);
                    i32 iy1 = static_cast<i32>(V1 >> 4) + (k >> 1);
                    u32 p1 = eval_bilin(ins.surf, static_cast<u8>(m + 1), ix1, iy1, U1 & 15u, V1 & 15u);
                    pix = ((16u - shd.grad_lf) * p0 + static_cast<u32>(shd.grad_lf) * p1) >> 4;
                    taps_used = 2;
                }
            } else { // ANISO
                taps_used = shd.grad_taps;
                u32 s_acc = 0;
                for (u32 j = 0; j < taps_used; ++j) {
                    s_acc += eval_bilin(ins.surf, m, ix + shd.grad_du * static_cast<i32>(j),
                                        iy + shd.grad_dv * static_cast<i32>(j), fu, fv);
                }
                raw_sum = s_acc;
                pix = ((s_acc * kAnisoRecip[taps_used]) >> 8) & 0xffffu;
            }
            req.q_result[k] = static_cast<u16>(pix & 0xffffu);
        }
        if (!req.is_quad) {
            u32 val24 = (ins.mode == 3) ? (raw_sum & 0xffffffu) : (req.q_result[0] & 0xffffu);
            req.raw_result = (taps_used << 28) | (static_cast<u32>(m) << 25) | val24;
        } else {
            u32 lo = static_cast<u32>(req.q_result[0]) | (static_cast<u32>(req.q_result[1]) << 16);
            u32 hi = static_cast<u32>(req.q_result[2]) | (static_cast<u32>(req.q_result[3]) << 16);
            req.raw_result = lo ^ hi;
        }
    }

    // ---------------------------------------------------------
    // Main Simulation Loop
    // ---------------------------------------------------------
    void run_simulation() {
        busy = true;
        done = false;
        limit_hit = false;
        err = false;

        // Cycle loop up to kCycleLimit
        // Note: cycle 0..kCycleLimit-1; retirement happens at cycle c (1-based: op 0 retires at cycle 5).
        // Let's advance cycle from 0 to kCycleLimit:
        // At cycle = 0: IF fetches op 0. At cycle = 5: op 0 retires!
        for (cycle = 0; cycle <= kCycleLimit; ++cycle) {
            // Check if both streams are completely done
            if (sh[0].finished && sh[1].finished) {
                done = true;
                busy = false;
                return;
            }
            if (cycle == kCycleLimit) {
                limit_hit = true;
                done = true;
                busy = false;
                return;
            }

            bool overflow = step_cycle();
            if (overflow) {
                err = true;
                done = true;
                busy = false;
                return;
            }
            if (sh[0].finished && sh[1].finished) {
                done = true;
                busy = false;
                return;
            }
        }
    }

    // ---------------------------------------------------------
    // Helper: Retire from ROB
    // ---------------------------------------------------------
    bool retire_shaders() {
        bool overflow = false;
        rob_retired_this_cycle = {false, false};
        // Simultaneous checkpoints appear in stream order 0 then 1
        for (u8 s = 0; s < 2; ++s) {
            Shader& shd = sh[s];
            if (!shd.rob.empty() && shd.rob.front().ready && shd.rob.front().retire_at <= cycle) {
                const RobEntry& e = shd.rob.front();
                digest[s] = fnv_step(digest[s], e.tag, e.val);
                ops[s] += 1;
                if ((ops[s] & 127u) == 0) {
                    if (ckpts.size() >= kMaxCkpts) {
                        overflow = true;
                    } else {
                        u32 idx = stream_ckpt_idx[s]++;
                        u32 delta = cycle - stream_last_ckpt[s];
                        stream_last_ckpt[s] = cycle;
                        CkptRecord rec;
                        rec.id = (static_cast<u32>(s) << 16) | (idx & 0xffffu);
                        rec.cyc = delta;
                        rec.digest = digest[s];
                        ckpts.push_back(rec);
                    }
                }
                if (e.is_sample) {
                    shd.slots[e.sample_slot].busy = false;
                }
                shd.rob.pop_front();
                rob_retired_this_cycle[s] = true;
            }
            if (shd.halted_fetch && !shd.id_reg.valid && !shd.fetch_hold.valid &&
                !shd.ex_reg.valid && shd.rob.empty()) {
                shd.finished = true;
            }
        }
        return overflow;
    }

    std::array<u32, 2> stream_last_ckpt{};
    std::array<u32, 2> stream_ckpt_idx{};
    std::array<bool, 2> rob_retired_this_cycle{};

    // ---------------------------------------------------------
    // Step Shared Memory -> Return Bus -> L1 -> Walker -> Sampler
    // ---------------------------------------------------------
    void step_memory_and_cache() {
        // 1. Return Bus -> fill_ret_link / walk_ret_link
        if (rbus.cooldown > 0) {
            --rbus.cooldown;
        }
        if (rbus.active) {
            if (rbus.beats_left > 1) {
                --rbus.beats_left;
            } else {
                // Last beat: push onto fill_ret_link or walk_ret_link
                if (rbus.is_walk) {
                    if (link_walk_ret.can_push()) {
                        WalkReturn wr;
                        wr.walk_slot = rbus.req.walk_slot;
                        wr.is_dir = rbus.req.is_dir;
                        link_walk_ret.push(wr);
                        rbus.active = false;
                        rbus.last_bank = rbus.bank;
                        rbus.last_was_walk = true;
                    }
                } else {
                    if (link_fill_ret.can_push()) {
                        FillReturn fr;
                        fr.mshr_id = rbus.req.mshr_id;
                        fr.gen = rbus.req.gen;
                        fr.is_prefetch = rbus.req.is_prefetch;
                        link_fill_ret.push(fr);
                        mem_recs[fr.mshr_id].completed = true;
                        mem_recs[fr.mshr_id].active = false;
                        rbus.active = false;
                        rbus.cooldown = 2;
                        rbus.last_bank = rbus.bank;
                        rbus.last_was_walk = false;
                    }
                }
            }
        }

        // Arbitrate next transfer onto Return Bus if idle
        if (!rbus.active && rbus.cooldown == 0) {
            // Check all 4 banks starting from rbus.bank_ptr
            int chosen = -1;
            int ready_cnt = 0;
            for (int off = 0; off < 4; ++off) {
                if (banks[off].busy && banks[off].data_ready) ++ready_cnt;
            }
            for (int off = 0; off < 4; ++off) {
                int b = (rbus.bank_ptr + off) & 3;
                if (banks[b].busy && banks[b].data_ready) {
                    bool is_pf = !banks[b].active.is_walk && banks[b].active.is_prefetch &&
                                 !mem_recs[banks[b].active.mshr_id].upgraded;
                    if (!is_pf) {
                        chosen = b;
                        break;
                    }
                }
            }
            if (chosen < 0) {
                for (int off = 0; off < 4; ++off) {
                    int b = (rbus.bank_ptr + off) & 3;
                    if (banks[b].busy && banks[b].data_ready) {
                        chosen = b;
                        break;
                    }
                }
            }
            if (chosen >= 0) {
                rbus.active = true;
                rbus.bank = static_cast<u8>(chosen);
                rbus.req = banks[chosen].active;
                rbus.is_walk = rbus.req.is_walk;
                rbus.beats_left = rbus.is_walk ? 1 : 2;
                banks[chosen].data_ready = false;
                if (ready_cnt > 1) {
                    rbus.bank_ptr = static_cast<u8>((chosen + 1) & 3);
                }
                // Note: bank stays in recovery until recover_done_cycle
            }
        }

        // 2. SRAM Banks progress + intake
        // Accept upgrade messages
        if (link_upgrade.valid()) {
            const UpgradeMsg& u = link_upgrade.front();
            if (mem_recs[u.mshr_id].active && mem_recs[u.mshr_id].gen == u.gen) {
                mem_recs[u.mshr_id].upgraded = true;
            }
            link_upgrade.pop();
        }
        // Accept mem_req_link and walk_req_link into bank FIFOs
        if (link_mem_req.valid()) {
            const MemReq& mr = link_mem_req.front();
            if (banks[mr.bank].fifo.size() < 4) {
                banks[mr.bank].fifo.push_back(mr);
                mem_recs[mr.mshr_id].active = true;
                mem_recs[mr.mshr_id].completed = false;
                mem_recs[mr.mshr_id].upgraded = false;
                mem_recs[mr.mshr_id].is_prefetch = mr.is_prefetch;
                mem_recs[mr.mshr_id].gen = mr.gen;
                mem_recs[mr.mshr_id].bank = mr.bank;
                link_mem_req.pop();
            }
        }
        if (link_walk_req.valid()) {
            const WalkReq& wr = link_walk_req.front();
            u8 b = sram_bank(wr.addr);
            if (banks[b].fifo.size() < 4) {
                MemReq mr;
                mr.addr = wr.addr;
                mr.is_walk = true;
                mr.is_dir = wr.is_dir;
                mr.walk_slot = wr.walk_slot;
                mr.bank = b;
                banks[b].fifo.push_back(mr);
                link_walk_req.pop();
            }
        }
        for (int b = 0; b < 4; ++b) {
            BankState& bk = banks[b];
            if (bk.busy) {
                if (!bk.data_ready && cycle >= bk.access_done_cycle &&
                    (!rbus.active || rbus.bank != b)) {
                    // Wait: data_ready becomes true when access finishes;
                    // bank clears busy when BOTH return bus took data AND recovery finished!
                }
                if (cycle == bk.access_done_cycle) {
                    bk.data_ready = true;
                }
                if (!bk.data_ready && (!rbus.active || rbus.bank != b) && cycle >= bk.recover_done_cycle) {
                    bk.busy = false;
                }
            }
            if (!bk.busy && !bk.fifo.empty()) {
                bk.active = bk.fifo.front();
                bk.fifo.pop_front();
                bk.busy = true;
                bk.data_ready = false;
                // Access latency = 8 cycles, total cycle (with recovery) = 14 cycles!
                // Wait: let's check exact access & recovery numbers!
                bk.access_done_cycle = cycle + 7;
                bk.recover_done_cycle = bk.active.is_walk ? (cycle + 14) : (cycle + 15);
            }
        }

        // 3. Fill Return FIFO & Fill Fanout Sequencer & L1 Single Tag/Data Port
        if (link_fill_ret.valid() && fill_ret_fifo.size() < 4) {
            fill_ret_fifo.push_back(link_fill_ret.front());
            link_fill_ret.pop();
        }
        if (!fill_fanout.active && !fill_ret_fifo.empty()) {
            FillReturn fr = fill_ret_fifo.front();
            fill_ret_fifo.pop_front();
            fill_fanout.active = true;
            fill_fanout.mshr_id = fr.mshr_id;
            fill_fanout.waiter_idx = 0;
            fill_fanout.l1_written = false;
        }

        // L1 tag/data port arbitration (single port/cycle):
        // Priority: 1) fill_fanout L1 write, 2) demand_fifo (0/1), 3) prefetch_link
        bool l1_port_used = false;
        if (fill_fanout.active) {
            MshrEntry& m = mshrs[fill_fanout.mshr_id];
            if (!fill_fanout.l1_written) {
                // Write line into L1
                u8 set = l1_set_index(m.phys_block);
                u16 tag = l1_tag(m.phys_block);
                int vic = -1;
                for (int w = 0; w < 4; ++w) {
                    if (!l1[set][w].valid) { vic = w; break; }
                }
                while (vic < 0) {
                    for (int w = 0; w < 4; ++w) {
                        if (l1[set][w].rrpv == 3) { vic = w; break; }
                    }
                    if (vic < 0) {
                        for (int w = 0; w < 4; ++w) {
                            if (l1[set][w].rrpv < 3) ++l1[set][w].rrpv;
                        }
                    }
                }
                l1[set][vic].valid = true;
                l1[set][vic].tag = tag;
                if (m.is_prefetch && !m.upgraded) {
                    l1[set][vic].rrpv = 3;
                } else if (m.mip >= 2) {
                    l1[set][vic].rrpv = 0;
                } else {
                    l1[set][vic].rrpv = 1;
                }
                fill_fanout.l1_written = true;
                l1_port_used = true;
                if (m.waiter_count == 0) {
                    m.valid = false;
                    fill_fanout.active = false;
                }
            } else {
                // Fanout block returns to waiters (1/cycle via link_blk_ret)
                if (fill_fanout.waiter_idx < m.waiter_count && link_blk_ret.can_push()) {
                    BlockReturn br;
                    br.stream = m.waiters[fill_fanout.waiter_idx].stream;
                    br.slot_id = m.waiters[fill_fanout.waiter_idx].slot_id;
                    br.blk_idx = m.waiters[fill_fanout.waiter_idx].blk_idx;
                    link_blk_ret.push(br);
                    ++fill_fanout.waiter_idx;
                    if (fill_fanout.waiter_idx >= m.waiter_count) {
                        m.valid = false;
                        fill_fanout.active = false;
                    }
                }
            }
        }

        // Demand FIFOs receive from link_demand_blk (after TLB!)
        for (int s = 0; s < 2; ++s) {
            if (link_demand_blk[s].valid() && demand_fifo[s].size() < 4) {
                demand_fifo[s].push_back(link_demand_blk[s].front());
                link_demand_blk[s].pop();
            }
        }

        // L1 Demand lookup if port free
        if (!l1_port_used) {
            int pick = -1;
            bool p0 = sh[0].pressure && !demand_fifo[0].empty();
            bool p1 = sh[1].pressure && !demand_fifo[1].empty();
            if (p0 && !p1) pick = 0;
            else if (p1 && !p0) pick = 1;
            else {
                for (int off = 0; off < 2; ++off) {
                    int s = (cache_stream_sel + off) & 1;
                    if (!demand_fifo[s].empty()) { pick = s; break; }
                }
            }
            if (pick >= 0) {
                DemandBlockReq req = demand_fifo[pick].front();
                u8 set = l1_set_index(req.phys_block);
                u16 tag = l1_tag(req.phys_block);
                int hit_way = -1;
                for (int w = 0; w < 4; ++w) {
                    if (l1[set][w].valid && l1[set][w].tag == tag) {
                        hit_way = w;
                        break;
                    }
                }
                if (hit_way >= 0) {
                    if (link_blk_ret.can_push()) {
                        bool both = !demand_fifo[0].empty() && !demand_fifo[1].empty();
                        l1[set][hit_way].rrpv = 0;
                        BlockReturn br{req.stream, req.slot_id, req.blk_idx};
                        link_blk_ret.push(br);
                        demand_fifo[pick].pop_front();
                        if (both) cache_stream_sel = static_cast<u8>(pick ^ 1);
                        l1_port_used = true;
                    }
                } else {
                    // Check MSHRs
                    int m_hit = -1;
                    int m_free = -1;
                    for (int i = 0; i < 8; ++i) {
                        if (mshrs[i].valid && mshrs[i].phys_block == req.phys_block) {
                            m_hit = i;
                            break;
                        }
                        if (!mshrs[i].valid && m_free < 0) m_free = i;
                    }
                    if (m_hit >= 0) {
                        MshrEntry& me = mshrs[m_hit];
                        if (me.waiter_count < 4) {
                            bool need_upg = (me.is_prefetch && !me.upgraded);
                            if (!need_upg || link_upgrade.can_push()) {
                                if (need_upg) {
                                    me.upgraded = true;
                                    UpgradeMsg um{static_cast<u8>(m_hit), me.gen};
                                    link_upgrade.push(um);
                                }
                                bool both = !demand_fifo[0].empty() && !demand_fifo[1].empty();
                                me.waiters[me.waiter_count++] = {req.stream, req.slot_id, req.blk_idx};
                                demand_fifo[pick].pop_front();
                                if (both) cache_stream_sel = static_cast<u8>(pick ^ 1);
                                l1_port_used = true;
                            }
                        }
                    } else if (m_free >= 0 && link_mem_req.can_push()) {
                        MshrEntry& me = mshrs[m_free];
                        me.valid = true;
                        me.phys_block = req.phys_block;
                        me.mip = req.mip;
                        me.is_prefetch = false;
                        me.upgraded = false;
                        me.filled = false;
                        me.gen ^= 1u;
                        me.waiter_count = 1;
                        me.waiters[0] = {req.stream, req.slot_id, req.blk_idx};

                        MemReq mr;
                        mr.addr = req.phys_block;
                        mr.is_walk = false;
                        mr.mshr_id = static_cast<u8>(m_free);
                        mr.gen = me.gen;
                        mr.is_prefetch = false;
                        mr.bank = sram_bank(req.phys_block);
                        link_mem_req.push(mr);

                        bool both = !demand_fifo[0].empty() && !demand_fifo[1].empty();
                        demand_fifo[pick].pop_front();
                        if (both) cache_stream_sel = static_cast<u8>(pick ^ 1);
                        l1_port_used = true;
                    }
                }
            }
        }

        // L1 Prefetch lookup if port free
        if (!l1_port_used && link_prefetch.valid()) {
            PrefetchReq pr = link_prefetch.front();
            u8 set = l1_set_index(pr.phys_block);
            u16 tag = l1_tag(pr.phys_block);
            bool hit = false;
            for (int w = 0; w < 4; ++w) {
                if (l1[set][w].valid && l1[set][w].tag == tag) { hit = true; break; }
            }
            if (!hit) {
                for (int i = 0; i < 8; ++i) {
                    if (mshrs[i].valid && mshrs[i].phys_block == pr.phys_block) { hit = true; break; }
                }
            }
            if (hit) {
                link_prefetch.pop();
                l1_port_used = true;
            } else {
                int m_free = -1;
                for (int i = 0; i < 8; ++i) {
                    if (!mshrs[i].valid) { m_free = i; break; }
                }
                if (m_free >= 0 && link_mem_req.can_push()) {
                    MshrEntry& me = mshrs[m_free];
                    me.valid = true;
                    me.phys_block = pr.phys_block;
                    me.mip = pr.mip;
                    me.is_prefetch = true;
                    me.upgraded = false;
                    me.filled = false;
                    me.gen ^= 1u;
                    me.waiter_count = 0;

                    MemReq mr;
                    mr.addr = pr.phys_block;
                    mr.is_walk = false;
                    mr.mshr_id = static_cast<u8>(m_free);
                    mr.gen = me.gen;
                    mr.is_prefetch = true;
                    mr.bank = sram_bank(pr.phys_block);
                    link_mem_req.push(mr);

                    link_prefetch.pop();
                    l1_port_used = true;
                }
            }
        }
    }

    // ---------------------------------------------------------
    // Step TLB, Directory Cache, Walker, Prefetcher, Sampler
    // ---------------------------------------------------------
    int tlb_lookup(u16 vtile, bool touch) {
        for (int i = 0; i < 16; ++i) {
            if (tlb[i].valid && tlb[i].key == vtile) {
                if (touch) plru_touch<16>(tlb_plru, i);
                return i;
            }
        }
        return -1;
    }

    void tlb_insert(u16 vtile, u16 phys) {
        int hit = tlb_lookup(vtile, true);
        if (hit >= 0) {
            tlb[hit].val = phys;
            return;
        }
        int vic = -1;
        for (int i = 0; i < 16; ++i) {
            if (!tlb[i].valid) { vic = i; break; }
        }
        if (vic < 0) vic = plru_victim<16>(tlb_plru);
        tlb[vic].valid = true;
        tlb[vic].key = vtile;
        tlb[vic].val = phys;
        plru_touch<16>(tlb_plru, vic);
    }

    int dir_lookup(u8 key, bool touch) {
        for (int i = 0; i < 8; ++i) {
            if (dir_cache[i].valid && dir_cache[i].key == key) {
                if (touch) plru_touch<8>(dir_plru, i);
                return i;
            }
        }
        return -1;
    }

    void dir_insert(u8 key, u16 val) {
        int hit = dir_lookup(key, true);
        if (hit >= 0) { dir_cache[hit].val = val; return; }
        int vic = -1;
        for (int i = 0; i < 8; ++i) {
            if (!dir_cache[i].valid) { vic = i; break; }
        }
        if (vic < 0) vic = plru_victim<8>(dir_plru);
        dir_cache[vic].valid = true;
        dir_cache[vic].key = key;
        dir_cache[vic].val = val;
        plru_touch<8>(dir_plru, vic);
    }

    void observe_fht(u8 stream, u8 surf, u8 mip, i32 bx, i32 by) {
        u8 idx = static_cast<u8>(((stream & 1u) << 3) | ((surf & 3u) << 1) | (mip & 1u));
        FhtEntry& e = fht[idx];
        if (!e.valid) {
            e.valid = true;
            e.bx = bx;
            e.by = by;
            e.dx = 0;
            e.dy = 0;
            e.conf = 0;
            return;
        }
        i32 cur_dx = bx - e.bx;
        i32 cur_dy = by - e.by;
        e.bx = bx;
        e.by = by;
        if (cur_dx == 0 && cur_dy == 0) return;
        if (cur_dx == e.dx && cur_dy == e.dy) {
            if (e.conf < 3) ++e.conf;
        } else if (e.conf == 0) {
            e.dx = cur_dx;
            e.dy = cur_dy;
            e.conf = 1;
        } else {
            --e.conf;
        }
        if (e.conf >= 2) {
            // Spatial prefetch
            i32 bdim = std::max<i32>(1, 64 >> mip);
            i32 px = bx + e.dx;
            i32 py = by + e.dy;
            if (surf_clamp[surf]) {
                px = std::max<i32>(0, std::min<i32>(bdim - 1, px));
                py = std::max<i32>(0, std::min<i32>(bdim - 1, py));
            } else {
                px &= (bdim - 1);
                py &= (bdim - 1);
            }
            u8 tx = static_cast<u8>(px >> 2);
            u8 ty = static_cast<u8>(py >> 2);
            if (!is_zmasked(surf, tx, ty) && pf_queue.size() < 4) {
                pf_queue.push_back({stream, surf, mip, static_cast<u8>(px), static_cast<u8>(py), false});
            }
            if (mip < 7 && !has_parent_slot) {
                u8 ppx = static_cast<u8>(px >> 1);
                u8 ppy = static_cast<u8>(py >> 1);
                u8 ptx = static_cast<u8>(ppx >> 2);
                u8 pty = static_cast<u8>(ppy >> 2);
                if (!is_zmasked(surf, ptx, pty)) {
                    has_parent_slot = true;
                    parent_slot = {stream, surf, static_cast<u8>(mip + 1), ppx, ppy, true};
                }
            }
        }
    }

    void step_sampler() {
        // 1. Walker return handling
        if (link_walk_ret.valid()) {
            WalkReturn wr = link_walk_ret.front();
            link_walk_ret.pop();
            WalkSlot& ws = walk_slots[wr.walk_slot];
            if (ws.active) {
                if (wr.is_dir) {
                    dir_insert(ws.dir_key, static_cast<u16>(ws.dir_key) << 6);
                    ws.stage = 2; // need PT read
                    ws.ready_cycle = cycle + 2;
                } else {
                    u16 phys = map_tile(ws.req.surf, ws.vtile);
                    tlb_insert(ws.vtile, phys);
                    // Re-queue primary + merged requests
                    auto enqueue_translated = [&](DemandBlockReq r) {
                        r.phys_block = (static_cast<u32>(phys) << 4) | ((r.by & 3u) << 2) | (r.bx & 3u);
                        r.tlb_done = true;
                        r.ready_cycle = cycle + 2;
                        tlb_retry_q.push_back(r);
                    };
                    enqueue_translated(ws.req);
                    for (u8 i = 0; i < ws.merged_cnt; ++i) {
                        if (ws.has_merged[i]) enqueue_translated(ws.merged[i]);
                    }
                    ws = WalkSlot{};
                }
            }
        }

        // Issue walk requests onto link_walk_req
        if (link_walk_req.can_push()) {
            for (u8 i = 0; i < 4; ++i) {
                WalkSlot& ws = walk_slots[i];
                if (ws.active && (ws.stage == 0 || ws.stage == 2) && cycle >= ws.ready_cycle) {
                    WalkReq wreq;
                    wreq.walk_slot = i;
                    if (ws.stage == 0) {
                        wreq.is_dir = true;
                        wreq.addr = 0x18000u | ws.dir_key;
                        ws.stage = 1;
                    } else {
                        wreq.is_dir = false;
                        wreq.addr = 0x10000u | ws.vtile;
                        ws.stage = 3;
                    }
                    link_walk_req.push(wreq);
                    break;
                }
            }
        }

        // Drain parent staging slot into pf_queue
        if (has_parent_slot && pf_queue.size() < 4) {
            pf_queue.push_back(parent_slot);
            has_parent_slot = false;
        }

        // Prefetch probe queue -> TLB prefetch port -> link_prefetch
        if (!pf_queue.empty() && cycle >= pf_space_free && link_prefetch.can_push()) {
            PfProbe p = pf_queue.front();
            u8 tx = p.bx >> 2;
            u8 ty = p.by >> 2;
            u16 vtile = static_cast<u16>(((p.surf & 3u) << 11) | ((p.mip & 7u) << 8) | ((ty & 0xfu) << 4) | (tx & 0xfu));
            bool ok = true;
            u16 phys = vtile;
            if (surf_virt[p.surf]) {
                int t_hit = tlb_lookup(vtile, true);
                if (t_hit < 0) ok = false; // drop prefetch on TLB miss
                else phys = tlb[t_hit].val;
            }
            if (ok) {
                PrefetchReq pr;
                pr.surf = p.surf;
                pr.mip = p.mip;
                pr.phys_block = (static_cast<u32>(phys) << 4) | ((p.by & 3u) << 2) | (p.bx & 3u);
                link_prefetch.push(pr);
                pf_space_free = cycle + 2;
            }
            pf_queue.pop_front();
        }

        // Block return from L1 -> Completion Table
        if (link_blk_ret.valid()) {
            BlockReturn br = link_blk_ret.front();
            link_blk_ret.pop();
            CompletionSlot& cs = ctable[br.slot_id];
            if (cs.active) {
                cs.ready_mask |= static_cast<u8>(1u << br.blk_idx);
                cs.all_zmasked = false;
                ++cs.nonzero_blocks;
            }
        }

        // TLB retry queue -> link_demand_blk
        if (!tlb_retry_q.empty() && cycle >= tlb_retry_q.front().ready_cycle) {
            DemandBlockReq r = tlb_retry_q.front();
            if (link_demand_blk[r.stream].can_push()) {
                observe_fht(r.stream, r.surf, r.mip, r.bx, r.by);
                link_demand_blk[r.stream].push(r);
                tlb_retry_q.pop_front();
            }
        }

        // Drain queue -> Zero-tile bypass OR TLB lookup -> link_demand_blk / Walker
        if (!drain_queue.empty()) {
            DemandBlockReq r = drain_queue.front();
            if (cycle >= r.ready_cycle) {
                u8 tx = r.bx >> 2;
                u8 ty = r.by >> 2;
                if (is_zmasked(r.surf, tx, ty)) {
                    drain_queue.pop_front();
                    CompletionSlot& cs = ctable[r.slot_id];
                    cs.ready_mask |= static_cast<u8>(1u << r.blk_idx);
                    if (cs.ready_mask == static_cast<u8>((1u << cs.expected_blocks) - 1u) && cs.all_zmasked) {
                        if (cs.cur_pass + 1 < cs.total_passes) {
                            cs.recirc_pending = true;
                            cs.recirc_timer = cycle + (cs.mode == 2 ? 3u : 5u);
                        } else {
                            cs.accum_done_cycle = cycle + 6u;
                        }
                    }
                } else if (!surf_virt[r.surf]) {
                    if (link_demand_blk[r.stream].can_push()) {
                        u16 vtile = static_cast<u16>(((r.surf & 3u) << 11) | ((r.mip & 7u) << 8) | ((ty & 0xfu) << 4) | (tx & 0xfu));
                        r.phys_block = (static_cast<u32>(vtile) << 4) | ((r.by & 3u) << 2) | (r.bx & 3u);
                        r.tlb_done = true;
                        observe_fht(r.stream, r.surf, r.mip, r.bx, r.by);
                        link_demand_blk[r.stream].push(r);
                        drain_queue.pop_front();
                    }
                } else {
                    // Virtual surface: 1 extra cycle for TLB lookup (handled via !r.tlb_done)
                    u16 vtile = static_cast<u16>(((r.surf & 3u) << 11) | ((r.mip & 7u) << 8) | ((ty & 0xfu) << 4) | (tx & 0xfu));
                    if (!r.tlb_done) {
                        drain_queue.front().tlb_done = true; // 1 cycle TLB lookup
                    } else {
                        int t_hit = tlb_lookup(vtile, true);
                        if (t_hit >= 0) {
                            if (link_demand_blk[r.stream].can_push()) {
                                r.phys_block = (static_cast<u32>(tlb[t_hit].val) << 4) | ((r.by & 3u) << 2) | (r.bx & 3u);
                                observe_fht(r.stream, r.surf, r.mip, r.bx, r.by);
                                link_demand_blk[r.stream].push(r);
                                drain_queue.pop_front();
                            }
                        } else {
                            // Check existing walker slot for same vtile
                            int w_hit = -1;
                            int w_free = -1;
                            for (int i = 0; i < 4; ++i) {
                                if (walk_slots[i].active && walk_slots[i].vtile == vtile) {
                                    w_hit = i;
                                    break;
                                }
                                if (!walk_slots[i].active && w_free < 0) w_free = i;
                            }
                            if (w_hit >= 0) {
                                if (walk_slots[w_hit].merged_cnt < 4) {
                                    walk_slots[w_hit].has_merged[walk_slots[w_hit].merged_cnt] = true;
                                    walk_slots[w_hit].merged[walk_slots[w_hit].merged_cnt] = r;
                                    ++walk_slots[w_hit].merged_cnt;
                                    drain_queue.pop_front();
                                }
                            } else if (w_free >= 0) {
                                WalkSlot& ws = walk_slots[w_free];
                                ws = WalkSlot{};
                                ws.active = true;
                                ws.vtile = vtile;
                                ws.dir_key = static_cast<u8>(((r.surf & 3u) << 2) | ((r.mip & 7u) << 2));
                                ws.dir_key = static_cast<u8>(((r.surf & 3u) << 5) | ((r.mip & 7u) << 2) | ((ty >> 2) & 3u));
                                ws.req = r;
                                int d_hit = dir_lookup(ws.dir_key, true);
                                ws.stage = (d_hit >= 0) ? 2 : 0;
                                ws.ready_cycle = (d_hit >= 0) ? 0u : (cycle + 3);
                                drain_queue.pop_front();
                            }
                        }
                    }
                }
            }
        }

        // Expander/Splitter -> Dedup -> Drain Queue (pipelined!)
        if (!splitter_q.empty() && cycle >= splitter_q.front().split_ready_cycle && drain_queue.empty()) {
            const ExpanderState& es = splitter_q.front();
            for (u8 i = 0; i < es.num_blocks; ++i) {
                DemandBlockReq req;
                req.stream = es.stream;
                req.slot_id = es.slot_id;
                req.blk_idx = i;
                req.surf = es.surf;
                req.mip = es.mip;
                req.bx = es.blks[i].bx;
                req.by = es.blks[i].by;
                req.ready_cycle = cycle + i;
                drain_queue.push_back(req);
            }
            splitter_q.pop_front();
        }

        // Sampler Ingress: Arbitrate between recirc_fifo and link_shader_req[0/1]
        if (splitter_q.size() < 6) {
            auto launch_pass = [&](u8 slot_id) {
                CompletionSlot& cs = ctable[slot_id];
                u8 h = cs.mip;
                bool is_bilin = (cs.mode != 0);
                i32 off_x = 0, off_y = 0;
                if (cs.mode == 2 && cs.cur_pass == 1) {
                    h = static_cast<u8>(cs.mip + 1);
                } else if (cs.mode == 3) {
                    off_x = cs.dir_u * static_cast<i32>(cs.cur_pass);
                    off_y = cs.dir_v * static_cast<i32>(cs.cur_pass);
                }
                u32 U = cs.u >> h;
                u32 V = cs.v >> h;
                int nlanes = cs.is_quad ? 4 : 1;
                std::array<std::pair<u8, u8>, 4> uniq{};
                u8 n_uniq = 0;
                auto add_blk = [&](i32 x, i32 y) {
                    x = bound_coord(cs.surf, h, x);
                    y = bound_coord(cs.surf, h, y);
                    u8 bx = static_cast<u8>(x >> 2);
                    u8 by = static_cast<u8>(y >> 2);
                    for (u8 k = 0; k < n_uniq; ++k) {
                        if (uniq[k].first == bx && uniq[k].second == by) return;
                    }
                    if (n_uniq < 4) uniq[n_uniq++] = {bx, by};
                };
                for (int k = 0; k < nlanes; ++k) {
                    i32 ix = static_cast<i32>(U >> 4) + (k & 1) + off_x;
                    i32 iy = static_cast<i32>(V >> 4) + (k >> 1) + off_y;
                    add_blk(ix, iy);
                    if (is_bilin) {
                        add_blk(ix + 1, iy);
                        add_blk(ix, iy + 1);
                        add_blk(ix + 1, iy + 1);
                    }
                }
                cs.expected_blocks = n_uniq;
                cs.ready_mask = 0;
                cs.accum_mask = 0;
                cs.all_zmasked = true;
                cs.nonzero_blocks = 0;
                cs.accum_done_cycle = 0;
                cs.recirc_pending = false;
                cs.recirc_timer = 0;
                ExpanderState es;
                es.valid = true;
                es.slot_id = slot_id;
                es.stream = cs.stream;
                es.surf = cs.surf;
                es.mip = h;
                es.num_blocks = n_uniq;
                for (u8 k = 0; k < n_uniq; ++k) {
                    es.blks[k].bx = uniq[k].first;
                    es.blks[k].by = uniq[k].second;
                }
                u32 split_extra = (n_uniq == 1) ? 0u : (n_uniq <= 2 ? 1u : 2u);
                u32 prev_ready = splitter_q.empty() ? 0u : splitter_q.back().split_ready_cycle;
                es.split_ready_cycle = std::max(cycle + 4 + split_extra, prev_ready + 1);
                splitter_q.push_back(es);
            };

            if (!recirc_fifo.empty() && (burst_cnt < 4 || (!link_shader_req[0].valid() && !link_shader_req[1].valid()))) {
                u8 slot_id = recirc_fifo.front();
                recirc_fifo.pop_front();
                ++burst_cnt;
                launch_pass(slot_id);
            } else {
                burst_cnt = 0;
                int pick = -1;
                bool p0 = sh[0].pressure && link_shader_req[0].valid();
                bool p1 = sh[1].pressure && link_shader_req[1].valid();
                if (p0 && !p1) pick = 0;
                else if (p1 && !p0) pick = 1;
                else {
                    for (int off = 0; off < 2; ++off) {
                        int s = (ingress_sel + off) & 1;
                        if (link_shader_req[s].valid()) { pick = s; break; }
                    }
                }
                if (pick >= 0) {
                    int free_slot = -1;
                    for (int i = 0; i < 12; ++i) {
                        if (!ctable[i].active) { free_slot = i; break; }
                    }
                    bool is_mp = false;
                    if (free_slot >= 0) {
                        const ShaderReq& rq = link_shader_req[pick].front();
                        is_mp = ((rq.mode == 2 && rq.lf != 0 && rq.mip < 7) || (rq.mode == 3 && rq.taps > 1));
                    }
                    if (free_slot >= 0 && (!is_mp || pass_credits > 0)) {
                        if (is_mp) --pass_credits;
                        bool both = link_shader_req[0].valid() && link_shader_req[1].valid();
                        ShaderReq r = link_shader_req[pick].front();
                        link_shader_req[pick].pop();
                        if (both) ingress_sel = static_cast<u8>(pick ^ 1);
                        CompletionSlot& cs = ctable[free_slot];
                        cs = CompletionSlot{};
                        cs.active = true;
                        cs.stream = r.stream;
                        cs.shader_tag = r.tag;
                        cs.is_quad = r.is_quad;
                        cs.surf = r.surf;
                        cs.mode = r.mode;
                        cs.mip = r.mip;
                        cs.lf = r.lf;
                        cs.taps = r.taps;
                        cs.dir_u = r.dir_u;
                        cs.dir_v = r.dir_v;
                        cs.u = r.u;
                        cs.v = r.v;
                        cs.cur_pass = 0;
                        if (r.mode == 2 && r.lf != 0 && r.mip < 7) cs.total_passes = 2;
                        else if (r.mode == 3) cs.total_passes = r.taps;
                        else cs.total_passes = 1;
                        cs.raw_result = r.raw_result;
                        cs.q_result = r.q_result;
                        launch_pass(static_cast<u8>(free_slot));
                    }
                }
            }
        }

        // Completion slots: Iterative Accumulator (2 cyc/blk for non-zmask) -> Recirculate or Reply
        for (int i = 0; i < 12; ++i) {
            CompletionSlot& cs = ctable[i];
            if (!cs.active) continue;
            if (!cs.all_zmasked && cs.expected_blocks > 0) {
                u8 pending = static_cast<u8>(cs.ready_mask & ~cs.accum_mask);
                if (pending != 0 && cycle >= cs.recirc_timer) {
                    // Accumulate lowest-index ready block (takes 2 cycles per block)
                    for (u8 k = 0; k < cs.expected_blocks; ++k) {
                        if ((pending >> k) & 1u) {
                            cs.accum_mask |= static_cast<u8>(1u << k);
                            cs.recirc_timer = cycle + 2;
                            break;
                        }
                    }
                    if (cs.accum_mask == static_cast<u8>((1u << cs.expected_blocks) - 1u)) {
                        if (cs.cur_pass + 1 < cs.total_passes) {
                            cs.recirc_pending = true;
                            cs.recirc_timer = cycle + (cs.mode == 2 ? 4u : 6u);
                        } else {
                            cs.accum_done_cycle = cycle + 6u;
                        }
                    }
                }
            }
            if (cs.recirc_pending && cycle >= cs.recirc_timer) {
                if (recirc_fifo.size() < 6) {
                    cs.recirc_pending = false;
                    cs.cur_pass += 1;
                    cs.ready_mask = 0;
                    cs.accum_mask = 0;
                    cs.all_zmasked = true;
                    cs.expected_blocks = 0;
                    cs.nonzero_blocks = 0;
                    cs.accum_done_cycle = 0;
                    cs.recirc_timer = 0;
                    recirc_fifo.push_back(static_cast<u8>(i));
                }
            } else if (!cs.recirc_pending && cs.ready_mask == static_cast<u8>((1u << cs.expected_blocks) - 1u) &&
                       (cs.all_zmasked || cs.accum_mask == cs.ready_mask) &&
                       cs.expected_blocks > 0 && cs.accum_done_cycle > 0 && cycle >= cs.accum_done_cycle) {
                // Send reply beat(s)
                if (link_shader_reply[cs.stream].can_push()) {
                    ShaderReply rep;
                    rep.tag = cs.shader_tag;
                    rep.is_quad = cs.is_quad;
                    if (!cs.is_quad) {
                        rep.lane = 0;
                        rep.last_lane = true;
                        rep.scalar_val = cs.raw_result;
                        link_shader_reply[cs.stream].push(rep);
                        if (cs.total_passes > 1) ++pass_credits;
                        cs = CompletionSlot{};
                    } else {
                        rep.lane = cs.reply_lane;
                        rep.last_lane = (cs.reply_lane == 3);
                        rep.lane_val = cs.q_result[cs.reply_lane];
                        link_shader_reply[cs.stream].push(rep);
                        if (rep.last_lane) {
                            if (cs.total_passes > 1) ++pass_credits;
                            cs = CompletionSlot{};
                        } else {
                            ++cs.reply_lane;
                        }
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------
    // Step Shader Core Pipeline (Reverse order: WB -> TEX -> EX -> ID -> IF)
    // ---------------------------------------------------------
    void step_shader(Shader& shd) {
        if (shd.finished) return;

        // 1. Sample reply intake from link_shader_reply
        if (link_shader_reply[shd.id].valid()) {
            ShaderReply rep = link_shader_reply[shd.id].front();
            link_shader_reply[shd.id].pop();
            SampleSlot& sl = shd.slots[rep.tag];
            if (!rep.is_quad) {
                sl.completed = true;
                if (sl.rd != 0) shd.r[sl.rd] = rep.scalar_val;
                // Find matching ROB entry and mark ready at cycle + 2!
                for (auto& re : shd.rob) {
                    if (re.valid && re.is_sample && re.sample_slot == rep.tag) {
                        re.ready = true;
                        re.retire_at = cycle + 2;
                        re.val = (sl.rd != 0) ? rep.scalar_val : 0;
                        shd.fence_free_cycle = std::max(shd.fence_free_cycle, re.retire_at);
                        break;
                    }
                }
                if (sl.rd != 0) shd.sb_scalar_free[sl.rd] = cycle + 2;
            } else {
                shd.q[sl.rd][rep.lane] = rep.lane_val;
                shd.q_lane_ready[sl.rd][rep.lane] = cycle + 1;
                sl.lanes_mask |= static_cast<u8>(1u << rep.lane);
                if (rep.last_lane) {
                    sl.completed = true;
                    shd.q_free_cycle[sl.rd] = cycle + 1;
                    for (auto& re : shd.rob) {
                        if (re.valid && re.is_sample && re.sample_slot == rep.tag) {
                            re.ready = true;
                            re.retire_at = cycle + 1;
                            shd.fence_free_cycle = std::max(shd.fence_free_cycle, re.retire_at);
                            break;
                        }
                    }
                }
            }
        }

        // 2. Texture issue FIFO -> link_shader_req
        if (!shd.issue_fifo.empty() && link_shader_req[shd.id].can_push()) {
            link_shader_req[shd.id].push(shd.issue_fifo.front());
            shd.issue_fifo.pop_front();
        }

        // 3. EX stage -> Execute & enqueue ROB / Texture FIFO
        bool branch_taken = false;
        u16 branch_target = 0;

        if (shd.ex_reg.valid) {
            const DecodedInstr& ins = shd.ex_reg;
            RobEntry re;
            re.valid = true;
            re.op = ins.op;
            re.rd = ins.rd;

            u32 res_s = 0;
            bool is_sample = (ins.op == OP_SAMPLE || ins.op == OP_QSAMPLE);

            if (ins.op <= OP_LUI) {
                u32 ra = shd.r[ins.ra];
                u32 rb = shd.r[ins.rb];
                switch (ins.op) {
                    case OP_ADD:  res_s = ra + rb; break;
                    case OP_SUB:  res_s = ra - rb; break;
                    case OP_AND:  res_s = ra & rb; break;
                    case OP_OR:   res_s = ra | rb; break;
                    case OP_XOR:  res_s = ra ^ rb; break;
                    case OP_ADDI: res_s = static_cast<u32>(static_cast<i32>(ra) + ins.imm); break;
                    case OP_SHLI: res_s = ra << ins.imm; break;
                    case OP_SHRI: res_s = ra >> ins.imm; break;
                    case OP_LUI:  res_s = static_cast<u32>(ins.imm) << 16; break;
                    default: break;
                }
                if (ins.rd != 0) {
                    shd.r[ins.rd] = res_s;
                    re.tag = 0x40u | ins.rd;
                    re.val = res_s;
                    shd.sb_alu_free[ins.rd] = cycle + 2;
                    shd.sb_writer_kind[ins.rd] = 0;
                }
                re.ready = true;
                re.retire_at = cycle + 3;
            } else if (ins.op == OP_MUL) {
                res_s = shd.r[ins.ra] * shd.r[ins.rb];
                if (ins.rd != 0) {
                    shd.r[ins.rd] = res_s;
                    re.tag = 0x40u | ins.rd;
                    re.val = res_s;
                    shd.sb_scalar_free[ins.rd] = cycle + 3;
                    shd.sb_writer_kind[ins.rd] = 1;
                }
                re.ready = true;
                re.retire_at = cycle + 3;
                shd.fence_free_cycle = std::max(shd.fence_free_cycle, cycle + 3);
            } else if (ins.op == OP_LODCALC) {
                u32 ra = shd.r[ins.ra];
                u32 rb = shd.r[ins.rb];
                i32 dudx = sign_ext(ra, 16);
                i32 dvdx = sign_ext(ra >> 16, 16);
                i32 dudy = sign_ext(rb, 16);
                i32 dvdy = sign_ext(rb >> 16, 16);
                auto len = [](i32 a, i32 b) -> u32 {
                    u32 aa = static_cast<u32>(a < 0 ? -a : a);
                    u32 bb = static_cast<u32>(b < 0 ? -b : b);
                    return std::max(aa, bb) + (std::min(aa, bb) >> 1);
                };
                u32 lx = len(dudx, dvdx);
                u32 ly = len(dudy, dvdy);
                u32 major = std::max(lx, ly);
                u32 minor = std::max<u32>(16u, std::min(lx, ly));
                u32 m4 = minor >> 4;
                u32 lod = 0;
                while ((1u << (lod + 1)) <= m4 && lod < 7) ++lod;
                u32 lf = (minor >> lod) & 15u;
                u32 taps = std::min<u32>(8u, std::max<u32>(1u, (major + minor - 1u) / minor));
                i32 gu = (lx >= ly) ? dudx : dudy;
                i32 gv = (lx >= ly) ? dvdx : dvdy;
                i32 du = (gu > 0) ? 1 : (gu < 0 ? -1 : 0);
                i32 dv = (gv > 0) ? 1 : (gv < 0 ? -1 : 0);
                shd.grad_taps = static_cast<u8>(taps);
                shd.grad_du = du;
                shd.grad_dv = dv;
                shd.grad_lod = static_cast<u8>(lod);
                shd.grad_lf = static_cast<u8>(lf);
                u32 g = (taps << 11) | ((static_cast<u32>(du) & 3u) << 9) |
                        ((static_cast<u32>(dv) & 3u) << 7) | (lod << 4) | lf;
                res_s = g << 17;
                if (ins.rd != 0) {
                    shd.r[ins.rd] = res_s;
                    re.tag = 0x40u | ins.rd;
                    re.val = res_s;
                    shd.sb_scalar_free[ins.rd] = cycle + 2;
                    shd.sb_writer_kind[ins.rd] = 2;
                }
                shd.grad_free_cycle = cycle + 2;
                re.ready = true;
                re.retire_at = cycle + 2;
                shd.fence_free_cycle = std::max(shd.fence_free_cycle, cycle + 2);
            } else if (ins.op >= OP_BEQ && ins.op <= OP_BLT) {
                u32 ra = shd.r[ins.ra];
                u32 rb = shd.r[ins.rb];
                bool tk = (ins.op == OP_BEQ) ? (ra == rb) :
                          (ins.op == OP_BNE) ? (ra != rb) : (ra < rb);
                u16 npc = static_cast<u16>((ins.pc + (tk ? ins.imm : 1)) & 1023);
                if (tk) {
                    branch_taken = true;
                    branch_target = npc;
                }
                re.tag = 0;
                re.val = ((tk ? 1u : 0u) << 10) | npc;
                re.ready = true;
                re.retire_at = cycle + 3;
            } else if (ins.op == OP_JMP) {
                u16 npc = static_cast<u16>(ins.imm & 1023);
                branch_taken = true;
                branch_target = npc;
                re.tag = 0;
                re.val = (1u << 10) | npc;
                re.ready = true;
                re.retire_at = cycle + 3;
            } else if (ins.op == OP_QPACK) {
                u32 ra = shd.r[ins.ra];
                u32 rb = shd.r[ins.rb];
                shd.q[ins.rd][0] = static_cast<u16>(ra & 0xffffu);
                shd.q[ins.rd][1] = static_cast<u16>((ra >> 16) & 0xffffu);
                shd.q[ins.rd][2] = static_cast<u16>(rb & 0xffffu);
                shd.q[ins.rd][3] = static_cast<u16>((rb >> 16) & 0xffffu);
                shd.q_free_cycle[ins.rd] = cycle + 1;
                for (int k = 0; k < 4; ++k) shd.q_lane_ready[ins.rd][k] = cycle + 1;
                re.tag = 0xc0u | ins.rd;
                re.val = ra ^ rb;
                re.ready = true;
                re.retire_at = cycle + 3;
            } else if (ins.op >= OP_QADD && ins.op <= OP_QMAD) {
                std::array<u16, 4> nq{};
                for (int k = 0; k < 4; ++k) {
                    u32 a = shd.q[ins.ra][k];
                    u32 b = shd.q[ins.rb][k];
                    u32 c = shd.q[ins.rd][k];
                    if (ins.op == OP_QADD) nq[k] = static_cast<u16>((a + b) & 0xffffu);
                    else if (ins.op == OP_QMUL) nq[k] = static_cast<u16>((a * b) & 0xffffu);
                    else nq[k] = static_cast<u16>((a * b + c) & 0xffffu);
                }
                shd.q[ins.rd] = nq;
                u32 lo = static_cast<u32>(nq[0]) | (static_cast<u32>(nq[1]) << 16);
                u32 hi = static_cast<u32>(nq[2]) | (static_cast<u32>(nq[3]) << 16);
                u32 done_cyc = (ins.op == OP_QADD) ? (cycle + 5) : (cycle + 6);
                u32 l0 = (ins.op == OP_QADD) ? (cycle + 1) : (cycle + 2);
                for (int k = 0; k < 4; ++k) shd.q_lane_ready[ins.rd][k] = l0 + k;
                shd.q_free_cycle[ins.rd] = done_cyc;
                shd.vec_free_cycle = cycle + 4;
                re.tag = 0xc0u | ins.rd;
                re.val = lo ^ hi;
                re.ready = true;
                re.retire_at = done_cyc;
                shd.fence_free_cycle = std::max(shd.fence_free_cycle, done_cyc);
            } else if (ins.op == OP_QREDUCE) {
                u32 lo = (static_cast<u32>(shd.q[ins.ra][1]) + static_cast<u32>(shd.q[ins.ra][0])) & 0xffffu;
                u32 hi = (static_cast<u32>(shd.q[ins.ra][3]) ^ static_cast<u32>(shd.q[ins.ra][2])) & 0xffffu;
                res_s = (hi << 16) | lo;
                if (ins.rd != 0) {
                    shd.r[ins.rd] = res_s;
                    re.tag = 0x40u | ins.rd;
                    re.val = res_s;
                    shd.sb_scalar_free[ins.rd] = cycle + 6;
                    shd.sb_writer_kind[ins.rd] = 3;
                }
                shd.vec_free_cycle = cycle + 6;
                re.ready = true;
                re.retire_at = cycle + 6;
                shd.fence_free_cycle = std::max(shd.fence_free_cycle, cycle + 6);
            } else if (is_sample) {
                int sl_idx = -1;
                for (int i = 0; i < 6; ++i) {
                    if (!shd.slots[i].busy) { sl_idx = i; break; }
                }
                ShaderReq req;
                compute_sample_functional(shd, ins, req);
                req.tag = static_cast<u8>(sl_idx);
                SampleSlot& sl = shd.slots[sl_idx];
                sl.busy = true;
                sl.completed = false;
                sl.is_quad = req.is_quad;
                sl.rd = ins.rd;
                sl.lanes_mask = 0;
                sl.scalar_val = req.raw_result;
                sl.q_val = req.q_result;

                shd.issue_fifo.push_back(req);
                shd.sample_space_free = cycle + (req.is_quad ? 3 : 1);
                if (!req.is_quad) {
                    if (ins.rd != 0) {
                        shd.sb_scalar_free[ins.rd] = 0xffffffffu; // cleared on reply
                        shd.sb_writer_kind[ins.rd] = 4;
                        re.tag = 0x40u | ins.rd;
                    }
                } else {
                    shd.q_free_cycle[ins.rd] = 0xffffffffu;
                    for (int k = 0; k < 4; ++k) shd.q_lane_ready[ins.rd][k] = 0xffffffffu;
                    re.tag = 0xc0u | ins.rd;
                    re.val = req.raw_result;
                }
                re.is_sample = true;
                re.sample_slot = static_cast<u8>(sl_idx);
                re.ready = false;
            } else if (ins.op == OP_FENCE) {
                re.tag = 0;
                re.val = 0;
                re.ready = true;
                re.retire_at = cycle + 3;
            }

            shd.rob.push_back(re);
            shd.ex_reg.valid = false;
        }

        // 4. ID stage -> check eligibility & advance to EX
        bool id_stall = false;
        bool next_pressure = false;
        if (shd.id_reg.valid) {
            if (branch_taken) {
                // Younger instruction in ID is discarded!
                shd.id_reg.valid = false;
            } else {
                const DecodedInstr& ins = shd.id_reg;
                if (ins.op == OP_HALT) {
                    // Drain earlier instructions
                    if (shd.rob.empty()) {
                        shd.halted_fetch = true;
                        shd.id_reg.valid = false;
                        shd.fetch_hold.valid = false;
                    } else {
                        id_stall = true;
                    }
                } else {
                    bool ok = true;
                    // ROB capacity (16)
                    if (shd.rob.size() + (rob_retired_this_cycle[shd.id] ? 1u : 0u) >= 16) ok = false;

                    // Helper checks
                    auto scalar_raw_ok = [&](u8 reg, bool allow_alu_bypass) -> bool {
                        if (reg == 0) return true;
                        if (cycle < shd.sb_scalar_free[reg]) {
                            if (shd.sb_writer_kind[reg] == 4) next_pressure = true;
                            return false;
                        }
                        if (!allow_alu_bypass && cycle < shd.sb_alu_free[reg]) return false;
                        return true;
                    };
                    auto scalar_waw_ok = [&](u8 reg, bool is_alu) -> bool {
                        if (reg == 0) return true;
                        if (cycle < shd.sb_scalar_free[reg]) return false;
                        if (!is_alu && cycle < shd.sb_alu_free[reg]) return false;
                        return true;
                    };

                    if (ins.op <= OP_LUI) {
                        if (!scalar_raw_ok(ins.ra, true)) ok = false;
                        if (ins.op <= OP_XOR && !scalar_raw_ok(ins.rb, true)) ok = false;
                        if (!scalar_waw_ok(ins.rd, true)) ok = false;
                    } else if (ins.op == OP_MUL) {
                        if (!scalar_raw_ok(ins.ra, true) || !scalar_raw_ok(ins.rb, true)) ok = false;
                        if (!scalar_waw_ok(ins.rd, false)) ok = false;
                    } else if (ins.op == OP_LODCALC) {
                        if (!scalar_raw_ok(ins.ra, false) || !scalar_raw_ok(ins.rb, true)) ok = false;
                        if (!scalar_waw_ok(ins.rd, false)) ok = false;
                        if (cycle < shd.grad_free_cycle) ok = false;
                    } else if (ins.op >= OP_BEQ && ins.op <= OP_BLT) {
                        if (!scalar_raw_ok(ins.ra, true) || !scalar_raw_ok(ins.rb, true)) ok = false;
                    } else if (ins.op == OP_QPACK) {
                        if (!scalar_raw_ok(ins.ra, true) || !scalar_raw_ok(ins.rb, true)) ok = false;
                        if (cycle < shd.q_free_cycle[ins.rd]) ok = false;
                    } else if (ins.op >= OP_QADD && ins.op <= OP_QMAD) {
                        if (cycle < shd.vec_free_cycle) ok = false;
                        if (cycle < shd.q_free_cycle[ins.rd]) ok = false;
                        if (cycle < shd.q_lane_ready[ins.ra][0] || cycle < shd.q_lane_ready[ins.rb][0]) ok = false;
                        if (ins.op == OP_QMAD && cycle < shd.q_lane_ready[ins.rd][0]) ok = false;
                    } else if (ins.op == OP_QREDUCE) {
                        if (cycle < shd.vec_free_cycle) ok = false;
                        if (cycle < shd.q_lane_ready[ins.ra][0]) ok = false;
                        if (!scalar_waw_ok(ins.rd, false)) ok = false;
                    } else if (ins.op == OP_SAMPLE || ins.op == OP_QSAMPLE) {
                        if (!scalar_raw_ok(ins.ra, true)) ok = false;
                        if (ins.op == OP_SAMPLE) {
                            if (!scalar_waw_ok(ins.rd, false)) ok = false;
                        } else {
                            if (cycle < shd.q_free_cycle[ins.rd]) ok = false;
                        }
                        if (cycle < shd.sample_space_free) ok = false;
                        if (cycle < shd.grad_free_cycle) ok = false;
                        if (shd.issue_fifo.size() >= 2) ok = false;
                        int free_slots = 0;
                        for (int i = 0; i < 6; ++i) if (!shd.slots[i].busy) ++free_slots;
                        if (free_slots == 0) ok = false;
                    } else if (ins.op == OP_FENCE) {
                        for (int i = 0; i < 6; ++i) if (shd.slots[i].busy) ok = false;
                        if (cycle < shd.fence_free_cycle) ok = false;
                    }

                    if (ok) {
                        shd.ex_reg = ins;
                        shd.id_reg.valid = false;
                    } else {
                        id_stall = true;
                    }
                }
            }
        }
        shd.pressure = next_pressure;

        // 5. IF stage -> Fetch into ID or fetch_hold
        if (branch_taken) {
            shd.fetch_hold.valid = false;
            shd.id_reg = decode_word(imem[shd.id][branch_target], branch_target);
            shd.pc = static_cast<u16>((branch_target + 1u) & 1023u);
        } else if (!shd.halted_fetch) {
            if (!id_stall && !shd.id_reg.valid) {
                if (shd.fetch_hold.valid) {
                    shd.id_reg = shd.fetch_hold;
                    shd.fetch_hold.valid = false;
                } else {
                    shd.id_reg = decode_word(imem[shd.id][shd.pc], shd.pc);
                    shd.pc = static_cast<u16>((shd.pc + 1u) & 1023u);
                }
            } else if (id_stall && !shd.fetch_hold.valid) {
                shd.fetch_hold = decode_word(imem[shd.id][shd.pc], shd.pc);
                shd.pc = static_cast<u16>((shd.pc + 1u) & 1023u);
            }
        }
    }

    bool step_cycle() {
        // 1. Retire ready instructions at head of ROB
        bool overflow = retire_shaders();

        // 2. Shared hardware: memory -> L1 -> sampler
        step_memory_and_cache();
        step_sampler();

        // 3. Shaders
        step_shader(sh[0]);
        step_shader(sh[1]);

        // 4. Commit all 13 skid buffers
        for (int s = 0; s < 2; ++s) {
            link_shader_req[s].commit();
            link_shader_reply[s].commit();
            link_demand_blk[s].commit();
        }
        link_blk_ret.commit();
        link_prefetch.commit();
        link_mem_req.commit();
        link_upgrade.commit();
        link_fill_ret.commit();
        link_walk_req.commit();
        link_walk_ret.commit();

        return overflow;
    }

    // ---------------------------------------------------------
    // MMIO Handlers
    // ---------------------------------------------------------
    void write_mmio(u32 addr, u32 val, tlm::tlm_response_status& status) {
        if (addr == 0x0000u) {
            bool cfg_rst = (val & 4u) != 0;
            bool soft_rst = (val & 1u) != 0;
            bool start = (val & 2u) != 0;
            if (cfg_rst) config_reset();
            if (soft_rst) {
                soft_reset();
                stream_last_ckpt.fill(0);
                stream_ckpt_idx.fill(0);
            }
            if (start && !cfg_rst && !soft_rst) {
                if (!busy) {
                    // Preserve imem and config across soft_reset-like start
                    // Wait: if harness ran START after soft_reset, state is already clean.
                    run_simulation();
                }
            }
            status = tlm::TLM_OK_RESPONSE;
        } else if (addr == 0x0008u) {
            stream_sel = static_cast<u8>(val & 1u);
            status = tlm::TLM_OK_RESPONSE;
        } else if (addr == 0x000cu) {
            imem_idx = static_cast<u16>(val & 0x3ffu);
            status = tlm::TLM_OK_RESPONSE;
        } else if (addr == 0x0010u) {
            if (busy) {
                err = true;
            } else {
                imem[stream_sel][imem_idx] = val;
            }
            status = tlm::TLM_OK_RESPONSE;
        } else if (addr == 0x0014u) {
            cfg_idx = static_cast<u16>(val & 0x3fffu);
            status = tlm::TLM_OK_RESPONSE;
        } else if (addr == 0x0018u) {
            if (busy) {
                err = true;
            } else {
                if (cfg_idx < 4u) {
                    surf_virt[cfg_idx] = (val & 1u) != 0;
                    surf_clamp[cfg_idx] = (val & 2u) != 0;
                } else if (cfg_idx >= 0x10u && cfg_idx < 0x30u) {
                    u32 off = cfg_idx - 0x10u;
                    zmask[off >> 3][off & 7u] = val;
                } else if (cfg_idx >= 0x2000u && cfg_idx < 0x4000u) {
                    u32 vtile = cfg_idx - 0x2000u;
                    ptmap[vtile] = static_cast<u16>(val & 0x1fffu);
                    ptmap_custom[vtile] = true;
                }
            }
            status = tlm::TLM_OK_RESPONSE;
        } else {
            status = tlm::TLM_ADDRESS_ERROR_RESPONSE;
        }
    }

    u32 read_mmio(u32 addr, tlm::tlm_response_status& status) const {
        status = tlm::TLM_OK_RESPONSE;
        if (addr == 0x0000u) {
            return (busy ? 1u : 0u) | (done ? 2u : 0u) | (limit_hit ? 4u : 0u) | (err ? 8u : 0u);
        } else if (addr == 0x0004u) {
            return kCycleLimit;
        } else if (addr == 0x0020u) {
            return ops[0];
        } else if (addr == 0x0024u) {
            return ops[1];
        } else if (addr == 0x0028u) {
            return digest[0];
        } else if (addr == 0x002cu) {
            return digest[1];
        } else if (addr == 0x0030u) {
            return static_cast<u32>(ckpts.size());
        } else if (addr >= 0x1000u && addr <= 0x3ffcu) {
            u32 off = addr - 0x1000u;
            u32 idx = off / 12u;
            u32 word = (off % 12u) >> 2;
            if (idx < ckpts.size()) {
                if (word == 0) return ckpts[idx].id;
                if (word == 1) return ckpts[idx].cyc;
                return ckpts[idx].digest;
            }
            return 0;
        } else {
            status = tlm::TLM_ADDRESS_ERROR_RESPONSE;
            return 0;
        }
    }
};

DeviceVP::DeviceVP(sc_core::sc_module_name name)
    : sc_core::sc_module(name), impl_(std::make_unique<Impl>()) {
    target_socket.register_b_transport(this, &DeviceVP::transport);
}

DeviceVP::~DeviceVP() = default;

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    auto cmd = tx.get_command();
    auto addr = tx.get_address();
    auto len = tx.get_data_length();
    auto sw = tx.get_streaming_width();
    auto* ptr = tx.get_data_ptr();
    auto* be = tx.get_byte_enable_ptr();

    if (cmd != tlm::TLM_READ_COMMAND && cmd != tlm::TLM_WRITE_COMMAND) {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        return;
    }
    if (be != nullptr) {
        tx.set_response_status(tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE);
        return;
    }
    if (len != 4 || sw != 4 || ptr == nullptr) {
        tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
        return;
    }
    if ((addr & 3u) != 0 || addr > 0xffffu) {
        tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
        return;
    }

    dvp::u32 a32 = static_cast<dvp::u32>(addr);
    tlm::tlm_response_status st = tlm::TLM_OK_RESPONSE;
    if (cmd == tlm::TLM_WRITE_COMMAND) {
        dvp::u32 val = static_cast<dvp::u32>(ptr[0]) |
                       (static_cast<dvp::u32>(ptr[1]) << 8) |
                       (static_cast<dvp::u32>(ptr[2]) << 16) |
                       (static_cast<dvp::u32>(ptr[3]) << 24);
        impl_->write_mmio(a32, val, st);
    } else {
        dvp::u32 val = impl_->read_mmio(a32, st);
        ptr[0] = static_cast<unsigned char>(val & 0xffu);
        ptr[1] = static_cast<unsigned char>((val >> 8) & 0xffu);
        ptr[2] = static_cast<unsigned char>((val >> 16) & 0xffu);
        ptr[3] = static_cast<unsigned char>((val >> 24) & 0xffu);
    }
    tx.set_response_status(st);
}
