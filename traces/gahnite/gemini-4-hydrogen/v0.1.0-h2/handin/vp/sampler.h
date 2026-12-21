#pragma once
#include "hw_types.h"
#include "memory.h"

namespace vp {

struct CompSlot {
    bool valid = false;
    u8 stream = 0;
    u8 sh_slot = 0;
    bool is_quad = false;
    u8 surf = 0;
    u8 bias = 0;
    u8 mode = 0;
    u16 u = 0;
    u16 v = 0;
    u16 grad = 0;

    u8 base_mip = 0;
    u8 total_passes = 0;
    u8 cur_pass = 0;
    u8 taps = 1;
    i8 dir_u = 0;
    i8 dir_v = 0;
    u8 lf = 0;

    // Current pass blocks
    u8 num_blks = 0;
    std::array<bool, 4> blk_ready{};
    std::array<bool, 4> blk_zmask{};
    std::array<u32, 4> blk_addr{};
    std::array<u8, 4> blk_mip{};
    std::array<u16, 4> blk_bx{};
    std::array<u16, 4> blk_by{};

    // Accumulated results across passes for 4 lanes
    std::array<u32, 4> acc_sum{};
    std::array<u16, 4> trilin_p0{};

    // Blending & reply state
    bool pass_expanded = false;
    bool pass_done = false;
    bool ready_to_blend = false;
    u8 blend_lane = 0;
    u8 recirc_timer = 0;
    u8 pipeline_delay = 0;
};

struct PassWork {
    u8 comp_slot = 0;
    u8 pass_idx = 0;
    u8 num_blks = 0;
    u8 timer = 0;
    bool all_zmask = true;
    std::array<DemBlkReq, 4> blks{};
    std::array<bool, 4> zmasked{};
    std::array<bool, 4> translated{};
    std::array<u16, 4> vtiles{};
    std::array<u16, 4> bxs{};
    std::array<u16, 4> bys{};
    u8 drain_idx = 0;
};

struct SamplerSubsystem {
    const ConfigSpace* cfg = nullptr;
    MemorySubsystem* mem = nullptr;

    // 4 shader interface skid buffers
    std::array<SkidBuffer<SampleReq>, 2> skid_sh_req;
    std::array<SkidBuffer<SampleReply>, 2> skid_sh_rep;

    // Shared sampler state
    u8 credits = 6;
    Fifo<u8, 6> recirc_fifo;
    u8 burst_cnt = 0;
    u8 ingress_sel = 0;

    std::array<CompSlot, 12> comp_table{};

    // Pipelined pass expander -> 2D splitter -> dedup -> drain queue
    bool exp_active = false;
    PassWork exp_work{};
    bool split_active = false;
    PassWork split_work{};
    bool drain_active = false;
    PassWork drain_work{};

    // Iterative accumulator and pixel blend pipeline
    int blend_slot = -1;
    u8 blend_lane = 0;
    u8 blend_delay = 0;
    u8 blend_stream_sel = 0;

    // Base pipeline delays for ZMASK=1 1-block NEAR
    // D(0) -> tex_fifo(1) -> skid_sh_req(2) -> ingress(3) -> exp+split+drain+zmask -> blend -> skid_sh_rep -> shader -> retire(16)
    void reset(const ConfigSpace* c, MemorySubsystem* m) {
        cfg = c;
        mem = m;
        for (auto& s : skid_sh_req) s.reset();
        for (auto& s : skid_sh_rep) s.reset();
        credits = 6;
        recirc_fifo.reset();
        burst_cnt = 0;
        ingress_sel = 0;
        for (auto& cs : comp_table) cs = CompSlot{};
        exp_active = false;
        split_active = false;
        drain_active = false;
        blend_slot = -1;
        blend_lane = 0;
        blend_delay = 0;
        blend_stream_sel = 0;
    }

    int alloc_comp_slot() const {
        for (int i = 0; i < 12; ++i) {
            if (!comp_table[i].valid) return i;
        }
        return -1;
    }

    static u8 pass_mip(const CompSlot& cs, u8 pass_idx) {
        if (cs.mode == MODE_TRILIN && pass_idx == 1) {
            return std::min<u8>(7, cs.base_mip + 1);
        }
        return cs.base_mip;
    }

    void prepare_pass(PassWork& pw, u8 slot_id, u8 pass_idx) {
        CompSlot& cs = comp_table[slot_id];
        pw = PassWork{};
        pw.comp_slot = slot_id;
        pw.pass_idx = pass_idx;
        u8 h = pass_mip(cs, pass_idx);
        u32 U = cs.u >> h;
        u32 V = cs.v >> h;
        i32 base_ix = i32(U >> 4);
        i32 base_iy = i32(V >> 4);

        if (cs.mode == MODE_ANISO) {
            base_ix += i32(cs.dir_u) * i32(pass_idx);
            base_iy += i32(cs.dir_v) * i32(pass_idx);
        }

        // Compute bounding box of all texels touched by all lanes in this pass
        i32 dx_max = (cs.is_quad ? 1 : 0) + (cs.mode == MODE_NEAR ? 0 : 1);
        i32 dy_max = (cs.is_quad ? 1 : 0) + (cs.mode == MODE_NEAR ? 0 : 1);

        // Deduplicate up to 4 unique blocks
        std::array<u32, 4> uniq_key{};
        u8 n = 0;
        pw.all_zmask = true;
        for (i32 oy = 0; oy <= dy_max; ++oy) {
            for (i32 ox = 0; ox <= dx_max; ++ox) {
                u32 bx_s = cfg->bound_coord(cs.surf, h, base_ix + ox) >> 2;
                u32 by_s = cfg->bound_coord(cs.surf, h, base_iy + oy) >> 2;
                u32 key = ((by_s & 0xffffU) << 16) | (bx_s & 0xffffU);
                bool found = false;
                for (u8 k = 0; k < n; ++k) {
                    if (uniq_key[k] == key) { found = true; break; }
                }
                if (!found && n < 4) {
                    uniq_key[n] = key;
                    u32 tx = bx_s >> 2;
                    u32 ty = by_s >> 2;
                    bool zm = cfg->is_zmasked(cs.surf, tx, ty);
                    pw.zmasked[n] = zm;
                    if (!zm) pw.all_zmask = false;
                    pw.bxs[n] = u16(bx_s);
                    pw.bys[n] = u16(by_s);
                    pw.vtiles[n] = u16(ConfigSpace::make_vtile(cs.surf, h, ty, tx));
                    pw.blks[n] = DemBlkReq{cs.stream, slot_id, n, cs.surf, h, u16(bx_s), u16(by_s), 0};
                    pw.translated[n] = false;
                    ++n;
                }
            }
        }
        pw.num_blks = n;
        cs.num_blks = n;
        for (u8 i = 0; i < 4; ++i) {
            cs.blk_ready[i] = (i >= n) || pw.zmasked[i];
            cs.blk_zmask[i] = (i < n) ? pw.zmasked[i] : true;
            cs.blk_mip[i] = h;
            cs.blk_bx[i] = (i < n) ? pw.bxs[i] : 0;
            cs.blk_by[i] = (i < n) ? pw.bys[i] : 0;
        }
        // Expander + 2D splitter delay:
        // ZMASK 1-blk: 0 extra, 2-blk: +2, 4-blk: +5
        // Wait: QSAMPLE NEAR 4-blk was +2 instead of +5!
        if (n <= 1) pw.timer = 1;
        else if (n == 2) pw.timer = (cs.mode == MODE_ANISO) ? 1 : 3;
        else if (cs.is_quad && cs.mode == MODE_NEAR) pw.timer = 3;
        else pw.timer = 6;
    }

    u16 eval_lane_texel(u8 surf, u8 h, i32 x, i32 y) const {
        u32 bx = cfg->bound_coord(surf, h, x);
        u32 by = cfg->bound_coord(surf, h, y);
        u32 tx = bx >> 4;
        u32 ty = by >> 4;
        if (cfg->is_zmasked(surf, tx, ty)) return 0;
        u32 vtile = ConfigSpace::make_vtile(surf, h, ty, tx);
        u32 phys = cfg->is_virt(surf) ? cfg->lookup_ptmap(vtile) : vtile;
        u32 a = ConfigSpace::phys_block_addr(phys, bx >> 2, by >> 2);
        auto words = ConfigSpace::read_block_words(a);
        return ConfigSpace::extract_texel(words, bx, by);
    }

    u16 eval_bilinear(u8 surf, u8 h, i32 ix, i32 iy, u32 fu, u32 fv) const {
        u32 t00 = eval_lane_texel(surf, h, ix, iy);
        u32 t10 = eval_lane_texel(surf, h, ix + 1, iy);
        u32 t01 = eval_lane_texel(surf, h, ix, iy + 1);
        u32 t11 = eval_lane_texel(surf, h, ix + 1, iy + 1);
        u32 b = (16U - fu) * (16U - fv) * t00 + fu * (16U - fv) * t10 +
                (16U - fu) * fv * t01 + fu * fv * t11;
        return u16(b);
    }

    void compute_pass_lane(CompSlot& cs, u8 lane) {
        u8 h = pass_mip(cs, cs.cur_pass);
        u32 U = cs.u >> h;
        u32 V = cs.v >> h;
        u32 fu = U & 15U;
        u32 fv = V & 15U;
        i32 ix = i32(U >> 4) + (lane & 1);
        i32 iy = i32(V >> 4) + ((lane >> 1) & 1);

        if (cs.mode == MODE_NEAR) {
            u16 px = u16(eval_lane_texel(cs.surf, h, ix, iy) << 8);
            cs.acc_sum[lane] = px;
        } else if (cs.mode == MODE_BILIN) {
            cs.acc_sum[lane] = eval_bilinear(cs.surf, h, ix, iy, fu, fv);
        } else if (cs.mode == MODE_TRILIN) {
            u16 b = eval_bilinear(cs.surf, h, ix, iy, fu, fv);
            if (cs.cur_pass == 0) {
                cs.trilin_p0[lane] = b;
                cs.acc_sum[lane] = b;
            } else {
                u32 p0 = cs.trilin_p0[lane];
                cs.acc_sum[lane] = ((16U - cs.lf) * p0 + cs.lf * b) >> 4;
            }
        } else { // MODE_ANISO
            ix += i32(cs.dir_u) * i32(cs.cur_pass);
            iy += i32(cs.dir_v) * i32(cs.cur_pass);
            u16 b = eval_bilinear(cs.surf, h, ix, iy, fu, fv);
            cs.acc_sum[lane] += b;
        }
    }

    u32 final_scalar_result(const CompSlot& cs) const {
        u32 taps_used = cs.total_passes;
        u32 val24 = cs.acc_sum[0] & 0xffffffU;
        return (taps_used << 28) | (u32(cs.base_mip & 7U) << 25) | val24;
    }

    u16 final_quad_lane(const CompSlot& cs, u8 lane) const {
        if (cs.mode == MODE_ANISO) {
            static constexpr u32 recip[9] = {0, 256, 128, 85, 64, 51, 42, 36, 32};
            return u16((cs.acc_sum[lane] * recip[cs.taps]) >> 8);
        }
        return u16(cs.acc_sum[lane] & 0xffffU);
    }

    void begin_cycle() {
        for (auto& s : skid_sh_req) s.begin_cycle();
        for (auto& s : skid_sh_rep) s.begin_cycle();
        recirc_fifo.begin_cycle();
    }

    void step() {
        // 1. Receive block returns from memory into completion slots
        if (mem->skid_blk_ret.has_data()) {
            const BlkReturn& br = mem->skid_blk_ret.front();
            CompSlot& cs = comp_table[br.comp_slot];
            if (cs.valid) {
                cs.blk_ready[br.blk_idx] = true;
                cs.blk_addr[br.blk_idx] = br.a;
            }
            mem->skid_blk_ret.pop();
        }

        // 2. Check all active slots for pass block readiness
        for (int i = 0; i < 12; ++i) {
            CompSlot& cs = comp_table[i];
            if (!cs.valid || !cs.pass_expanded || cs.ready_to_blend || cs.pass_done) continue;
            if (cs.recirc_timer > 0) {
                --cs.recirc_timer;
                continue;
            }
            bool all_ok = true;
            for (u8 b = 0; b < cs.num_blks; ++b) {
                if (!cs.blk_ready[b]) { all_ok = false; break; }
            }
            if (all_ok) {
                if (cs.pipeline_delay > 0) {
                    --cs.pipeline_delay;
                } else {
                    cs.ready_to_blend = true;
                }
            }
        }
        // Update sampler_active[0..1] for memory pressure gating (only blocks not yet pushed to L1 dem_fifo!)
        mem->sampler_active = {skid_sh_req[0].has_data(), skid_sh_req[1].has_data()};
        if (exp_active) mem->sampler_active[comp_table[exp_work.comp_slot].stream] = true;
        if (split_active) mem->sampler_active[comp_table[split_work.comp_slot].stream] = true;
        if (drain_active) mem->sampler_active[comp_table[drain_work.comp_slot].stream] = true;

        // 3. Blend pipeline & reply generation
        if (blend_slot >= 0) {
            CompSlot& cs = comp_table[blend_slot];
            if (blend_delay > 0) {
                --blend_delay;
            } else {
                compute_pass_lane(cs, blend_lane);
                bool last_pass = (cs.cur_pass + 1 == cs.total_passes);
                if (last_pass) {
                    if (skid_sh_rep[cs.stream].can_push()) {
                        SampleReply rep{};
                        rep.slot_id = cs.sh_slot;
                        rep.is_quad = cs.is_quad;
                        rep.lane = blend_lane;
                        if (cs.is_quad) rep.qdata = final_quad_lane(cs, blend_lane);
                        else rep.sdata = final_scalar_result(cs);
                        skid_sh_rep[cs.stream].push(rep);

                        if (!cs.is_quad || blend_lane == 3) {
                            cs.valid = false;
                            blend_slot = -1;
                        } else {
                            ++blend_lane;
                        }
                    }
                } else {
                    if (!cs.is_quad || blend_lane == 3) {
                        // Recirculate for next pass
                        if (!recirc_fifo.full()) {
                            ++cs.cur_pass;
                            cs.ready_to_blend = false;
                            cs.pass_expanded = false;
                            recirc_fifo.push(u8(blend_slot));
                            blend_slot = -1;
                        }
                    } else {
                        ++blend_lane;
                    }
                }
            }
        }
        if (blend_slot < 0) {
                // Pick ready slot using stream selection bit (and pressure)
                int pick = -1;
                int pref_s = blend_stream_sel;
                if (mem->pressure[0] && !mem->pressure[1]) pref_s = 0;
                else if (mem->pressure[1] && !mem->pressure[0]) pref_s = 1;
                for (int pass = 0; pass < 2 && pick < 0; ++pass) {
                    int s = (pass == 0) ? pref_s : (pref_s ^ 1);
                    for (int i = 0; i < 12; ++i) {
                        if (comp_table[i].valid && comp_table[i].stream == s && comp_table[i].ready_to_blend) {
                            pick = i;
                            blend_stream_sel = u8(s ^ 1);
                            break;
                        }
                    }
                }
                if (pick >= 0) {
                    blend_slot = pick;
                    blend_lane = 0;
                    blend_delay = 0;
                }
        }

        // 4. Drain queue: translate (TLB) and push to skid_dem_blk[stream]
        if (drain_active) {
            CompSlot& cs = comp_table[drain_work.comp_slot];
            auto finish_pass_drain = [&]() {
                cs.pass_expanded = true;
                if (credits < 6) ++credits;
                bool is_last = (cs.cur_pass + 1 == cs.total_passes);
                if (!is_last) {
                    if (cs.mode == MODE_TRILIN) cs.pipeline_delay = cs.is_quad ? 3 : 4;
                    else cs.pipeline_delay = cs.is_quad ? 9 : 6;
                } else {
                    cs.pipeline_delay = cs.is_quad ? 7 : 8;
                }
                drain_active = false;
            };
            if (drain_work.all_zmask) {
                // Zero-tile fast bypass
                finish_pass_drain();
            } else {
                // Process drain_idx block
                while (drain_work.drain_idx < drain_work.num_blks &&
                       drain_work.zmasked[drain_work.drain_idx]) {
                    ++drain_work.drain_idx;
                }
                if (drain_work.drain_idx >= drain_work.num_blks) {
                    finish_pass_drain();
                } else {
                    u8 idx = drain_work.drain_idx;
                    if (!drain_work.translated[idx]) {
                        if (cfg->is_virt(cs.surf)) {
                            u16 vt = drain_work.vtiles[idx];
                            int hit = mem->tlb.find(vt);
                            if (hit >= 0) {
                                mem->tlb.touch(hit);
                                u32 phys = mem->tlb.val[hit];
                                drain_work.blks[idx].a = ConfigSpace::phys_block_addr(
                                    phys, drain_work.bxs[idx], drain_work.bys[idx]);
                                drain_work.translated[idx] = true;
                                return; // TLB hit costs 1 cycle
                            } else {
                                // Nonblocking TLB miss: allocate walk slot
                                int ws = mem->alloc_walk();
                                if (ws >= 0) {
                                    WalkSlot& slot = mem->walk_slots[ws];
                                    slot = WalkSlot{};
                                    slot.valid = true;
                                    slot.vtile = vt;
                                    slot.dir_key = u8(ConfigSpace::dir_key(vt));
                                    slot.state = WalkSlot::INIT_WAIT;
                                    slot.wait_timer = 3;
                                    slot.reqs[0] = drain_work.blks[idx];
                                    slot.bxs[0] = drain_work.bxs[idx];
                                    slot.bys[0] = drain_work.bys[idx];
                                    slot.req_count = 1;
                                    ++drain_work.drain_idx;
                                    if (drain_work.drain_idx >= drain_work.num_blks) {
                                        finish_pass_drain();
                                    }
                                }
                            }
                        } else {
                            u32 phys = drain_work.vtiles[idx];
                            drain_work.blks[idx].a = ConfigSpace::phys_block_addr(
                                phys, drain_work.bxs[idx], drain_work.bys[idx]);
                            drain_work.translated[idx] = true;
                        }
                    }
                    if (drain_work.translated[idx]) {
                        if (mem->skid_dem_blk[cs.stream].can_push()) {
                            mem->skid_dem_blk[cs.stream].push(drain_work.blks[idx]);
                            ++drain_work.drain_idx;
                            if (drain_work.drain_idx >= drain_work.num_blks) {
                                finish_pass_drain();
                            }
                        }
                    }
                }
            }
        }

        // 5. Splitter -> Drain queue
        if (split_active) {
            if (split_work.timer > 0) --split_work.timer;
            if (split_work.timer == 0 && !drain_active) {
                drain_work = split_work;
                drain_active = true;
                split_active = false;
            }
        }

        // 6. Expander -> Splitter
        if (exp_active && !split_active) {
            split_work = exp_work;
            split_active = true;
            exp_active = false;
        }

        // 7. Ingress / Recirculation selection -> Expander
        if (!exp_active) {
            bool take_recirc = recirc_fifo.has_data() && (burst_cnt < 4 || (!skid_sh_req[0].has_data() && !skid_sh_req[1].has_data()));
            if (take_recirc) {
                u8 slot_id = recirc_fifo.front();
                recirc_fifo.pop();
                prepare_pass(exp_work, slot_id, comp_table[slot_id].cur_pass);
                exp_active = true;
                ++burst_cnt;
            } else if (credits > 0) {
                int s = -1;
                bool h0 = skid_sh_req[0].has_data();
                bool h1 = skid_sh_req[1].has_data();
                bool p0 = mem->pressure[0] && h0;
                bool p1 = mem->pressure[1] && h1;
                if (p0 && !p1) s = 0;
                else if (p1 && !p0) s = 1;
                else if (h0 && h1) {
                    s = ingress_sel;
                    ingress_sel = u8(s ^ 1);
                } else if (h0) s = 0;
                else if (h1) s = 1;
                if (s >= 0) {
                    int cs_id = alloc_comp_slot();
                    if (cs_id >= 0) {
                        const SampleReq& req = skid_sh_req[s].front();
                        CompSlot& cs = comp_table[cs_id];
                        cs = CompSlot{};
                        cs.valid = true;
                        cs.stream = req.stream;
                        cs.sh_slot = req.slot_id;
                        cs.is_quad = req.is_quad;
                        cs.surf = req.surf;
                        cs.bias = req.bias;
                        cs.mode = req.mode;
                        cs.u = req.u;
                        cs.v = req.v;
                        cs.grad = req.grad;

                        u8 grad_taps = (req.grad >> 11) & 0xfU;
                        i8 du = i8(sign_extend((req.grad >> 9) & 3U, 2));
                        i8 dv = i8(sign_extend((req.grad >> 7) & 3U, 2));
                        u8 lod = (req.grad >> 4) & 7U;
                        u8 lf = req.grad & 0xfU;

                        cs.base_mip = std::min<u8>(7, lod + req.bias);
                        cs.taps = grad_taps;
                        cs.dir_u = du;
                        cs.dir_v = dv;
                        cs.lf = lf;
                        if (req.mode == MODE_NEAR || req.mode == MODE_BILIN) cs.total_passes = 1;
                        else if (req.mode == MODE_TRILIN) cs.total_passes = (lf == 0 || cs.base_mip == 7) ? 1 : 2;
                        else cs.total_passes = grad_taps;
                        cs.cur_pass = 0;

                        --credits;
                        burst_cnt = 0;
                        skid_sh_req[s].pop();

                        prepare_pass(exp_work, u8(cs_id), 0);
                        exp_active = true;
                    }
                }
            }
        }
    }

    void end_cycle() {
        for (auto& s : skid_sh_req) s.end_cycle();
        for (auto& s : skid_sh_rep) s.end_cycle();
    }
};

} // namespace vp
