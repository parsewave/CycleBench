#include "sim_core.h"
#include <algorithm>
#include <cstdlib>

namespace {

constexpr u16 kRecip[9] = {0, 256, 128, 85, 64, 51, 42, 36, 32};

inline i32 sign_extend(u32 val, int bits) {
    u32 mask = (1u << bits) - 1u;
    val &= mask;
    u32 sign = 1u << (bits - 1);
    return static_cast<i32>((val ^ sign) - sign);
}

inline i32 sgn32(i32 v) {
    return (v > 0) ? 1 : ((v < 0) ? -1 : 0);
}

inline int floor_log2_u32(u32 v) {
    int r = 0;
    while (v >>= 1) ++r;
    return r;
}

} // namespace

void ShaderState::reset_runtime() {
    pc = 0;
    fetch_halted = false;
    halted = false;
    rf.fill(0);
    sb.fill(false);
    sb_is_sample.fill(false);
    for (auto& q : qf) q.fill(0);
    qbusy.fill(false);
    qbusy_is_sample.fill(false);
    for (auto& l : qlane) l.fill(true);
    grad = GradState{};

    d_insn.reset();
    e_insn.reset();
    t_insn.reset();
    m2_insn.reset();
    grad_hold.reset();
    red_slot.reset();
    w_insn.reset();

    vec_issue = VecIssueState{};
    vec_v1 = VecPipeLane{};
    vec_wb = VecPipeLane{};

    rob.clear();
    next_rob_id = 0;

    for (auto& s : sample_slots) s = SampleSlot{};
    issue_spacing = 0;
    tex_issue_fifo.clear();
    pending_scalar_sample.reset();
    pressure_reg = false;

    ops = 0;
    digest = kFnvInit;
    ckpt_idx = 0;
    last_ckpt_cyc = 0;
}

SimCore::SimCore() {
    shaders_[0].sid = 0;
    shaders_[1].sid = 1;
    config_reset();
    soft_reset();
}

void SimCore::config_reset() {
    for (auto& s : surf_cfg_) {
        s.virt = false;
        s.clamp = false;
    }
    for (auto& z : zmask_) z.fill(0);
    ptmap_.fill(0);
    ptmap_custom_.fill(false);
}

void SimCore::soft_reset() {
    busy_ = false;
    done_ = false;
    limit_hit_ = false;
    err_ = false;
    cyc_ = 0;
    ckpts_.clear();

    shaders_[0].reset_runtime();
    shaders_[1].reset_runtime();

    for (auto& l : link_shader_req_) l.clear();
    for (auto& l : link_shader_rep_) l.clear();
    for (auto& l : link_demand_blk_) l.clear();
    link_blk_ret_.clear();
    link_prefetch_.clear();
    link_mem_req_.clear();
    link_upgrade_.clear();
    link_fill_ret_.clear();
    link_walk_req_.clear();
    link_walk_ret_.clear();

    fe_credits_ = 6;
    recirc_fifo_.clear();
    fe_burst_cnt_ = 0;
    fe_ingress_sel_ = 0;
    pass_exp_.reset();
    pass_exp2_.reset();
    splitter_.reset();
    dedup_stage_.reset();
    drain_queue_.clear();
    for (auto& c : comp_table_) c = CompSlot{};
    blend_stream_sel_ = 0;
    accum_active_slot_.reset();
    blend_s1_ = BlendStage{};
    blend_s2_ = BlendStage{};
    for (auto& z : zero_pipe_) z = ZeroBypassStage{};

    for (auto& t : tlb_) t = TlbEntry{};
    tlb_plru_ = 0;
    for (auto& d : dir_cache_) d = DirEntry{};
    dir_plru_ = 0;
    for (auto& w : walker_) w = WalkerSlot{};
    xlat_stage_.reset();

    for (auto& f : fht_) f = FhtEntry{};
    parent_stage_.reset();
    pf_probe_q_.clear();
    pf_probe_spacing_ = 0;

    for (auto& q : l1_demand_fifo_) q.clear();
    for (auto& set : l1_tags_) {
        for (auto& way : set) way = L1Way{};
    }
    for (auto& m : mshrs_) m = MshrEntry{};
    fill_ret_fifo_.clear();
    l1_port_busy_ = 0;
    l1_stream_sel_ = 0;
    l1_op_kind_ = L1OpKind::NONE;
    fanout_active_ = false;
    fanout_mshr_ = 0;
    fanout_idx_ = 0;

    for (auto& b : banks_) {
        b.fifo.clear();
        b.active = false;
        b.access_rem = 0;
        b.ready_for_bus = false;
        b.on_bus = false;
        b.recovery_rem = 0;
        b.last_was_walk = false;
        b.extra_class_rec = 0;
    }
    for (auto& mr : mem_recs_) mr = MemRecord{};
    rbus_ = ReturnBusState{};
}

void SimCore::write_imem(u8 stream, u16 idx, u32 word) {
    shaders_[stream & 1u].imem[idx & 0x3ffu] = word;
}

void SimCore::write_config(u16 idx, u32 val) {
    if (busy_) {
        err_ = true;
        return;
    }
    if (idx < 4) {
        surf_cfg_[idx].virt = (val & 1u) != 0;
        surf_cfg_[idx].clamp = (val & 2u) != 0;
    } else if (idx >= 0x10 && idx < 0x30) {
        u16 off = static_cast<u16>(idx - 0x10);
        zmask_[off / 8][off % 8] = val;
    } else if (idx >= 0x2000 && idx < 0x4000) {
        u16 vtile = static_cast<u16>(idx - 0x2000);
        ptmap_custom_[vtile] = true;
        ptmap_[vtile] = static_cast<u16>(val & 0x1fffu);
    }
}

u32 SimCore::status_word() const {
    u32 w = 0;
    if (busy_) w |= 1u;
    if (done_) w |= 2u;
    if (limit_hit_) w |= 4u;
    if (err_) w |= 8u;
    return w;
}

u32 SimCore::read_ckpt_word(u32 idx, u32 word) const {
    if (idx >= ckpts_.size()) return 0;
    const auto& c = ckpts_[idx];
    if (word == 0) return c.word0;
    if (word == 1) return c.cyc;
    if (word == 2) return c.digest;
    return 0;
}

DecodedInsn SimCore::decode_word(u32 raw, u16 pc) {
    DecodedInsn d{};
    d.raw = raw;
    d.pc = pc;
    u8 op_code = static_cast<u8>((raw >> 26) & 0x3fu);
    d.op = static_cast<Op>(op_code);
    u8 f_dst = static_cast<u8>((raw >> 22) & 0xfu);
    u8 f_src1 = static_cast<u8>((raw >> 18) & 0xfu);
    u8 f_src2 = static_cast<u8>((raw >> 14) & 0xfu);

    switch (d.op) {
        case Op::ADD: case Op::SUB: case Op::AND: case Op::OR: case Op::XOR:
        case Op::MUL: case Op::LODCALC:
            d.rd = f_dst; d.ra = f_src1; d.rb = f_src2;
            d.uses_ra = true; d.uses_rb = true; d.writes_r = (d.rd != 0);
            break;
        case Op::ADDI:
            d.rd = f_dst; d.ra = f_src1;
            d.imm = sign_extend((raw >> 6) & 0xfffu, 12);
            d.uses_ra = true; d.writes_r = (d.rd != 0);
            break;
        case Op::SHLI: case Op::SHRI:
            d.rd = f_dst; d.ra = f_src1;
            d.imm = static_cast<i32>((raw >> 6) & 0x1fu);
            d.uses_ra = true; d.writes_r = (d.rd != 0);
            break;
        case Op::LUI:
            d.rd = f_dst;
            d.imm = static_cast<i32>((raw >> 6) & 0xffffu);
            d.writes_r = (d.rd != 0);
            break;
        case Op::BEQ: case Op::BNE: case Op::BLT:
            d.ra = f_src1; d.rb = f_src2;
            d.target = static_cast<u16>((static_cast<i32>(pc) + sign_extend((raw >> 4) & 0x3ffu, 10)) & 0x3ff);
            d.uses_ra = true; d.uses_rb = true;
            break;
        case Op::JMP:
            d.target = static_cast<u16>(raw & 0x3ffu);
            break;
        case Op::QPACK:
            d.qd = f_dst & 7u; d.ra = f_src1; d.rb = f_src2;
            d.uses_ra = true; d.uses_rb = true; d.writes_q = true;
            break;
        case Op::QADD: case Op::QMUL: case Op::QMAD:
            d.qd = f_dst & 7u; d.qa = f_src1 & 7u; d.qb = f_src2 & 7u;
            d.uses_qa = true; d.uses_qb = true; d.writes_q = true;
            if (d.op == Op::QMAD) d.uses_qd = true;
            break;
        case Op::QREDUCE:
            d.rd = f_dst; d.qa = f_src1 & 7u;
            d.uses_qa = true; d.writes_r = (d.rd != 0);
            break;
        case Op::SAMPLE:
            d.rd = f_dst; d.ra = f_src1;
            d.surf = static_cast<u8>((raw >> 16) & 3u);
            d.bias = static_cast<u8>((raw >> 13) & 7u);
            d.mode = static_cast<u8>((raw >> 11) & 3u);
            d.uses_ra = true; d.writes_r = (d.rd != 0);
            break;
        case Op::QSAMPLE:
            d.qd = f_dst & 7u; d.ra = f_src1;
            d.surf = static_cast<u8>((raw >> 16) & 3u);
            d.bias = static_cast<u8>((raw >> 13) & 7u);
            d.mode = static_cast<u8>((raw >> 11) & 3u);
            d.uses_ra = true; d.writes_q = true;
            break;
        case Op::FENCE:
        case Op::HALT:
            break;
    }
    return d;
}

void SimCore::compute_lodcalc(u32 ra, u32 rb, GradState& out_grad, u32& out_rd) {
    i32 dudx = static_cast<i16>(ra & 0xffffu);
    i32 dvdx = static_cast<i16>((ra >> 16) & 0xffffu);
    i32 dudy = static_cast<i16>(rb & 0xffffu);
    i32 dvdy = static_cast<i16>((rb >> 16) & 0xffffu);

    auto length = [](i32 a, i32 b) -> u32 {
        u32 aa = static_cast<u32>(a < 0 ? -static_cast<std::int64_t>(a) : static_cast<std::int64_t>(a));
        u32 bb = static_cast<u32>(b < 0 ? -static_cast<std::int64_t>(b) : static_cast<std::int64_t>(b));
        return std::max(aa, bb) + (std::min(aa, bb) >> 1);
    };

    u32 lx = length(dudx, dvdx);
    u32 ly = length(dudy, dvdy);
    u32 major = std::max(lx, ly);
    u32 minor = std::max<u32>(16u, std::min(lx, ly));
    u8 lod = static_cast<u8>(std::min(7, floor_log2_u32(minor >> 4)));
    u8 lf = static_cast<u8>((minor >> lod) & 15u);
    u32 raw_taps = (major + minor - 1u) / minor;
    u8 taps = static_cast<u8>(std::min<u32>(8u, std::max<u32>(1u, raw_taps)));
    i32 gu = (lx >= ly) ? dudx : dudy;
    i32 gv = (lx >= ly) ? dvdx : dvdy;

    out_grad.taps = taps;
    out_grad.dir_u = sgn32(gu);
    out_grad.dir_v = sgn32(gv);
    out_grad.lod = lod;
    out_grad.lf = lf;
    out_rd = out_grad.pack15() << 17;
}

u32 SimCore::fnv_step(u32 h, u8 tag, u32 val) {
    h = (h ^ tag) * kFnvPrime;
    for (int i = 0; i < 4; ++i) {
        h = (h ^ ((val >> (8 * i)) & 0xffu)) * kFnvPrime;
    }
    return h;
}

bool SimCore::is_zero_tile(u8 s, u8 tx, u8 ty) const {
    u32 word = zmask_[s & 3u][(ty >> 1) & 7u];
    u32 bit = 16u * (ty & 1u) + (tx & 15u);
    return ((word >> bit) & 1u) != 0;
}

u16 SimCore::ptmap_lookup(u16 vtile) const {
    vtile &= 0x1fffu;
    if (ptmap_custom_[vtile]) return ptmap_[vtile];
    u16 ty = (vtile >> 4) & 0xfu;
    return static_cast<u16>((vtile ^ ty) & 0x1fffu);
}

u8 SimCore::l1_set_index(u32 a) {
    u8 hi = static_cast<u8>((((a >> 8) & 1u) << 5) | (((a >> 2) & 3u) << 3) |
                            (((a >> 4) & 1u) << 2) | (a & 3u));
    u8 lo = static_cast<u8>((((a >> 12) & 7u) << 3) | (((a >> 15) & 3u) << 1) |
                            ((a >> 9) & 1u));
    return hi ^ lo;
}

u16 SimCore::l1_tag(u32 a) {
    return static_cast<u16>((((a >> 9) & 0xffu) << 3) | ((a >> 5) & 7u));
}

u8 SimCore::sram_bank(u32 a) {
    return static_cast<u8>((a & 3u) ^ ((a >> 4) & 3u));
}

u8 SimCore::plru_victim(u32 bits, int ways) {
    int node = 0;
    int depth = (ways == 16) ? 4 : 3;
    u8 way = 0;
    for (int d = 0; d < depth; ++d) {
        u32 dir = (bits >> node) & 1u;
        way = static_cast<u8>((way << 1) | dir);
        node = 2 * node + 1 + static_cast<int>(dir);
    }
    return way;
}

u32 SimCore::plru_touch(u32 bits, int ways, u8 way) {
    int node = 0;
    int depth = (ways == 16) ? 4 : 3;
    for (int d = depth - 1; d >= 0; --d) {
        u32 dir = (way >> d) & 1u;
        // Point node AWAY from the touched way
        if (dir == 0) {
            bits |= (1u << node);
        } else {
            bits &= ~(1u << node);
        }
        node = 2 * node + 1 + static_cast<int>(dir);
    }
    return bits;
}

u8 SimCore::read_texel(u8 s, u8 m, i32 x, i32 y) const {
    i32 dim = 256 >> m;
    if (surf_cfg_[s].clamp) {
        x = std::min(dim - 1, std::max(0, x));
        y = std::min(dim - 1, std::max(0, y));
    } else {
        x &= (dim - 1);
        y &= (dim - 1);
    }
    u8 bx = static_cast<u8>(x >> 2);
    u8 by = static_cast<u8>(y >> 2);
    u8 tx = static_cast<u8>(x >> 4);
    u8 ty = static_cast<u8>(y >> 4);
    if (is_zero_tile(s, tx, ty)) return 0;

    u16 vtile = static_cast<u16>((static_cast<u32>(s) << 11) | (static_cast<u32>(m) << 8) |
                                 (static_cast<u32>(ty) << 4) | tx);
    u16 phys = surf_cfg_[s].virt ? ptmap_lookup(vtile) : vtile;
    u32 a = (static_cast<u32>(phys) << 4) | ((static_cast<u32>(by) & 3u) << 2) | (bx & 3u);
    u32 p = static_cast<u32>(4 * (y & 3) + (x & 3));
    u32 w = p >> 2;
    u32 word = (((a << 2) | w) * 0x04010201u) + 0x13572468u;
    return static_cast<u8>((word >> (8u * (p & 3u))) & 0xffu);
}

u32 SimCore::eval_bilin(u8 s, u8 m, i32 x, i32 y, u32 fu, u32 fv) const {
    u32 t00 = read_texel(s, m, x, y);
    u32 t10 = read_texel(s, m, x + 1, y);
    u32 t01 = read_texel(s, m, x, y + 1);
    u32 t11 = read_texel(s, m, x + 1, y + 1);
    return (16u - fu) * (16u - fv) * t00 +
           fu * (16u - fv) * t10 +
           (16u - fu) * fv * t01 +
           fu * fv * t11;
}

void SimCore::eval_sample_functional(const SampleReq& req, u32& scalar_res, u16 quad_res[4]) const {
    u32 u = req.uv & 0xfffu;
    u32 v = (req.uv >> 16) & 0xfffu;
    u8 m = static_cast<u8>(std::min<int>(7, static_cast<int>(req.grad.lod) + static_cast<int>(req.bias)));
    u32 U = u >> m;
    u32 V = v >> m;
    u32 fu = U & 15u;
    u32 fv = V & 15u;

    int num_lanes = req.is_quad ? 4 : 1;
    u8 taps_used = 1;
    u32 scalar_raw = 0;

    for (int k = 0; k < num_lanes; ++k) {
        i32 ix = static_cast<i32>(U >> 4) + (k & 1);
        i32 iy = static_cast<i32>(V >> 4) + (k >> 1);
        u32 pix = 0;
        if (req.mode == 0) { // NEAR
            pix = static_cast<u32>(read_texel(req.surf, m, ix, iy)) << 8;
            taps_used = 1;
            if (k == 0) scalar_raw = pix;
        } else if (req.mode == 1) { // BILIN
            pix = eval_bilin(req.surf, m, ix, iy, fu, fv);
            taps_used = 1;
            if (k == 0) scalar_raw = pix;
        } else if (req.mode == 2) { // TRILIN
            u32 p0 = eval_bilin(req.surf, m, ix, iy, fu, fv);
            if (req.grad.lf == 0 || m == 7) {
                pix = p0;
                taps_used = 1;
            } else {
                u8 m1 = static_cast<u8>(m + 1);
                u32 U1 = u >> m1;
                u32 V1 = v >> m1;
                u32 fu1 = U1 & 15u;
                u32 fv1 = V1 & 15u;
                i32 ix1 = static_cast<i32>(U1 >> 4) + (k & 1);
                i32 iy1 = static_cast<i32>(V1 >> 4) + (k >> 1);
                u32 p1 = eval_bilin(req.surf, m1, ix1, iy1, fu1, fv1);
                pix = ((16u - req.grad.lf) * p0 + req.grad.lf * p1) >> 4;
                taps_used = 2;
            }
            if (k == 0) scalar_raw = pix;
        } else { // ANISO
            u32 sum = 0;
            taps_used = req.grad.taps;
            for (int j = 0; j < taps_used; ++j) {
                sum += eval_bilin(req.surf, m, ix + req.grad.dir_u * j, iy + req.grad.dir_v * j, fu, fv);
            }
            pix = ((sum * kRecip[taps_used]) >> 8) & 0xffffu;
            if (k == 0) scalar_raw = sum;
        }
        quad_res[k] = static_cast<u16>(pix & 0xffffu);
    }
    scalar_res = (static_cast<u32>(taps_used) << 28) |
                 (static_cast<u32>(m) << 25) |
                 (scalar_raw & 0xffffffu);
}

void SimCore::expand_pass_blocks(const SampleReq& req, ExpanderPass& out) const {
    out = ExpanderPass{};
    out.req = req;
    u32 u = req.uv & 0xfffu;
    u32 v = (req.uv >> 16) & 0xfffu;
    u8 base_m = static_cast<u8>(std::min<int>(7, static_cast<int>(req.grad.lod) + static_cast<int>(req.bias)));
    u8 h = base_m;
    i32 off_x = 0, off_y = 0;
    if (req.mode == 2 && req.pass_idx == 1) {
        h = static_cast<u8>(base_m + 1);
    } else if (req.mode == 3) {
        off_x = req.grad.dir_u * static_cast<i32>(req.pass_idx);
        off_y = req.grad.dir_v * static_cast<i32>(req.pass_idx);
    }
    out.mip = h;
    i32 dim = 256 >> h;
    u32 U = u >> h;
    u32 V = v >> h;
    bool is_bilin = (req.mode != 0);
    int num_lanes = req.is_quad ? 4 : 1;

    auto bound = [&](i32 c) -> i32 {
        if (surf_cfg_[req.surf].clamp) return std::min(dim - 1, std::max(0, c));
        return c & (dim - 1);
    };

    auto add_block = [&](i32 x, i32 y) -> u8 {
        x = bound(x);
        y = bound(y);
        u8 bx = static_cast<u8>(x >> 2);
        u8 by = static_cast<u8>(y >> 2);
        for (u8 i = 0; i < out.num_blocks; ++i) {
            if (out.blocks[i].bx == bx && out.blocks[i].by == by) return i;
        }
        u8 idx = out.num_blocks++;
        u8 tx = static_cast<u8>(x >> 4);
        u8 ty = static_cast<u8>(y >> 4);
        PassBlockInfo info{};
        info.surf = req.surf;
        info.mip = h;
        info.bx = bx;
        info.by = by;
        info.tx = tx;
        info.ty = ty;
        info.vtile = static_cast<u16>((static_cast<u32>(req.surf) << 11) |
                                      (static_cast<u32>(h) << 8) |
                                      (static_cast<u32>(ty) << 4) | tx);
        info.is_zero = is_zero_tile(req.surf, tx, ty);
        out.blocks[idx] = info;
        return idx;
    };

    for (int k = 0; k < num_lanes; ++k) {
        i32 ix = static_cast<i32>(U >> 4) + (k & 1) + off_x;
        i32 iy = static_cast<i32>(V >> 4) + (k >> 1) + off_y;
        u8 mask = 0;
        if (!is_bilin) {
            u8 bi = add_block(ix, iy);
            mask |= static_cast<u8>(1u << bi);
        } else {
            for (int dy = 0; dy <= 1; ++dy) {
                for (int dx = 0; dx <= 1; ++dx) {
                    u8 bi = add_block(ix + dx, iy + dy);
                    mask |= static_cast<u8>(1u << bi);
                }
            }
        }
        out.lane_block_mask[k] = mask;
    }

    // 2D splitter delay:
    // 1 block -> 0 extra; 2 blocks (edge) -> +1; 4 blocks (corner) -> +2;
    // macro-tile boundary crossing -> +2!
    u8 split = 0;
    if (out.num_blocks == 2) split = 1;
    else if (out.num_blocks >= 3) split = 2;

    bool cross_tile = false;
    for (u8 i = 1; i < out.num_blocks; ++i) {
        if (out.blocks[i].tx != out.blocks[0].tx || out.blocks[i].ty != out.blocks[0].ty) {
            cross_tile = true;
            break;
        }
    }
    if (cross_tile) split = static_cast<u8>(split + 2);
    out.split_delay = split;
}

void SimCore::start_run() {
    if (busy_) return;
    busy_ = true;
    done_ = false;
    limit_hit_ = false;
    err_ = false;
    cyc_ = 0;
    ckpts_.clear();

    // Load initial instruction PC 0 into Decode for cycle 1
    for (u8 s = 0; s < 2; ++s) {
        auto& sh = shaders_[s];
        sh.d_insn = decode_word(sh.imem[0], 0);
        sh.pc = 1;
    }

    while (cyc_ < kCycleLimit) {
        ++cyc_;
        tick();
        if (err_) {
            busy_ = false;
            done_ = true;
            return;
        }
        if (shaders_[0].halted && shaders_[1].halted) {
            busy_ = false;
            done_ = true;
            return;
        }
    }
    limit_hit_ = true;
    busy_ = false;
    done_ = true;
}

void SimCore::tick() {
    // 1. Step all subsystems (each reads current cycle's registered state and schedules link/next state)
    step_memory();
    step_cache();
    step_prefetcher();
    step_translation();
    step_frontend();
    step_shader(0);
    step_shader(1);

    // 2. Step all 13 skid buffers simultaneously on the clock edge
    for (auto& l : link_shader_req_) l.step();
    for (auto& l : link_shader_rep_) l.step();
    for (auto& l : link_demand_blk_) l.step();
    link_blk_ret_.step();
    link_prefetch_.step();
    link_mem_req_.step();
    link_upgrade_.step();
    link_fill_ret_.step();
    link_walk_req_.step();
    link_walk_ret_.step();
}

void SimCore::step_shader(u8 s) {
    auto& sh = shaders_[s];
    if (sh.halted) return;

    auto find_rob = [&](u32 rid) -> RobEntry* {
        for (auto& r : sh.rob) {
            if (r.id == rid) return &r;
        }
        return nullptr;
    };

    // Snapshot in-flight flags BEFORE this cycle's completions
    bool mul_in_flight = false;
    bool lod_in_flight = false;
    bool red_in_flight = false;
    bool sample_in_flight = false;
    for (const auto& r : sh.rob) {
        if (!r.done) {
            if (r.op == Op::MUL) mul_in_flight = true;
            else if (r.op == Op::LODCALC) lod_in_flight = true;
            else if (r.op == Op::QREDUCE) red_in_flight = true;
            else if (r.op == Op::SAMPLE || r.op == Op::QSAMPLE) sample_in_flight = true;
        }
    }
    bool vec_in_flight = false;
    for (int i = 0; i < 8; ++i) {
        if (sh.qbusy[i] && !sh.qbusy_is_sample[i]) vec_in_flight = true;
    }

    // Snapshot ROB fullness, qlane, and free sample slot BEFORE this cycle's writes/completions
    bool rob_full_now = (sh.rob.size() >= 16);
    auto qlane_start = sh.qlane;
    int free_sample_slot = -1;
    for (int i = 0; i < 6; ++i) {
        if (!sh.sample_slots[i].valid) { free_sample_slot = i; break; }
    }

    // 1. Retire up to 1 completed instruction from ROB head (done from previous cycles!)
    if (!sh.rob.empty() && sh.rob.front().done) {
        RobEntry ret = sh.rob.front();
        sh.rob.pop_front();
        if (ret.op == Op::HALT) {
            sh.halted = true;
            return;
        }
        sh.digest = fnv_step(sh.digest, ret.tag, ret.val);
        ++sh.ops;
        if ((sh.ops & 127u) == 0) {
            if (ckpts_.size() < kMaxCkpts) {
                Checkpoint cp{};
                cp.word0 = (static_cast<u32>(s) << 16) | (sh.ckpt_idx & 0xffffu);
                cp.cyc = cyc_ - sh.last_ckpt_cyc;
                cp.digest = sh.digest;
                ckpts_.push_back(cp);
                ++sh.ckpt_idx;
                sh.last_ckpt_cyc = cyc_;
            } else {
                err_ = true;
            }
        }
    }

    // 2. Apply W stage (writes RF, marks ROB done for NEXT cycle's retirement!)
    u8 w_clear_sb = 0;
    if (sh.w_insn.has_value()) {
        const auto& wi = *sh.w_insn;
        if (auto* r = find_rob(wi.rob_id)) {
            r->done = true;
            if (wi.dec.writes_r) {
                sh.rf[wi.dec.rd] = wi.res;
                r->tag = static_cast<u8>(0x40u | wi.dec.rd);
                r->val = wi.res;
            } else if (wi.dec.op == Op::JMP || wi.dec.op == Op::BEQ ||
                       wi.dec.op == Op::BNE || wi.dec.op == Op::BLT) {
                r->tag = 0;
                r->val = ((wi.taken ? 1u : 0u) << 10) | (wi.next_pc & 0x3ffu);
            } else {
                r->tag = 0;
                r->val = 0;
            }
        }
        if (wi.dec.writes_r &&
            (wi.dec.op == Op::MUL || wi.dec.op == Op::LODCALC ||
             wi.dec.op == Op::QREDUCE || wi.dec.op == Op::SAMPLE)) {
            w_clear_sb = wi.dec.rd;
        }
        if (wi.dec.op == Op::SAMPLE) {
            sh.sample_slots[wi.sample_tag].valid = false;
        }
    }

    // Apply non-WB completions scheduled for this cycle
    for (auto& r : sh.rob) {
        if (r.done_now) {
            r.done_now = false;
            r.done = true;
        }
    }

    // Quad WB stage (vector ALU lane write)
    i32 qwb_clear_reg = -1;
    if (sh.vec_wb.valid) {
        u8 qd = sh.vec_wb.insn.dec.qd;
        u8 ln = sh.vec_wb.lane;
        sh.qf[qd][ln] = sh.vec_wb.val;
        sh.qlane[qd][ln] = true;
        if (ln == 3) {
            if (auto* r = find_rob(sh.vec_wb.insn.rob_id)) {
                r->done = true;
                u32 lo = static_cast<u32>(sh.qf[qd][0]) | (static_cast<u32>(sh.qf[qd][1]) << 16);
                u32 hi = static_cast<u32>(sh.qf[qd][2]) | (static_cast<u32>(sh.qf[qd][3]) << 16);
                r->tag = static_cast<u8>(0xc0u | qd);
                r->val = hi ^ lo;
            }
            qwb_clear_reg = qd;
        }
    }

    // Check arriving reply on link_shader_rep_[s]
    // Quad replies write directly into qf on this cycle (Lane 0 at 17, Lane 3 at 20 for L1 hit!).
    // Scalar replies enter pending_scalar_sample to arbitrate for W next cycle (W at 18 for L1 hit!).
    i32 qsample_clear_reg = -1;
    if (link_shader_rep_[s].valid()) {
        const auto& rep = link_shader_rep_[s].front();
        if (rep.is_quad) {
            link_shader_rep_[s].pop();
            auto& slot = sh.sample_slots[rep.tag];
            u8 qd = slot.dest;
            u8 ln = rep.lane;
            sh.qf[qd][ln] = static_cast<u16>(rep.data & 0xffffu);
            sh.qlane[qd][ln] = true;
            slot.qdata[ln] = static_cast<u16>(rep.data & 0xffffu);
            ++slot.lanes_done;
            if (rep.last_lane) {
                if (auto* r = find_rob(slot.rob_id)) {
                    r->done = true;
                    u32 lo = static_cast<u32>(slot.qdata[0]) | (static_cast<u32>(slot.qdata[1]) << 16);
                    u32 hi = static_cast<u32>(slot.qdata[2]) | (static_cast<u32>(slot.qdata[3]) << 16);
                    r->tag = static_cast<u8>(0xc0u | qd);
                    r->val = hi ^ lo;
                }
                qsample_clear_reg = qd;
                slot.valid = false;
            }
        } else if (!sh.pending_scalar_sample.has_value()) {
            link_shader_rep_[s].pop();
            auto& slot = sh.sample_slots[rep.tag];
            PipeInsn pi{};
            pi.dec.op = Op::SAMPLE;
            pi.dec.rd = slot.dest;
            pi.dec.writes_r = (slot.dest != 0);
            pi.rob_id = slot.rob_id;
            pi.res = rep.data;
            pi.sample_tag = rep.tag;
            if (pi.dec.writes_r) {
                sh.pending_scalar_sample = pi;
            } else {
                // SAMPLE r0 skips scalar WB port!
                if (auto* r = find_rob(slot.rob_id)) {
                    r->done_now = true;
                    r->tag = 0;
                    r->val = 0;
                }
                slot.valid = false;
            }
        }
    }

    // Push head of tex_issue_fifo onto link_shader_req_[s]
    if (!sh.tex_issue_fifo.empty() && link_shader_req_[s].can_push()) {
        link_shader_req_[s].push(sh.tex_issue_fifo.front());
        sh.tex_issue_fifo.pop_front();
    }

    // 3. Execute stage (scalar + QPACK + SAMPLE uv read)
    auto get_val = [&](u8 reg_idx) -> u32 {
        if (reg_idx == 0) return 0;
        if (sh.t_insn.has_value() && sh.t_insn->dec.writes_r &&
            sh.t_insn->dec.rd == reg_idx &&
            sh.t_insn->dec.op != Op::MUL && sh.t_insn->dec.op != Op::LODCALC &&
            sh.t_insn->dec.op != Op::QREDUCE && sh.t_insn->dec.op != Op::SAMPLE) {
            return sh.t_insn->res;
        }
        if (sh.w_insn.has_value() && sh.w_insn->dec.writes_r && sh.w_insn->dec.rd == reg_idx) {
            return sh.w_insn->res;
        }
        return sh.rf[reg_idx];
    };

    bool branch_taken = false;
    u16 branch_target = 0;
    bool e_is_mul = sh.e_insn.has_value() && sh.e_insn->dec.op == Op::MUL;
    bool e_is_lod = sh.e_insn.has_value() && sh.e_insn->dec.op == Op::LODCALC;
    bool e_is_qpack = sh.e_insn.has_value() && sh.e_insn->dec.op == Op::QPACK;
    bool e_is_sample = sh.e_insn.has_value() &&
                       (sh.e_insn->dec.op == Op::SAMPLE || sh.e_insn->dec.op == Op::QSAMPLE);
    bool e_is_alu_like = sh.e_insn.has_value() && !e_is_mul && !e_is_lod && !e_is_qpack && !e_is_sample;
    i32 qpack_clear_reg = -1;

    if (sh.e_insn.has_value()) {
        auto& ei = *sh.e_insn;
        u32 va = get_val(ei.dec.ra);
        u32 vb = get_val(ei.dec.rb);
        switch (ei.dec.op) {
            case Op::ADD: ei.res = va + vb; break;
            case Op::SUB: ei.res = va - vb; break;
            case Op::AND: ei.res = va & vb; break;
            case Op::OR:  ei.res = va | vb; break;
            case Op::XOR: ei.res = va ^ vb; break;
            case Op::ADDI: ei.res = va + static_cast<u32>(ei.dec.imm); break;
            case Op::SHLI: ei.res = va << static_cast<u32>(ei.dec.imm); break;
            case Op::SHRI: ei.res = va >> static_cast<u32>(ei.dec.imm); break;
            case Op::LUI:  ei.res = static_cast<u32>(ei.dec.imm) << 16; break;
            case Op::MUL:  ei.res = va * vb; break;
            case Op::LODCALC: {
                GradState g{};
                compute_lodcalc(va, vb, g, ei.res);
                sh.grad = g;
                break;
            }
            case Op::QPACK: {
                u8 qd = ei.dec.qd;
                sh.qf[qd][0] = static_cast<u16>(va & 0xffffu);
                sh.qf[qd][1] = static_cast<u16>((va >> 16) & 0xffffu);
                sh.qf[qd][2] = static_cast<u16>(vb & 0xffffu);
                sh.qf[qd][3] = static_cast<u16>((vb >> 16) & 0xffffu);
                sh.qlane[qd] = {true, true, true, true};
                qpack_clear_reg = qd;
                ei.qval = vb ^ va;
                break;
            }
            case Op::SAMPLE:
            case Op::QSAMPLE:
                ei.res = va; // carry uv to T stage!
                break;
            case Op::JMP:
                ei.taken = true;
                ei.next_pc = ei.dec.target & 0x3ffu;
                branch_taken = true;
                branch_target = ei.next_pc;
                break;
            case Op::BEQ:
            case Op::BNE:
            case Op::BLT: {
                bool tk = (ei.dec.op == Op::BEQ) ? (va == vb) :
                          (ei.dec.op == Op::BNE) ? (va != vb) : (va < vb);
                ei.taken = tk;
                ei.next_pc = static_cast<u16>((tk ? ei.dec.target : (ei.dec.pc + 1u)) & 0x3ffu);
                if (tk) {
                    branch_taken = true;
                    branch_target = ei.next_pc;
                }
                break;
            }
            default: break;
        }
    }

    // 4. Vector pipeline step
    VecPipeLane next_vec_wb{};
    VecPipeLane next_vec_v1{};
    std::optional<PipeInsn> next_red_slot = sh.red_slot;
    bool vec_issue_done = false;
    bool vec_issue_stalled = false;

    if (sh.vec_v1.valid) {
        next_vec_wb = sh.vec_v1;
    }

    if (sh.vec_issue.valid) {
        const auto& vi = sh.vec_issue.insn;
        u8 ln = sh.vec_issue.lane;
        Op op = vi.dec.op;
        auto lane_ready = [&](u8 qr) -> bool {
            if ((op == Op::QADD || op == Op::QMUL || op == Op::QMAD) && qr == vi.dec.qd) return true;
            return qlane_start[qr][ln];
        };
        bool ready = lane_ready(vi.dec.qa);
        if (op == Op::QADD || op == Op::QMUL || op == Op::QMAD) {
            ready = ready && lane_ready(vi.dec.qb);
        }
        if (ready) {
            if (op == Op::QADD) {
                next_vec_wb.valid = true;
                next_vec_wb.insn = vi;
                next_vec_wb.lane = ln;
                next_vec_wb.val = static_cast<u16>(sh.qf[vi.dec.qa][ln] + sh.qf[vi.dec.qb][ln]);
            } else if (op == Op::QMUL) {
                next_vec_v1.valid = true;
                next_vec_v1.insn = vi;
                next_vec_v1.lane = ln;
                next_vec_v1.val = static_cast<u16>(sh.qf[vi.dec.qa][ln] * sh.qf[vi.dec.qb][ln]);
            } else if (op == Op::QMAD) {
                next_vec_v1.valid = true;
                next_vec_v1.insn = vi;
                next_vec_v1.lane = ln;
                next_vec_v1.val = static_cast<u16>(sh.qf[vi.dec.qa][ln] * sh.qf[vi.dec.qb][ln] + sh.qf[vi.dec.qd][ln]);
            } else if (op == Op::QREDUCE) {
                sh.vec_issue.red_lanes[ln] = sh.qf[vi.dec.qa][ln];
                if (ln == 3) {
                    const auto* ls = sh.vec_issue.red_lanes;
                    u16 lo = static_cast<u16>(ls[1] + ls[0]);
                    u16 hi = static_cast<u16>(ls[3] ^ ls[2]);
                    PipeInsn fin = vi;
                    fin.res = (static_cast<u32>(hi) << 16) | lo;
                    next_red_slot = fin;
                }
            }
            if (ln == 3) vec_issue_done = true;
        } else {
            vec_issue_stalled = true;
        }
    }

    // 5. Texture stage (T) enqueue for SAMPLE/QSAMPLE into 2-entry tex_issue_fifo
    bool t_sample_stalled = false;
    bool t_is_sample = sh.t_insn.has_value() &&
                       (sh.t_insn->dec.op == Op::SAMPLE || sh.t_insn->dec.op == Op::QSAMPLE);
    if (t_is_sample) {
        if (sh.tex_issue_fifo.size() < 2) {
            const auto& ti = *sh.t_insn;
            SampleReq sr{};
            sr.stream = s;
            sr.tag = ti.sample_tag;
            sr.is_quad = (ti.dec.op == Op::QSAMPLE);
            sr.dest = sr.is_quad ? ti.dec.qd : ti.dec.rd;
            sr.uv = ti.res;
            sr.surf = ti.dec.surf;
            sr.bias = ti.dec.bias;
            sr.mode = ti.dec.mode;
            sr.grad = sh.grad;
            sr.pass_idx = 0;
            u8 m = static_cast<u8>(std::min<int>(7, static_cast<int>(sr.grad.lod) + static_cast<int>(sr.bias)));
            if (sr.mode == 2) sr.total_passes = (sr.grad.lf == 0 || m == 7) ? 1 : 2;
            else if (sr.mode == 3) sr.total_passes = sr.grad.taps;
            else sr.total_passes = 1;
            sh.tex_issue_fifo.push_back(sr);
        } else {
            t_sample_stalled = true;
        }
    }

    // 6. Scalar WB arbitration: SAMPLE > QREDUCE > MUL > LODCALC > ALU
    std::optional<PipeInsn> next_w;
    std::optional<PipeInsn> next_grad_hold = sh.grad_hold;
    std::optional<PipeInsn> next_pending_sample = sh.pending_scalar_sample;
    bool mul_stalled = false;
    bool t_stalled = t_sample_stalled;
    bool wb_taken = false;

    if (sh.pending_scalar_sample.has_value()) {
        next_w = *sh.pending_scalar_sample;
        wb_taken = true;
        next_pending_sample.reset();
    }

    if (sh.red_slot.has_value()) {
        if (sh.red_slot->dec.writes_r) {
            if (!wb_taken) {
                next_w = *sh.red_slot;
                wb_taken = true;
                if (next_red_slot.has_value() && next_red_slot->rob_id == sh.red_slot->rob_id) {
                    next_red_slot.reset();
                }
            }
        } else {
            if (auto* r = find_rob(sh.red_slot->rob_id)) r->done_now = true;
            if (next_red_slot.has_value() && next_red_slot->rob_id == sh.red_slot->rob_id) {
                next_red_slot.reset();
            }
        }
    }

    if (sh.m2_insn.has_value()) {
        if (sh.m2_insn->dec.writes_r) {
            if (!wb_taken) {
                next_w = *sh.m2_insn;
                wb_taken = true;
            } else {
                mul_stalled = true;
            }
        } else {
            if (auto* r = find_rob(sh.m2_insn->rob_id)) r->done_now = true;
        }
    }

    std::optional<PipeInsn> lod_cand = sh.grad_hold.has_value() ? sh.grad_hold :
                                       (e_is_lod ? sh.e_insn : std::nullopt);
    if (lod_cand.has_value()) {
        if (lod_cand->dec.writes_r) {
            if (!wb_taken) {
                next_w = *lod_cand;
                wb_taken = true;
                next_grad_hold.reset();
            } else {
                next_grad_hold = lod_cand;
            }
        } else {
            if (auto* r = find_rob(lod_cand->rob_id)) r->done_now = true;
            next_grad_hold.reset();
        }
    }

    if (sh.t_insn.has_value() && !t_is_sample) {
        if (sh.t_insn->dec.writes_r) {
            if (!wb_taken) {
                next_w = *sh.t_insn;
                wb_taken = true;
            } else {
                t_stalled = true;
            }
        } else {
            if (auto* r = find_rob(sh.t_insn->rob_id)) {
                r->done_now = true;
                if (sh.t_insn->dec.op == Op::JMP || sh.t_insn->dec.op == Op::BEQ ||
                    sh.t_insn->dec.op == Op::BNE || sh.t_insn->dec.op == Op::BLT) {
                    r->tag = 0;
                    r->val = ((sh.t_insn->taken ? 1u : 0u) << 10) | (sh.t_insn->next_pc & 0x3ffu);
                } else if (sh.t_insn->dec.op == Op::QPACK) {
                    r->tag = static_cast<u8>(0xc0u | sh.t_insn->dec.qd);
                    r->val = sh.t_insn->qval;
                }
            }
        }
    }

    bool pipe_stalled = t_stalled || (mul_stalled && e_is_mul);

    // 7. Decode eligibility + Scoreboard Pressure calculation
    bool d_can_issue = false;
    bool sample_sb_stall = false;

    if (sh.d_insn.has_value() && !branch_taken && !pipe_stalled) {
        const auto& di = *sh.d_insn;
        Op op = di.op;
        bool raw_r = (di.uses_ra && di.ra != 0 && sh.sb[di.ra]) ||
                     (di.uses_rb && di.rb != 0 && sh.sb[di.rb]);
        bool waw_r = (di.writes_r && sh.sb[di.rd]);
        bool grad_busy = (op == Op::LODCALC || op == Op::SAMPLE || op == Op::QSAMPLE) && lod_in_flight;
        bool red_busy = (op == Op::QREDUCE) && red_in_flight;
        bool vec_busy = (op == Op::QADD || op == Op::QMUL || op == Op::QMAD || op == Op::QREDUCE) && sh.vec_issue.valid;
        bool waw_q = di.writes_q && sh.qbusy[di.qd];
        bool war_q = false;
        if (di.writes_q && sh.vec_issue.valid) {
            const auto& vi = sh.vec_issue.insn.dec;
            if ((vi.uses_qa && vi.qa == di.qd) || (vi.uses_qb && vi.qb == di.qd) || (vi.uses_qd && vi.qd == di.qd)) {
                war_q = true;
            }
        }
        auto qsrc_ready = [&](u8 qr) -> bool {
            if (static_cast<i32>(qr) == qpack_clear_reg) return false;
            return qlane_start[qr][0];
        };
        bool raw_q = (di.uses_qa && !qsrc_ready(di.qa)) ||
                     (di.uses_qb && !qsrc_ready(di.qb)) ||
                     (di.uses_qd && !qsrc_ready(di.qd));
        bool sample_res_busy = (op == Op::SAMPLE || op == Op::QSAMPLE) &&
                               (free_sample_slot < 0 || sh.issue_spacing > 0);
        bool fence_busy = (op == Op::FENCE) &&
                          (mul_in_flight || lod_in_flight || red_in_flight || vec_in_flight || sample_in_flight);

        // Scoreboard pressure bit: Decode stalled waiting on an outstanding sample result (or FENCE/slot waiting on samples)
        if ((di.uses_ra && di.ra != 0 && sh.sb[di.ra] && sh.sb_is_sample[di.ra]) ||
            (di.uses_rb && di.rb != 0 && sh.sb[di.rb] && sh.sb_is_sample[di.rb]) ||
            (di.writes_r && sh.sb[di.rd] && sh.sb_is_sample[di.rd]) ||
            (di.uses_qa && !qsrc_ready(di.qa) && sh.qbusy_is_sample[di.qa]) ||
            (di.uses_qb && !qsrc_ready(di.qb) && sh.qbusy_is_sample[di.qb]) ||
            (di.uses_qd && !qsrc_ready(di.qd) && sh.qbusy_is_sample[di.qd]) ||
            (di.writes_q && sh.qbusy[di.qd] && sh.qbusy_is_sample[di.qd]) ||
            (op == Op::FENCE && sample_in_flight) ||
            ((op == Op::SAMPLE || op == Op::QSAMPLE) && free_sample_slot < 0)) {
            sample_sb_stall = true;
        }

        if (!(raw_r || waw_r || grad_busy || red_busy || vec_busy ||
              waw_q || war_q || raw_q || sample_res_busy || fence_busy || rob_full_now)) {
            d_can_issue = true;
        }
    }

    // 8. Commit end-of-cycle shader state updates
    sh.pressure_reg = sample_sb_stall;
    if (sh.issue_spacing > 0) --sh.issue_spacing;

    if (w_clear_sb != 0) {
        sh.sb[w_clear_sb] = false;
        sh.sb_is_sample[w_clear_sb] = false;
    }
    if (qwb_clear_reg >= 0) {
        sh.qbusy[qwb_clear_reg] = false;
        sh.qbusy_is_sample[qwb_clear_reg] = false;
    }
    if (qpack_clear_reg >= 0) {
        sh.qbusy[qpack_clear_reg] = false;
        sh.qbusy_is_sample[qpack_clear_reg] = false;
    }
    if (qsample_clear_reg >= 0) {
        sh.qbusy[qsample_clear_reg] = false;
        sh.qbusy_is_sample[qsample_clear_reg] = false;
    }

    sh.w_insn = next_w;
    sh.grad_hold = next_grad_hold;
    sh.red_slot = next_red_slot;
    sh.pending_scalar_sample = next_pending_sample;
    if (!mul_stalled) {
        sh.m2_insn = e_is_mul ? sh.e_insn : std::nullopt;
    }
    if (!t_stalled) {
        sh.t_insn = (e_is_alu_like || e_is_qpack || e_is_sample) ? sh.e_insn : std::nullopt;
    }

    sh.vec_wb = next_vec_wb;
    sh.vec_v1 = next_vec_v1;
    if (sh.vec_issue.valid) {
        if (vec_issue_done) sh.vec_issue.valid = false;
        else if (!vec_issue_stalled) ++sh.vec_issue.lane;
    }

    if (branch_taken && !pipe_stalled) {
        sh.e_insn.reset();
        sh.pc = branch_target;
        sh.d_insn = decode_word(sh.imem[sh.pc], sh.pc);
        sh.pc = static_cast<u16>((sh.pc + 1u) & 0x3ffu);
    } else if (pipe_stalled) {
        if (!t_stalled && !(mul_stalled && e_is_mul)) {
            sh.e_insn.reset();
        } else if (t_stalled && !(e_is_alu_like || e_is_qpack || e_is_sample) && !(mul_stalled && e_is_mul)) {
            sh.e_insn.reset();
        }
    } else if (sh.d_insn.has_value() && d_can_issue) {
        DecodedInsn di = *sh.d_insn;
        u32 rid = sh.next_rob_id++;
        RobEntry re{};
        re.id = rid;
        re.op = di.op;
        sh.rob.push_back(re);

        PipeInsn pi{};
        pi.dec = di;
        pi.rob_id = rid;

        if (di.op == Op::MUL || di.op == Op::LODCALC || di.op == Op::QREDUCE) {
            if (di.writes_r) { sh.sb[di.rd] = true; sh.sb_is_sample[di.rd] = false; }
        } else if (di.op == Op::SAMPLE) {
            if (di.writes_r) { sh.sb[di.rd] = true; sh.sb_is_sample[di.rd] = true; }
            u8 tag = static_cast<u8>(free_sample_slot);
            pi.sample_tag = tag;
            sh.sample_slots[tag] = SampleSlot{true, false, di.rd, rid, 0, {0,0,0,0}};
            sh.issue_spacing = 1;
        } else if (di.op == Op::QSAMPLE) {
            sh.qbusy[di.qd] = true;
            sh.qbusy_is_sample[di.qd] = true;
            sh.qlane[di.qd] = {false, false, false, false};
            u8 tag = static_cast<u8>(free_sample_slot);
            pi.sample_tag = tag;
            sh.sample_slots[tag] = SampleSlot{true, true, di.qd, rid, 0, {0,0,0,0}};
            sh.issue_spacing = 1;
        } else if (di.op == Op::QPACK) {
            sh.qbusy[di.qd] = true;
            sh.qbusy_is_sample[di.qd] = false;
            sh.qlane[di.qd] = {false, false, false, false};
        } else if (di.op == Op::QADD || di.op == Op::QMUL || di.op == Op::QMAD) {
            sh.qbusy[di.qd] = true;
            sh.qbusy_is_sample[di.qd] = false;
            sh.qlane[di.qd] = {false, false, false, false};
        }

        if (di.op == Op::QADD || di.op == Op::QMUL || di.op == Op::QMAD || di.op == Op::QREDUCE) {
            sh.vec_issue.valid = true;
            sh.vec_issue.insn = pi;
            sh.vec_issue.lane = 0;
            sh.e_insn.reset();
        } else {
            sh.e_insn = pi;
        }

        if (di.op == Op::HALT) {
            sh.fetch_halted = true;
            sh.d_insn.reset();
        } else {
            sh.d_insn = decode_word(sh.imem[sh.pc], sh.pc);
            sh.pc = static_cast<u16>((sh.pc + 1u) & 0x3ffu);
        }
    } else if (!sh.d_insn.has_value() && !sh.fetch_halted) {
        sh.e_insn.reset();
        sh.d_insn = decode_word(sh.imem[sh.pc], sh.pc);
        sh.pc = static_cast<u16>((sh.pc + 1u) & 0x3ffu);
    } else {
        sh.e_insn.reset();
    }
}

void SimCore::step_frontend() {
    // 1. Blend pipeline output -> link_shader_rep_[s]
    bool blend_s2_stall = false;
    if (blend_s2_.valid) {
        u8 s = blend_s2_.rep.stream;
        if (link_shader_rep_[s].can_push()) {
            link_shader_rep_[s].push(blend_s2_.rep);
        } else {
            blend_s2_stall = true;
        }
    }

    BlendStage next_blend_s2 = blend_s2_stall ? blend_s2_ : blend_s1_;
    BlendStage next_blend_s1{};
    bool blend_s1_can_accept = !blend_s2_stall;

    // 2. Push awaiting_recirc slots into 6-entry recirc_fifo_ (BEFORE accum/deliver updates them this cycle!)
    for (int i = 0; i < 12; ++i) {
        auto& cs = comp_table_[i];
        if (cs.valid && cs.awaiting_recirc) {
            if (cs.recirc_timer > 0) {
                --cs.recirc_timer;
            } else if (recirc_fifo_.size() < 6) {
                SampleReq next_pass = cs.req;
                ++next_pass.pass_idx;
                next_pass.is_recirc = true;
                next_pass.comp_slot = static_cast<u8>(i);
                recirc_fifo_.push_back(next_pass);
                cs.awaiting_recirc = false;
            }
        }
    }

    // 3. Shared iterative accumulator & pixel blend pipeline (reads comp_table_ from START of cycle!)
    auto slot_can_emit_final_lane = [&](const CompSlot& cs) -> bool {
        if (!cs.valid || cs.num_blocks == 0) return false;
        if (cs.req.pass_idx + 1 < cs.req.total_passes) return false;
        u8 need = cs.lane_block_mask[cs.next_lane];
        return (cs.blocks_ready_mask & need) == need;
    };

    if (accum_active_slot_.has_value()) {
        u8 idx = *accum_active_slot_;
        auto& cs = comp_table_[idx];
        if (!cs.valid || !slot_can_emit_final_lane(cs)) {
            accum_active_slot_.reset();
        } else if (cs.accum_remaining > 0) {
            --cs.accum_remaining;
        } else if (blend_s1_can_accept) {
            SampleReply rep{};
            rep.stream = cs.req.stream;
            rep.tag = cs.req.tag;
            rep.is_quad = cs.req.is_quad;
            rep.dest = cs.req.dest;
            rep.lane = cs.next_lane;
            u8 max_lanes = cs.req.is_quad ? 4 : 1;
            rep.last_lane = (cs.next_lane + 1 >= max_lanes);
            rep.data = cs.req.is_quad ? cs.quad_result[cs.next_lane] : cs.scalar_result;
            next_blend_s1.valid = true;
            next_blend_s1.rep = rep;
            ++cs.next_lane;
            if (rep.last_lane) {
                cs.valid = false;
                accum_active_slot_.reset();
            } else if (cs.req.mode == 3 && cs.req.total_passes > 1) {
                cs.accum_remaining = static_cast<u8>(2u * (cs.req.total_passes - 1u));
            } else {
                accum_active_slot_.reset();
            }
        }
    }

    if (!accum_active_slot_.has_value() && !next_blend_s1.valid) {
        int chosen = -1;
        for (int attempt = 0; attempt < 2 && chosen < 0; ++attempt) {
            u8 st = static_cast<u8>((blend_stream_sel_ + attempt) & 1u);
            for (int i = 0; i < 6; ++i) {
                int slot_idx = st * 6 + i;
                const auto& cs = comp_table_[slot_idx];
                if (!cs.valid) continue;
                if (slot_can_emit_final_lane(cs) && (cs.accum_remaining > 0 || blend_s1_can_accept)) {
                    chosen = slot_idx;
                    bool oth = false;
                    for (int j = 0; j < 6; ++j) {
                        const auto& ocs = comp_table_[(st ^ 1) * 6 + j];
                        if (slot_can_emit_final_lane(ocs) && (ocs.accum_remaining > 0 || blend_s1_can_accept)) {
                            oth = true; break;
                        }
                    }
                    if (oth) blend_stream_sel_ ^= 1u;
                    break;
                }
            }
        }
        if (chosen >= 0) {
            auto& cs = comp_table_[chosen];
            if (cs.accum_remaining > 0) {
                --cs.accum_remaining;
                accum_active_slot_ = static_cast<u8>(chosen);
            } else {
                SampleReply rep{};
                rep.stream = cs.req.stream;
                rep.tag = cs.req.tag;
                rep.is_quad = cs.req.is_quad;
                rep.dest = cs.req.dest;
                rep.lane = cs.next_lane;
                u8 max_lanes = cs.req.is_quad ? 4 : 1;
                rep.last_lane = (cs.next_lane + 1 >= max_lanes);
                rep.data = cs.req.is_quad ? cs.quad_result[cs.next_lane] : cs.scalar_result;
                next_blend_s1.valid = true;
                next_blend_s1.rep = rep;
                ++cs.next_lane;
                if (rep.last_lane) {
                    cs.valid = false;
                } else if (cs.req.mode == 3 && cs.req.total_passes > 1) {
                    cs.accum_remaining = static_cast<u8>(2u * (cs.req.total_passes - 1u));
                    accum_active_slot_ = static_cast<u8>(chosen);
                }
            }
        }
    }

    // 4. Receive completed block returns into Completion Table (registered: visible to Blend/Accum NEXT cycle!)
    auto deliver_block = [&](const BlockRet& br) {
        auto& cs = comp_table_[br.comp_slot];
        if (!cs.valid) return;
        cs.blocks_ready_mask |= static_cast<u8>(1u << br.block_idx);
        u8 all_mask = static_cast<u8>((1u << cs.num_blocks) - 1u);
        bool is_final_pass = (cs.req.pass_idx + 1 >= cs.req.total_passes);
        if (!is_final_pass && cs.blocks_ready_mask == all_mask) {
            cs.recirc_timer = 1;
            cs.awaiting_recirc = true;
        }
    };

    if (link_blk_ret_.valid()) {
        deliver_block(link_blk_ret_.front());
        link_blk_ret_.pop();
    }
    if (zero_pipe_[2].valid) {
        deliver_block(zero_pipe_[2].ret);
    }

    // Advance zero-bypass pipe (3 stages -> 2 cycles faster than L1 HIT!)
    zero_pipe_[2] = zero_pipe_[1];
    zero_pipe_[1] = zero_pipe_[0];
    zero_pipe_[0] = ZeroBypassStage{};

    blend_s2_ = next_blend_s2;
    blend_s1_ = next_blend_s1;

    // 5. Dedup stage -> 2-entry Drain Queue
    bool dedup_freed = false;
    if (dedup_stage_.has_value()) {
        if (drain_queue_.size() < 2) {
            drain_queue_.push_back(*dedup_stage_);
            dedup_freed = true;
        }
    }
    if (dedup_freed) dedup_stage_.reset();

    // 6. 2D Splitter -> Dedup stage
    bool splitter_done = false;
    if (splitter_.has_value()) {
        if (splitter_->split_delay > 0) {
            --splitter_->split_delay;
        } else if (!dedup_stage_.has_value()) {
            const auto& bi = splitter_->blocks[splitter_->emit_idx];
            XlatItem xi{};
            xi.breq.stream = splitter_->req.stream;
            xi.breq.comp_slot = splitter_->req.comp_slot;
            xi.breq.block_idx = splitter_->emit_idx;
            xi.breq.surf = bi.surf;
            xi.breq.mip = bi.mip;
            xi.breq.bx = bi.bx;
            xi.breq.by = bi.by;
            xi.breq.is_zero = bi.is_zero;
            xi.vtile = bi.vtile;
            xi.dir_key = static_cast<u8>((static_cast<u32>(bi.surf) << 5) |
                                         (static_cast<u32>(bi.mip) << 2) |
                                         ((bi.ty >> 2) & 3u));
            xi.is_virt = surf_cfg_[bi.surf].virt;
            if (!xi.is_virt) {
                xi.breq.phys_addr = (static_cast<u32>(bi.vtile) << 4) |
                                    ((static_cast<u32>(bi.by) & 3u) << 2) |
                                    (bi.bx & 3u);
            }
            dedup_stage_ = xi;
            ++splitter_->emit_idx;
            if (splitter_->emit_idx >= splitter_->num_blocks) {
                splitter_done = true;
            }
        }
    }

    // 7. Pipelined Pass Expander Stage 2 -> 2D Splitter
    bool exp2_moved = false;
    if (!splitter_.has_value() || splitter_done) {
        if (pass_exp2_.has_value()) {
            auto& cs = comp_table_[pass_exp2_->req.comp_slot];
            cs.req = pass_exp2_->req;
            cs.num_blocks = pass_exp2_->num_blocks;
            cs.blocks_ready_mask = 0;
            for (int k = 0; k < 4; ++k) cs.lane_block_mask[k] = pass_exp2_->lane_block_mask[k];
            if (cs.req.pass_idx + 1 >= cs.req.total_passes && cs.req.mode == 3 && cs.req.total_passes > 1) {
                cs.accum_remaining = static_cast<u8>(2u * (cs.req.total_passes - 1u));
            } else {
                cs.accum_remaining = 0;
            }
            splitter_ = *pass_exp2_;
            exp2_moved = true;
        } else if (splitter_done) {
            splitter_.reset();
        }
    }

    // 8. Pipelined Pass Expander Stage 1 -> Stage 2
    bool exp1_moved = false;
    if (!pass_exp2_.has_value() || exp2_moved) {
        if (pass_exp_.has_value()) {
            pass_exp2_ = *pass_exp_;
            exp1_moved = true;
        } else if (exp2_moved) {
            pass_exp2_.reset();
        }
    }

    // 9. Ingress Arbitration -> Pass Expander Stage 1
    if (!pass_exp_.has_value() || exp1_moved) {
        if (exp1_moved) pass_exp_.reset();
        bool have_recirc = !recirc_fifo_.empty();
        auto can_accept_req = [&](u8 st) -> bool {
            if (!link_shader_req_[st].valid()) return false;
            return (link_shader_req_[st].front().total_passes <= 1) || (fe_credits_ > 0);
        };
        bool have_s0 = can_accept_req(0);
        bool have_s1 = can_accept_req(1);

        bool pick_recirc = false;
        if (have_recirc) {
            if (!(have_s0 || have_s1) || fe_burst_cnt_ < 3) {
                pick_recirc = true;
            }
        }

        if (pick_recirc) {
            SampleReq sr = recirc_fifo_.front();
            recirc_fifo_.pop_front();
            if (sr.pass_idx + 1 >= sr.total_passes && fe_credits_ < 6) {
                ++fe_credits_;
            }
            ExpanderPass ep{};
            expand_pass_blocks(sr, ep);
            pass_exp_ = ep;
            if (fe_burst_cnt_ < 7) ++fe_burst_cnt_;
        } else if (have_s0 || have_s1) {
            u8 pick_s = 0;
            if (have_s0 && have_s1) {
                bool p0 = shaders_[0].pressure_reg;
                bool p1 = shaders_[1].pressure_reg;
                if (p0 != p1) {
                    pick_s = p1 ? 1 : 0;
                } else {
                    pick_s = fe_ingress_sel_;
                    fe_ingress_sel_ ^= 1u;
                }
            } else {
                pick_s = have_s0 ? 0 : 1;
            }
            fe_burst_cnt_ = 0;

            SampleReq sr = link_shader_req_[pick_s].front();
            link_shader_req_[pick_s].pop();
            u8 slot_idx = static_cast<u8>(pick_s * 6 + sr.tag);
            sr.comp_slot = slot_idx;
            if (sr.total_passes > 1) --fe_credits_;

            auto& cs = comp_table_[slot_idx];
            cs = CompSlot{};
            cs.valid = true;
            cs.req = sr;
            eval_sample_functional(sr, cs.scalar_result, cs.quad_result);

            ExpanderPass ep{};
            expand_pass_blocks(sr, ep);
            pass_exp_ = ep;
        }
    }
}

void SimCore::step_translation() {
    auto record_fht = [&](const BlockReq& br) {
        if (br.is_zero) return;
        u8 idx = static_cast<u8>(((br.stream & 1u) << 3) | ((br.surf & 3u) << 1) | (br.mip & 1u));
        auto& e = fht_[idx];
        i32 bx = static_cast<i32>(br.bx);
        i32 by = static_cast<i32>(br.by);
        if (!e.valid) {
            e.valid = true;
            e.last_bx = bx;
            e.last_by = by;
            e.stride_x = 0;
            e.stride_y = 0;
            e.conf = 0;
            return;
        }
        i32 dx = bx - e.last_bx;
        i32 dy = by - e.last_by;
        if (dx == 0 && dy == 0) return;

        e.last_bx = bx;
        e.last_by = by;
        if (dx == e.stride_x && dy == e.stride_y) {
            if (e.conf < 3) ++e.conf;
            if (e.conf >= 2) {
                // Emit spatial prefetch (bx+dx, by+dy) and parent-mip prefetch ((bx+dx)>>1, (by+dy)>>1)
                i32 bdim = (256 >> br.mip) >> 2;
                if (bdim < 1) bdim = 1;
                i32 px = bx + dx;
                i32 py = by + dy;
                if (surf_cfg_[br.surf].clamp) {
                    px = std::min(bdim - 1, std::max(0, px));
                    py = std::min(bdim - 1, std::max(0, py));
                } else {
                    px &= (bdim - 1);
                    py &= (bdim - 1);
                }
                if (pf_probe_q_.size() < 4) {
                    pf_probe_q_.push_back(PrefetchProbeItem{
                        br.surf, br.mip, static_cast<u8>(px), static_cast<u8>(py), false
                    });
                }
                if (br.mip < 7) {
                    parent_stage_ = PrefetchProbeItem{
                        br.surf, static_cast<u8>(br.mip + 1),
                        static_cast<u8>(px >> 1), static_cast<u8>(py >> 1), true
                    };
                }
            }
        } else {
            if (e.conf == 0) {
                e.stride_x = dx;
                e.stride_y = dy;
                e.conf = 1;
            } else {
                --e.conf;
            }
        }
    };

    // 1. Step 4 walker slots FIRST (using state from START of cycle!)
    bool walk_req_sent = false;
    bool demand_pushed[2] = {false, false};

    for (u8 i = 0; i < 4; ++i) {
        auto& ws = walker_[i];
        if (!ws.valid) continue;
        if (ws.delay > 0) {
            --ws.delay;
            continue;
        }
        if (ws.state == 2 && !walk_req_sent && link_walk_req_.can_push()) {
            WalkReq wq{};
            wq.walker_slot = i;
            wq.is_dir = true;
            wq.walk_addr = 0x18000u | ws.item.dir_key;
            wq.key_or_vtile = ws.item.dir_key;
            link_walk_req_.push(wq);
            walk_req_sent = true;
            ws.state = 3; // wait_dir_ret
        } else if (ws.state == 4 && !walk_req_sent && link_walk_req_.can_push()) {
            WalkReq wq{};
            wq.walker_slot = i;
            wq.is_dir = false;
            wq.walk_addr = 0x10000u | ws.item.vtile;
            wq.key_or_vtile = ws.item.vtile;
            link_walk_req_.push(wq);
            walk_req_sent = true;
            ws.state = 5; // wait_page_ret
        } else if (ws.state == 6) {
            u8 st = ws.item.breq.stream;
            if (!demand_pushed[st] && link_demand_blk_[st].can_push()) {
                link_demand_blk_[st].push(ws.item.breq);
                demand_pushed[st] = true;
                record_fht(ws.item.breq);
                ws.valid = false;
            }
        }
    }

    // 2. Handle returning walk responses on link_walk_ret_ (registered: visible to walker NEXT cycle!)
    if (link_walk_ret_.valid()) {
        WalkRet wr = link_walk_ret_.front();
        link_walk_ret_.pop();
        auto& ws = walker_[wr.walker_slot];
        if (ws.valid) {
            if (wr.is_dir) {
                int hit = -1;
                int inv = -1;
                for (int i = 0; i < 8; ++i) {
                    if (dir_cache_[i].valid && dir_cache_[i].key == ws.item.dir_key) { hit = i; break; }
                    if (!dir_cache_[i].valid && inv < 0) inv = i;
                }
                u8 way = (hit >= 0) ? static_cast<u8>(hit) :
                         (inv >= 0) ? static_cast<u8>(inv) : plru_victim(dir_plru_, 8);
                dir_cache_[way] = DirEntry{true, ws.item.dir_key, wr.value};
                dir_plru_ = static_cast<u8>(plru_touch(dir_plru_, 8, way));
                ws.state = 4; // wait_page_req
                ws.delay = 2; // total Dir->Page bank-to-bank = 13 cycles!
            } else {
                int hit = -1;
                int inv = -1;
                for (int i = 0; i < 16; ++i) {
                    if (tlb_[i].valid && tlb_[i].vtile == ws.item.vtile) { hit = i; break; }
                    if (!tlb_[i].valid && inv < 0) inv = i;
                }
                u8 way = (hit >= 0) ? static_cast<u8>(hit) :
                         (inv >= 0) ? static_cast<u8>(inv) : plru_victim(tlb_plru_, 16);
                tlb_[way] = TlbEntry{true, ws.item.vtile, wr.value};
                tlb_plru_ = static_cast<u16>(plru_touch(tlb_plru_, 16, way));

                ws.item.breq.phys_addr = (static_cast<u32>(wr.value) << 4) |
                                         ((static_cast<u32>(ws.item.breq.by) & 3u) << 2) |
                                         (ws.item.breq.bx & 3u);
                ws.state = 6;
                ws.delay = 0; // shifted -2 (paired with +2 before walk_req) -> 1-level walk still +14!
            }
        }
    }

    // 3. Process 1-cycle virtual TLB lookup stage (xlat_stage_)
    bool xlat_freed = false;
    if (xlat_stage_.has_value()) {
        const auto& xi = *xlat_stage_;
        int thit = -1;
        for (int i = 0; i < 16; ++i) {
            if (tlb_[i].valid && tlb_[i].vtile == xi.vtile) { thit = i; break; }
        }
        if (thit >= 0) {
            u8 st = xi.breq.stream;
            if (!demand_pushed[st] && link_demand_blk_[st].can_push()) {
                tlb_plru_ = static_cast<u16>(plru_touch(tlb_plru_, 16, static_cast<u8>(thit)));
                BlockReq br = xi.breq;
                br.phys_addr = (static_cast<u32>(tlb_[thit].phys) << 4) |
                               ((static_cast<u32>(br.by) & 3u) << 2) | (br.bx & 3u);
                link_demand_blk_[st].push(br);
                demand_pushed[st] = true;
                record_fht(br);
                xlat_freed = true;
            }
        } else {
            // Allocate one of 4 walker slots!
            int free_ws = -1;
            for (int i = 0; i < 4; ++i) {
                if (!walker_[i].valid) { free_ws = i; break; }
            }
            if (free_ws >= 0) {
                auto& ws = walker_[free_ws];
                ws.valid = true;
                ws.item = xi;
                // Check dir cache right here!
                int dhit = -1;
                for (int j = 0; j < 8; ++j) {
                    if (dir_cache_[j].valid && dir_cache_[j].key == xi.dir_key) { dhit = j; break; }
                }
                if (dhit >= 0) {
                    dir_plru_ = static_cast<u8>(plru_touch(dir_plru_, 8, static_cast<u8>(dhit)));
                    ws.state = 4; // dir hit -> +2 before page req!
                    ws.delay = 2;
                } else {
                    ws.state = 2; // dir miss -> +4 before dir req!
                    ws.delay = 4;
                }
                xlat_freed = true;
            }
        }
    }
    if (xlat_freed) xlat_stage_.reset();

    // 4. Pop head of drain_queue_ (Zero-bypass, Direct -> link_demand_blk_, or Virtual -> xlat_stage_)
    if (!drain_queue_.empty()) {
        const auto& xi = drain_queue_.front();
        if (xi.breq.is_zero) {
            if (!zero_pipe_[0].valid) {
                zero_pipe_[0].valid = true;
                zero_pipe_[0].ret = BlockRet{xi.breq.stream, xi.breq.comp_slot, xi.breq.block_idx, true, 0};
                drain_queue_.pop_front();
            }
        } else if (!xi.is_virt) {
            u8 st = xi.breq.stream;
            if (!demand_pushed[st] && link_demand_blk_[st].can_push()) {
                link_demand_blk_[st].push(xi.breq);
                demand_pushed[st] = true;
                record_fht(xi.breq);
                drain_queue_.pop_front();
            }
        } else {
            if (!xlat_stage_.has_value()) {
                xlat_stage_ = xi;
                drain_queue_.pop_front();
            }
        }
    }
}

void SimCore::step_prefetcher() {
    if (pf_probe_spacing_ > 0) --pf_probe_spacing_;

    // Move parent_stage_ into pf_probe_q_ if room
    if (parent_stage_.has_value() && pf_probe_q_.size() < 4) {
        pf_probe_q_.push_back(*parent_stage_);
        parent_stage_.reset();
    }

    if (!pf_probe_q_.empty() && pf_probe_spacing_ == 0 && link_prefetch_.can_push()) {
        PrefetchProbeItem item = pf_probe_q_.front();
        pf_probe_q_.pop_front();
        u8 tx = static_cast<u8>(item.bx >> 2);
        u8 ty = static_cast<u8>(item.by >> 2);
        if (is_zero_tile(item.surf, tx, ty)) return; // drop zero-masked prefetch

        u16 vtile = static_cast<u16>((static_cast<u32>(item.surf) << 11) |
                                     (static_cast<u32>(item.mip) << 8) |
                                     (static_cast<u32>(ty) << 4) | tx);
        u16 phys = vtile;
        if (surf_cfg_[item.surf].virt) {
            // Read TLB prefetch port; drop on TLB miss (Probe 23 B1!)
            int thit = -1;
            for (int i = 0; i < 16; ++i) {
                if (tlb_[i].valid && tlb_[i].vtile == vtile) { thit = i; break; }
            }
            if (thit < 0) return;
            phys = tlb_[thit].phys;
        }
        PrefetchReq pr{};
        pr.surf = item.surf;
        pr.mip = item.mip;
        pr.phys_addr = (static_cast<u32>(phys) << 4) |
                       ((static_cast<u32>(item.by) & 3u) << 2) | (item.bx & 3u);
        link_prefetch_.push(pr);
        pf_probe_spacing_ = 6;
    }
}

void SimCore::step_cache() {
    // Snapshot registered FIFO sizes and MSHR full status at START of cycle
    bool had_fill_ret = !fill_ret_fifo_.empty();
    bool had_dem[2] = {!l1_demand_fifo_[0].empty(), !l1_demand_fifo_[1].empty()};
    std::array<bool, 8> mshr_full_start{};
    std::array<u32, 8> mshr_addr_start{};
    for (int i = 0; i < 8; ++i) {
        mshr_full_start[i] = mshrs_[i].valid && (mshrs_[i].num_reqs >= 4);
        mshr_addr_start[i] = mshrs_[i].phys_addr;
    }

    // 1. Drain incoming demand block links into 4-entry demand FIFOs
    for (u8 s = 0; s < 2; ++s) {
        if (link_demand_blk_[s].valid() && l1_demand_fifo_[s].size() < 4) {
            l1_demand_fifo_[s].push_back(link_demand_blk_[s].front());
            link_demand_blk_[s].pop();
        }
    }

    // 2. Drain incoming fill return link into 4-entry fill_ret_fifo_
    if (link_fill_ret_.valid() && fill_ret_fifo_.size() < 4) {
        fill_ret_fifo_.push_back(link_fill_ret_.front());
        link_fill_ret_.pop();
    }

    // 3. Fill fanout sequencer (returns 1 merged requester per cycle onto link_blk_ret_!)
    bool blk_ret_used = false;
    if (fanout_active_) {
        auto& m = mshrs_[fanout_mshr_];
        if (fanout_idx_ < m.num_reqs) {
            if (link_blk_ret_.can_push()) {
                const auto& req = m.reqs[fanout_idx_];
                link_blk_ret_.push(BlockRet{req.stream, req.comp_slot, req.block_idx, false, req.phys_addr});
                blk_ret_used = true;
                ++fanout_idx_;
                if (fanout_idx_ >= m.num_reqs) {
                    m.valid = false;
                    fanout_active_ = false;
                }
            }
        } else {
            m.valid = false;
            fanout_active_ = false;
        }
    }

    // 4. Complete active 2-cycle L1 port operation (Cycle 2 of tag/data port)
    if (l1_port_busy_ > 0) {
        --l1_port_busy_;
        if (l1_port_busy_ == 0) {
            if (l1_op_kind_ == L1OpKind::DEMAND) {
                const auto& br = l1_cur_demand_;
                u8 set = l1_set_index(br.phys_addr);
                u16 tag = l1_tag(br.phys_addr);
                int hit_way = -1;
                for (int w = 0; w < 4; ++w) {
                    if (l1_tags_[set][w].valid && l1_tags_[set][w].tag == tag) { hit_way = w; break; }
                }
                if (hit_way >= 0) {
                    // L1 HIT! SRRIP hit promotion: rrpv = max(0, rrpv - 1)
                    if (l1_tags_[set][hit_way].rrpv > 0) --l1_tags_[set][hit_way].rrpv;
                    if (!blk_ret_used && link_blk_ret_.can_push()) {
                        link_blk_ret_.push(BlockRet{br.stream, br.comp_slot, br.block_idx, false, br.phys_addr});
                        blk_ret_used = true;
                    } else {
                        // Retry next cycle if block return link busy
                        l1_port_busy_ = 1;
                        return;
                    }
                } else {
                    // L1 MISS! Check MSHRs for merge or allocate new MSHR
                    int match = -1;
                    int free_m = -1;
                    for (int i = 0; i < 8; ++i) {
                        if (mshrs_[i].valid && mshrs_[i].phys_addr == br.phys_addr && !mshrs_[i].fill_arrived) {
                            match = i; break;
                        }
                        if (!mshrs_[i].valid && free_m < 0) free_m = i;
                    }
                    if (match >= 0) {
                        auto& m = mshrs_[match];
                        if (m.num_reqs < 4) {
                            m.reqs[m.num_reqs++] = br;
                            if (m.is_prefetch) {
                                // Demand-upgrade sideband!
                                m.is_prefetch = false;
                                if (link_upgrade_.can_push()) {
                                    link_upgrade_.push(UpgradeReq{static_cast<u8>(match), m.gen});
                                }
                            }
                        } else {
                            // MSHR requester list full (4): push back to front of demand FIFO!
                            l1_demand_fifo_[br.stream].push_front(br);
                        }
                    } else if (free_m >= 0 && link_mem_req_.can_push()) {
                        auto& m = mshrs_[free_m];
                        m.valid = true;
                        m.phys_addr = br.phys_addr;
                        m.mip = br.mip;
                        m.is_prefetch = false;
                        m.gen ^= 1u;
                        m.req_sent = true;
                        m.fill_arrived = false;
                        m.num_reqs = 1;
                        m.reqs[0] = br;
                        link_mem_req_.push(MemReq{static_cast<u8>(free_m), m.gen, br.phys_addr, false});
                    } else {
                        // MSHR or mem_req full: re-queue at front of demand FIFO
                        l1_demand_fifo_[br.stream].push_front(br);
                    }
                }
            } else if (l1_op_kind_ == L1OpKind::PREFETCH) {
                const auto& pr = l1_cur_pf_;
                u8 set = l1_set_index(pr.phys_addr);
                u16 tag = l1_tag(pr.phys_addr);
                bool hit = false;
                for (int w = 0; w < 4; ++w) {
                    if (l1_tags_[set][w].valid && l1_tags_[set][w].tag == tag) { hit = true; break; }
                }
                if (!hit) {
                    bool in_mshr = false;
                    int free_m = -1;
                    for (int i = 0; i < 8; ++i) {
                        if (mshrs_[i].valid && mshrs_[i].phys_addr == pr.phys_addr) { in_mshr = true; break; }
                        if (!mshrs_[i].valid && free_m < 0) free_m = i;
                    }
                    if (!in_mshr && free_m >= 0 && link_mem_req_.can_push()) {
                        auto& m = mshrs_[free_m];
                        m.valid = true;
                        m.phys_addr = pr.phys_addr;
                        m.mip = pr.mip;
                        m.is_prefetch = true;
                        m.gen ^= 1u;
                        m.req_sent = true;
                        m.fill_arrived = false;
                        m.num_reqs = 0;
                        link_mem_req_.push(MemReq{static_cast<u8>(free_m), m.gen, pr.phys_addr, true});
                    }
                }
            } else if (l1_op_kind_ == L1OpKind::FILL) {
                const auto& fr = l1_cur_fill_;
                auto& m = mshrs_[fr.mshr_id];
                u8 set = l1_set_index(fr.phys_addr);
                u16 tag = l1_tag(fr.phys_addr);
                // Install into L1 with 2-bit mip-sensitive SRRIP (m >= 2 -> rrpv = 1, m < 2 -> rrpv = 2)
                int slot = -1;
                for (int w = 0; w < 4; ++w) {
                    if (l1_tags_[set][w].valid && l1_tags_[set][w].tag == tag) { slot = w; break; }
                }
                if (slot < 0) {
                    for (int w = 0; w < 4; ++w) {
                        if (!l1_tags_[set][w].valid) { slot = w; break; }
                    }
                }
                if (slot < 0) {
                    // SRRIP victim search with aging!
                    while (slot < 0) {
                        for (int w = 0; w < 4; ++w) {
                            if (l1_tags_[set][w].rrpv == 3) { slot = w; break; }
                        }
                        if (slot < 0) {
                            for (int w = 0; w < 4; ++w) {
                                if (l1_tags_[set][w].rrpv < 3) ++l1_tags_[set][w].rrpv;
                            }
                        }
                    }
                }
                l1_tags_[set][slot].valid = true;
                l1_tags_[set][slot].tag = tag;
                l1_tags_[set][slot].rrpv = m.is_prefetch ? 3 : ((m.mip >= 2) ? 1 : 2);

                m.fill_arrived = true;
                if (m.num_reqs == 0) {
                    // Pure prefetch fill: release MSHR immediately!
                    m.valid = false;
                } else {
                    // Return requester 0 immediately on this cycle (Cycle 2 of fill!) and fanout rest at 1/cycle!
                    if (!blk_ret_used && link_blk_ret_.can_push()) {
                        const auto& req = m.reqs[0];
                        link_blk_ret_.push(BlockRet{req.stream, req.comp_slot, req.block_idx, false, req.phys_addr});
                        blk_ret_used = true;
                        if (m.num_reqs == 1) {
                            m.valid = false;
                        } else {
                            fanout_active_ = true;
                            fanout_mshr_ = fr.mshr_id;
                            fanout_idx_ = 1;
                        }
                    } else {
                        fanout_active_ = true;
                        fanout_mshr_ = fr.mshr_id;
                        fanout_idx_ = 0;
                    }
                }
            }
            l1_op_kind_ = L1OpKind::NONE;
        }
        return; // port busy, cannot start new op on this cycle
    }

    // 5. Arbitrate for L1 single tag/data port (Priority: FILL > DEMAND > PREFETCH)
    // Wait: don't start a new FILL while fanout_active_ is still draining previous fill!
    if (had_fill_ret && !fanout_active_) {
        l1_cur_fill_ = fill_ret_fifo_.front();
        fill_ret_fifo_.pop_front();
        l1_op_kind_ = L1OpKind::FILL;
        l1_port_busy_ = 1; // occupies this cycle (Cycle 1) and next cycle (Cycle 2 -> completes!)
        return;
    }

    // Check demand FIFOs (respecting 4-requester MSHR full check so we don't spin unnecessarily!)
    auto demand_ready = [&](u8 s) -> bool {
        if (!had_dem[s]) return false;
        const auto& br = l1_demand_fifo_[s].front();
        // Check if blocked by a full MSHR for the same address (at start of cycle!)
        for (int i = 0; i < 8; ++i) {
            if (mshr_full_start[i] && mshr_addr_start[i] == br.phys_addr) {
                return false;
            }
        }
        return true;
    };

    bool d0 = demand_ready(0);
    bool d1 = demand_ready(1);
    if (d0 || d1) {
        u8 pick = 0;
        if (d0 && d1) {
            auto is_mshr_merge = [&](u8 s) -> bool {
                u32 pa = l1_demand_fifo_[s].front().phys_addr;
                u8 set = l1_set_index(pa);
                u16 tag = l1_tag(pa);
                for (int w = 0; w < 4; ++w) {
                    if (l1_tags_[set][w].valid && l1_tags_[set][w].tag == tag) return false;
                }
                for (int i = 0; i < 8; ++i) {
                    if (mshrs_[i].valid && mshrs_[i].phys_addr == pa && !mshrs_[i].fill_arrived) {
                        return true;
                    }
                }
                return false;
            };
            bool p0 = shaders_[0].pressure_reg;
            bool p1 = shaders_[1].pressure_reg;
            bool m0 = l1_demand_fifo_[0].front().mip >= 2;
            bool m1 = l1_demand_fifo_[1].front().mip >= 2;
            bool g0 = is_mshr_merge(0);
            bool g1 = is_mshr_merge(1);
            if (p0 != p1) {
                pick = p1 ? 1 : 0;
            } else if (m0 != m1) {
                pick = m1 ? 1 : 0;
            } else if (g0 != g1) {
                pick = g1 ? 1 : 0;
                l1_stream_sel_ ^= 1u;
            } else {
                pick = l1_stream_sel_;
                l1_stream_sel_ ^= 1u;
            }
        } else {
            pick = d0 ? 0 : 1;
        }
        BlockReq br = l1_demand_fifo_[pick].front();
        l1_demand_fifo_[pick].pop_front();
        // Check if this demand is an MSHR merge (L1 miss + existing MSHR -> 1-cycle port occupancy!)
        u8 set = l1_set_index(br.phys_addr);
        u16 tag = l1_tag(br.phys_addr);
        bool l1_hit = false;
        for (int w = 0; w < 4; ++w) {
            if (l1_tags_[set][w].valid && l1_tags_[set][w].tag == tag) { l1_hit = true; break; }
        }
        int match = -1;
        if (!l1_hit) {
            for (int i = 0; i < 8; ++i) {
                if (mshrs_[i].valid && mshrs_[i].phys_addr == br.phys_addr && !mshrs_[i].fill_arrived) {
                    match = i; break;
                }
            }
        }
        if (match >= 0 && mshrs_[match].num_reqs < 4) {
            auto& m = mshrs_[match];
            m.reqs[m.num_reqs++] = br;
            if (m.is_prefetch) {
                m.is_prefetch = false;
                if (link_upgrade_.can_push()) {
                    link_upgrade_.push(UpgradeReq{static_cast<u8>(match), m.gen});
                }
            }
            // 1-cycle port occupancy: done on this cycle, port free next cycle!
            return;
        }
        l1_cur_demand_ = br;
        l1_op_kind_ = L1OpKind::DEMAND;
        l1_port_busy_ = 1; // 2-cycle L1 port occupancy!
        return;
    }

    if (link_prefetch_.valid()) {
        PrefetchReq pr = link_prefetch_.front();
        link_prefetch_.pop();
        // Cycle 1 tag/MSHR lookup: if already in L1 or MSHR (or cannot allocate), finish in 1 cycle!
        u8 set = l1_set_index(pr.phys_addr);
        u16 tag = l1_tag(pr.phys_addr);
        bool hit = false;
        for (int w = 0; w < 4; ++w) {
            if (l1_tags_[set][w].valid && l1_tags_[set][w].tag == tag) { hit = true; break; }
        }
        bool in_mshr = false;
        for (int i = 0; i < 8; ++i) {
            if (mshrs_[i].valid && mshrs_[i].phys_addr == pr.phys_addr) { in_mshr = true; break; }
        }
        if (hit || in_mshr) {
            return;
        }
        l1_cur_pf_ = pr;
        l1_op_kind_ = L1OpKind::PREFETCH;
        l1_port_busy_ = 1;
    }
}

void SimCore::step_memory() {
    // 1. Handle demand-upgrade sideband
    if (link_upgrade_.valid()) {
        UpgradeReq up = link_upgrade_.front();
        link_upgrade_.pop();
        auto& rec = mem_recs_[up.mshr_id];
        if (rec.active && rec.gen == up.gen) {
            rec.upgraded = true;
            // Upgrade any queued or active item in the banks!
            for (auto& b : banks_) {
                if (b.active && !b.cur.is_walk && b.cur.id == up.mshr_id && b.cur.gen == up.gen) {
                    b.cur.is_prefetch = false;
                }
                for (auto& it : b.fifo) {
                    if (!it.is_walk && it.id == up.mshr_id && it.gen == up.gen) {
                        it.is_prefetch = false;
                    }
                }
            }
        }
    }

    // 2. Accept incoming walk requests and memory fill requests into 4 SRAM bank FIFOs
    if (link_walk_req_.valid()) {
        const auto& wq = link_walk_req_.front();
        u8 b = sram_bank(wq.walk_addr);
        if (banks_[b].fifo.size() < 4) {
            BankItem bi{};
            bi.is_walk = true;
            bi.is_prefetch = false;
            bi.addr = wq.walk_addr;
            bi.id = wq.walker_slot;
            bi.walk_is_dir = wq.is_dir;
            bi.walk_key = wq.key_or_vtile;
            banks_[b].fifo.push_back(bi);
            link_walk_req_.pop();
        }
    }

    if (link_mem_req_.valid()) {
        const auto& mq = link_mem_req_.front();
        u8 b = sram_bank(mq.phys_addr);
        if (banks_[b].fifo.size() < 4) {
            BankItem bi{};
            bi.is_walk = false;
            bi.is_prefetch = mq.is_prefetch;
            bi.addr = mq.phys_addr;
            bi.id = mq.mshr_id;
            bi.gen = mq.gen;
            banks_[b].fifo.push_back(bi);
            mem_recs_[mq.mshr_id] = MemRecord{true, false, false, mq.gen};
            link_mem_req_.pop();
        }
    }

    // 3. Step 64-bit Split Return Bus (2 beats/fill, 1 beat/walk, 2-cycle bank/class turnaround, walk priority w/ burst counter)
    if (rbus_.busy) {
        if (rbus_.beats_rem > 0) {
            --rbus_.beats_rem;
        }
        if (rbus_.beats_rem == 0) {
            // Transfer complete! Push onto fill_ret or walk_ret link!
            bool pushed = false;
            if (rbus_.item.is_walk) {
                if (link_walk_ret_.can_push()) {
                    WalkRet wr{};
                    wr.walker_slot = rbus_.item.id;
                    wr.is_dir = rbus_.item.walk_is_dir;
                    wr.key_or_vtile = rbus_.item.walk_key;
                    wr.value = wr.is_dir ? static_cast<u16>((wr.key_or_vtile & 0x7fu) << 6)
                                         : ptmap_lookup(wr.key_or_vtile);
                    link_walk_ret_.push(wr);
                    pushed = true;
                }
            } else {
                if (link_fill_ret_.can_push()) {
                    FillRet fr{};
                    fr.mshr_id = rbus_.item.id;
                    fr.gen = rbus_.item.gen;
                    fr.phys_addr = rbus_.item.addr;
                    link_fill_ret_.push(fr);
                    mem_recs_[fr.mshr_id].completed = true;
                    mem_recs_[fr.mshr_id].active = false;
                    pushed = true;
                }
            }
            if (pushed) {
                auto& bk = banks_[rbus_.bank_id];
                bk.active = false;
                bk.ready_for_bus = false;
                bk.on_bus = false;
                bk.recovery_rem = 7; // 6 access + (2 fill / 1 walk) + 7 recovery = 15 fill / 14 walk!
                bk.last_was_walk = rbus_.item.is_walk;
                bk.extra_class_rec = 0;
                rbus_.busy = false;
                rbus_.has_last = true;
                rbus_.last_bank = rbus_.bank_id;
                rbus_.last_class = rbus_.item.is_walk ? 1 : 0; // 0=fill (demand or prefetch), 1=walk
                rbus_.idle_cycles = 0;
            }
        }
    } else {
        if (rbus_.idle_cycles < 100) ++rbus_.idle_cycles;
        // Arbitrate among banks with ready_for_bus == true, respecting 2-cycle bank/class turnaround!
        auto can_start = [&](int b) -> bool {
            if (!banks_[b].ready_for_bus) return false;
            if (!rbus_.has_last) return true;
            int cls = banks_[b].cur.is_walk ? 1 : 0;
            u8 need = (b != rbus_.last_bank || cls != rbus_.last_class) ? 2 : 0;
            return rbus_.idle_cycles >= need;
        };
        auto find_ready = [&](int want_class) -> int {
            for (int off = 0; off < 4; ++off) {
                int b = (rbus_.bank_ptr + off) & 3;
                if (!can_start(b)) continue;
                int cls = banks_[b].cur.is_walk ? 2 : (banks_[b].cur.is_prefetch ? 1 : 0);
                if (cls == want_class) return b;
            }
            return -1;
        };
        int b_walk = find_ready(2);
        int b_dem = find_ready(0);
        int b_pf = find_ready(1);

        int pick = -1;
        if (b_walk >= 0 && (rbus_.walk_burst < 3 || (b_dem < 0 && b_pf < 0))) {
            pick = b_walk;
            if (b_dem >= 0 || b_pf >= 0) rbus_.walk_burst = static_cast<u8>((rbus_.walk_burst + 1u) & 3u);
            else rbus_.walk_burst = 0;
        } else if (b_dem >= 0) {
            pick = b_dem;
            rbus_.walk_burst = 0;
        } else if (b_pf >= 0) {
            pick = b_pf;
            rbus_.walk_burst = 0;
        } else if (b_walk >= 0) {
            pick = b_walk;
            rbus_.walk_burst = 0;
        }

        if (pick >= 0) {
            rbus_.busy = true;
            rbus_.bank_id = static_cast<u8>(pick);
            rbus_.item = banks_[pick].cur;
            rbus_.beats_rem = banks_[pick].cur.is_walk ? 1 : 2;
            rbus_.bank_ptr = static_cast<u8>((rbus_.bank_ptr + 1) & 3);
            banks_[pick].on_bus = true;
            banks_[pick].ready_for_bus = false;
        }
    }

    // 4. Step 4 SRAM banks (access & recovery state)
    for (int b = 0; b < 4; ++b) {
        auto& bk = banks_[b];
        if (bk.active) {
            if (!bk.ready_for_bus && !bk.on_bus) {
                if (bk.access_rem > 0) --bk.access_rem;
                if (bk.access_rem == 0) bk.ready_for_bus = true;
            }
        } else {
            if (bk.recovery_rem > 0) {
                --bk.recovery_rem;
            } else if (bk.extra_class_rec > 0) {
                --bk.extra_class_rec;
            }
            if (bk.recovery_rem == 0 && !bk.fifo.empty()) {
                bool next_is_walk = bk.fifo.front().is_walk;
                if (next_is_walk || !bk.last_was_walk || bk.extra_class_rec == 0) {
                    bk.cur = bk.fifo.front();
                    bk.fifo.pop_front();
                    bk.active = true;
                    bk.access_rem = 6;
                    bk.ready_for_bus = false;
                    bk.on_bus = false;
                    bk.extra_class_rec = 0;
                }
            }
        }
    }
}
