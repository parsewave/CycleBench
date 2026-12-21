#include "sim_core.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace vp {

namespace {

inline i32 s16(u32 v) {
    u32 u = v & 0xffffu;
    return (u & 0x8000u) ? static_cast<i32>(u | 0xffff0000u) : static_cast<i32>(u);
}

inline u32 iabs32(i32 x) {
    return static_cast<u32>(x < 0 ? -x : x);
}

u32 eval_lodcalc(u32 va, u32 vb, u32& out_grad) {
    i32 dudx = s16(va);
    i32 dvdx = s16(va >> 16);
    i32 dudy = s16(vb);
    i32 dvdy = s16(vb >> 16);

    auto len = [](i32 a, i32 b) -> u32 {
        u32 aa = iabs32(a);
        u32 ab = iabs32(b);
        return std::max(aa, ab) + (std::min(aa, ab) >> 1);
    };

    u32 lx = len(dudx, dvdx);
    u32 ly = len(dudy, dvdy);
    u32 major = std::max(lx, ly);
    u32 minor = std::max(16u, std::min(lx, ly));

    u32 q = minor >> 4;
    u32 lod = 0;
    while (q > 1u && lod < 7u) {
        q >>= 1;
        ++lod;
    }
    if ((minor >> 4) >= (1u << 7)) lod = 7;

    u32 lf = (minor >> lod) & 0xfu;
    u32 taps = std::min(8u, std::max(1u, (major + minor - 1u) / minor));
    i32 gu = (lx >= ly) ? dudx : dudy;
    i32 gv = (lx >= ly) ? dvdx : dvdy;
    u32 du = (gu > 0) ? 1u : ((gu < 0) ? 3u : 0u);
    u32 dv = (gv > 0) ? 1u : ((gv < 0) ? 3u : 0u);

    out_grad = (taps << 11) | (du << 9) | (dv << 7) | (lod << 4) | lf;
    return out_grad << 17;
}

inline void bound_xy(const ConfigState& cfg, u8 s, u8 h, i32 cx, i32 cy, i32& ox, i32& oy) {
    i32 dim = 256 >> h;
    if (cfg.surf[s].clamp) {
        ox = std::min(dim - 1, std::max(0, cx));
        oy = std::min(dim - 1, std::max(0, cy));
    } else {
        ox = cx & (dim - 1);
        oy = cy & (dim - 1);
    }
}

u32 texel_at(const ConfigState& cfg, u8 s, u8 h, i32 cx, i32 cy) {
    i32 x = 0, y = 0;
    bound_xy(cfg, s, h, cx, cy, x, y);
    u32 bx = static_cast<u32>(x) >> 2;
    u32 by = static_cast<u32>(y) >> 2;
    u32 tx = static_cast<u32>(x) >> 4;
    u32 ty = static_cast<u32>(y) >> 4;
    if (cfg.is_zmask(s, static_cast<u8>(tx), static_cast<u8>(ty))) return 0;
    u32 vtile = make_vtile(s, h, static_cast<u8>(ty), static_cast<u8>(tx));
    u32 phys = cfg.surf[s].virt ? cfg.ptmap[vtile] : vtile;
    u32 a = make_phys_blk(static_cast<u16>(phys), static_cast<u8>(by), static_cast<u8>(bx));
    u32 p = 4u * (static_cast<u32>(y) & 3u) + (static_cast<u32>(x) & 3u);
    u32 w = p >> 2;
    u32 word = ((((a << 2) | w) * 0x04010201u) + 0x13572468u);
    return (word >> (8u * (p & 3u))) & 0xffu;
}

u32 bilin_at(const ConfigState& cfg, u8 s, u8 h, i32 ix, i32 iy, u32 fu, u32 fv) {
    u32 t00 = texel_at(cfg, s, h, ix, iy);
    u32 t10 = texel_at(cfg, s, h, ix + 1, iy);
    u32 t01 = texel_at(cfg, s, h, ix, iy + 1);
    u32 t11 = texel_at(cfg, s, h, ix + 1, iy + 1);
    return (16u - fu) * (16u - fv) * t00 +
           fu * (16u - fv) * t10 +
           (16u - fu) * fv * t01 +
           fu * fv * t11;
}

void compute_sample_functional(const ConfigState& cfg, SampleReq& req) {
    constexpr u32 RECIP[9] = {0, 256, 128, 85, 64, 51, 42, 36, 32};
    u32 u = req.uv & 0xfffu;
    u32 v = (req.uv >> 16) & 0xfffu;
    u32 taps = (req.grad >> 11) & 0xfu;
    u32 du_raw = (req.grad >> 9) & 0x3u;
    u32 dv_raw = (req.grad >> 7) & 0x3u;
    i32 du = (du_raw >= 2u) ? static_cast<i32>(du_raw) - 4 : static_cast<i32>(du_raw);
    i32 dv = (dv_raw >= 2u) ? static_cast<i32>(dv_raw) - 4 : static_cast<i32>(dv_raw);
    u8 lod = static_cast<u8>((req.grad >> 4) & 0x7u);
    u32 lf = req.grad & 0xfu;

    u8 m = static_cast<u8>(std::min<u32>(7u, static_cast<u32>(lod) + req.bias));
    u32 U = u >> m;
    u32 V = v >> m;
    u32 fu = U & 15u;
    u32 fv = V & 15u;

    int lanes = req.is_quad ? 4 : 1;
    u32 taps_used = 1;
    u32 sum0 = 0;

    for (int k = 0; k < lanes; ++k) {
        i32 ix = static_cast<i32>(U >> 4) + (k & 1);
        i32 iy = static_cast<i32>(V >> 4) + (k >> 1);
        u32 px = 0;
        if (req.mode == 0) {
            px = texel_at(cfg, req.surf, m, ix, iy) << 8;
            taps_used = 1;
        } else if (req.mode == 1) {
            px = bilin_at(cfg, req.surf, m, ix, iy, fu, fv);
            taps_used = 1;
        } else if (req.mode == 2) {
            u32 p0 = bilin_at(cfg, req.surf, m, ix, iy, fu, fv);
            if (lf == 0 || m == 7) {
                px = p0;
                taps_used = 1;
            } else {
                u32 U1 = u >> (m + 1);
                u32 V1 = v >> (m + 1);
                u32 fu1 = U1 & 15u;
                u32 fv1 = V1 & 15u;
                i32 ix1 = static_cast<i32>(U1 >> 4) + (k & 1);
                i32 iy1 = static_cast<i32>(V1 >> 4) + (k >> 1);
                u32 p1 = bilin_at(cfg, req.surf, static_cast<u8>(m + 1), ix1, iy1, fu1, fv1);
                px = ((16u - lf) * p0 + lf * p1) >> 4;
                taps_used = 2;
            }
        } else {
            u32 total = 0;
            for (u32 j = 0; j < taps; ++j) {
                total += bilin_at(cfg, req.surf, m,
                                  ix + du * static_cast<i32>(j),
                                  iy + dv * static_cast<i32>(j), fu, fv);
            }
            if (k == 0) sum0 = total;
            px = (total * RECIP[taps]) >> 8;
            taps_used = taps;
        }
        req.quad_res[k] = static_cast<u16>(px & 0xffffu);
    }

    if (!req.is_quad) {
        u32 low24 = (req.mode == 3) ? (sum0 & 0xffffffu) : (req.quad_res[0] & 0xffffu);
        req.scalar_res = (taps_used << 28) | (static_cast<u32>(m) << 25) | low24;
    }
    req.total_passes = static_cast<u8>(taps_used);
}

PassWork expand_pass_blocks(const ConfigState& cfg, const SampleReq& req) {
    PassWork pw;
    pw.req = req;
    u32 u = req.uv & 0xfffu;
    u32 v = (req.uv >> 16) & 0xfffu;
    u32 du_raw = (req.grad >> 9) & 0x3u;
    u32 dv_raw = (req.grad >> 7) & 0x3u;
    i32 du = (du_raw >= 2u) ? static_cast<i32>(du_raw) - 4 : static_cast<i32>(du_raw);
    i32 dv = (dv_raw >= 2u) ? static_cast<i32>(dv_raw) - 4 : static_cast<i32>(dv_raw);
    u8 lod = static_cast<u8>((req.grad >> 4) & 0x7u);
    u8 m = static_cast<u8>(std::min<u32>(7u, static_cast<u32>(lod) + req.bias));

    u8 pass_mip = m;
    i32 step_u = 0, step_v = 0;
    if (req.mode == 2 && req.pass_idx == 1) {
        pass_mip = static_cast<u8>(m + 1);
    } else if (req.mode == 3) {
        step_u = du * static_cast<i32>(req.pass_idx);
        step_v = dv * static_cast<i32>(req.pass_idx);
    }

    u32 U = u >> pass_mip;
    u32 V = v >> pass_mip;
    int lanes = req.is_quad ? 4 : 1;

    struct Coord { u8 bx, by, tx, ty; };
    std::vector<Coord> uniq;

    auto add_texel = [&](i32 cx, i32 cy) {
        i32 x = 0, y = 0;
        bound_xy(cfg, req.surf, pass_mip, cx, cy, x, y);
        u8 bx = static_cast<u8>(x >> 2);
        u8 by = static_cast<u8>(y >> 2);
        u8 tx = static_cast<u8>(x >> 4);
        u8 ty = static_cast<u8>(y >> 4);
        for (const auto& c : uniq) {
            if (c.bx == bx && c.by == by) return;
        }
        uniq.push_back(Coord{bx, by, tx, ty});
    };

    for (int k = 0; k < lanes; ++k) {
        i32 ix = static_cast<i32>(U >> 4) + (k & 1) + step_u;
        i32 iy = static_cast<i32>(V >> 4) + (k >> 1) + step_v;
        if (req.mode == 0) {
            add_texel(ix, iy);
        } else {
            add_texel(ix, iy);
            add_texel(ix + 1, iy);
            add_texel(ix, iy + 1);
            add_texel(ix + 1, iy + 1);
        }
    }

    pw.n_blocks = static_cast<u8>(std::min<size_t>(4, uniq.size()));
    bool diff_x = false, diff_y = false;
    bool diff_tx = false, diff_ty = false;
    for (u8 i = 0; i < pw.n_blocks; ++i) {
        if (uniq[i].bx != uniq[0].bx) diff_x = true;
        if (uniq[i].by != uniq[0].by) diff_y = true;
        if (uniq[i].tx != uniq[0].tx) diff_tx = true;
        if (uniq[i].ty != uniq[0].ty) diff_ty = true;

        BlockReq br;
        br.stream = req.stream;
        br.slot_id = req.comp_slot;
        br.blk_idx = i;
        br.surf = req.surf;
        br.mip = pass_mip;
        br.bx = uniq[i].bx;
        br.by = uniq[i].by;
        br.tx = uniq[i].tx;
        br.ty = uniq[i].ty;
        br.is_zero = cfg.is_zmask(req.surf, br.tx, br.ty);
        br.is_virt = cfg.surf[req.surf].virt;
        br.vtile = make_vtile(req.surf, pass_mip, br.ty, br.tx);
        if (!br.is_zero) ++pw.n_nz;
        pw.blocks[i] = br;
    }

    pw.cross_tile = diff_tx || diff_ty;
    u8 split_base = 0;
    if (pw.n_blocks == 4) split_base = 2;
    else if (pw.n_blocks >= 2) split_base = (diff_x && diff_y) ? 2 : 1;
    pw.split_extra = split_base + (pw.cross_tile ? 2 : 0);
    return pw;
}

template <size_t N>
int plru_victim(u32 state) {
    int node = 1;
    int idx = 0;
    int levels = 0;
    for (size_t v = N; v > 1; v >>= 1) ++levels;
    for (int l = 0; l < levels; ++l) {
        int bit = (state >> (node - 1)) & 1;
        idx = (idx << 1) | bit;
        node = (node << 1) | bit;
    }
    return idx;
}

template <size_t N>
u32 plru_touch(u32 state, int way) {
    int node = 1;
    int levels = 0;
    for (size_t v = N; v > 1; v >>= 1) ++levels;
    for (int l = levels - 1; l >= 0; --l) {
        int dir = (way >> l) & 1;
        if (dir == 0) state |= (1u << (node - 1));
        else          state &= ~(1u << (node - 1));
        node = (node << 1) | dir;
    }
    return state;
}

int tlb_lookup(const DeviceState& ds, u16 vtile) {
    for (int i = 0; i < 16; ++i) {
        if (ds.tlb[i].valid && ds.tlb[i].key == vtile) return i;
    }
    return -1;
}

void tlb_insert(DeviceState& ds, u16 vtile, u16 phys) {
    int idx = tlb_lookup(ds, vtile);
    if (idx < 0) {
        for (int i = 0; i < 16; ++i) {
            if (!ds.tlb[i].valid) { idx = i; break; }
        }
    }
    if (idx < 0) idx = plru_victim<16>(ds.tlb_plru);
    ds.tlb[idx].valid = true;
    ds.tlb[idx].key = vtile;
    ds.tlb[idx].val = phys;
    ds.tlb_plru = static_cast<u16>(plru_touch<16>(ds.tlb_plru, idx));
}

int dir_lookup(const DeviceState& ds, u8 key) {
    for (int i = 0; i < 8; ++i) {
        if (ds.dir_cache[i].valid && ds.dir_cache[i].key == key) return i;
    }
    return -1;
}

void dir_insert(DeviceState& ds, u8 key, u16 val) {
    int idx = dir_lookup(ds, key);
    if (idx < 0) {
        for (int i = 0; i < 8; ++i) {
            if (!ds.dir_cache[i].valid) { idx = i; break; }
        }
    }
    if (idx < 0) idx = plru_victim<8>(ds.dir_plru);
    ds.dir_cache[idx].valid = true;
    ds.dir_cache[idx].key = key;
    ds.dir_cache[idx].val = val;
    ds.dir_plru = static_cast<u8>(plru_touch<8>(ds.dir_plru, idx));
}

int l1_lookup(DeviceState& ds, u32 a, bool touch) {
    u32 set = l1_set(a);
    u32 tag = l1_tag(a);
    for (int w = 0; w < 4; ++w) {
        if (ds.l1[set][w].valid && ds.l1[set][w].tag == tag) {
            if (touch) ds.l1[set][w].rrpv = 0;
            return w;
        }
    }
    return -1;
}

void l1_insert(DeviceState& ds, u32 a, u8 mip, bool is_prefetch) {
    u32 set = l1_set(a);
    u32 tag = l1_tag(a);
    int way = l1_lookup(ds, a, false);
    if (way < 0) {
        for (int w = 0; w < 4; ++w) {
            if (!ds.l1[set][w].valid) { way = w; break; }
        }
    }
    if (way < 0) {
        while (true) {
            for (int w = 0; w < 4; ++w) {
                if (ds.l1[set][w].rrpv == 3) {
                    way = w;
                    break;
                }
            }
            if (way >= 0) break;
            for (int w = 0; w < 4; ++w) {
                if (ds.l1[set][w].rrpv < 3) ++ds.l1[set][w].rrpv;
            }
        }
    }
    ds.l1[set][way].valid = true;
    ds.l1[set][way].tag = tag;
    if (is_prefetch) ds.l1[set][way].rrpv = 3;
    else ds.l1[set][way].rrpv = (mip >= 4) ? 1 : 2;
}

int find_mshr(const DeviceState& ds, u32 a) {
    for (int i = 0; i < 8; ++i) {
        if (ds.mshrs[i].valid && ds.mshrs[i].phys_addr == a) return i;
    }
    return -1;
}

int alloc_mshr(DeviceState& ds) {
    for (int i = 0; i < 8; ++i) {
        if (!ds.mshrs[i].valid) return i;
    }
    return -1;
}

void observe_fht_and_emit(DeviceState& ds, const BlockReq& br) {
    if (br.is_prefetch || br.is_zero) return;
    u32 fidx = ((br.stream & 1u) << 3) | ((br.surf & 3u) << 1) | (br.mip & 1u);
    auto& e = ds.fht[fidx];
    if (!e.valid) {
        e.valid = true;
        e.bx = br.bx;
        e.by = br.by;
        e.sx = 0;
        e.sy = 0;
        e.conf = 0;
        return;
    }
    i32 dx = static_cast<i32>(br.bx) - static_cast<i32>(e.bx);
    i32 dy = static_cast<i32>(br.by) - static_cast<i32>(e.by);
    bool nonzero_stride = (dx != 0 || dy != 0);
    if (nonzero_stride && dx == e.sx && dy == e.sy) {
        if (e.conf < 3) ++e.conf;
    } else if (nonzero_stride) {
        e.sx = dx;
        e.sy = dy;
        e.conf = 1;
    } else {
        e.conf = 0;
    }
    e.bx = br.bx;
    e.by = br.by;

    if (e.conf >= 2 && (e.sx != 0 || e.sy != 0)) {
        i32 dim_blk = (256 >> br.mip) >> 2;
        if (dim_blk > 0) {
            i32 nbx = static_cast<i32>(br.bx) + e.sx;
            i32 nby = static_cast<i32>(br.by) + e.sy;
            if (ds.cfg.surf[br.surf].clamp) {
                nbx = std::min(dim_blk - 1, std::max(0, nbx));
                nby = std::min(dim_blk - 1, std::max(0, nby));
            } else {
                nbx &= (dim_blk - 1);
                nby &= (dim_blk - 1);
            }
            u8 tx = static_cast<u8>(nbx >> 2);
            u8 ty = static_cast<u8>(nby >> 2);
            if (!ds.cfg.is_zmask(br.surf, tx, ty) && ds.pf_probe_queue.size() < 4) {
                BlockReq pf;
                pf.stream = br.stream;
                pf.surf = br.surf;
                pf.mip = br.mip;
                pf.bx = static_cast<u8>(nbx);
                pf.by = static_cast<u8>(nby);
                pf.tx = tx;
                pf.ty = ty;
                pf.is_virt = ds.cfg.surf[br.surf].virt;
                pf.is_prefetch = true;
                pf.vtile = make_vtile(br.surf, br.mip, ty, tx);
                pf.ready_cyc = ds.cycle + 1;
                ds.pf_probe_queue.push_back(pf);
            }
        }
        if (br.mip < 7) {
            u8 pmip = static_cast<u8>(br.mip + 1);
            u8 pbx = br.bx >> 1;
            u8 pby = br.by >> 1;
            u8 ptx = pbx >> 2;
            u8 pty = pby >> 2;
            if (!ds.cfg.is_zmask(br.surf, ptx, pty)) {
                BlockReq ppf;
                ppf.stream = br.stream;
                ppf.surf = br.surf;
                ppf.mip = pmip;
                ppf.bx = pbx;
                ppf.by = pby;
                ppf.tx = ptx;
                ppf.ty = pty;
                ppf.is_virt = ds.cfg.surf[br.surf].virt;
                ppf.is_prefetch = true;
                ppf.vtile = make_vtile(br.surf, pmip, pty, ptx);
                ppf.ready_cyc = ds.cycle + 1;
                ds.parent_staging = ppf;
                ds.has_parent_staging = true;
            }
        }
    }
}

void mark_comp_block_done(DeviceState& ds, u8 comp_slot) {
    auto& cs = ds.comp_table[comp_slot];
    if (!cs.valid) return;
    if (cs.blocks_done < cs.n_blocks) ++cs.blocks_done;
    if (cs.blocks_done == cs.n_blocks) {
        if (cs.req.pass_idx + 1 < cs.req.total_passes) {
            if (cs.req.mode == 2) {
                cs.waiting_recirc = true;
                cs.ready_cyc = ds.cycle + 1;
            } else {
                cs.in_accum = true;
                cs.accum_lane = 0;
                cs.ready_cyc = ds.cycle + 1;
            }
        } else {
            cs.in_accum = true;
            cs.accum_lane = 0;
            cs.ready_cyc = ds.cycle + 1;
        }
    }
}

void step_shader(DeviceState& ds, int sid) {
    auto& sh = ds.sh[sid];
    if (sh.halted) return;
    u32 c = ds.cycle;

    // Snapshot start-of-cycle flip-flops
    const auto sb_snap = sh.sb;
    const auto q_busy_snap = sh.q_busy;
    const auto q_lane_snap = sh.q_lane_ready;
    const bool grad_busy_snap = sh.grad_busy;
    const bool lod0_snap = sh.lod_pipe[0].valid;
    const u32 vec_issue_snap = sh.vec.issue_busy;
    const u32 reduce_busy_snap = sh.reduce_busy;
    const u32 sample_spacing_snap = sh.sample_spacing;
    std::array<bool, 6> slot_snap{};
    for (int i = 0; i < 6; ++i) slot_snap[i] = sh.slots[i].active;
    const u32 rob_size_snap = static_cast<u32>(sh.rob.size());
    bool any_fence_blocker_snap = false;
    for (const auto& re : sh.rob) {
        if (re.is_fence_blocker) { any_fence_blocker_snap = true; break; }
    }

    auto complete_rob = [&](u32 seq, u8 tag, u32 val) {
        for (auto& re : sh.rob) {
            if (re.seq == seq) {
                re.done = true;
                re.tag = tag;
                re.val = val;
                re.is_fence_blocker = false;
                break;
            }
        }
    };

    // Writeback arbitration
    bool scalar_wb_used = false;
    bool w_stalled = false;

    if (sh.lod_pipe[1].valid && sh.lod_pipe[1].insn.rd != 0) scalar_wb_used = true;
    for (const auto& vo : sh.vec.ops) {
        if (vo.is_reduce && vo.latency_left <= 1 && vo.op.insn.rd != 0) {
            if (!scalar_wb_used) scalar_wb_used = true;
        }
    }
    bool reply_ready_now = sh.reply_wb.valid && sh.reply_wb.ready_cyc <= c;
    if (reply_ready_now && !sh.reply_wb.rep.is_quad && sh.reply_wb.rep.rd != 0) {
        if (!scalar_wb_used) scalar_wb_used = true;
    }

    if (sh.tw.valid && sh.tw.insn.rd != 0 && scalar_wb_used) w_stalled = true;
    if (sh.mul_pipe[1].valid && sh.mul_pipe[1].insn.rd != 0 && scalar_wb_used) w_stalled = true;

    bool push_reply_wb = (!sh.reply_wb.valid && ds.reply_skid[sid].ready(c));

    ShaderState::Latch cur_fd = sh.fd;
    ShaderState::Latch cur_dx = sh.dx;
    ShaderState::Latch cur_xt = sh.xt;
    ShaderState::Latch cur_tw = sh.tw;
    ShaderState::Latch cur_mul0 = sh.mul_pipe[0];
    ShaderState::Latch cur_mul1 = sh.mul_pipe[1];
    ShaderState::Latch cur_lod0 = sh.lod_pipe[0];
    ShaderState::Latch cur_lod1 = sh.lod_pipe[1];

    // -- Writeback execution --
    bool wb_taken = false;

    if (cur_lod1.valid) {
        if (cur_lod1.insn.rd != 0) {
            wb_taken = true;
            sh.r[cur_lod1.insn.rd] = cur_lod1.res;
            if (sh.sb[cur_lod1.insn.rd] > 0) --sh.sb[cur_lod1.insn.rd];
        }
        sh.grad = cur_lod1.next_pc;
        sh.grad_busy = false;
        complete_rob(cur_lod1.seq, cur_lod1.insn.rd ? static_cast<u8>(0x40u | cur_lod1.insn.rd) : 0,
                     cur_lod1.insn.rd ? cur_lod1.res : 0);
        sh.lod_pipe[1].valid = false;
    }

    for (auto it = sh.vec.ops.begin(); it != sh.vec.ops.end();) {
        if (it->latency_left > 0) --it->latency_left;
        if (!it->is_reduce && it->op.insn.op != OP_QPACK) {
            u32 thresh = (it->op.insn.op == OP_QADD) ? 1u : 2u;
            if (it->latency_left <= thresh) {
                sh.q_lane_ready[it->op.insn.rd & 7u][0] = true;
            }
        }
        if (it->latency_left == 0) {
            auto& vo = it->op;
            if (it->is_reduce) {
                if (vo.insn.rd == 0) {
                    complete_rob(vo.seq, 0, 0);
                    it = sh.vec.ops.erase(it);
                    continue;
                } else if (!wb_taken) {
                    wb_taken = true;
                    sh.r[vo.insn.rd] = vo.res;
                    if (sh.sb[vo.insn.rd] > 0) --sh.sb[vo.insn.rd];
                    complete_rob(vo.seq, static_cast<u8>(0x40u | vo.insn.rd), vo.res);
                    it = sh.vec.ops.erase(it);
                    continue;
                }
            } else {
                u8 qd = vo.insn.rd & 7u;
                for (int k = 0; k < 4; ++k) {
                    sh.q[qd][k] = static_cast<u16>((k < 2 ? (vo.va >> (16 * k)) : (vo.vb >> (16 * (k - 2)))) & 0xffffu);
                    sh.q_lane_ready[qd][k] = true;
                }
                sh.q_busy[qd] = 0;
                u32 vhash = (static_cast<u32>(sh.q[qd][0]) | (static_cast<u32>(sh.q[qd][1]) << 16)) ^
                            (static_cast<u32>(sh.q[qd][2]) | (static_cast<u32>(sh.q[qd][3]) << 16));
                complete_rob(vo.seq, static_cast<u8>(0xc0u | qd), vhash);
                it = sh.vec.ops.erase(it);
                continue;
            }
        }
        ++it;
    }

    if (reply_ready_now) {
        const auto& rep = sh.reply_wb.rep;
        if (rep.is_quad) {
            sh.q[rep.rd][rep.lane] = rep.val16;
            sh.q_lane_ready[rep.rd][rep.lane] = true;
            if (rep.is_last_lane) {
                sh.q_busy[rep.rd] = 0;
                sh.slots[rep.sample_slot].active = false;
                u32 low32 = static_cast<u32>(sh.q[rep.rd][0]) |
                            (static_cast<u32>(sh.q[rep.rd][1]) << 16);
                u32 hi32 = static_cast<u32>(sh.q[rep.rd][2]) |
                           (static_cast<u32>(sh.q[rep.rd][3]) << 16);
                complete_rob(rep.rob_seq, static_cast<u8>(0xc0u | rep.rd), low32 ^ hi32);
            }
            sh.reply_wb.valid = false;
        } else if (rep.rd == 0) {
            sh.slots[rep.sample_slot].active = false;
            complete_rob(rep.rob_seq, 0, 0);
            sh.reply_wb.valid = false;
        } else if (!wb_taken) {
            wb_taken = true;
            sh.r[rep.rd] = rep.val32;
            if (sh.sb[rep.rd] > 0) --sh.sb[rep.rd];
            sh.slots[rep.sample_slot].active = false;
            complete_rob(rep.rob_seq, static_cast<u8>(0x40u | rep.rd), rep.val32);
            sh.reply_wb.valid = false;
        }
    }
    if (push_reply_wb) {
        sh.reply_wb.valid = true;
        sh.reply_wb.rep = ds.reply_skid[sid].pop();
        sh.reply_wb.ready_cyc = c + 1;
    }

    if (cur_tw.valid) {
        if (cur_tw.insn.rd == 0) {
            complete_rob(cur_tw.seq, 0, 0);
            sh.tw.valid = false;
        } else if (!wb_taken) {
            wb_taken = true;
            sh.r[cur_tw.insn.rd] = cur_tw.res;
            complete_rob(cur_tw.seq, static_cast<u8>(0x40u | cur_tw.insn.rd), cur_tw.res);
            sh.tw.valid = false;
        }
    }
    if (cur_mul1.valid) {
        if (cur_mul1.insn.rd == 0) {
            complete_rob(cur_mul1.seq, 0, 0);
            sh.mul_pipe[1].valid = false;
        } else if (!wb_taken) {
            wb_taken = true;
            sh.r[cur_mul1.insn.rd] = cur_mul1.res;
            if (sh.sb[cur_mul1.insn.rd] > 0) --sh.sb[cur_mul1.insn.rd];
            complete_rob(cur_mul1.seq, static_cast<u8>(0x40u | cur_mul1.insn.rd), cur_mul1.res);
            sh.mul_pipe[1].valid = false;
        }
    }

    // Decrement start-of-cycle timers (if > 0) AFTER snapshot, BEFORE D sets new values!
    if (sh.vec.issue_busy > 0) --sh.vec.issue_busy;
    if (sh.reduce_busy > 0) --sh.reduce_busy;
    if (sh.sample_spacing > 0) --sh.sample_spacing;

    if (!sh.tex_issue_fifo.empty() && !ds.req_skid[sid].full()) {
        auto sr = sh.tex_issue_fifo.front();
        if (sr.ready_cyc <= c) {
            sh.tex_issue_fifo.pop_front();
            ds.req_skid[sid].push(sr, c);
        }
    }

    // Bypass helper for X / G1 stage: sees cur_xt (T) and cur_tw (W) at start of cycle
    auto resolve_x_bypass = [&](u8 reg) -> u32 {
        if (reg == 0) return 0;
        if (cur_xt.valid && is_alu_op(cur_xt.insn.op) && cur_xt.insn.rd == reg) return cur_xt.res;
        if (cur_tw.valid && is_alu_op(cur_tw.insn.op) && cur_tw.insn.rd == reg) return cur_tw.res;
        return sh.r[reg];
    };

    // -- T -> W, M1 -> M2, G1 -> G2 (evaluate LODCALC in G1 so T->G1 bypass sees preceding ALU!) --
    if (!w_stalled) {
        if (cur_xt.valid) {
            sh.tw = cur_xt;
            sh.xt.valid = false;
        }
        if (cur_mul0.valid) {
            sh.mul_pipe[1] = cur_mul0;
            sh.mul_pipe[0].valid = false;
        }
    }
    if (!sh.lod_pipe[1].valid && cur_lod0.valid) {
        u32 va = resolve_x_bypass(cur_lod0.insn.ra);
        u32 vb = resolve_x_bypass(cur_lod0.insn.rb);
        u32 new_grad = 0;
        u32 res = eval_lodcalc(va, vb, new_grad);
        sh.lod_pipe[1] = cur_lod0;
        sh.lod_pipe[1].res = res;
        sh.lod_pipe[1].next_pc = new_grad;
        sh.lod_pipe[0].valid = false;
    }

    // -- X (Execute) --
    bool redirect_taken = false;
    u32 redirect_pc = 0;

    if (!w_stalled && cur_dx.valid) {
        const auto& ins = cur_dx.insn;
        if (ins.op == OP_FENCE) {
            // FENCE takes 1 cycle D -> X and completes at D+1!
            complete_rob(cur_dx.seq, 0, 0);
            sh.dx.valid = false;
        } else if (is_alu_op(ins.op)) {
            u32 va = resolve_x_bypass(ins.ra);
            u32 vb = resolve_x_bypass(ins.rb);
            u32 res = 0;
            switch (ins.op) {
                case OP_ADD: res = va + vb; break;
                case OP_SUB: res = va - vb; break;
                case OP_AND: res = va & vb; break;
                case OP_OR:  res = va | vb; break;
                case OP_XOR: res = va ^ vb; break;
                case OP_ADDI: res = va + static_cast<u32>(ins.simm); break;
                case OP_SHLI: res = va << ins.uimm; break;
                case OP_SHRI: res = va >> ins.uimm; break;
                case OP_LUI:  res = ins.uimm << 16; break;
                default: break;
            }
            sh.xt = cur_dx;
            sh.xt.res = res;
            sh.dx.valid = false;
        } else if (ins.op == OP_MUL) {
            u32 va = resolve_x_bypass(ins.ra);
            u32 vb = resolve_x_bypass(ins.rb);
            sh.mul_pipe[0] = cur_dx;
            sh.mul_pipe[0].res = va * vb;
            sh.dx.valid = false;
        } else if (is_branch_op(ins.op)) {
            u32 va = resolve_x_bypass(ins.ra);
            u32 vb = resolve_x_bypass(ins.rb);
            bool taken = false;
            u32 nxt = (ins.pc + 1u) & 1023u;
            if (ins.op == OP_JMP) {
                taken = true;
                nxt = ins.uimm & 1023u;
            } else {
                if (ins.op == OP_BEQ) taken = (va == vb);
                else if (ins.op == OP_BNE) taken = (va != vb);
                else if (ins.op == OP_BLT) taken = (va < vb);
                if (taken) nxt = static_cast<u32>(static_cast<i32>(ins.pc) + ins.simm) & 1023u;
            }
            u32 val = ((taken ? 1u : 0u) << 10) | (nxt & 1023u);
            complete_rob(cur_dx.seq, 0, val);
            if (taken) {
                redirect_taken = true;
                redirect_pc = nxt;
                sh.fd.valid = false;
                sh.halt_fetched = false;
            }
            sh.dx.valid = false;
        } else if (is_sample_op(ins.op)) {
            if (sh.tex_issue_fifo.size() < 2) {
                u32 uv = resolve_x_bypass(ins.ra);
                SampleReq sr;
                sr.stream = static_cast<u8>(sid);
                sr.sample_slot = static_cast<u8>(cur_dx.va);
                sr.seq = cur_dx.seq;
                sr.rd = ins.rd;
                sr.is_quad = (ins.op == OP_QSAMPLE);
                sr.surf = ins.surf;
                sr.bias = ins.bias;
                sr.mode = ins.mode;
                sr.uv = uv;
                sr.grad = sh.grad;
                sr.ready_cyc = c + 1;
                compute_sample_functional(ds.cfg, sr);
                if (sr.is_quad) {
                    sh.slots[sr.sample_slot].quad_res = sr.quad_res;
                }
                sh.tex_issue_fifo.push_back(sr);
                sh.dx.valid = false;
            }
        }
    }

    auto get_q_val = [&](u8 q) -> std::array<u16, 4> {
        for (auto it = sh.vec.ops.rbegin(); it != sh.vec.ops.rend(); ++it) {
            if (!it->is_reduce && (it->op.insn.rd & 7u) == q) {
                std::array<u16, 4> tmp{};
                for (int k = 0; k < 4; ++k) {
                    tmp[k] = static_cast<u16>((k < 2 ? (it->op.va >> (16 * k)) : (it->op.vb >> (16 * (k - 2)))) & 0xffffu);
                }
                return tmp;
            }
        }
        // Check active QSAMPLE slots (if chaining from QSAMPLE!)
        for (int sl = 0; sl < 6; ++sl) {
            if (sh.slots[sl].active && sh.slots[sl].is_quad && (sh.slots[sl].rd & 7u) == q) {
                std::array<u16, 4> tmp = sh.q[q];
                for (int k = 0; k < 4; ++k) {
                    if (!sh.q_lane_ready[q][k]) tmp[k] = sh.slots[sl].quad_res[k];
                }
                return tmp;
            }
        }
        return sh.q[q];
    };

    // -- D (Decode) --
    bool decode_stalled = false;
    if (!redirect_taken && cur_fd.valid) {
        if (w_stalled || sh.dx.valid) {
            decode_stalled = true;
        } else {
            const auto& ins = cur_fd.insn;
            bool eligible = (rob_size_snap < 16u);
            auto sb_busy = [&](u8 r) { return r != 0 && sb_snap[r] > 0; };

            if (ins.op == OP_HALT) {
                RobEntry re;
                re.valid = true;
                re.seq = sh.next_seq++;
                re.insn = ins;
                re.done = true;
                sh.rob.push_back(re);
                sh.fd.valid = false;
            } else if (ins.op == OP_FENCE) {
                if (any_fence_blocker_snap) eligible = false;
                if (eligible) {
                    RobEntry re;
                    re.valid = true;
                    re.seq = sh.next_seq++;
                    re.insn = ins;
                    sh.rob.push_back(re);
                    sh.dx.valid = true;
                    sh.dx.insn = ins;
                    sh.dx.seq = re.seq;
                    sh.fd.valid = false;
                } else decode_stalled = true;
            } else if (is_alu_op(ins.op)) {
                if (sb_busy(ins.ra) || (ins.op <= OP_XOR && sb_busy(ins.rb)) || sb_busy(ins.rd)) {
                    eligible = false;
                }
                if (eligible) {
                    RobEntry re;
                    re.valid = true;
                    re.seq = sh.next_seq++;
                    re.insn = ins;
                    sh.rob.push_back(re);
                    sh.dx.valid = true;
                    sh.dx.insn = ins;
                    sh.dx.seq = re.seq;
                    sh.fd.valid = false;
                } else decode_stalled = true;
            } else if (ins.op == OP_MUL) {
                if (sb_busy(ins.ra) || sb_busy(ins.rb) || sb_busy(ins.rd)) eligible = false;
                if (eligible) {
                    RobEntry re;
                    re.valid = true;
                    re.seq = sh.next_seq++;
                    re.insn = ins;
                    re.is_fence_blocker = true;
                    sh.rob.push_back(re);
                    if (ins.rd != 0) ++sh.sb[ins.rd];
                    sh.dx.valid = true;
                    sh.dx.insn = ins;
                    sh.dx.seq = re.seq;
                    sh.fd.valid = false;
                } else decode_stalled = true;
            } else if (ins.op == OP_LODCALC) {
                if (grad_busy_snap || lod0_snap || sb_busy(ins.ra) || sb_busy(ins.rb) || sb_busy(ins.rd)) {
                    eligible = false;
                }
                if (eligible) {
                    RobEntry re;
                    re.valid = true;
                    re.seq = sh.next_seq++;
                    re.insn = ins;
                    re.is_fence_blocker = true;
                    sh.rob.push_back(re);
                    if (ins.rd != 0) ++sh.sb[ins.rd];
                    sh.grad_busy = true;
                    ShaderState::Latch l;
                    l.valid = true;
                    l.insn = ins;
                    l.seq = re.seq;
                    sh.lod_pipe[0] = l;
                    sh.fd.valid = false;
                } else decode_stalled = true;
            } else if (is_branch_op(ins.op)) {
                if (ins.op != OP_JMP && (sb_busy(ins.ra) || sb_busy(ins.rb))) eligible = false;
                if (eligible) {
                    RobEntry re;
                    re.valid = true;
                    re.seq = sh.next_seq++;
                    re.insn = ins;
                    re.is_branch_or_jmp = true;
                    sh.rob.push_back(re);
                    sh.dx.valid = true;
                    sh.dx.insn = ins;
                    sh.dx.seq = re.seq;
                    sh.fd.valid = false;
                } else decode_stalled = true;
            } else if (ins.op == OP_QPACK) {
                u8 qd = ins.rd & 7u;
                if (vec_issue_snap > 0 || q_busy_snap[qd] > 0 || sb_busy(ins.ra) || sb_busy(ins.rb)) {
                    eligible = false;
                }
                if (eligible) {
                    RobEntry re;
                    re.valid = true;
                    re.seq = sh.next_seq++;
                    re.insn = ins;
                    re.is_fence_blocker = true;
                    sh.rob.push_back(re);
                    u32 va = resolve_x_bypass(ins.ra);
                    u32 vb = resolve_x_bypass(ins.rb);
                    sh.q_busy[qd] = 1;
                    sh.q_lane_ready[qd].fill(false);
                    ShaderState::VecOpActive act;
                    act.valid = true;
                    act.is_reduce = false;
                    act.latency_left = 1;
                    act.op.valid = true;
                    act.op.insn = ins;
                    act.op.seq = re.seq;
                    act.op.va = va;
                    act.op.vb = vb;
                    sh.vec.ops.push_back(act);
                    sh.vec.issue_busy = 0; // P=1 => P-1 = 0
                    sh.fd.valid = false;
                } else decode_stalled = true;
            } else if (ins.op == OP_QADD || ins.op == OP_QMUL || ins.op == OP_QMAD) {
                u8 qd = ins.rd & 7u, qa = ins.ra & 7u, qb = ins.rb & 7u;
                if (vec_issue_snap > 0 || q_busy_snap[qd] > 0 ||
                    !q_lane_snap[qa][0] || !q_lane_snap[qb][0]) {
                    eligible = false;
                }
                if (eligible) {
                    RobEntry re;
                    re.valid = true;
                    re.seq = sh.next_seq++;
                    re.insn = ins;
                    re.is_fence_blocker = true;
                    sh.rob.push_back(re);

                    auto la = get_q_val(qa);
                    auto lb = get_q_val(qb);
                    auto ld = get_q_val(qd);
                    std::array<u16, 4> res{};
                    for (int k = 0; k < 4; ++k) {
                        u32 v = 0;
                        if (ins.op == OP_QADD) v = static_cast<u32>(la[k]) + lb[k];
                        else if (ins.op == OP_QMUL) v = static_cast<u32>(la[k]) * lb[k];
                        else v = static_cast<u32>(la[k]) * lb[k] + ld[k];
                        res[k] = static_cast<u16>(v & 0xffffu);
                    }
                    sh.q_busy[qd] = 1;
                    sh.q_lane_ready[qd].fill(false);
                    ShaderState::VecOpActive act;
                    act.valid = true;
                    act.is_reduce = false;
                    act.latency_left = (ins.op == OP_QADD) ? 5u : 6u;
                    act.op.valid = true;
                    act.op.insn = ins;
                    act.op.seq = re.seq;
                    act.op.va = static_cast<u32>(res[0]) | (static_cast<u32>(res[1]) << 16);
                    act.op.vb = static_cast<u32>(res[2]) | (static_cast<u32>(res[3]) << 16);
                    sh.vec.ops.push_back(act);
                    sh.vec.issue_busy = 4u; // P=5 => P-1 = 4
                    sh.fd.valid = false;
                } else decode_stalled = true;
            } else if (ins.op == OP_QREDUCE) {
                u8 qa = ins.ra & 7u;
                if (vec_issue_snap > 0 || reduce_busy_snap > 0 ||
                    !q_lane_snap[qa][0] || sb_busy(ins.rd)) {
                    eligible = false;
                }
                if (eligible) {
                    RobEntry re;
                    re.valid = true;
                    re.seq = sh.next_seq++;
                    re.insn = ins;
                    re.is_fence_blocker = true;
                    sh.rob.push_back(re);

                    auto la = get_q_val(qa);
                    u32 hi = static_cast<u32>(la[3] ^ la[2]);
                    u32 lo = static_cast<u32>((la[1] + la[0]) & 0xffffu);
                    if (ins.rd != 0) ++sh.sb[ins.rd];
                    ShaderState::VecOpActive act;
                    act.valid = true;
                    act.is_reduce = true;
                    act.latency_left = 6u;
                    act.op.valid = true;
                    act.op.insn = ins;
                    act.op.seq = re.seq;
                    act.op.res = (hi << 16) | lo;
                    sh.vec.ops.push_back(act);
                    sh.vec.issue_busy = 4u; // P=5 => P-1 = 4
                    sh.reduce_busy = 6u;    // P=7 => P-1 = 6
                    sh.fd.valid = false;
                } else decode_stalled = true;
            } else if (is_sample_op(ins.op)) {
                int free_slot = -1;
                for (int sl = 0; sl < 6; ++sl) {
                    if (!slot_snap[sl]) { free_slot = sl; break; }
                }
                bool dst_ok = (ins.op == OP_QSAMPLE) ? (q_busy_snap[ins.rd & 7u] == 0) : !sb_busy(ins.rd);
                if (free_slot < 0 || sample_spacing_snap > 0 || grad_busy_snap || sb_busy(ins.ra) || !dst_ok) {
                    eligible = false;
                }
                if (eligible) {
                    RobEntry re;
                    re.valid = true;
                    re.seq = sh.next_seq++;
                    re.insn = ins;
                    re.is_fence_blocker = true;
                    sh.rob.push_back(re);

                    sh.slots[free_slot].active = true;
                    sh.slots[free_slot].rob_seq = re.seq;
                    sh.slots[free_slot].rd = ins.rd;
                    sh.slots[free_slot].is_quad = (ins.op == OP_QSAMPLE);
                    if (ins.op == OP_QSAMPLE) {
                        u8 qd = ins.rd & 7u;
                        sh.q_busy[qd] = 1;
                        sh.q_lane_ready[qd].fill(false);
                    } else {
                        if (ins.rd != 0) ++sh.sb[ins.rd];
                    }
                    sh.sample_spacing = 1u; // P=2 => P-1 = 1
                    sh.dx.valid = true;
                    sh.dx.insn = ins;
                    sh.dx.seq = re.seq;
                    sh.dx.va = static_cast<u32>(free_slot);
                    sh.fd.valid = false;
                } else decode_stalled = true;
            }
        }
    }

    // -- F (Fetch) stage -- check live sh.rob.size() AFTER D pushed!
    if (redirect_taken) {
        sh.pc = redirect_pc;
        sh.halt_fetched = false;
    }
    if (!decode_stalled && !sh.fd.valid && !sh.halt_fetched) {
        if (sh.rob.size() < 16u) {
            u32 w = ds.imem[sid][sh.pc & 1023u];
            DecodedInsn ins = decode_word(w, sh.pc & 1023u);
            sh.fd.valid = true;
            sh.fd.insn = ins;
            if (ins.op == OP_HALT) {
                sh.halt_fetched = true;
            } else {
                sh.pc = (sh.pc + 1u) & 1023u;
            }
        }
    }

    // =========================================================================
    // 2. ROB In-Order Retirement AT END OF CYCLE c
    // =========================================================================
    if (!sh.rob.empty()) {
        auto& head = sh.rob.front();
        if (head.insn.op == OP_HALT) {
            sh.halted = true;
            sh.rob.pop_front();
        } else if (head.done) {
            sh.ops++;
            sh.digest = fnv_step(sh.digest, head.tag, head.val);
            if ((sh.ops % 128u) == 0u) {
                if (ds.ckpts.size() < MAX_CKPTS) {
                    Checkpoint ck;
                    ck.id = (static_cast<u32>(sid) << 16) | ((sh.ops / 128u) - 1u);
                    ck.cyc = c - sh.last_ckpt_cyc;
                    ck.digest = sh.digest;
                    ds.ckpts.push_back(ck);
                    sh.last_ckpt_cyc = c;
                } else {
                    ds.err = true;
                }
            }
            sh.rob.pop_front();
        }
    }

    int sb_cnt = 0;
    for (int r = 1; r < 16; ++r) {
        if (sh.sb[r] > 0) ++sb_cnt;
    }
    for (int q = 0; q < 8; ++q) {
        if (sh.q_busy[q] > 0) ++sb_cnt;
    }
    sh.sb_pressure = (sb_cnt >= 3 || sh.rob.size() >= 12);
}

} // namespace

void step_device(DeviceState& ds) {
    u32 c = ds.cycle;

    // =========================================================================
    // A. Split Return Bus, SRAM Banks, Fill Return & Fanout, L1 Cache & MSHRs
    // =========================================================================

    if (ds.fill_fanout_active) {
        auto& m = ds.mshrs[ds.fill_fanout_mshr];
        if (!ds.block_ret_skid.full()) {
            while (ds.fill_fanout_idx < m.waiters.size() && !m.waiters[ds.fill_fanout_idx].is_comp) {
                ++ds.fill_fanout_idx;
            }
            if (ds.fill_fanout_idx < m.waiters.size()) {
                auto& wt = m.waiters[ds.fill_fanout_idx];
                BlockReq br;
                br.stream = wt.stream;
                br.slot_id = wt.comp_slot;
                br.blk_idx = wt.blk_idx;
                ds.block_ret_skid.push(br, c);
                ++ds.fill_fanout_idx;
            }
            if (ds.fill_fanout_idx >= m.waiters.size()) {
                m.valid = false;
                m.waiters.clear();
                ds.fill_fanout_active = false;
            }
        }
    }

    if (ds.block_ret_skid.ready(c)) {
        auto br = ds.block_ret_skid.pop();
        mark_comp_block_done(ds, br.slot_id);
    }

    if (ds.l1_port_busy > 0) --ds.l1_port_busy;
    if (!ds.fill_fanout_active && !ds.fill_ret_fifo.empty() && ds.l1_port_busy == 0) {
        u8 mid = ds.fill_ret_fifo.front();
        auto& m = ds.mshrs[mid];
        ds.fill_ret_fifo.pop_front();
        l1_insert(ds, m.phys_addr, m.mip, m.is_prefetch && !m.upgraded);
        ds.l1_port_busy = 4;
        if (!m.waiters.empty()) {
            ds.fill_fanout_active = true;
            ds.fill_fanout_mshr = mid;
            ds.fill_fanout_idx = 0;
        } else {
            m.valid = false;
        }
    }

    if (ds.fill_ret_skid.ready(c) && ds.fill_ret_fifo.size() < 4) {
        u8 mid = ds.fill_ret_skid.pop();
        ds.fill_ret_fifo.push_back(mid);
    }

    if (ds.walk_ret_skid.ready(c)) {
        auto wreq = ds.walk_ret_skid.pop();
        auto& ws = ds.walkers[wreq.id];
        if (wreq.is_dir) {
            dir_insert(ds, ws.dir_key, static_cast<u16>(static_cast<u16>(ws.dir_key) << 6));
            ws.dir_done = true;
            ws.ready_cyc = c + 1;
        } else {
            tlb_insert(ds, ws.vtile, ws.phys_tile);
            for (auto& br : ws.waiters) {
                br.phys_tile = ws.phys_tile;
                br.phys_addr = make_phys_blk(ws.phys_tile, br.by, br.bx);
                br.tlb_done = true;
                br.ready_cyc = c;
                ds.demand_fifo[br.stream].push_front(br);
            }
            ws.waiters.clear();
            ws.valid = false;
        }
    }

    if (ds.ret_bus.active) {
        --ds.ret_bus.beats_left;
        if (ds.ret_bus.beats_left == 0) {
            if (ds.ret_bus.is_walk) {
                ds.walk_ret_skid.push(ds.ret_bus.req, c);
            } else {
                ds.fill_ret_skid.push(ds.ret_bus.req.id, c);
            }
            ds.last_ret_was_walk = ds.ret_bus.is_walk;
            ds.last_ret_bank = ds.ret_bus.bank;
            ds.ret_bus.active = false;
        }
    }
    if (!ds.ret_bus.active) {
        int chosen = -1;
        for (int off = 0; off < 4; ++off) {
            int b = (ds.bank_sel_ptr + off) & 3;
            if (ds.banks[b].busy && ds.banks[b].data_ready) {
                if (ds.banks[b].active.is_walk && ds.walk_burst_cnt >= 3) {
                    continue;
                }
                chosen = b;
                break;
            }
        }
        if (chosen < 0) {
            for (int off = 0; off < 4; ++off) {
                int b = (ds.bank_sel_ptr + off) & 3;
                if (ds.banks[b].busy && ds.banks[b].data_ready) {
                    chosen = b;
                    break;
                }
            }
        }
        if (chosen >= 0) {
            auto& bk = ds.banks[chosen];
            bk.data_ready = false;
            ds.ret_bus.active = true;
            ds.ret_bus.is_walk = bk.active.is_walk;
            ds.ret_bus.beats_left = bk.active.is_walk ? 1 : 2;
            ds.ret_bus.bank = static_cast<u8>(chosen);
            ds.ret_bus.req = bk.active;
            if (bk.active.is_walk) {
                if (ds.walk_burst_cnt < 3) ++ds.walk_burst_cnt;
            } else {
                ds.walk_burst_cnt = 0;
            }
            ds.bank_sel_ptr = static_cast<u8>((chosen + 1) & 3);
        }
    }

    if (ds.mem_req_skid.ready(c)) {
        const auto& mreq = ds.mem_req_skid.front();
        if (ds.banks[mreq.bank].fifo.size() < 4) {
            ds.banks[mreq.bank].fifo.push_back(ds.mem_req_skid.pop());
        }
    }
    if (ds.walk_req_skid.ready(c)) {
        const auto& wreq = ds.walk_req_skid.front();
        if (ds.banks[wreq.bank].fifo.size() < 4) {
            ds.banks[wreq.bank].fifo.push_back(ds.walk_req_skid.pop());
        }
    }
    for (int b = 0; b < 4; ++b) {
        auto& bk = ds.banks[b];
        if (bk.busy) {
            if (bk.access_left > 0) {
                --bk.access_left;
                if (bk.access_left == 0) {
                    bk.data_ready = true;
                }
            }
            if (bk.recovery_left > 0) {
                --bk.recovery_left;
            }
            if (bk.access_left == 0 && bk.recovery_left == 0 && !bk.data_ready) {
                bk.busy = false;
            }
        }
        if (!bk.busy && !bk.fifo.empty() && bk.fifo.front().ready_cyc <= c) {
            bk.active = bk.fifo.front();
            bk.fifo.pop_front();
            bk.busy = true;
            bk.access_left = 10;
            bk.recovery_left = 15;
            bk.data_ready = false;
        }
    }

    for (int w = 0; w < 4; ++w) {
        auto& ws = ds.walkers[w];
        if (!ws.valid || ws.ready_cyc > c) continue;
        if (ws.is_dir_miss && !ws.dir_issued && !ds.walk_req_skid.full()) {
            SramReq sr;
            sr.is_walk = true;
            sr.is_dir = true;
            sr.addr = 0x18000u | ws.dir_key;
            sr.bank = sram_bank(sr.addr);
            sr.id = static_cast<u8>(w);
            sr.ready_cyc = c;
            ds.walk_req_skid.push(sr, c);
            ws.dir_issued = true;
        } else if (ws.dir_done && !ws.page_issued && !ds.walk_req_skid.full()) {
            SramReq sr;
            sr.is_walk = true;
            sr.is_dir = false;
            sr.addr = 0x10000u | ws.vtile;
            sr.bank = sram_bank(sr.addr);
            sr.id = static_cast<u8>(w);
            sr.ready_cyc = ws.is_dir_miss ? c : (c + 1);
            ds.walk_req_skid.push(sr, c);
            ws.page_issued = true;
        }
    }

    // =========================================================================
    // B. L1 Lookup (Demand vs Prefetch), TLB, FHT
    // =========================================================================

    for (int s = 0; s < 2; ++s) {
        if (ds.demand_skid[s].ready(c) && ds.demand_fifo[s].size() < 4) {
            ds.demand_fifo[s].push_back(ds.demand_skid[s].pop());
        }
    }
    if (ds.pf_spacing > 0) --ds.pf_spacing;
    if (ds.pf_spacing == 0 && !ds.prefetch_skid.full()) {
        if (!ds.pf_probe_queue.empty() && ds.pf_probe_queue.front().ready_cyc <= c) {
            auto pf = ds.pf_probe_queue.front();
            ds.pf_probe_queue.pop_front();
            ds.prefetch_skid.push(pf, c);
            ds.pf_spacing = 4;
        } else if (ds.has_parent_staging && ds.parent_staging.ready_cyc <= c) {
            ds.prefetch_skid.push(ds.parent_staging, c);
            ds.has_parent_staging = false;
            ds.pf_spacing = 4;
        }
    }

    if (ds.l1_port_busy == 0 && !ds.fill_fanout_active) {
        auto demand_ready = [&](int s) -> bool {
            return !ds.demand_fifo[s].empty() && ds.demand_fifo[s].front().ready_cyc <= c;
        };
        int dsel = -1;
        bool r0 = demand_ready(0);
        bool r1 = demand_ready(1);
        if (r0 && r1) {
            if (ds.sh[0].sb_pressure && !ds.sh[1].sb_pressure) dsel = 0;
            else if (ds.sh[1].sb_pressure && !ds.sh[0].sb_pressure) dsel = 1;
            else {
                dsel = ds.l1_stream_sel;
                ds.l1_stream_sel ^= 1;
            }
        } else if (r0) {
            dsel = 0;
        } else if (r1) {
            dsel = 1;
        }

        if (dsel >= 0) {
            auto& br = ds.demand_fifo[dsel].front();
            if (br.is_virt && !br.tlb_done) {
                int tidx = tlb_lookup(ds, static_cast<u16>(br.vtile));
                if (tidx >= 0) {
                    ds.tlb_plru = static_cast<u16>(plru_touch<16>(ds.tlb_plru, tidx));
                    br.phys_tile = ds.tlb[tidx].val;
                    br.phys_addr = make_phys_blk(br.phys_tile, br.by, br.bx);
                    br.tlb_done = true;
                    br.ready_cyc = c + 1;
                } else {
                    int widx = -1;
                    for (int w = 0; w < 4; ++w) {
                        if (!ds.walkers[w].valid) { widx = w; break; }
                    }
                    if (widx >= 0) {
                        BlockReq copy = br;
                        ds.demand_fifo[dsel].pop_front();
                        u8 dkey = static_cast<u8>(make_dir_key(copy.surf, copy.mip, copy.ty));
                        int didx = dir_lookup(ds, dkey);
                        auto& ws = ds.walkers[widx];
                        ws.valid = true;
                        ws.vtile = static_cast<u16>(copy.vtile);
                        ws.dir_key = dkey;
                        ws.phys_tile = ds.cfg.ptmap[copy.vtile];
                        ws.waiters.clear();
                        ws.waiters.push_back(copy);
                        if (didx >= 0) {
                            ds.dir_plru = static_cast<u8>(plru_touch<8>(ds.dir_plru, didx));
                            ws.is_dir_miss = false;
                            ws.dir_done = true;
                            ws.dir_issued = true;
                            ws.page_issued = false;
                            ws.ready_cyc = c;
                        } else {
                            ws.is_dir_miss = true;
                            ws.dir_done = false;
                            ws.dir_issued = false;
                            ws.page_issued = false;
                            ws.ready_cyc = c;
                        }
                    }
                }
            } else {
                if (!br.is_virt && !br.tlb_done) {
                    br.phys_tile = static_cast<u16>(br.vtile);
                    br.phys_addr = make_phys_blk(br.phys_tile, br.by, br.bx);
                    br.tlb_done = true;
                }
                int hit = l1_lookup(ds, br.phys_addr, true);
                if (hit >= 0) {
                    if (!ds.block_ret_skid.full()) {
                        BlockReq copy = br;
                        ds.demand_fifo[dsel].pop_front();
                        observe_fht_and_emit(ds, copy);
                        ds.block_ret_skid.push(copy, c + 4); // L1 Hit +4 cycles => 18 total
                        ds.l1_port_busy = 2;
                    }
                } else {
                    int mid = find_mshr(ds, br.phys_addr);
                    if (mid >= 0) {
                        auto& m = ds.mshrs[mid];
                        if (m.waiters.size() < 4) {
                            BlockReq copy = br;
                            ds.demand_fifo[dsel].pop_front();
                            observe_fht_and_emit(ds, copy);
                            if (m.is_prefetch && !m.upgraded) {
                                m.upgraded = true;
                                m.mip = copy.mip;
                            }
                            m.waiters.push_back({true, copy.stream, copy.slot_id, copy.blk_idx});
                            ds.l1_port_busy = 2;
                        }
                    } else if (!ds.mem_req_skid.full()) {
                        mid = alloc_mshr(ds);
                        if (mid >= 0) {
                            BlockReq copy = br;
                            ds.demand_fifo[dsel].pop_front();
                            observe_fht_and_emit(ds, copy);
                            auto& m = ds.mshrs[mid];
                            m.valid = true;
                            m.phys_addr = copy.phys_addr;
                            m.mip = copy.mip;
                            m.is_prefetch = false;
                            m.upgraded = false;
                            m.waiters.clear();
                            m.waiters.push_back({true, copy.stream, copy.slot_id, copy.blk_idx});

                            SramReq sr;
                            sr.is_walk = false;
                            sr.addr = copy.phys_addr;
                            sr.bank = sram_bank(sr.addr);
                            sr.id = static_cast<u8>(mid);
                            sr.ready_cyc = c + 1;
                            ds.mem_req_skid.push(sr, c);
                            ds.l1_port_busy = 2;
                        }
                    }
                }
            }
        } else if (ds.prefetch_skid.ready(c)) {
            auto pf = ds.prefetch_skid.pop();
            bool tlb_ok = true;
            if (pf.is_virt) {
                int tidx = tlb_lookup(ds, static_cast<u16>(pf.vtile));
                if (tidx < 0) {
                    tlb_ok = false;
                } else {
                    pf.phys_tile = ds.tlb[tidx].val;
                }
            } else {
                pf.phys_tile = static_cast<u16>(pf.vtile);
            }
            if (tlb_ok) {
                pf.phys_addr = make_phys_blk(pf.phys_tile, pf.by, pf.bx);
                int hit = l1_lookup(ds, pf.phys_addr, false);
                int mid = find_mshr(ds, pf.phys_addr);
                if (hit < 0 && mid < 0 && !ds.mem_req_skid.full()) {
                    mid = alloc_mshr(ds);
                    if (mid >= 0) {
                        auto& m = ds.mshrs[mid];
                        m.valid = true;
                        m.phys_addr = pf.phys_addr;
                        m.mip = pf.mip;
                        m.is_prefetch = true;
                        m.upgraded = false;
                        m.waiters.clear();

                        SramReq sr;
                        sr.is_walk = false;
                        sr.addr = pf.phys_addr;
                        sr.bank = sram_bank(sr.addr);
                        sr.id = static_cast<u8>(mid);
                        sr.ready_cyc = c + 1;
                        ds.mem_req_skid.push(sr, c);
                        ds.l1_port_busy = 2;
                    }
                }
            }
        }
    }

    // =========================================================================
    // C. Shared Sampler Pipeline
    // =========================================================================

    for (int off = 0; off < 12; ++off) {
        int idx = (ds.accum_stream_sel * 6 + off) % 12;
        auto& cs = ds.comp_table[idx];
        if (!cs.valid) continue;
        if (cs.in_blend && cs.ready_cyc <= c) {
            u8 st = cs.req.stream;
            if (!ds.reply_skid[st].full()) {
                SampleReply rep;
                rep.stream = st;
                rep.sample_slot = cs.req.sample_slot;
                rep.rd = cs.req.rd;
                rep.is_quad = cs.req.is_quad;
                rep.rob_seq = cs.req.seq;
                if (cs.req.is_quad) {
                    rep.lane = cs.accum_lane;
                    rep.val16 = cs.req.quad_res[cs.accum_lane];
                    rep.is_last_lane = (cs.accum_lane == 3);
                    ds.reply_skid[st].push(rep, c);
                    if (cs.accum_lane < 3) {
                        ++cs.accum_lane;
                        cs.ready_cyc = c + 1;
                    } else {
                        cs.valid = false;
                        if (cs.req.total_passes > 1 && ds.recirc_credits < 6) ++ds.recirc_credits;
                    }
                } else {
                    rep.val32 = cs.req.scalar_res;
                    rep.is_last_lane = true;
                    ds.reply_skid[st].push(rep, c);
                    cs.valid = false;
                    if (cs.req.total_passes > 1 && ds.recirc_credits < 6) ++ds.recirc_credits;
                }
            }
            ds.accum_stream_sel ^= 1;
            break;
        }
        if (cs.in_accum && cs.ready_cyc <= c) {
            if (cs.req.pass_idx + 1 < cs.req.total_passes) {
                int total_lanes = cs.req.is_quad ? 4 : 1;
                if (cs.accum_lane + 1 < total_lanes) {
                    ++cs.accum_lane;
                    cs.ready_cyc = c + 1;
                } else if (ds.recirc_fifo.size() < 6) {
                    cs.in_accum = false;
                    ++cs.req.pass_idx;
                    ds.recirc_fifo.push_back(cs.req);
                    cs.waiting_recirc = true;
                    cs.ready_cyc = c + 1;
                }
            } else {
                cs.in_accum = false;
                cs.in_blend = true;
                cs.accum_lane = 0;
                cs.ready_cyc = cs.req.is_quad ? (c + 1) : (c + 2);
            }
            ds.accum_stream_sel ^= 1;
            break;
        }
        if (cs.waiting_recirc && cs.req.mode == 2 && cs.ready_cyc <= c) {
            if (ds.recirc_fifo.size() < 6) {
                ++cs.req.pass_idx;
                ds.recirc_fifo.push_back(cs.req);
                cs.waiting_recirc = false;
            }
        }
    }

    while (!ds.zmask_pipe.empty() && ds.zmask_pipe.front().ready_cyc <= c) {
        u8 cslot = ds.zmask_pipe.front().slot_id;
        ds.zmask_pipe.pop_front();
        mark_comp_block_done(ds, cslot);
    }

    if (!ds.drain_queue.empty() && ds.drain_queue.front().ready_cyc <= c) {
        auto& br = ds.drain_queue.front();
        if (br.is_zero) {
            u8 cslot = br.slot_id;
            ds.drain_queue.pop_front();
            ds.zmask_pipe.push_back(DeviceState::ZmaskBypass{cslot, c + 4});
        } else {
            if (!ds.demand_skid[br.stream].full()) {
                BlockReq bcopy = br;
                ds.drain_queue.pop_front();
                ds.demand_skid[bcopy.stream].push(bcopy, c);
            }
        }
    }

    if (!ds.split_pipe.empty()) {
        auto& pw = ds.split_pipe.front();
        if (pw.ready_cyc <= c && ds.drain_queue.size() < 2) {
            if (pw.drain_cursor < pw.n_blocks) {
                BlockReq br = pw.blocks[pw.drain_cursor];
                br.ready_cyc = c + 1;
                ds.drain_queue.push_back(br);
                ++pw.drain_cursor;
                if (pw.drain_cursor >= pw.n_blocks) {
                    ds.split_pipe.pop_front();
                }
            }
        }
    }

    if (ds.exp_pipe.ready(c)) {
        auto pw = ds.exp_pipe.pop();
        pw.drain_cursor = 0;
        pw.ready_cyc = c + 2 + pw.split_extra;
        ds.split_pipe.push_back(pw);
    }

    if (!ds.exp_pipe.full()) {
        bool rr0 = ds.req_skid[0].ready(c);
        bool rr1 = ds.req_skid[1].ready(c);
        bool rrc = !ds.recirc_fifo.empty();

        auto launch_sample = [&](SampleReq sr, bool from_recirc) {
            if (!from_recirc) {
                int slot = -1;
                for (int i = 0; i < 12; ++i) {
                    if (!ds.comp_table[i].valid) { slot = i; break; }
                }
                if (slot < 0) return false;
                if (sr.total_passes > 1) {
                    if (ds.recirc_credits == 0) return false;
                    --ds.recirc_credits;
                }
                sr.comp_slot = static_cast<u8>(slot);
            }
            PassWork pw = expand_pass_blocks(ds.cfg, sr);
            auto& cs = ds.comp_table[sr.comp_slot];
            cs.valid = true;
            cs.req = sr;
            cs.n_blocks = pw.n_blocks;
            cs.blocks_done = 0;
            cs.waiting_recirc = false;
            cs.in_accum = false;
            cs.in_blend = false;
            ds.exp_pipe.push(pw, c);
            return true;
        };

        if (rr0 || rr1) {
            int win = -1;
            if (rr0 && rr1) {
                win = ds.ingress_sel;
                ds.ingress_sel ^= 1;
            } else {
                win = rr0 ? 0 : 1;
            }
            SampleReq sr = ds.req_skid[win].front();
            if (launch_sample(sr, false)) {
                ds.req_skid[win].pop();
            }
        } else if (rrc) {
            SampleReq sr = ds.recirc_fifo.front();
            if (launch_sample(sr, true)) {
                ds.recirc_fifo.pop_front();
            }
        }
    }

    // =========================================================================
    // D. Shaders Tick (Streams 0 & 1)
    // =========================================================================
    step_shader(ds, 0);
    if (!ds.err) step_shader(ds, 1);

    if (ds.err) {
        ds.done = true;
        ds.busy = false;
    }
}

} // namespace vp
