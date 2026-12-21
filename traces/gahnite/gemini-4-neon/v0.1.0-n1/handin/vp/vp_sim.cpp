#include "vp_sim.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace texvp {

namespace {

inline int32_t sext12(uint32_t v) {
    v &= 0xFFFu;
    return (v & 0x800u) ? int32_t(v | 0xFFFFF000u) : int32_t(v);
}

inline int32_t sext10(uint32_t v) {
    v &= 0x3FFu;
    return (v & 0x200u) ? int32_t(v | 0xFFFFFC00u) : int32_t(v);
}

inline int8_t sign2(int32_t v) {
    if (v > 0) return 1;
    if (v < 0) return -1;
    return 0;
}

inline int floor_log2_pos(uint32_t v) {
    int r = 0;
    while (v >>= 1) ++r;
    return r;
}

// Standard binary tree-PLRU for N = 2^K entries (N-1 bits)
template <int K>
inline void plru_update(uint16_t& bits, int way) {
    int node = 0;
    for (int lvl = K - 1; lvl >= 0; --lvl) {
        int dir = (way >> lvl) & 1;
        // Point away from accessed way
        if (dir == 0) {
            bits |= uint16_t(1u << node);  // accessed left -> point right (1)
            node = 2 * node + 1;
        } else {
            bits &= uint16_t(~(1u << node)); // accessed right -> point left (0)
            node = 2 * node + 2;
        }
    }
}

template <int K>
inline int plru_victim(uint16_t bits) {
    int node = 0;
    int way = 0;
    for (int lvl = K - 1; lvl >= 0; --lvl) {
        int dir = (bits >> node) & 1;
        way = (way << 1) | dir;
        node = 2 * node + 1 + dir;
    }
    return way;
}

} // namespace

void ShaderCore::reset_runtime() {
    r.fill(0);
    for (auto& qr : q) qr.fill(0);
    grad = GradFields{};
    sb = 0;
    qbusy.fill(false);
    qlane_ready.fill(0xFu);
    fetch_pc = 0;
    fetch_halted = false;
    stream_done = false;
    d_reg = PipeInst{};
    x_reg = PipeInst{};
    t_reg = PipeInst{};
    w_reg = PipeInst{};
    rob.clear();
    next_rob_seq = 1;
    for (auto& m : mul_pipe) m = MulStage{};
    grad_busy = false;
    grad_rem = 0;
    grad_wb_pending = false;
    grad_rd = 0;
    grad_res = 0;
    grad_next = GradFields{};
    grad_rob_seq = 0;
    vec_issue_rem = 0;
    vec_op = VecOp{};
    vec_s1 = VecPipeStage{};
    vec_s2 = VecPipeStage{};
    red_busy = false;
    red_lane = 0;
    red_rem = 0;
    red_wb_pending = false;
    red_rd = 0;
    red_qa = 0;
    red_vals.fill(0);
    red_res = 0;
    red_rob_seq = 0;
    for (auto& s : slots) s = SampleSlot{};
    issue_spacing = 0;
    tex_fifo.clear();
    samp_wb_pending = false;
    samp_wb_item = ReplyItem{};
    pressure_bit = false;
    pressure_hold = 0;
    ops = 0;
    digest = FNV_INIT;
    ckpt_idx = 0;
    last_ckpt_cyc = 0;
}

void ShaderCore::mark_rob_done(uint32_t seq, uint64_t cur_cyc) {
    for (auto& e : rob) {
        if (e.seq == seq) {
            e.done = true;
            e.retire_earliest = cur_cyc + 1;
            return;
        }
    }
}

int ShaderCore::alloc_sample_slot() const {
    for (int i = 0; i < 6; ++i) {
        if (!slots[i].valid) return i;
    }
    return -1;
}

int ShaderCore::active_sample_count() const {
    int c = 0;
    for (int i = 0; i < 6; ++i) {
        if (slots[i].valid) ++c;
    }
    return c;
}

bool ShaderCore::any_mul_active() const {
    if (x_reg.valid && x_reg.op == OP_MUL) return true;
    for (const auto& m : mul_pipe) {
        if (m.valid) return true;
    }
    return false;
}

bool ShaderCore::fence_blocked() const {
    if (active_sample_count() > 0) return true;
    if (any_mul_active()) return true;
    if (grad_busy || grad_wb_pending) return true;
    if (red_busy || red_wb_pending) return true;
    if (vec_op.valid || vec_s1.valid || vec_s2.valid || vec_issue_rem > 0) return true;
    for (int i = 0; i < 8; ++i) {
        if (qbusy[i]) return true;
    }
    return false;
}

DeviceSim::DeviceSim() {
    sh[0].sid = 0;
    sh[1].sid = 1;
    reset_config();
    reset_runtime();
}

void DeviceSim::reset_config() {
    for (auto& s : surf) s = SurfaceCfg{};
    for (auto& z : zmask) z.fill(0);
    ptmap_custom.fill(false);
    ptmap_phys.fill(0);
}

void DeviceSim::reset_runtime() {
    sh[0].reset_runtime();
    sh[1].reset_runtime();
    for (auto& sk : req_skid) sk.reset();
    for (auto& sk : rep_skid) sk.reset();
    for (auto& sk : dem_skid) sk.reset();
    blk_ret_skid.reset();
    pref_skid.reset();
    mem_req_skid.reset();
    upg_skid.reset();
    fill_ret_skid.reset();
    walk_req_skid.reset();
    walk_ret_skid.reset();

    mp_credits = 6;
    recirc_fifo.clear();
    recirc_burst = 0;
    ingress_sel = 0;
    for (auto& c : comp_table) c = CompSlot{};
    exp_pipe.clear();
    drain_queue.clear();
    blend_stream_sel = 0;
    for (auto& s : blend_pipe) s = BlendPipeStage{};

    for (auto& e : tlb) e = TlbEntry{};
    tlb_plru = 0;
    for (auto& e : dir_cache) e = DirEntry{};
    dir_plru = 0;
    for (auto& w : walker) w = WalkerSlot{};
    tlb_stage = TlbStage{};

    for (auto& f : fht) f = FhtEntry{};
    parent_stage_valid = false;
    parent_stage = BlockReq{};
    pref_probe_q.clear();
    pref_spacing = 0;

    dem_fifo[0].clear();
    dem_fifo[1].clear();
    l1_stream_sel = 0;
    l1_port_busy = 0;
    for (auto& set : l1) {
        for (auto& way : set) way = CacheWay{};
    }
    for (auto& m : mshrs) m = MshrEntry{};
    fill_ret_fifo.clear();
    fill_fanout_mshr = -1;
    fill_fanout_idx = 0;

    for (auto& b : banks) {
        b.fifo.clear();
        b.active = false;
        b.cur = MemReq{};
        b.access_rem = 0;
        b.ready_for_bus = false;
        b.recovery_rem = 0;
    }
    for (auto& mr : mem_recs) mr = MemRec{};
    ret_bus = ReturnBus{};

    cur_cyc = 0;
    busy = false;
    done = false;
    limit_hit = false;
    err = false;
    ckpt_count = 0;
}

uint32_t DeviceSim::fnv1a_retire(uint32_t h, uint8_t tag, uint32_t val) {
    h = (h ^ tag) * FNV_PRIME;
    h = (h ^ (val & 0xFFu)) * FNV_PRIME;
    h = (h ^ ((val >> 8) & 0xFFu)) * FNV_PRIME;
    h = (h ^ ((val >> 16) & 0xFFu)) * FNV_PRIME;
    h = (h ^ ((val >> 24) & 0xFFu)) * FNV_PRIME;
    return h;
}

GradFields DeviceSim::calc_lod(uint32_t ra, uint32_t rb) {
    int32_t dudx = int16_t(ra & 0xFFFFu);
    int32_t dvdx = int16_t((ra >> 16) & 0xFFFFu);
    int32_t dudy = int16_t(rb & 0xFFFFu);
    int32_t dvdy = int16_t((rb >> 16) & 0xFFFFu);

    auto length = [](int32_t a, int32_t b) -> uint32_t {
        uint32_t aa = uint32_t(a < 0 ? -int64_t(a) : int64_t(a));
        uint32_t ab = uint32_t(b < 0 ? -int64_t(b) : int64_t(b));
        return std::max(aa, ab) + (std::min(aa, ab) >> 1);
    };
    uint32_t lx = length(dudx, dvdx);
    uint32_t ly = length(dudy, dvdy);
    uint32_t major = std::max(lx, ly);
    uint32_t minor = std::max<uint32_t>(16u, std::min(lx, ly));
    uint32_t lod = std::min<uint32_t>(7u, uint32_t(floor_log2_pos(minor >> 4)));
    uint32_t lf = (minor >> lod) & 15u;
    uint32_t taps = std::min<uint32_t>(8u, std::max<uint32_t>(1u, (major + minor - 1u) / minor));
    int32_t gu = (lx >= ly) ? dudx : dudy;
    int32_t gv = (lx >= ly) ? dvdx : dvdy;
    int8_t du = sign2(gu);
    int8_t dv = sign2(gv);

    GradFields g;
    g.taps = uint8_t(taps);
    g.dir_u = du;
    g.dir_v = dv;
    g.lod = uint8_t(lod);
    g.lf = uint8_t(lf);
    g.packed = uint16_t(((taps & 0xFu) << 11) | ((uint32_t(du) & 3u) << 9) |
                        ((uint32_t(dv) & 3u) << 7) | ((lod & 7u) << 4) | (lf & 0xFu));
    return g;
}

int DeviceSim::bound_coord(uint8_t s, uint8_t m, int c) const {
    int dim = 256 >> m;
    if (surf[s].clamp) {
        if (c < 0) return 0;
        if (c >= dim) return dim - 1;
        return c;
    }
    return c & (dim - 1);
}

bool DeviceSim::is_zero_tile(uint8_t s, int tx, int ty) const {
    return ((zmask[s][ty >> 1] >> (16 * (ty & 1) + tx)) & 1u) != 0;
}

uint16_t DeviceSim::translate_tile(uint8_t s, uint8_t m, int tx, int ty) const {
    uint16_t vtile = uint16_t((uint32_t(s) << 11) | (uint32_t(m) << 8) | (uint32_t(ty) << 4) | uint32_t(tx));
    if (!surf[s].virt) return vtile;
    if (ptmap_custom[vtile]) return ptmap_phys[vtile];
    return uint16_t((vtile ^ uint16_t(ty)) & 0x1FFFu);
}

uint8_t DeviceSim::read_texel(uint8_t s, uint8_t m, int x, int y) const {
    x = bound_coord(s, m, x);
    y = bound_coord(s, m, y);
    int bx = x >> 2, by = y >> 2;
    int tx = x >> 4, ty = y >> 4;
    if (is_zero_tile(s, tx, ty)) return 0;
    uint16_t phys = translate_tile(s, m, tx, ty);
    uint32_t a = (uint32_t(phys) << 4) | (uint32_t(by & 3) << 2) | uint32_t(bx & 3);
    uint32_t p = uint32_t(4 * (y & 3) + (x & 3));
    uint32_t w = p >> 2;
    uint32_t word = (((a << 2) | w) * 0x04010201u) + 0x13572468u;
    return uint8_t((word >> (8u * (p & 3u))) & 0xFFu);
}

uint32_t DeviceSim::sample_bilin(uint8_t s, uint8_t h, int x, int y, int fu, int fv) const {
    uint32_t t00 = read_texel(s, h, x, y);
    uint32_t t10 = read_texel(s, h, x + 1, y);
    uint32_t t01 = read_texel(s, h, x, y + 1);
    uint32_t t11 = read_texel(s, h, x + 1, y + 1);
    return uint32_t(16 - fu) * uint32_t(16 - fv) * t00
         + uint32_t(fu) * uint32_t(16 - fv) * t10
         + uint32_t(16 - fu) * uint32_t(fv) * t01
         + uint32_t(fu) * uint32_t(fv) * t11;
}

void DeviceSim::eval_sample(SampleReq& req) const {
    static constexpr uint32_t RECIP[9] = {0, 256, 128, 85, 64, 51, 42, 36, 32};
    uint32_t u = req.uv & 0xFFFu;
    uint32_t v = (req.uv >> 16) & 0xFFFu;
    uint8_t m = std::min<uint8_t>(7u, uint8_t(req.grad.lod + req.bias));
    req.base_mip = m;

    uint8_t taps_used = 1;
    if (req.mode == 2) {
        taps_used = (req.grad.lf == 0 || m == 7) ? 1 : 2;
    } else if (req.mode == 3) {
        taps_used = req.grad.taps;
    }
    req.num_passes = taps_used;

    int nlanes = req.is_quad ? 4 : 1;
    for (int k = 0; k < nlanes; ++k) {
        uint32_t U = u >> m, V = v >> m;
        int fu = int(U & 15u), fv = int(V & 15u);
        int ix = int(U >> 4) + (k & 1);
        int iy = int(V >> 4) + (k >> 1);
        uint32_t px = 0;
        uint32_t raw24 = 0;
        if (req.mode == 0) {
            px = uint32_t(read_texel(req.surf, m, ix, iy)) << 8;
            raw24 = px;
        } else if (req.mode == 1) {
            px = sample_bilin(req.surf, m, ix, iy, fu, fv);
            raw24 = px;
        } else if (req.mode == 2) {
            uint32_t p0 = sample_bilin(req.surf, m, ix, iy, fu, fv);
            if (req.grad.lf == 0 || m == 7) {
                px = p0;
            } else {
                uint32_t U1 = u >> (m + 1), V1 = v >> (m + 1);
                int fu1 = int(U1 & 15u), fv1 = int(V1 & 15u);
                int ix1 = int(U1 >> 4) + (k & 1);
                int iy1 = int(V1 >> 4) + (k >> 1);
                uint32_t p1 = sample_bilin(req.surf, uint8_t(m + 1), ix1, iy1, fu1, fv1);
                px = ((16u - req.grad.lf) * p0 + uint32_t(req.grad.lf) * p1) >> 4;
            }
            raw24 = px;
        } else {
            uint32_t sum = 0;
            for (int j = 0; j < taps_used; ++j) {
                sum += sample_bilin(req.surf, m, ix + req.grad.dir_u * j, iy + req.grad.dir_v * j, fu, fv);
            }
            px = ((sum * RECIP[taps_used]) >> 8) & 0xFFFFu;
            raw24 = sum & 0xFFFFFFu;
        }
        if (req.is_quad) {
            req.quad_val[k] = uint16_t(px & 0xFFFFu);
        } else {
            req.scalar_val = (uint32_t(taps_used) << 28) | (uint32_t(m) << 25) | (raw24 & 0xFFFFFFu);
        }
    }
}

uint32_t DeviceSim::l1_set(uint32_t a) {
    uint32_t lo = (((a >> 8) & 1u) << 5) | (((a >> 2) & 3u) << 3) | (((a >> 4) & 1u) << 2) | (a & 3u);
    uint32_t hi = (((a >> 12) & 7u) << 3) | (((a >> 15) & 3u) << 1) | ((a >> 9) & 1u);
    return (lo ^ hi) & 0x3Fu;
}

uint16_t DeviceSim::l1_tag(uint32_t a) {
    return uint16_t((((a >> 9) & 0xFFu) << 3) | ((a >> 5) & 7u));
}

uint8_t DeviceSim::sram_bank(uint32_t a) {
    return uint8_t((a & 3u) ^ ((a >> 4) & 3u));
}

int DeviceSim::tlb_lookup(uint16_t vtile, bool update_plru) {
    for (int i = 0; i < 16; ++i) {
        if (tlb[i].valid && tlb[i].vtile == vtile) {
            if (update_plru) plru_update<4>(tlb_plru, i);
            return i;
        }
    }
    return -1;
}

void DeviceSim::tlb_insert(uint16_t vtile, uint16_t phys) {
    for (int i = 0; i < 16; ++i) {
        if (tlb[i].valid && tlb[i].vtile == vtile) {
            tlb[i].phys = phys;
            plru_update<4>(tlb_plru, i);
            return;
        }
    }
    int victim = -1;
    for (int i = 0; i < 16; ++i) {
        if (!tlb[i].valid) {
            victim = i;
            break;
        }
    }
    if (victim < 0) {
        victim = plru_victim<4>(tlb_plru);
    }
    tlb[victim].valid = true;
    tlb[victim].vtile = vtile;
    tlb[victim].phys = phys;
    plru_update<4>(tlb_plru, victim);
}

int DeviceSim::dir_lookup(uint8_t key, bool update_plru) {
    for (int i = 0; i < 8; ++i) {
        if (dir_cache[i].valid && dir_cache[i].key == key) {
            if (update_plru) {
                uint16_t tmp = dir_plru;
                plru_update<3>(tmp, i);
                dir_plru = uint8_t(tmp & 0x7Fu);
            }
            return i;
        }
    }
    return -1;
}

void DeviceSim::dir_insert(uint8_t key, uint16_t val) {
    for (int i = 0; i < 8; ++i) {
        if (dir_cache[i].valid && dir_cache[i].key == key) {
            dir_cache[i].val = val;
            uint16_t tmp = dir_plru;
            plru_update<3>(tmp, i);
            dir_plru = uint8_t(tmp & 0x7Fu);
            return;
        }
    }
    int victim = -1;
    for (int i = 0; i < 8; ++i) {
        if (!dir_cache[i].valid) {
            victim = i;
            break;
        }
    }
    if (victim < 0) {
        victim = plru_victim<3>(uint16_t(dir_plru));
    }
    dir_cache[victim].valid = true;
    dir_cache[victim].key = key;
    dir_cache[victim].val = val;
    uint16_t tmp = dir_plru;
    plru_update<3>(tmp, victim);
    dir_plru = uint8_t(tmp & 0x7Fu);
}

void DeviceSim::l1_insert(uint32_t addr, uint8_t mip, bool is_prefetch) {
    uint32_t s = l1_set(addr);
    uint16_t t = l1_tag(addr);
    uint8_t ins_rrpv = is_prefetch ? 3u : (mip >= 2u ? 1u : 2u);
    auto& ways = l1[s];
    for (int w = 0; w < 4; ++w) {
        if (ways[w].valid && ways[w].tag == t) {
            if (!is_prefetch && ways[w].rrpv > ins_rrpv) ways[w].rrpv = ins_rrpv;
            return;
        }
    }
    for (int w = 0; w < 4; ++w) {
        if (!ways[w].valid) {
            ways[w].valid = true;
            ways[w].tag = t;
            ways[w].rrpv = ins_rrpv;
            return;
        }
    }
    while (true) {
        for (int w = 0; w < 4; ++w) {
            if (ways[w].rrpv == 3) {
                ways[w].tag = t;
                ways[w].rrpv = ins_rrpv;
                return;
            }
        }
        for (int w = 0; w < 4; ++w) {
            if (ways[w].rrpv < 3) ++ways[w].rrpv;
        }
    }
}

void DeviceSim::expand_pass(int comp_slot, uint8_t pass_idx) {
    const auto& req = comp_table[comp_slot].req;
    uint8_t m = req.base_mip;
    if (req.mode == 2 && pass_idx == 1) {
        m = uint8_t(m + 1);
    }
    uint32_t u = req.uv & 0xFFFu;
    uint32_t v = (req.uv >> 16) & 0xFFFu;
    uint32_t U = u >> m, V = v >> m;
    int base_ix = int(U >> 4);
    int base_iy = int(V >> 4);
    if (req.mode == 3) {
        base_ix += req.grad.dir_u * int(pass_idx);
        base_iy += req.grad.dir_v * int(pass_idx);
    }

    bool is_bilin = (req.mode != 0);
    int nlanes = req.is_quad ? 4 : 1;

    // Collect unique blocks (up to 4) across all lanes & offsets
    ExpanderJob job;
    job.valid = true;
    job.comp_slot = comp_slot;
    job.pass_idx = pass_idx;
    job.num_blocks = 0;

    uint8_t bx_set[4]{};
    int nb_x = 0;
    uint8_t by_set[4]{};
    int nb_y = 0;
    uint16_t tile_set[4]{};
    int nt = 0;

    auto add_coord = [&](int cx, int cy) {
        int x = bound_coord(req.surf, m, cx);
        int y = bound_coord(req.surf, m, cy);
        uint8_t bx = uint8_t(x >> 2);
        uint8_t by = uint8_t(y >> 2);
        uint8_t tx = uint8_t(x >> 4);
        uint8_t ty = uint8_t(y >> 4);
        uint16_t vtile = uint16_t((uint32_t(req.surf) << 11) | (uint32_t(m) << 8) | (uint32_t(ty) << 4) | uint32_t(tx));

        bool found_x = false;
        for (int i = 0; i < nb_x; ++i) if (bx_set[i] == bx) found_x = true;
        if (!found_x && nb_x < 4) bx_set[nb_x++] = bx;

        bool found_y = false;
        for (int i = 0; i < nb_y; ++i) if (by_set[i] == by) found_y = true;
        if (!found_y && nb_y < 4) by_set[nb_y++] = by;

        bool found_t = false;
        for (int i = 0; i < nt; ++i) if (tile_set[i] == vtile) found_t = true;
        if (!found_t && nt < 4) tile_set[nt++] = vtile;

        for (int i = 0; i < job.num_blocks; ++i) {
            if (job.blocks[i].bx == bx && job.blocks[i].by == by) return i;
        }
        if (job.num_blocks < 4) {
            int idx = job.num_blocks;
            BlockReq br;
            br.comp_slot = comp_slot;
            br.block_idx = uint8_t(idx);
            br.stream = req.stream;
            br.surf = req.surf;
            br.mip = m;
            br.bx = bx;
            br.by = by;
            br.vtile = vtile;
            br.is_prefetch = false;
            br.is_zero = is_zero_tile(req.surf, tx, ty);
            if (!br.is_zero && !surf[req.surf].virt) {
                uint16_t phys = translate_tile(req.surf, m, tx, ty);
                br.phys_addr = (uint32_t(phys) << 4) | (uint32_t(by & 3) << 2) | uint32_t(bx & 3);
            }
            job.blocks[job.num_blocks++] = br;
            return idx;
        }
        return 0;
    };

    std::array<uint8_t, 4> lmask{};
    for (int k = 0; k < nlanes; ++k) {
        int ix = base_ix + (k & 1);
        int iy = base_iy + (k >> 1);
        lmask[k] |= uint8_t(1u << add_coord(ix, iy));
        if (is_bilin) {
            lmask[k] |= uint8_t(1u << add_coord(ix + 1, iy));
            lmask[k] |= uint8_t(1u << add_coord(ix, iy + 1));
            lmask[k] |= uint8_t(1u << add_coord(ix + 1, iy + 1));
        }
    }

    int split_extra = 0;
    if (nt > 1) split_extra += 2;
    if (nb_x > 1) split_extra += 1;
    if (nb_y > 1) split_extra += 1;
    if (nb_x > 1 && nb_y > 1) split_extra += 1;

    int base_cyc = (job.num_blocks == 4) ? 4 : 5;
    job.rem_cyc = base_cyc + split_extra;
    job.next_emit = 0;
    auto& cs = comp_table[comp_slot];
    cs.blocks_expected = job.num_blocks;
    cs.blocks_received = 0;
    cs.blocks_ready_mask = 0;
    cs.blocks_ready_latched = 0;
    cs.lane_block_mask = lmask;
    cs.pass_expanded = true;
    cs.next_lane = 0;
    if (pass_idx + 1 == req.num_passes) {
        cs.accum_rem = (req.mode == 3 && req.num_passes >= 2) ? 2 * (req.num_passes - 1) : 0;
    } else {
        cs.accum_rem = 0;
    }
    exp_pipe.push_back(job);
}

void DeviceSim::observe_fht(uint8_t stream, uint8_t s, uint8_t m, uint8_t bx, uint8_t by) {
    uint8_t idx = uint8_t(((stream & 1u) << 3) | ((s & 3u) << 1) | (m & 1u));
    auto& e = fht[idx];
    if (!e.valid) {
        e.valid = true;
        e.last_x = bx;
        e.last_y = by;
        e.stride_x = 0;
        e.stride_y = 0;
        e.conf = 0;
        return;
    }
    int16_t dx = int16_t(bx) - e.last_x;
    int16_t dy = int16_t(by) - e.last_y;
    if (dx == 0 && dy == 0) {
        return;
    }
    if (dx == e.stride_x && dy == e.stride_y) {
        if (e.conf < 3) ++e.conf;
        e.last_x = bx;
        e.last_y = by;
        if (e.conf >= 2) {
            int dim_b = 64 >> m;
            int nx = int(bx) + int(dx);
            int ny = int(by) + int(dy);
            bool oob = (nx < 0 || nx >= dim_b || ny < 0 || ny >= dim_b);
            if (surf[s].clamp) {
                if (oob) return;
            } else {
                nx &= (dim_b - 1);
                ny &= (dim_b - 1);
            }
            int ntx = nx >> 2, nty = ny >> 2;
            if (!is_zero_tile(s, ntx, nty)) {
                BlockReq pr;
                pr.stream = stream;
                pr.surf = s;
                pr.mip = m;
                pr.bx = uint8_t(nx);
                pr.by = uint8_t(ny);
                pr.vtile = uint16_t((uint32_t(s) << 11) | (uint32_t(m) << 8) | (uint32_t(nty) << 4) | uint32_t(ntx));
                pr.is_prefetch = true;
                pr.ready_cyc = cur_cyc + 2;
                bool dup = false;
                for (const auto& q : pref_probe_q) {
                    if (q.vtile == pr.vtile && q.bx == pr.bx && q.by == pr.by) {
                        dup = true;
                        break;
                    }
                }
                if (!dup && pref_probe_q.size() < 4) {
                    pref_probe_q.push_back(pr);
                }
            }
            if (m < 7) {
                int px = nx >> 1, py = ny >> 1;
                int ptx = px >> 2, pty = py >> 2;
                if (!is_zero_tile(s, ptx, pty)) {
                    BlockReq par;
                    par.stream = stream;
                    par.surf = s;
                    par.mip = uint8_t(m + 1);
                    par.bx = uint8_t(px);
                    par.by = uint8_t(py);
                    par.vtile = uint16_t((uint32_t(s) << 11) | (uint32_t(m + 1) << 8) | (uint32_t(pty) << 4) | uint32_t(ptx));
                    par.is_prefetch = true;
                    par.ready_cyc = cur_cyc + 1;
                    parent_stage_valid = true;
                    parent_stage = par;
                }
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
        e.last_x = bx;
        e.last_y = by;
    }
}

void DeviceSim::step_cycle() {
    ++cur_cyc;

    // =========================================================================
    // 1. RETURN BUS & 4 SRAM BANKS
    // =========================================================================
    // 1a. Advance return bus turnaround & active transfer
    if (ret_bus.turnaround_rem > 0) {
        --ret_bus.turnaround_rem;
    }
    if (ret_bus.busy) {
        --ret_bus.beats_rem;
        if (ret_bus.beats_rem == 0) {
            int b = ret_bus.cur_bank;
            bool ok = true;
            if (ret_bus.cur_req.is_walk) {
                if (walk_ret_skid.can_push()) {
                    WalkRet wr;
                    wr.walker_slot = ret_bus.cur_req.id;
                    wr.is_dir = ret_bus.cur_req.is_dir;
                    walk_ret_skid.push(wr, cur_cyc);
                } else {
                    ok = false;
                }
            } else {
                if (fill_ret_skid.can_push()) {
                    FillRet fr;
                    fr.mshr_idx = ret_bus.cur_req.id;
                    fr.gen = ret_bus.cur_req.gen;
                    fill_ret_skid.push(fr, cur_cyc);
                    if (ret_bus.cur_req.id >= 0 && ret_bus.cur_req.id < 8) {
                        mem_recs[ret_bus.cur_req.id].completed = true;
                        mem_recs[ret_bus.cur_req.id].active = false;
                    }
                } else {
                    ok = false;
                }
            }
            if (ok) {
                ret_bus.last_bank = b;
                ret_bus.last_was_walk = ret_bus.cur_req.is_walk;
                ret_bus.busy = false;
                ret_bus.turnaround_rem = 3; // 2 idle turnaround cycles before next bank!
                banks[b].active = false;
                banks[b].ready_for_bus = false;
                banks[b].recovery_rem = 7; // decremented in 1c -> 6 cycles recovery after bus end!
            } else {
                ret_bus.beats_rem = 1;
            }
        }
    }

    // 1b. Arbitrate return bus if free
    if (!ret_bus.busy && ret_bus.turnaround_rem == 0) {
        int chosen_bank = -1;
        int eligible_cnt = 0;
        bool any_walk = false, any_fill = false;
        for (int b = 0; b < 4; ++b) {
            if (banks[b].ready_for_bus) {
                if (banks[b].cur.is_walk) any_walk = true;
                else any_fill = true;
            }
        }
        bool prefer_walk = any_walk && (!any_fill || ret_bus.walk_burst < 3);
        for (int off = 0; off < 4; ++off) {
            int b = (ret_bus.bank_ptr + off) & 3;
            if (banks[b].ready_for_bus) {
                if (prefer_walk && !banks[b].cur.is_walk) continue;
                if (!prefer_walk && any_fill && banks[b].cur.is_walk) continue;
                ++eligible_cnt;
                if (chosen_bank < 0) chosen_bank = b;
            }
        }
        if (chosen_bank >= 0) {
            ret_bus.busy = true;
            ret_bus.cur_bank = chosen_bank;
            ret_bus.cur_req = banks[chosen_bank].cur;
            ret_bus.beats_rem = ret_bus.cur_req.is_walk ? 1 : 2;
            if (eligible_cnt >= 2) {
                ret_bus.bank_ptr = uint8_t((chosen_bank + 1) & 3);
            }
            if (ret_bus.cur_req.is_walk) {
                if (any_fill) {
                    if (ret_bus.walk_burst < 3) ++ret_bus.walk_burst;
                } else {
                    ret_bus.walk_burst = 0;
                }
            } else {
                ret_bus.walk_burst = 0;
            }
            --ret_bus.beats_rem;
            if (ret_bus.beats_rem == 0) {
                if (walk_ret_skid.can_push()) {
                    WalkRet wr;
                    wr.walker_slot = ret_bus.cur_req.id;
                    wr.is_dir = ret_bus.cur_req.is_dir;
                    walk_ret_skid.push(wr, cur_cyc);
                    ret_bus.last_bank = chosen_bank;
                    ret_bus.last_was_walk = true;
                    ret_bus.busy = false;
                    ret_bus.turnaround_rem = 3;
                    banks[chosen_bank].active = false;
                    banks[chosen_bank].ready_for_bus = false;
                    banks[chosen_bank].recovery_rem = 7;
                } else {
                    ret_bus.beats_rem = 1;
                }
            }
        }
    }

    // 1c. Advance SRAM banks (recovery, active access, pop from bank FIFO)
    for (int b = 0; b < 4; ++b) {
        auto& bk = banks[b];
        if (bk.recovery_rem > 0) {
            --bk.recovery_rem;
        }
        if (bk.active && !bk.ready_for_bus) {
            --bk.access_rem;
            if (bk.access_rem == 0) {
                bk.ready_for_bus = true;
            }
        }
        if (!bk.active && bk.recovery_rem == 0 && !bk.fifo.empty()) {
            bk.cur = bk.fifo.front();
            bk.fifo.pop_front();
            bk.active = true;
            bk.access_rem = 7; // 7 cycles access -> ready_for_bus on start+7
            bk.ready_for_bus = false;
        }
    }

    // 1d. Drain mem_req_skid and walk_req_skid into bank FIFOs
    if (walk_req_skid.has_ready(cur_cyc)) {
        const auto& mr = walk_req_skid.front();
        uint8_t b = sram_bank(mr.addr);
        if (banks[b].fifo.size() < 4) {
            banks[b].fifo.push_back(walk_req_skid.pop());
        }
    }
    if (mem_req_skid.has_ready(cur_cyc)) {
        const auto& mr = mem_req_skid.front();
        uint8_t b = sram_bank(mr.addr);
        if (banks[b].fifo.size() < 4) {
            MemReq req = mem_req_skid.pop();
            banks[b].fifo.push_back(req);
            if (req.id >= 0 && req.id < 8) {
                mem_recs[req.id].active = true;
                mem_recs[req.id].completed = false;
                mem_recs[req.id].upgraded = false;
                mem_recs[req.id].gen = req.gen;
            }
        }
    }
    if (upg_skid.has_ready(cur_cyc)) {
        int mid = upg_skid.pop();
        if (mid >= 0 && mid < 8) {
            mem_recs[mid].upgraded = true;
        }
    }

    // =========================================================================
    // 2. L1 CACHE, MSHRs, FILL RETURN FIFO & FILL FANOUT SEQUENCER
    // =========================================================================
    // Capture start-of-cycle fill_ret_fifo state (1-cycle registered FIFO!)
    const bool fill_fifo_has_start = !fill_ret_fifo.empty();

    // 2b. Demand block skid buffers -> 2x 4-entry demand FIFOs
    for (int s = 0; s < 2; ++s) {
        if (dem_skid[s].has_ready(cur_cyc) && dem_fifo[s].size() < 4) {
            dem_fifo[s].push_back(dem_skid[s].pop());
        }
    }

    // 2c. Fill fanout sequencer (sends 1 merged requester per clock to blk_ret_skid, frees MSHR on cycle after last beat)
    bool fanout_busy_this_cycle = (fill_fanout_mshr >= 0);
    if (fill_fanout_mshr >= 0) {
        auto& m = mshrs[fill_fanout_mshr];
        if (fill_fanout_idx < m.num_reqs) {
            if (blk_ret_skid.can_push()) {
                blk_ret_skid.push(m.reqs[fill_fanout_idx], cur_cyc);
                ++fill_fanout_idx;
            }
        } else {
            m.valid = false;
            m.num_reqs = 0;
            fill_fanout_mshr = -1;
            fill_fanout_idx = 0;
        }
    }

    // 2d. Single L1 tag/data port arbitration (2-cycle port occupancy for L1 HIT, L1 MISS, FILL WRITE!)
    if (l1_port_busy > 0) --l1_port_busy;
    bool l1_port_used = fanout_busy_this_cycle || (l1_port_busy > 0);
    if (!l1_port_used && fill_fifo_has_start && fill_fanout_mshr < 0) {
        FillRet fr = fill_ret_fifo.front();
        fill_ret_fifo.pop_front();
        auto& m = mshrs[fr.mshr_idx];
        l1_insert(m.addr, m.mip, m.is_prefetch);
        l1_port_used = true;
        l1_port_busy = 2;
        if (m.num_reqs > 0) {
            if (blk_ret_skid.can_push()) {
                blk_ret_skid.push(m.reqs[0], cur_cyc);
                fill_fanout_mshr = fr.mshr_idx;
                fill_fanout_idx = 1;
            } else {
                fill_fanout_mshr = fr.mshr_idx;
                fill_fanout_idx = 0;
            }
        } else {
            // Pure prefetch fill: free MSHR immediately (still holds l1_port_busy=2!)
            m.valid = false;
        }
    }

    if (!l1_port_used) {
        // Choose between dem_fifo[0] and dem_fifo[1] (pressure bit & round-robin)
        bool v0 = !dem_fifo[0].empty();
        bool v1 = !dem_fifo[1].empty();
        int chosen = -1;
        if (v0 && v1) {
            if (sh[0].pressure_bit != sh[1].pressure_bit) {
                chosen = sh[0].pressure_bit ? 0 : 1;
            } else {
                chosen = l1_stream_sel;
                l1_stream_sel ^= 1;
            }
        } else if (v0) {
            chosen = 0;
        } else if (v1) {
            chosen = 1;
        }

        if (chosen >= 0) {
            const auto& br = dem_fifo[chosen].front();
            uint32_t set_i = l1_set(br.phys_addr);
            uint16_t tag_v = l1_tag(br.phys_addr);
            int hit_way = -1;
            for (int w = 0; w < 4; ++w) {
                if (l1[set_i][w].valid && l1[set_i][w].tag == tag_v) {
                    hit_way = w;
                    break;
                }
            }
            if (hit_way >= 0) {
                if (blk_ret_skid.can_push()) {
                    if (l1[set_i][hit_way].rrpv > 0) --l1[set_i][hit_way].rrpv;
                    BlockRet ret{br.comp_slot, br.block_idx};
                    blk_ret_skid.push(ret, cur_cyc);
                    dem_fifo[chosen].pop_front();
                    l1_port_used = true;
                    l1_port_busy = 2;
                }
            } else {
                // Check MSHR hit
                int mhit = -1;
                for (int i = 0; i < 8; ++i) {
                    if (mshrs[i].valid && mshrs[i].addr == br.phys_addr && i != fill_fanout_mshr) {
                        mhit = i;
                        break;
                    }
                }
                if (mhit >= 0) {
                    if (mshrs[mhit].num_reqs < 4) {
                        if (mshrs[mhit].is_prefetch) {
                            mshrs[mhit].is_prefetch = false;
                            if (upg_skid.can_push()) upg_skid.push(mhit, cur_cyc);
                        }
                        mshrs[mhit].reqs[mshrs[mhit].num_reqs++] = BlockRet{br.comp_slot, br.block_idx};
                        dem_fifo[chosen].pop_front();
                        l1_port_used = true;
                    }
                    // else: stall in dem_fifo until MSHR completes fill!
                } else {
                    // Allocate new MSHR
                    int mfree = -1;
                    for (int i = 0; i < 8; ++i) {
                        if (!mshrs[i].valid) { mfree = i; break; }
                    }
                    if (mfree >= 0 && mem_req_skid.can_push()) {
                        auto& m = mshrs[mfree];
                        m.valid = true;
                        m.addr = br.phys_addr;
                        m.mip = br.mip;
                        m.is_prefetch = false;
                        m.gen ^= 1;
                        m.mem_sent = true;
                        m.fill_ready = false;
                        m.num_reqs = 1;
                        m.reqs[0] = BlockRet{br.comp_slot, br.block_idx};
                        MemReq mr;
                        mr.addr = br.phys_addr;
                        mr.is_walk = false;
                        mr.is_dir = false;
                        mr.id = mfree;
                        mr.gen = m.gen;
                        mr.stream = br.stream;
                        mem_req_skid.push(mr, cur_cyc);
                        dem_fifo[chosen].pop_front();
                        l1_port_used = true;
                        l1_port_busy = 2;
                    }
                }
            }
        } else if (pref_skid.has_ready(cur_cyc)) {
            const auto& pr = pref_skid.front();
            uint32_t set_i = l1_set(pr.phys_addr);
            uint16_t tag_v = l1_tag(pr.phys_addr);
            bool hit = false;
            for (int w = 0; w < 4; ++w) {
                if (l1[set_i][w].valid && l1[set_i][w].tag == tag_v) { hit = true; break; }
            }
            bool mhit = false;
            for (int i = 0; i < 8; ++i) {
                if (mshrs[i].valid && mshrs[i].addr == pr.phys_addr) { mhit = true; break; }
            }
            if (hit || mhit) {
                pref_skid.pop();
                l1_port_used = true;
            } else {
                int mfree = -1;
                for (int i = 0; i < 8; ++i) {
                    if (!mshrs[i].valid) { mfree = i; break; }
                }
                if (mfree >= 0 && mem_req_skid.can_push()) {
                    BlockReq req = pref_skid.pop();
                    auto& m = mshrs[mfree];
                    m.valid = true;
                    m.addr = req.phys_addr;
                    m.mip = req.mip;
                    m.is_prefetch = true;
                    m.gen ^= 1;
                    m.mem_sent = true;
                    m.fill_ready = false;
                    m.num_reqs = 0;
                    MemReq mr;
                    mr.addr = req.phys_addr;
                    mr.is_walk = false;
                    mr.is_dir = false;
                    mr.id = mfree;
                    mr.gen = m.gen;
                    mr.stream = req.stream;
                    mem_req_skid.push(mr, cur_cyc);
                    l1_port_used = true;
                    l1_port_busy = 2;
                }
            }
        }
    }

    // 2a (post-arb). Fill return skid -> 4-entry fill return FIFO (visible on NEXT cycle!)
    if (fill_ret_skid.has_ready(cur_cyc) && fill_ret_fifo.size() < 4) {
        fill_ret_fifo.push_back(fill_ret_skid.pop());
    }

    // =========================================================================
    // 3. TRANSLATION (TLB, 4-SLOT WALKER, DIR CACHE) & PREFETCHER PROBE QUEUE
    // =========================================================================
    // 3a. Walk return skid -> walker slot
    if (walk_ret_skid.has_ready(cur_cyc)) {
        WalkRet wr = walk_ret_skid.pop();
        auto& ws = walker[wr.walker_slot];
        // Restore dir_miss 1-cycle before dir_addr + 2-cycle after dir_ret (matches P14, P20, P21, P25, P27!)
        if (ws.valid) {
            if (wr.is_dir) {
                dir_insert(ws.dir_key, uint16_t(ws.dir_key) << 6);
                ws.state = 3;
                ws.delay = 2;
            } else {
                uint16_t phys = translate_tile(ws.blk.surf, ws.blk.mip, ws.blk.bx >> 2, ws.blk.by >> 2);
                tlb_insert(ws.blk.vtile, phys);
                ws.blk.phys_addr = (uint32_t(phys) << 4) | (uint32_t(ws.blk.by & 3) << 2) | uint32_t(ws.blk.bx & 3);
                ws.state = 5; // retry into dem_skid
                ws.delay = 2;
            }
        }
    }

    // 3b. Advance walker slots (1 push/cycle per ready/valid link; start-of-cycle free slots!)
    bool walker_valid_start[4];
    for (int i = 0; i < 4; ++i) walker_valid_start[i] = walker[i].valid;
    bool walk_req_pushed = false;
    bool dem_pushed[2] = {false, false};
    for (int i = 0; i < 4; ++i) {
        auto& ws = walker[i];
        if (!ws.valid) continue;
        if (ws.delay > 0) {
            --ws.delay;
            continue;
        }
        if (ws.state == 0) {
            // Check directory cache
            int dh = dir_lookup(ws.dir_key, true);
            if (dh >= 0) {
                // DIR HIT -> send pt_addr
                if (!walk_req_pushed && walk_req_skid.can_push()) {
                    MemReq mr;
                    mr.addr = 0x10000u | uint32_t(ws.blk.vtile);
                    mr.is_walk = true;
                    mr.is_dir = false;
                    mr.id = i;
                    walk_req_skid.push(mr, cur_cyc);
                    walk_req_pushed = true;
                    ws.state = 4; // waiting for pt return
                }
            } else {
                ws.state = 1;
                ws.delay = 1;
            }
        } else if (ws.state == 1) {
            if (!walk_req_pushed && walk_req_skid.can_push()) {
                MemReq mr;
                mr.addr = 0x18000u | uint32_t(ws.dir_key);
                mr.is_walk = true;
                mr.is_dir = true;
                mr.id = i;
                walk_req_skid.push(mr, cur_cyc);
                walk_req_pushed = true;
                ws.state = 2; // waiting for dir return
            }
        } else if (ws.state == 3) {
            if (!walk_req_pushed && walk_req_skid.can_push()) {
                MemReq mr;
                mr.addr = 0x10000u | uint32_t(ws.blk.vtile);
                mr.is_walk = true;
                mr.is_dir = false;
                mr.id = i;
                walk_req_skid.push(mr, cur_cyc);
                walk_req_pushed = true;
                ws.state = 4; // waiting for pt return
            }
        } else if (ws.state == 5) {
            if (!dem_pushed[ws.blk.stream] && dem_skid[ws.blk.stream].can_push()) {
                observe_fht(ws.blk.stream, ws.blk.surf, ws.blk.mip, ws.blk.bx, ws.blk.by);
                dem_skid[ws.blk.stream].push(ws.blk, cur_cyc);
                dem_pushed[ws.blk.stream] = true;
                ws.valid = false;
            }
        }
    }

    // 3c. Demand TLB lookup stage (for Virtual surfaces)
    const bool tlb_stage_busy_start = tlb_stage.valid;
    if (tlb_stage.valid) {
        auto& br = tlb_stage.blk;
        int ti = tlb_lookup(br.vtile, true);
        if (ti >= 0) {
            if (!dem_pushed[br.stream] && dem_skid[br.stream].can_push()) {
                br.phys_addr = (uint32_t(tlb[ti].phys) << 4) | (uint32_t(br.by & 3) << 2) | uint32_t(br.bx & 3);
                observe_fht(br.stream, br.surf, br.mip, br.bx, br.by);
                dem_skid[br.stream].push(br, cur_cyc);
                dem_pushed[br.stream] = true;
                tlb_stage.valid = false;
            }
        } else {
            // Allocate walker slot (start-of-cycle availability)
            int wfree = -1;
            for (int i = 0; i < 4; ++i) {
                if (!walker_valid_start[i]) { wfree = i; break; }
            }
            if (wfree >= 0) {
                auto& ws = walker[wfree];
                ws.valid = true;
                ws.blk = br;
                uint8_t ty = uint8_t(br.by >> 2);
                ws.dir_key = uint8_t(((br.surf & 3u) << 5) | ((br.mip & 7u) << 2) | ((ty >> 2) & 3u));
                ws.state = 0;
                ws.delay = 0;
                tlb_stage.valid = false;
            }
        }
    }

    // 3d. Prefetch probe queue & parent staging slot -> pref_skid (TLB read port 2!)
    if (pref_spacing > 0) --pref_spacing;
    if (pref_spacing == 0 && !pref_probe_q.empty() && pref_probe_q.front().ready_cyc <= cur_cyc) {
        BlockReq pr = pref_probe_q.front();
        if (surf[pr.surf].virt) {
            int ti = tlb_lookup(pr.vtile, false);
            if (ti < 0) {
                // Drop prefetch on TLB miss!
                pref_probe_q.pop_front();
                pref_spacing = 4;
            } else if (pref_skid.can_push()) {
                pr.phys_addr = (uint32_t(tlb[ti].phys) << 4) | (uint32_t(pr.by & 3) << 2) | uint32_t(pr.bx & 3);
                pref_skid.push(pr, cur_cyc);
                pref_probe_q.pop_front();
                pref_spacing = 4;
            }
        } else {
            if (pref_skid.can_push()) {
                uint16_t phys = translate_tile(pr.surf, pr.mip, pr.bx >> 2, pr.by >> 2);
                pr.phys_addr = (uint32_t(phys) << 4) | (uint32_t(pr.by & 3) << 2) | uint32_t(pr.bx & 3);
                pref_skid.push(pr, cur_cyc);
                pref_probe_q.pop_front();
                pref_spacing = 4;
            }
        }
    }
    if (parent_stage_valid && parent_stage.ready_cyc <= cur_cyc) {
        bool dup = false;
        for (const auto& q : pref_probe_q) {
            if (q.vtile == parent_stage.vtile && q.bx == parent_stage.bx && q.by == parent_stage.by) {
                dup = true;
                break;
            }
        }
        if (dup) {
            parent_stage_valid = false;
        } else if (pref_probe_q.size() < 4) {
            parent_stage.ready_cyc = cur_cyc + 1;
            pref_probe_q.push_back(parent_stage);
            parent_stage_valid = false;
        }
    }

    // =========================================================================
    // 4. SHARED SAMPLER FRONT-END (COMPLETION, BLEND, DRAIN, EXPANDER, INGRESS)
    // =========================================================================
    // 4a. Blend output pipeline (3 stages -> rep_skid)
    if (blend_pipe[2].valid) {
        const auto& it = blend_pipe[2].item;
        if (rep_skid[it.stream].can_push()) {
            rep_skid[it.stream].push(it, cur_cyc);
            blend_pipe[2].valid = false;
        }
    }
    if (!blend_pipe[2].valid && blend_pipe[1].valid) {
        blend_pipe[2] = blend_pipe[1];
        blend_pipe[1].valid = false;
    }
    if (!blend_pipe[1].valid && blend_pipe[0].valid) {
        blend_pipe[1] = blend_pipe[0];
        blend_pipe[0].valid = false;
    }

    // 4b. Iterative Accumulator & Blend Unit (per-lane block readiness + stream arbitration!)
    if (!blend_pipe[0].valid) {
        int pick_s[2] = {-1, -1};
        for (int i = 0; i < 12; ++i) {
            const auto& cs = comp_table[i];
            if (cs.valid && cs.pass_expanded && cs.cur_pass + 1 == cs.req.num_passes) {
                uint8_t need = cs.lane_block_mask[cs.next_lane];
                if (need != 0 && (cs.blocks_ready_latched & need) == need) {
                    int st = cs.req.stream;
                    if (pick_s[st] < 0) pick_s[st] = i;
                }
            }
        }
        int chosen = -1;
        if (pick_s[0] >= 0 && pick_s[1] >= 0) {
            chosen = pick_s[blend_stream_sel];
            blend_stream_sel ^= 1;
        } else if (pick_s[0] >= 0) {
            chosen = pick_s[0];
        } else if (pick_s[1] >= 0) {
            chosen = pick_s[1];
        }
        if (chosen >= 0) {
            auto& cs = comp_table[chosen];
            if (cs.accum_rem > 0) {
                --cs.accum_rem;
            } else {
                int num_lanes = cs.req.is_quad ? 4 : 1;
                ReplyItem rep;
                rep.stream = cs.req.stream;
                rep.slot_id = cs.req.slot_id;
                rep.rd = cs.req.rd;
                rep.is_quad = cs.req.is_quad;
                rep.lane = uint8_t(cs.next_lane);
                rep.is_last = (cs.next_lane == num_lanes - 1);
                rep.val = cs.req.is_quad ? uint32_t(cs.req.quad_val[cs.next_lane]) : cs.req.scalar_val;
                rep.rob_seq = cs.req.rob_seq;
                blend_pipe[0].valid = true;
                blend_pipe[0].item = rep;
                ++cs.next_lane;
                if (cs.next_lane >= num_lanes) {
                    cs.valid = false;
                    cs.ready_for_blend = false;
                } else {
                    cs.accum_rem = (cs.req.mode == 3 && cs.req.num_passes >= 2) ? 2 * (cs.req.num_passes - 1) : 0;
                }
            }
        }
    }

    // 4c. Completion table receives block return & advances recirculation timers
    if (blk_ret_skid.has_ready(cur_cyc)) {
        BlockRet br = blk_ret_skid.pop();
        if (br.comp_slot >= 0 && comp_table[br.comp_slot].valid) {
            ++comp_table[br.comp_slot].blocks_received;
            comp_table[br.comp_slot].blocks_ready_mask |= uint8_t(1u << br.block_idx);
        }
    }

    for (int i = 0; i < 12; ++i) {
        auto& cs = comp_table[i];
        if (!cs.valid) continue;
        cs.blocks_ready_latched = cs.blocks_ready_mask;
        if (cs.pass_expanded && cs.blocks_received >= cs.blocks_expected) {
            if (cs.cur_pass + 1 < cs.req.num_passes) {
                if (cs.recirc_timer == 0) {
                    cs.recirc_timer = 3;
                } else {
                    --cs.recirc_timer;
                    if (cs.recirc_timer == 0 && recirc_fifo.size() < 6) {
                        cs.pass_expanded = false;
                        ++cs.cur_pass;
                        PassWork pw;
                        pw.comp_slot = i;
                        pw.pass_idx = cs.cur_pass;
                        pw.is_recirc = true;
                        recirc_fifo.push_back(pw);
                    }
                }
            }
        }
    }

    // 4d. Drain queue (drains 1 non-zero block/cycle to translation stage; cannot bypass active tlb_stage!)
    if (!drain_queue.empty() && !tlb_stage_busy_start) {
        const auto& br = drain_queue.front();
        if (surf[br.surf].virt) {
            tlb_stage.valid = true;
            tlb_stage.blk = br;
            drain_queue.pop_front();
        } else {
            if (!dem_pushed[br.stream] && dem_skid[br.stream].can_push()) {
                observe_fht(br.stream, br.surf, br.mip, br.bx, br.by);
                dem_skid[br.stream].push(br, cur_cyc);
                dem_pushed[br.stream] = true;
                drain_queue.pop_front();
            }
        }
    }

    // 4e. Advance Pass Expander / 2D Splitter pipeline (drains 1 block/cycle from head job!)
    for (auto& job : exp_pipe) {
        if (job.rem_cyc > 0) --job.rem_cyc;
    }
    if (!exp_pipe.empty() && exp_pipe.front().rem_cyc == 0) {
        auto& job = exp_pipe.front();
        const auto& br = job.blocks[job.next_emit];
        if (br.is_zero) {
            ++comp_table[job.comp_slot].blocks_received;
            comp_table[job.comp_slot].blocks_ready_mask |= uint8_t(1u << br.block_idx);
            ++job.next_emit;
        } else if (drain_queue.size() < 2) {
            drain_queue.push_back(br);
            ++job.next_emit;
        }
        if (job.next_emit >= job.num_blocks) {
            exp_pipe.pop_front();
        }
    }

    // 4f. Shared Sampler Ingress (recirc_fifo vs req_skid[0] vs req_skid[1])
    {
        bool has_recirc = !recirc_fifo.empty();
        bool has_s0 = req_skid[0].has_ready(cur_cyc);
        bool has_s1 = req_skid[1].has_ready(cur_cyc);

        auto can_accept_new = [&](int s) -> bool {
            if (!(s == 0 ? has_s0 : has_s1)) return false;
            const auto& req = req_skid[s].front();
            if (req.num_passes > 1 && mp_credits <= 0) return false;
            for (int i = 0; i < 12; ++i) {
                if (!comp_table[i].valid) return true;
            }
            return false;
        };

        bool ok0 = can_accept_new(0);
        bool ok1 = can_accept_new(1);
        bool choose_recirc = has_recirc && (!(ok0 || ok1) || recirc_burst < 3);

        if (choose_recirc) {
            PassWork pw = recirc_fifo.front();
            recirc_fifo.pop_front();
            // Release multi-pass credit on final pass ingress!
            if (pw.pass_idx + 1 == comp_table[pw.comp_slot].req.num_passes) {
                ++mp_credits;
            }
            expand_pass(pw.comp_slot, pw.pass_idx);
            if (recirc_burst < 7) ++recirc_burst;
        } else if (ok0 || ok1) {
            int chosen = -1;
            if (ok0 && ok1) {
                if (sh[0].pressure_bit != sh[1].pressure_bit) {
                    chosen = sh[0].pressure_bit ? 0 : 1;
                } else {
                    chosen = ingress_sel;
                    ingress_sel ^= 1;
                }
            } else {
                chosen = ok0 ? 0 : 1;
            }
            SampleReq req = req_skid[chosen].pop();
            int cslot = -1;
            for (int i = 0; i < 12; ++i) {
                if (!comp_table[i].valid) { cslot = i; break; }
            }
            auto& cs = comp_table[cslot];
            cs = CompSlot{};
            cs.valid = true;
            cs.req = req;
            cs.cur_pass = 0;
            if (req.num_passes > 1) --mp_credits;
            expand_pass(cslot, 0);
            recirc_burst = 0;
        }
    }

    // =========================================================================
    // 5. SHADER CORES (STREAM 0 & STREAM 1)
    // =========================================================================
    bool overflow_this_cycle = false;
    for (int s = 0; s < 2; ++s) {
        auto& sc = sh[s];
        if (sc.stream_done) continue;

        // Capture registered start-of-cycle state for Decode hazard checks!
        const size_t rob_size_start = sc.rob.size();
        uint16_t pipe_wmask_xt = 0;
        if (sc.x_reg.valid && sc.x_reg.writes_scalar_w) pipe_wmask_xt |= uint16_t(1u << sc.x_reg.rd);
        if (sc.t_reg.valid && sc.t_reg.writes_scalar_w) pipe_wmask_xt |= uint16_t(1u << sc.t_reg.rd);
        const bool grad_busy_start = sc.grad_busy || sc.grad_wb_pending;
        const bool red_busy_start = sc.red_busy || sc.red_wb_pending;
        const bool red_stepper_busy_start = sc.red_busy && sc.red_lane < 4;
        const bool vec_op_busy_start = sc.vec_op.valid;
        const int vec_issue_start = sc.vec_issue_rem;
        const bool fence_blocked_start = sc.fence_blocked();
        const int free_slot_start = sc.alloc_sample_slot();
        uint16_t ssb_start = 0;
        uint8_t qsb_start = 0;
        int active_samp_start = 0;
        for (int sl = 0; sl < 6; ++sl) {
            if (sc.slots[sl].valid) {
                ++active_samp_start;
                if (sc.slots[sl].is_quad) qsb_start |= uint8_t(1u << sc.slots[sl].rd);
                else if (sc.slots[sl].rd != 0) ssb_start |= uint16_t(1u << sc.slots[sl].rd);
            }
        }

        // 5a. Retire head of ROB (1 op/cycle)
        if (!sc.rob.empty() && sc.rob.front().done && sc.rob.front().retire_earliest <= cur_cyc) {
            RobEntry re = sc.rob.front();
            sc.rob.pop_front();
            sc.ops++;
            sc.digest = fnv1a_retire(sc.digest, re.tag, re.val);
            if ((sc.ops & 127u) == 0u) {
                if (ckpt_count < MAX_CKPTS) {
                    auto& rec = ckpts[ckpt_count++];
                    rec.word0 = (uint32_t(s) << 16) | (sc.ckpt_idx & 0xFFFFu);
                    rec.cyc = uint32_t(cur_cyc - sc.last_ckpt_cyc);
                    rec.digest = sc.digest;
                    sc.last_ckpt_cyc = uint32_t(cur_cyc);
                    sc.ckpt_idx++;
                } else {
                    err = true;
                    overflow_this_cycle = true;
                }
            }
        }

        // 5b. 5-Way Scalar Writeback Arbiter:
        // Priority: SAMPLE reply > QREDUCE > MUL > LODCALC > W-stage ALU
        bool want_samp = sc.samp_wb_pending;
        bool want_red = sc.red_wb_pending;
        bool want_mul = sc.mul_pipe[2].valid;
        bool want_lod = sc.grad_wb_pending;
        bool want_alu = sc.w_reg.valid && sc.w_reg.writes_scalar_w;

        // Track which unit actually uses the scalar regfile write port (only rd != 0!)
        bool port_used = false;
        bool samp_wins = false, red_wins = false, mul_wins = false, lod_wins = false, alu_wins = false;

        if (want_samp) {
            if (sc.samp_wb_item.rd == 0) {
                samp_wins = true;
            } else if (!port_used) {
                samp_wins = true;
                port_used = true;
            }
        }
        if (want_red) {
            if (sc.red_rd == 0) {
                red_wins = true;
            } else if (!port_used) {
                red_wins = true;
                port_used = true;
            }
        }
        if (want_mul) {
            if (sc.mul_pipe[2].rd == 0) {
                mul_wins = true;
            } else if (!port_used) {
                mul_wins = true;
                port_used = true;
            }
        }
        if (want_lod) {
            if (sc.grad_rd == 0) {
                lod_wins = true;
            } else if (!port_used) {
                lod_wins = true;
                port_used = true;
            }
        }
        if (want_alu) {
            if (!port_used) {
                alu_wins = true;
                port_used = true;
            }
        }

        bool pipe_stall_w = want_alu && !alu_wins;
        bool mul_stall = want_mul && !mul_wins;

        // Perform scalar WB commits (note: scoreboard bits clear AT END of this cycle,
        // so Decode sees pre-commit sb during this cycle!)
        uint16_t sb_to_clear = 0;

        if (samp_wins) {
            const auto& it = sc.samp_wb_item;
            if (it.rd != 0) {
                sc.r[it.rd] = it.val;
                sb_to_clear |= uint16_t(1u << it.rd);
            }
            sc.slots[it.slot_id].valid = false;
            sc.mark_rob_done(it.rob_seq, cur_cyc);
            sc.samp_wb_pending = false;
        }
        if (red_wins) {
            if (sc.red_rd != 0) {
                sc.r[sc.red_rd] = sc.red_res;
                sb_to_clear |= uint16_t(1u << sc.red_rd);
            }
            sc.mark_rob_done(sc.red_rob_seq, cur_cyc);
            sc.red_wb_pending = false;
            sc.red_busy = false;
        }
        if (mul_wins) {
            if (sc.mul_pipe[2].rd != 0) {
                sc.r[sc.mul_pipe[2].rd] = sc.mul_pipe[2].res;
                sb_to_clear |= uint16_t(1u << sc.mul_pipe[2].rd);
            }
            sc.mark_rob_done(sc.mul_pipe[2].rob_seq, cur_cyc);
            sc.mul_pipe[2].valid = false;
        }
        if (lod_wins) {
            if (sc.grad_rd != 0) {
                sc.r[sc.grad_rd] = sc.grad_res;
                sb_to_clear |= uint16_t(1u << sc.grad_rd);
            }
            sc.grad = sc.grad_next;
            sc.mark_rob_done(sc.grad_rob_seq, cur_cyc);
            sc.grad_wb_pending = false;
            sc.grad_busy = false;
        }

        // Complete W-stage normal op (ALU / branch / JMP / QPACK / FENCE / etc.)
        if (sc.w_reg.valid && !pipe_stall_w) {
            if (sc.w_reg.writes_scalar_w && sc.w_reg.rd != 0) {
                sc.r[sc.w_reg.rd] = sc.w_reg.res;
            }
            // Normal ops that finish in W mark ROB done here
            uint8_t wop = sc.w_reg.op;
            if (wop <= OP_LUI || (wop >= OP_BEQ && wop <= OP_QPACK)) {
                sc.mark_rob_done(sc.w_reg.rob_seq, cur_cyc);
            }
        }

        // 5c. Receive replies from rep_skid[s]
        // (Quad lane writes immediately on this cycle; Scalar latches into samp_wb_pending for next cycle WB!)
        std::array<uint8_t, 8> qlane_set{};
        std::array<bool, 8> qbusy_clear{};
        if (rep_skid[s].has_ready(cur_cyc)) {
            const auto& rep = rep_skid[s].front();
            if (rep.is_quad) {
                ReplyItem it = rep_skid[s].pop();
                sc.q[it.rd][it.lane] = uint16_t(it.val & 0xFFFFu);
                qlane_set[it.rd] |= uint8_t(1u << it.lane);
                ++sc.slots[it.slot_id].lanes_done;
                if (it.is_last) {
                    qbusy_clear[it.rd] = true;
                    sc.slots[it.slot_id].valid = false;
                    // Update ROB value with final XOR of upper & lower 32-bit halves
                    uint32_t lo = uint32_t(sc.q[it.rd][0]) | (uint32_t(sc.q[it.rd][1]) << 16);
                    uint32_t hi = uint32_t(sc.q[it.rd][2]) | (uint32_t(sc.q[it.rd][3]) << 16);
                    for (auto& e : sc.rob) {
                        if (e.seq == it.rob_seq) { e.val = lo ^ hi; break; }
                    }
                    sc.mark_rob_done(it.rob_seq, cur_cyc);
                }
            } else if (!sc.samp_wb_pending) {
                sc.samp_wb_item = rep_skid[s].pop();
                sc.samp_wb_pending = true;
                for (auto& e : sc.rob) {
                    if (e.seq == sc.samp_wb_item.rob_seq && sc.samp_wb_item.rd != 0) {
                        e.val = sc.samp_wb_item.val;
                        break;
                    }
                }
            }
        }

        // 5d. Advance async shader units (Multiplier, Gradient, Vector ALU, Reduction)
        if (!mul_stall) {
            sc.mul_pipe[2] = sc.mul_pipe[1];
            sc.mul_pipe[1] = sc.mul_pipe[0];
            sc.mul_pipe[0].valid = false;
        }

        if (sc.grad_busy && !sc.grad_wb_pending && sc.grad_rem > 0) {
            --sc.grad_rem;
            if (sc.grad_rem == 0) {
                sc.grad_wb_pending = true;
            }
        }

        if (sc.red_busy && !sc.red_wb_pending) {
            if (sc.red_lane < 4) {
                if ((sc.qlane_ready[sc.red_qa] >> sc.red_lane) & 1u) {
                    sc.red_vals[sc.red_lane] = sc.q[sc.red_qa][sc.red_lane];
                    ++sc.red_lane;
                    if (sc.red_lane == 4) {
                        sc.red_rem = 1; // 1 more cycle (D+5) -> wb_pending at end of D+5 -> WB on D+6!
                    }
                }
            } else {
                --sc.red_rem;
                if (sc.red_rem == 0) {
                    auto& la = sc.red_vals;
                    sc.red_res = (uint32_t(la[3] ^ la[2]) << 16) | uint32_t((la[1] + la[0]) & 0xFFFFu);
                    for (auto& e : sc.rob) {
                        if (e.seq == sc.red_rob_seq && sc.red_rd != 0) {
                            e.val = sc.red_res;
                            break;
                        }
                    }
                    sc.red_wb_pending = true;
                }
            }
        }

        if (sc.vec_issue_rem > 0) --sc.vec_issue_rem;

        // Stage 2 writeback for QMUL/QMAD (D+3..D+6)
        if (sc.vec_s2.valid) {
            auto s2 = sc.vec_s2;
            sc.q[s2.qd][s2.lane] = s2.val;
            qlane_set[s2.qd] |= uint8_t(1u << s2.lane);
            sc.vec_s2.valid = false;
            if (s2.is_last) {
                qbusy_clear[s2.qd] = true;
                uint32_t lo = uint32_t(sc.q[s2.qd][0]) | (uint32_t(sc.q[s2.qd][1]) << 16);
                uint32_t hi = uint32_t(sc.q[s2.qd][2]) | (uint32_t(sc.q[s2.qd][3]) << 16);
                for (auto& e : sc.rob) {
                    if (e.seq == s2.rob_seq) { e.val = lo ^ hi; break; }
                }
                sc.mark_rob_done(s2.rob_seq, cur_cyc);
            }
        }

        // Stage 1: QADD writeback (D+2..D+5) / QMUL,QMAD advance to Stage 2
        if (sc.vec_s1.valid) {
            auto s1 = sc.vec_s1;
            sc.vec_s1.valid = false;
            if (s1.op == OP_QADD) {
                sc.q[s1.qd][s1.lane] = s1.val;
                qlane_set[s1.qd] |= uint8_t(1u << s1.lane);
                if (s1.is_last) {
                    qbusy_clear[s1.qd] = true;
                    uint32_t lo = uint32_t(sc.q[s1.qd][0]) | (uint32_t(sc.q[s1.qd][1]) << 16);
                    uint32_t hi = uint32_t(sc.q[s1.qd][2]) | (uint32_t(sc.q[s1.qd][3]) << 16);
                    for (auto& e : sc.rob) {
                        if (e.seq == s1.rob_seq) { e.val = lo ^ hi; break; }
                    }
                    sc.mark_rob_done(s1.rob_seq, cur_cyc);
                }
            } else {
                sc.vec_s2 = s1;
            }
        }

        // Stage 0: Vector lane read/issue (D+1..D+4, checks per-lane qlane_ready!)
        if (sc.vec_op.valid && sc.vec_op.lane < 4) {
            auto& vo = sc.vec_op;
            uint8_t l = vo.lane;
            bool src_ok = ((sc.qlane_ready[vo.qa] >> l) & 1u) && ((sc.qlane_ready[vo.qb] >> l) & 1u);
            if (src_ok) {
                uint16_t a = sc.q[vo.qa][l];
                uint16_t b = sc.q[vo.qb][l];
                uint16_t d = vo.old_qd[l];
                uint16_t r16 = (vo.op == OP_QADD) ? uint16_t((a + b) & 0xFFFFu)
                             : (vo.op == OP_QMUL) ? uint16_t((uint32_t(a) * uint32_t(b)) & 0xFFFFu)
                                                  : uint16_t((uint32_t(a) * uint32_t(b) + uint32_t(d)) & 0xFFFFu);
                sc.vec_s1.valid = true;
                sc.vec_s1.op = vo.op;
                sc.vec_s1.qd = vo.qd;
                sc.vec_s1.lane = l;
                sc.vec_s1.val = r16;
                sc.vec_s1.is_last = (l == 3);
                sc.vec_s1.rob_seq = vo.rob_seq;
                ++vo.lane;
                if (l == 3) {
                    vo.valid = false;
                }
            }
        }

        // 5e. Texture issue FIFO -> req_skid[s]
        if (!sc.tex_fifo.empty() && req_skid[s].can_push()) {
            req_skid[s].push(sc.tex_fifo.front(), cur_cyc);
            sc.tex_fifo.pop_front();
        }

        // 5f. Advance T -> W, X -> T, D -> X, Fetch -> D (respecting pipe_stall_w & T-stage FIFO full!)
        bool tex_fifo_stall = (!pipe_stall_w && sc.t_reg.valid &&
                               (sc.t_reg.op == OP_SAMPLE || sc.t_reg.op == OP_QSAMPLE) &&
                               sc.tex_fifo.size() >= 2);
        bool stall_t = pipe_stall_w || tex_fifo_stall;

        // T stage: enqueue SAMPLE/QSAMPLE into tex_fifo
        if (!stall_t && sc.t_reg.valid && (sc.t_reg.op == OP_SAMPLE || sc.t_reg.op == OP_QSAMPLE)) {
            SampleReq sr;
            sr.stream = uint8_t(s);
            sr.slot_id = sc.t_reg.sample_slot;
            sr.rd = sc.t_reg.rd;
            sr.is_quad = (sc.t_reg.op == OP_QSAMPLE);
            sr.uv = sc.t_reg.val_a;
            sr.surf = sc.t_reg.surf;
            sr.bias = sc.t_reg.bias;
            sr.mode = sc.t_reg.mode;
            sr.grad = sc.grad;
            sr.rob_seq = sc.t_reg.rob_seq;
            eval_sample(sr);
            sc.tex_fifo.push_back(sr);
        }

        // Compute T->X and W->X bypasses for X stage!
        auto read_scalar_bypass_x = [&](uint8_t reg) -> uint32_t {
            if (reg == 0) return 0;
            if (sc.t_reg.valid && sc.t_reg.writes_scalar_w && sc.t_reg.rd == reg) return sc.t_reg.res;
            if (sc.w_reg.valid && sc.w_reg.writes_scalar_w && sc.w_reg.rd == reg) return sc.w_reg.res;
            return sc.r[reg];
        };

        // X stage execution
        bool branch_taken_x = false;
        uint32_t branch_target_x = 0;
        PipeInst next_t = sc.t_reg;
        if (!stall_t) {
            next_t = PipeInst{};
            if (sc.x_reg.valid) {
                PipeInst ex = sc.x_reg;
                uint32_t a = read_scalar_bypass_x(ex.ra);
                uint32_t b = read_scalar_bypass_x(ex.rb);
                ex.val_a = a;
                ex.val_b = b;
                switch (ex.op) {
                    case OP_ADD:  ex.res = a + b; break;
                    case OP_SUB:  ex.res = a - b; break;
                    case OP_AND:  ex.res = a & b; break;
                    case OP_OR:   ex.res = a | b; break;
                    case OP_XOR:  ex.res = a ^ b; break;
                    case OP_ADDI: ex.res = a + uint32_t(ex.imm); break;
                    case OP_SHLI: ex.res = a << uint32_t(ex.imm); break;
                    case OP_SHRI: ex.res = a >> uint32_t(ex.imm); break;
                    case OP_LUI:  ex.res = uint32_t(ex.imm) << 16; break;
                    case OP_MUL: {
                        uint32_t prod = a * b;
                        // Enters mul_pipe[1] at X (D+1) -> shifts to mul_pipe[2] at D+2 -> WB at D+3!
                        sc.mul_pipe[1].valid = true;
                        sc.mul_pipe[1].rd = ex.rd;
                        sc.mul_pipe[1].res = prod;
                        sc.mul_pipe[1].rob_seq = ex.rob_seq;
                        if (ex.rd != 0) {
                            for (auto& e : sc.rob) if (e.seq == ex.rob_seq) { e.val = prod; break; }
                        }
                        break;
                    }
                    case OP_LODCALC: {
                        GradFields gf = calc_lod(a, b);
                        uint32_t res = uint32_t(gf.packed) << 17;
                        sc.grad_next = gf;
                        sc.grad_res = res;
                        sc.grad_wb_pending = true;
                        if (ex.rd != 0) {
                            for (auto& e : sc.rob) if (e.seq == ex.rob_seq) { e.val = res; break; }
                        }
                        break;
                    }
                    case OP_BEQ:
                    case OP_BNE:
                    case OP_BLT: {
                        bool taken = (ex.op == OP_BEQ) ? (a == b)
                                   : (ex.op == OP_BNE) ? (a != b) : (a < b);
                        uint32_t npc = taken ? ((ex.pc + uint32_t(ex.imm)) & 1023u) : ((ex.pc + 1u) & 1023u);
                        uint32_t rv = (taken ? (1u << 10) : 0u) | npc;
                        for (auto& e : sc.rob) if (e.seq == ex.rob_seq) { e.val = rv; break; }
                        if (taken) {
                            branch_taken_x = true;
                            branch_target_x = npc;
                        }
                        break;
                    }
                    case OP_JMP: {
                        uint32_t npc = uint32_t(ex.imm) & 1023u;
                        uint32_t rv = (1u << 10) | npc;
                        for (auto& e : sc.rob) if (e.seq == ex.rob_seq) { e.val = rv; break; }
                        branch_taken_x = true;
                        branch_target_x = npc;
                        break;
                    }
                    case OP_QPACK: {
                        sc.q[ex.rd][0] = uint16_t(a & 0xFFFFu);
                        sc.q[ex.rd][1] = uint16_t((a >> 16) & 0xFFFFu);
                        sc.q[ex.rd][2] = uint16_t(b & 0xFFFFu);
                        sc.q[ex.rd][3] = uint16_t((b >> 16) & 0xFFFFu);
                        qlane_set[ex.rd] = 0xFu;
                        qbusy_clear[ex.rd] = true;
                        uint32_t rv = a ^ b;
                        for (auto& e : sc.rob) if (e.seq == ex.rob_seq) { e.val = rv; break; }
                        break;
                    }
                    default: break;
                }
                if (ex.writes_scalar_w && ex.rd != 0) {
                    for (auto& e : sc.rob) if (e.seq == ex.rob_seq) { e.val = ex.res; break; }
                }
                next_t = ex;
            }
        }

        // Update W and T registers
        if (!pipe_stall_w) {
            sc.w_reg = stall_t ? PipeInst{} : sc.t_reg;
        }
        if (!stall_t) {
            sc.t_reg = next_t;
        }

        // Fetch into D if D is empty (note: cyc=1 fetches pc=0 directly into D so op0 is decoded at cyc=1!)
        if (!sc.d_reg.valid && !sc.fetch_halted) {
            uint32_t raw = sc.imem[sc.fetch_pc];
            PipeInst di;
            di.valid = true;
            di.pc = sc.fetch_pc;
            di.raw = raw;
            di.op = uint8_t(raw >> 26);
            uint8_t rdf = uint8_t((raw >> 22) & 0xFu);
            uint8_t raf = uint8_t((raw >> 18) & 0xFu);
            uint8_t rbf = uint8_t((raw >> 14) & 0xFu);
            bool dst_q = (di.op >= OP_QPACK && di.op <= OP_QMAD) || di.op == OP_QSAMPLE;
            bool src_q = (di.op >= OP_QADD && di.op <= OP_QREDUCE);
            di.rd = dst_q ? (rdf & 7u) : rdf;
            di.ra = src_q ? (raf & 7u) : raf;
            di.rb = src_q ? (rbf & 7u) : rbf;
            if (di.op == OP_ADDI) di.imm = sext12((raw >> 6) & 0xFFFu);
            else if (di.op == OP_SHLI || di.op == OP_SHRI) di.imm = int32_t((raw >> 6) & 0x1Fu);
            else if (di.op == OP_LUI) di.imm = int32_t((raw >> 6) & 0xFFFFu);
            else if (di.op >= OP_BEQ && di.op <= OP_BLT) di.imm = sext10((raw >> 4) & 0x3FFu);
            else if (di.op == OP_JMP) di.imm = int32_t(raw & 0x3FFu);
            if (di.op == OP_SAMPLE || di.op == OP_QSAMPLE) {
                di.surf = uint8_t((raw >> 16) & 3u);
                di.bias = uint8_t((raw >> 13) & 7u);
                di.mode = uint8_t((raw >> 11) & 3u);
            }
            di.writes_scalar_w = (di.op <= OP_LUI) && (di.rd != 0);
            sc.d_reg = di;
            sc.fetch_pc = (sc.fetch_pc + 1u) & 1023u;
        }

        // Decrement issue spacing counter (checked BEFORE decrement!)
        int cur_spacing = sc.issue_spacing;
        if (sc.issue_spacing > 0) --sc.issue_spacing;

        // Decode stage!
        bool can_issue_d = !stall_t && sc.d_reg.valid;
        bool stall_samp_this_cycle = false;
        if (branch_taken_x) {
            // Taken branch in X flushes D and redirects fetch_pc!
            sc.d_reg = PipeInst{};
            sc.fetch_pc = branch_target_x;
            sc.fetch_halted = false;
            can_issue_d = false;
            if (!stall_t) sc.x_reg = PipeInst{};
        } else if (can_issue_d) {
            const auto& di = sc.d_reg;
            if (di.op == OP_HALT) {
                // HALT stops fetching and drains earlier ops
                sc.fetch_halted = true;
                sc.d_reg = PipeInst{};
                sc.x_reg = PipeInst{};
                can_issue_d = false;
            } else {
                bool stall_d = false;
                if (rob_size_start >= 16) stall_d = true;

                // Scalar RAW / WAW checks against scoreboard
                auto check_sraw = [&](uint8_t r) {
                    if (r != 0 && ((sc.sb >> r) & 1u)) {
                        stall_d = true;
                        if ((ssb_start >> r) & 1u) stall_samp_this_cycle = true;
                    }
                };
                auto check_swaw = [&](uint8_t r) {
                    if (r != 0 && ((sc.sb >> r) & 1u)) {
                        stall_d = true;
                        if ((ssb_start >> r) & 1u) stall_samp_this_cycle = true;
                    }
                };
                auto check_awaw = [&](uint8_t r) {
                    check_swaw(r);
                    if (r != 0 && ((pipe_wmask_xt >> r) & 1u)) stall_d = true;
                };

                switch (di.op) {
                    case OP_ADD: case OP_SUB: case OP_AND: case OP_OR: case OP_XOR:
                        check_sraw(di.ra); check_sraw(di.rb); check_swaw(di.rd);
                        break;
                    case OP_ADDI: case OP_SHLI: case OP_SHRI:
                        check_sraw(di.ra); check_swaw(di.rd);
                        break;
                    case OP_LUI:
                        check_swaw(di.rd);
                        break;
                    case OP_MUL:
                        check_sraw(di.ra); check_sraw(di.rb); check_awaw(di.rd);
                        if (mul_stall) stall_d = true;
                        break;
                    case OP_LODCALC:
                        check_sraw(di.ra); check_sraw(di.rb); check_awaw(di.rd);
                        if (grad_busy_start) stall_d = true;
                        break;
                    case OP_BEQ: case OP_BNE: case OP_BLT:
                        check_sraw(di.ra); check_sraw(di.rb);
                        break;
                    case OP_JMP:
                        break;
                    case OP_QPACK:
                        check_sraw(di.ra); check_sraw(di.rb);
                        if (sc.qbusy[di.rd]) {
                            stall_d = true;
                            if ((qsb_start >> di.rd) & 1u) stall_samp_this_cycle = true;
                        }
                        break;
                    case OP_QADD: case OP_QMUL: case OP_QMAD:
                        if (vec_issue_start > 0 || vec_op_busy_start || red_stepper_busy_start) stall_d = true;
                        if (sc.qbusy[di.rd]) {
                            stall_d = true;
                            if ((qsb_start >> di.rd) & 1u) stall_samp_this_cycle = true;
                        }
                        if ((sc.qlane_ready[di.ra] & 1u) == 0) {
                            stall_d = true;
                            if ((qsb_start >> di.ra) & 1u) stall_samp_this_cycle = true;
                        }
                        if ((sc.qlane_ready[di.rb] & 1u) == 0) {
                            stall_d = true;
                            if ((qsb_start >> di.rb) & 1u) stall_samp_this_cycle = true;
                        }
                        break;
                    case OP_QREDUCE:
                        if (vec_issue_start > 0 || vec_op_busy_start || red_busy_start) stall_d = true;
                        if ((sc.qlane_ready[di.ra] & 1u) == 0) {
                            stall_d = true;
                            if ((qsb_start >> di.ra) & 1u) stall_samp_this_cycle = true;
                        }
                        check_awaw(di.rd);
                        break;
                    case OP_SAMPLE:
                        check_sraw(di.ra); check_awaw(di.rd);
                        if (grad_busy_start) stall_d = true;
                        if (cur_spacing > 0 || free_slot_start < 0) stall_d = true;
                        break;
                    case OP_QSAMPLE:
                        check_sraw(di.ra);
                        if (sc.qbusy[di.rd]) {
                            stall_d = true;
                            if ((qsb_start >> di.rd) & 1u) stall_samp_this_cycle = true;
                        }
                        if (grad_busy_start) stall_d = true;
                        if (cur_spacing > 0 || free_slot_start < 0) stall_d = true;
                        break;
                    case OP_FENCE:
                        if (fence_blocked_start) {
                            stall_d = true;
                            if (active_samp_start > 0) stall_samp_this_cycle = true;
                        }
                        break;
                    default: break;
                }

                if (!stall_d) {
                    PipeInst issued = di;
                    uint32_t seq = sc.next_rob_seq++;
                    issued.rob_seq = seq;
                    RobEntry re;
                    re.seq = seq;
                    re.done = false;
                    if (issued.op == OP_FENCE || (issued.op >= OP_BEQ && issued.op <= OP_JMP)) {
                        re.tag = 0;
                    } else if ((issued.op >= OP_QPACK && issued.op <= OP_QMAD) || issued.op == OP_QSAMPLE) {
                        re.tag = uint8_t(0xC0u | issued.rd);
                    } else {
                        re.tag = (issued.rd != 0) ? uint8_t(0x40u | issued.rd) : 0u;
                    }
                    if (issued.op == OP_FENCE) {
                        re.done = true;
                        re.retire_earliest = cur_cyc + 1;
                    }
                    sc.rob.push_back(re);

                    // Set scoreboards / launch units
                    if (issued.op == OP_MUL) {
                        if (issued.rd != 0) sc.sb |= uint16_t(1u << issued.rd);
                    } else if (issued.op == OP_LODCALC) {
                        if (issued.rd != 0) sc.sb |= uint16_t(1u << issued.rd);
                        sc.grad_busy = true;
                        sc.grad_rem = 0; // becomes wb_pending when X executes!
                        sc.grad_rd = issued.rd;
                        sc.grad_rob_seq = seq;
                    } else if (issued.op == OP_QPACK) {
                        sc.qbusy[issued.rd] = true;
                        sc.qlane_ready[issued.rd] = 0;
                    } else if (issued.op == OP_QADD || issued.op == OP_QMUL || issued.op == OP_QMAD) {
                        sc.qbusy[issued.rd] = true;
                        sc.qlane_ready[issued.rd] = 0;
                        sc.vec_issue_rem = 4;
                        sc.vec_op = ShaderCore::VecOp{};
                        sc.vec_op.valid = true;
                        sc.vec_op.op = issued.op;
                        sc.vec_op.qd = issued.rd;
                        sc.vec_op.qa = issued.ra;
                        sc.vec_op.qb = issued.rb;
                        sc.vec_op.lane = 0;
                        sc.vec_op.old_qd = sc.q[issued.rd];
                        sc.vec_op.rob_seq = seq;
                    } else if (issued.op == OP_QREDUCE) {
                        if (issued.rd != 0) sc.sb |= uint16_t(1u << issued.rd);
                        sc.vec_issue_rem = 4;
                        sc.red_busy = true;
                        sc.red_lane = 0;
                        sc.red_rem = 0;
                        sc.red_rd = issued.rd;
                        sc.red_qa = issued.ra;
                        sc.red_rob_seq = seq;
                    } else if (issued.op == OP_SAMPLE || issued.op == OP_QSAMPLE) {
                        int sl = sc.alloc_sample_slot();
                        issued.sample_slot = uint8_t(sl);
                        sc.slots[sl].valid = true;
                        sc.slots[sl].is_quad = (issued.op == OP_QSAMPLE);
                        sc.slots[sl].rd = issued.rd;
                        sc.slots[sl].lanes_done = 0;
                        sc.slots[sl].rob_seq = seq;
                        sc.issue_spacing = 1;
                        if (issued.op == OP_SAMPLE) {
                            if (issued.rd != 0) sc.sb |= uint16_t(1u << issued.rd);
                        } else {
                            sc.qbusy[issued.rd] = true;
                            sc.qlane_ready[issued.rd] = 0;
                        }
                    }
                    sc.x_reg = issued;
                    sc.d_reg = PipeInst{};
                } else {
                    sc.x_reg = PipeInst{};
                }
            }
        } else if (!stall_t) {
            sc.x_reg = PipeInst{};
        }

        // Apply end-of-cycle scoreboard clears (visible to Decode on NEXT cycle!)
        sc.sb &= uint16_t(~sb_to_clear);
        for (int q = 0; q < 8; ++q) {
            sc.qlane_ready[q] |= qlane_set[q];
            if (qbusy_clear[q]) sc.qbusy[q] = false;
        }

        // Update registered scoreboard pressure bit (sample-dependency stall with 1-cycle hold)
        if (stall_samp_this_cycle) {
            sc.pressure_hold = 2;
        } else if (sc.pressure_hold > 0) {
            --sc.pressure_hold;
        }
        sc.pressure_bit = (sc.pressure_hold > 0);

        // Check stream halt completion
        if (sc.fetch_halted && sc.rob.empty() && !sc.x_reg.valid && !sc.t_reg.valid && !sc.w_reg.valid && !sc.fence_blocked()) {
            sc.stream_done = true;
        }
    }

    if (overflow_this_cycle) {
        done = true;
        busy = false;
        return;
    }
    if (sh[0].stream_done && sh[1].stream_done) {
        done = true;
        busy = false;
        return;
    }
    if (cur_cyc >= CYCLE_LIMIT) {
        limit_hit = true;
        done = true;
        busy = false;
    }
}

void DeviceSim::run_to_completion() {
    busy = true;
    done = false;
    limit_hit = false;
    err = false;
    while (!done) {
        step_cycle();
    }
}

} // namespace texvp
