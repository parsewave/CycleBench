#include "sim.h"
#include <algorithm>
#include <array>
#include <climits>
#include <deque>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace {
constexpr int kCycleLimit = 262144;
constexpr std::uint32_t kFnvInit = 0x811c9dc5u;
constexpr int kInf = INT_MAX / 2;

std::uint32_t fnv_update(std::uint32_t h, std::uint8_t tag, std::uint32_t v) {
    h = (h ^ tag) * 0x01000193u;
    for (int i = 0; i < 4; ++i) h = (h ^ ((v >> (8 * i)) & 0xffu)) * 0x01000193u;
    return h;
}
int sign16(std::uint32_t x) {
    x &= 0xffffu;
    return x >= 0x8000u ? int(x) - 65536 : int(x);
}
int unpack2(int x) { return x >= 2 ? x - 4 : x; }

struct ConfigView {
    const std::array<std::uint32_t, 4>* surf;
    const std::array<std::array<std::uint32_t, 8>, 4>* zmask;
    const std::array<std::uint16_t, 8192>* ptmap;
    const std::array<bool, 8192>* custom;
};

struct BlockDesc {
    int surf = 0, mip = 0;
    int bx = 0, by = 0; // global block coordinates within mip
    int tx = 0, ty = 0;
    bool zero = false;
    int vtile = 0;
    int phys = 0;
    int addr = 0; // physical block address (17 bit)
    bool virt = false;
};
struct PassDesc {
    int mip = 0;
    std::vector<BlockDesc> blocks;
    std::vector<int> lane_mask; // per block: bit k set if lane k needs this block
};
struct SampleDesc {
    bool quad = false;
    int mode = 0, surf = 0, bias = 0, base_mip = 0, taps_used = 1;
    std::vector<PassDesc> passes;
};

BlockDesc make_block(const ConfigView& cfg, int surf, int mip, int xb, int yb) {
    BlockDesc b;
    b.surf = surf; b.mip = mip; b.bx = xb >> 2; b.by = yb >> 2; b.tx = xb >> 4; b.ty = yb >> 4;
    std::uint32_t sw = (*cfg.surf)[surf];
    b.virt = (sw & 1u) != 0;
    b.zero = (((*cfg.zmask)[surf][b.ty >> 1] >> (16 * (b.ty & 1) + b.tx)) & 1u) != 0;
    b.vtile = (surf << 11) | (mip << 8) | (b.ty << 4) | b.tx;
    if (!b.virt) b.phys = b.vtile;
    else if ((*cfg.custom)[b.vtile]) b.phys = (*cfg.ptmap)[b.vtile];
    else b.phys = (b.vtile ^ b.ty) & 0x1fff;
    b.addr = (b.phys << 4) | ((b.by & 3) << 2) | (b.bx & 3);
    return b;
}
int bound_coord(const ConfigView& cfg, int surf, int mip, int c) {
    int dim = 256 >> mip;
    bool clamp = (((*cfg.surf)[surf] >> 1) & 1u) != 0;
    if (clamp) return std::min(dim - 1, std::max(0, c));
    return c & (dim - 1);
}
int texel_value(const ConfigView& cfg, int surf, int mip, int xr, int yr) {
    int x = bound_coord(cfg, surf, mip, xr);
    int y = bound_coord(cfg, surf, mip, yr);
    BlockDesc b = make_block(cfg, surf, mip, x, y);
    if (b.zero) return 0;
    int p = 4 * (y & 3) + (x & 3);
    int w = p >> 2;
    std::uint32_t word = (std::uint32_t(((b.addr << 2) | w)) * 0x04010201u) + 0x13572468u;
    return int((word >> (8 * (p & 3))) & 255u);
}

struct TraceOp {
    bool halt = false;
    std::uint32_t word = 0;
    int op = 0, pc = 0, next_pc = 0;
    int scalar_dest = -1, quad_dest = -1;
    std::vector<int> scalar_srcs;
    std::vector<int> quad_srcs;
    bool grad_src = false, grad_dest = false;
    bool taken_branch = false;
    std::uint8_t tag = 0;
    std::uint32_t value = 0;
    std::shared_ptr<SampleDesc> sample;
};

struct FuncCore {
    const std::array<std::uint32_t, 1024>* imem = nullptr;
    ConfigView cfg{};
    int pc = 0;
    std::array<std::uint32_t, 16> r{};
    std::array<std::uint64_t, 8> q{};
    int grad = 1 << 11;
    bool finished = false;

    static int lane(std::uint64_t v, int k) { return int((v >> (16 * k)) & 0xffffu); }

    // Build one sample's functional result and its pass/block footprint.
    // Returns pixels[4], fills sample desc, sum for lane0 (ANISO unscaled).
    void build_sample(std::uint32_t uv, int surf, int bias, int mode, bool quad,
                      SampleDesc& desc, std::array<int, 4>& pixels, int& sum0) const {
        static const int recip[9] = {0, 256, 128, 85, 64, 51, 42, 36, 32};
        desc.quad = quad; desc.mode = mode; desc.surf = surf; desc.bias = bias;
        int u = int(uv & 0xfffu), v = int((uv >> 16) & 0xfffu);
        int taps_g = (grad >> 11) & 15;
        int dir_u = unpack2((grad >> 9) & 3), dir_v = unpack2((grad >> 7) & 3);
        int lod = (grad >> 4) & 7, lf = grad & 15;
        int m = std::min(7, lod + bias);
        desc.base_mip = m;
        int lanes = quad ? 4 : 1;
        auto origin = [&](int h, int k, int& ix, int& iy, int& fu, int& fv) {
            int U = u >> h, V = v >> h;
            ix = (U >> 4) + (k & 1); iy = (V >> 4) + (k >> 1); fu = U & 15; fv = V & 15;
        };
        auto bilin = [&](int h, int x, int y, int k) {
            int ix, iy, fu, fv; origin(h, k, ix, iy, fu, fv);
            (void)ix; (void)iy;
            int t00 = texel_value(cfg, surf, h, x, y);
            int t10 = texel_value(cfg, surf, h, x + 1, y);
            int t01 = texel_value(cfg, surf, h, x, y + 1);
            int t11 = texel_value(cfg, surf, h, x + 1, y + 1);
            return (16 - fu) * (16 - fv) * t00 + fu * (16 - fv) * t10 +
                   (16 - fu) * fv * t01 + fu * fv * t11;
        };
        auto add_pass = [&](int h, int tap_index) {
            PassDesc p; p.mip = h;
            std::map<std::pair<int, int>, int> seen;
            for (int k = 0; k < lanes; ++k) {
                int ix, iy, fu, fv; origin(h, k, ix, iy, fu, fv);
                int ox = ix, oy = iy;
                if (mode == 3) { ox += dir_u * tap_index; oy += dir_v * tap_index; }
                std::pair<int, int> tex[4];
                int ntex = 0;
                if (mode == 0) { tex[ntex++] = {ox, oy}; }
                else { tex[ntex++] = {ox, oy}; tex[ntex++] = {ox + 1, oy}; tex[ntex++] = {ox, oy + 1}; tex[ntex++] = {ox + 1, oy + 1}; }
                for (int i = 0; i < ntex; ++i) {
                    int xb = bound_coord(cfg, surf, h, tex[i].first);
                    int yb = bound_coord(cfg, surf, h, tex[i].second);
                    auto key = std::make_pair(xb >> 2, yb >> 2);
                    auto it = seen.find(key);
                    int bi;
                    if (it == seen.end()) {
                        bi = static_cast<int>(p.blocks.size());
                        seen[key] = bi;
                        p.blocks.push_back(make_block(cfg, surf, h, xb, yb));
                        p.lane_mask.push_back(0);
                    } else bi = it->second;
                    p.lane_mask[bi] |= (1 << k);
                }
            }
            desc.passes.push_back(std::move(p));
        };

        sum0 = 0;
        if (mode == 0 || mode == 1) {
            desc.taps_used = 1; add_pass(m, 0);
            for (int k = 0; k < 4; ++k) {
                int ix, iy, fu, fv; origin(m, k, ix, iy, fu, fv);
                pixels[k] = mode == 0 ? (texel_value(cfg, surf, m, ix, iy) << 8) : bilin(m, ix, iy, k);
            }
            sum0 = pixels[0];
        } else if (mode == 2) {
            add_pass(m, 0);
            bool two = !(lf == 0 || m == 7);
            if (two) add_pass(m + 1, 0);
            desc.taps_used = two ? 2 : 1;
            for (int k = 0; k < 4; ++k) {
                int ix, iy, fu, fv; origin(m, k, ix, iy, fu, fv);
                int p0 = bilin(m, ix, iy, k);
                if (!two) pixels[k] = p0;
                else {
                    int ix1, iy1, fu1, fv1; origin(m + 1, k, ix1, iy1, fu1, fv1);
                    int p1 = bilin(m + 1, ix1, iy1, k);
                    pixels[k] = ((16 - lf) * p0 + lf * p1) >> 4;
                }
            }
            sum0 = pixels[0];
        } else {
            desc.taps_used = taps_g;
            for (int j = 0; j < taps_g; ++j) add_pass(m, j);
            for (int k = 0; k < 4; ++k) {
                int ix, iy, fu, fv; origin(m, k, ix, iy, fu, fv);
                int sum = 0;
                for (int j = 0; j < taps_g; ++j) sum += bilin(m, ix + dir_u * j, iy + dir_v * j, k);
                pixels[k] = int((std::uint32_t(sum * recip[taps_g]) >> 8) & 0xffffu);
                if (k == 0) sum0 = sum;
            }
        }
    }

    TraceOp step() {
        TraceOp t;
        std::uint32_t w = (*imem)[pc & 1023];
        t.word = w; t.pc = pc; t.op = int(w >> 26);
        int op = t.op;
        int rd = int((w >> 22) & 15u), ra = int((w >> 18) & 15u), rb = int((w >> 14) & 15u);
        int nxt = (pc + 1) & 1023;
        auto set_scalar = [&](int idx, std::uint32_t val) {
            t.scalar_dest = idx;
            if (idx) {
                r[idx] = val;
                t.tag = std::uint8_t(0x40 | idx); t.value = val;
            } else { t.tag = 0; t.value = 0; }
        };
        auto set_quad = [&](int idx, std::uint64_t val) {
            t.quad_dest = idx; q[idx] = val;
            t.tag = std::uint8_t(0xc0 | idx);
            t.value = std::uint32_t((val >> 32) ^ val);
        };
        if (op == 23) { // HALT
            t.halt = true; finished = true; t.next_pc = pc; return t;
        }
        switch (op) {
            case 0: case 1: case 2: case 3: case 4: case 9: {
                t.scalar_srcs = {ra, rb};
                std::uint32_t a = r[ra], b = r[rb], val = 0;
                if (op == 0) val = a + b; else if (op == 1) val = a - b;
                else if (op == 2) val = a & b; else if (op == 3) val = a | b;
                else if (op == 4) val = a ^ b; else val = a * b;
                set_scalar(rd, val); break;
            }
            case 5: {
                t.scalar_srcs = {ra};
                int imm = int((w >> 6) & 0xfffu); if (imm >= 2048) imm -= 4096;
                set_scalar(rd, r[ra] + std::uint32_t(imm)); break;
            }
            case 6: case 7: {
                t.scalar_srcs = {ra};
                int n = int((w >> 6) & 31u);
                set_scalar(rd, op == 6 ? (r[ra] << n) : (r[ra] >> n)); break;
            }
            case 8: set_scalar(rd, ((w >> 6) & 0xffffu) << 16); break;
            case 10: {
                t.scalar_srcs = {ra, rb}; t.grad_dest = true;
                std::uint32_t A = r[ra], B = r[rb];
                int dudx = sign16(A), dvdx = sign16(A >> 16), dudy = sign16(B), dvdy = sign16(B >> 16);
                auto len = [](int a, int b) {
                    int aa = std::abs(a), bb = std::abs(b);
                    return std::max(aa, bb) + (std::min(aa, bb) >> 1);
                };
                int lx = len(dudx, dvdx), ly = len(dudy, dvdy);
                int major = std::max(lx, ly), minor = std::max(16, std::min(lx, ly));
                int lod = 0; while ((1 << (lod + 1)) <= (minor >> 4)) ++lod; lod = std::min(7, lod);
                int lf = (minor >> lod) & 15;
                int taps = std::min(8, std::max(1, (major + minor - 1) / minor));
                int gu = lx >= ly ? dudx : dudy, gv = lx >= ly ? dvdx : dvdy;
                int du = (gu > 0) - (gu < 0), dv = (gv > 0) - (gv < 0);
                int packed = (taps << 11) | ((du & 3) << 9) | ((dv & 3) << 7) | (lod << 4) | lf;
                grad = packed;
                set_scalar(rd, std::uint32_t(packed) << 17); break;
            }
            case 11: case 12: case 13: {
                t.scalar_srcs = {ra, rb};
                std::uint32_t a = r[ra], b = r[rb];
                bool taken = op == 11 ? (a == b) : op == 12 ? (a != b) : (a < b);
                int off = int((w >> 4) & 0x3ffu); if (off >= 512) off -= 1024;
                if (taken) nxt = (pc + off) & 1023;
                t.taken_branch = taken; t.tag = 0;
                t.value = (taken ? (1u << 10) : 0u) | std::uint32_t(nxt & 1023); break;
            }
            case 14:
                nxt = int(w & 0x3ffu); t.taken_branch = true; t.tag = 0;
                t.value = (1u << 10) | std::uint32_t(nxt); break;
            case 15: {
                t.scalar_srcs = {ra, rb};
                set_quad(rd & 7, (std::uint64_t(r[rb]) << 32) | r[ra]); break;
            }
            case 16: case 17: case 18: {
                int qd = rd & 7, qa = ra & 7, qb = rb & 7;
                t.quad_srcs = {qa, qb};
                if (op == 18) t.quad_srcs.push_back(qd);
                std::uint64_t A = q[qa], B = q[qb], O = q[qd], out = 0;
                for (int k = 0; k < 4; ++k) {
                    int la = lane(A, k), lb = lane(B, k), lo = lane(O, k), lv = 0;
                    if (op == 16) lv = la + lb; else if (op == 17) lv = la * lb; else lv = la * lb + lo;
                    out |= std::uint64_t(lv & 0xffff) << (16 * k);
                }
                set_quad(qd, out); break;
            }
            case 19: {
                int qa = ra & 7; t.quad_srcs = {qa};
                std::uint64_t A = q[qa];
                std::uint32_t val = (std::uint32_t((lane(A, 3) ^ lane(A, 2)) & 0xffff) << 16) |
                                     std::uint32_t((lane(A, 1) + lane(A, 0)) & 0xffff);
                set_scalar(rd, val); break;
            }
            case 20: case 21: {
                bool quad = op == 21;
                int surf = int((w >> 16) & 3u), bias = int((w >> 13) & 7u), mode = int((w >> 11) & 3u);
                t.scalar_srcs = {ra}; t.grad_src = true;
                auto desc = std::make_shared<SampleDesc>();
                std::array<int, 4> pixels{}; int sum0 = 0;
                build_sample(r[ra], surf, bias, mode, quad, *desc, pixels, sum0);
                t.sample = desc;
                if (!quad) {
                    std::uint32_t low = mode == 3 ? (std::uint32_t(sum0) & 0xffffffu)
                                                  : (std::uint32_t(pixels[0]) & 0xffffffu);
                    std::uint32_t val = (std::uint32_t(desc->taps_used & 15) << 28) |
                                        (std::uint32_t(desc->base_mip & 7) << 25) | low;
                    set_scalar(rd, val);
                } else {
                    std::uint64_t out = 0;
                    for (int k = 0; k < 4; ++k) out |= std::uint64_t(pixels[k] & 0xffff) << (16 * k);
                    set_quad(rd & 7, out);
                }
                break;
            }
            case 22: t.tag = 0; t.value = 0; break; // FENCE
            default: t.tag = 0; t.value = 0; break;
        }
        pc = nxt; t.next_pc = nxt;
        return t;
    }
};

// ---------------- Timing parameters (initial fitted estimates) ----------------
struct Params {
    int rob_size = 14;
    int sample_slots = 6;
    int qsample_link_duration = 1;
    int sample_link_duration = 1;
    int texture_fifo = 2;
    int sample_launch_delay = 2;   // decode -> pass can start
    int split_base = 2;            // pass start -> first block generated
    int split_gap = 1;             // per additional block
    int tile_split_extra = 0;      // added to split_base when >1 tile (fitted below as base add handled in code)
    int multi_tile_extra = 2;
    int tile_gen_extra = 1;
    int zero_latency = 6;          // block gen -> zero block ready
    int tlb_latency = 1;           // block gen -> translation decision
    int cache_port_service = 2;
    int cache_hit_latency = 7;     // port start -> block ready
    int cache_miss_service = 3;
    int miss_to_bank = 2;          // port start -> bank request available
    int bank_service = 15;
    int bank_latency = 13;         // bank start -> output available for return bus
    int walk_link = 1;
    int fill_base = 3;             // fanout start -> first requester ready
    int fill_per_req = 1;
    int blend_scalar_final = 1;   // lane occupancy of the pipelined blend unit
    int blend_quad_final = 4;
    int post_blend_scalar = 5;    // occupancy end -> sample completion
    int post_blend_quad = 4;
    int reply_latency = 3;
    int reply_lat_scalar = 6;
    int reply_lat_quad = 5;
    int post_trilin = 1;           // blocks ready -> next pass can start
    int post_aniso_scalar = 3;
    int post_aniso_quad = 9;
    int pass_credits = 6;
    int qs_burst_len = 8;
    int qs_burst_gap = 1;
    int qs_burst_reset_idle = 12;
    int pf_threshold = 2;
    int pf_spacing = 1;
    int pf_queue_max = 4;
};

// Completion (C) and scoreboard release (S) offsets from decode, per opcode.
void op_timing(int op, int& comp, int& s_scalar, int& s_quad_raw, int& s_quad_waw) {
    comp = 3; s_scalar = 1; s_quad_raw = 1; s_quad_waw = 1;
    if (op == 9) { comp = 3; s_scalar = 4; }
    else if (op == 10) { comp = 2; s_scalar = 3; }
    else if (op == 11 || op == 12 || op == 13 || op == 14) { comp = 1; }
    else if (op == 15) { comp = 1; s_quad_raw = 2; s_quad_waw = 2; }
    else if (op == 16) { comp = 5; s_quad_raw = 5; s_quad_waw = 6; }
    else if (op == 17 || op == 18) { comp = 6; s_quad_raw = 6; s_quad_waw = 7; }
    else if (op == 19) { comp = 6; s_scalar = 7; }
    else if (op == 22) { comp = 1; }
}

int cache_set_of(int a) {
    int s = ((a >> 8) & 1) << 5 | ((a >> 2) & 3) << 3 | ((a >> 4) & 1) << 2 | (a & 3);
    int x = ((a >> 12) & 7) << 3 | ((a >> 15) & 3) << 1 | ((a >> 9) & 1);
    return (s ^ x) & 63;
}
int cache_tag_of(int a) { return (((a >> 9) & 0xff) << 3) | ((a >> 5) & 7); }
int bank_of(int a) { return (a & 3) ^ ((a >> 4) & 3); }

// Tree-PLRU for N=16 (15 bits) and N=8 (7 bits), generic arrays via vector<int>.
struct TreePlru {
    int n = 0; std::vector<int> bits; // node i (1-based heap), bit=direction to victim child (0=left)
    void init(int n_) { n = n_; bits.assign(std::max(1, n), 0); }
    int victim() const {
        int node = 1;
        while (node < n) node = node * 2 + (bits[node] ? 1 : 0);
        return node - n;
    }
    void access(int idx) {
        int node = idx + n;
        while (node > 1) { int parent = node / 2; bits[parent] = (node % 2 == 0) ? 1 : 0; node = parent; }
    }
};

struct RobEntry {
    int completion = kInf;
    std::uint8_t tag = 0;
    std::uint32_t value = 0;
};

struct SampleObj {
    int stream = 0, entry = -1;
    std::shared_ptr<SampleDesc> desc;
    int scalar_dest = -1, quad_dest = -1;
    int decode_cycle = 0, launch_ready = 0;
    int cur_pass = 0;
    enum State { InFifo, Splitting, WaitBlocks, PostPass, WaitBlend, Blending, WaitAccum, Accumming, ReplyWait, Done } state = InFifo;
    int next_block = 0, next_block_time = 0;
    int blocks_ready = 0;
    int post_ready_time = 0, completion_time = kInf, all_ready_time = 0, slot_release_time = kInf;
    std::array<int, 4> lane_left{0, 0, 0, 0};
    std::array<int, 4> lane_ready_time{0, 0, 0, 0};
    int blend_lane = 0;
    bool slot_released = false;
    int pass_start = 0;
    int accum_done = 0;
    bool credit = false;
};
struct BlockJob {
    int sample = -1, pass = 0, stream = 0, block_idx = -1;
    bool prefetch = false;
    BlockDesc desc;
    enum State { Translating, WaitWalkSlot, WaitingWalk, TranslatedWait, InDemandFifo, InPrefetchQ, WaitMshr, WaitReady, Done } state = InDemandFifo;
    int trans_time = 0, ready_time = kInf, walk = -1, mshr = -1;
    int gen_time = 0;
};
struct Mshr {
    bool active = false;
    int addr = 0, mip = 0;
    std::vector<int> requesters;
    bool prefetch_only = true;
};
struct WalkObj {
    bool active = false;
    int vtile = 0, key = 0;
    enum Stage { DirLookup, DirMemWait, PageMemWait } stage = DirLookup;
    int ready_time = 0;
    std::vector<int> waiters;
};
struct BankReq {
    enum Kind { Fill, WalkDir, WalkPage } kind = Fill;
    int id = -1; // mshr or walk index
    int addr = 0, bank = 0, ready_time = 0, output_time = kInf;
    enum State { Queued, InBank, WaitOutput, InReturnQ, OnBus, Done } state = Queued;
};

struct SimResult {
    std::array<std::uint32_t, 2> ops{};
    std::array<std::uint32_t, 2> digests{kFnvInit, kFnvInit};
    struct Ck { std::uint32_t stream, index, cyc, digest; };
    std::vector<Ck> ckpts;
    bool limit = false, err = false;
};

struct Simulator {
    Params P;
    ConfigView cfg;
    const std::array<std::array<std::uint32_t, 1024>, 2>* imem;

    struct Stream {
        FuncCore core;
        bool has_cand = false, no_more = false;
        TraceOp cand;
        int fetch_ready = 2;
        std::vector<RobEntry> entries;
        int rob_head = 0;
        std::array<int, 16> scalar_clear{};
        std::array<int, 8> quad_raw{}, quad_waw{};
        std::array<std::array<int, 4>, 8> lane_ready{};
        int grad_clear = 0;
        int res_gradient = 0, res_vector = 0, res_reduce = 0;
        int outstanding_samples = 0;
        int sample_link_free = 0;
        std::deque<int> texture_fifo;
        std::deque<int> demand_fifo;
        int last_retire = 0, last_ckpt_cycle = 0, ckpt_idx = 0;
        std::map<int,int> wb_resv; // scalar writeback cycle -> entry index
        int qs_burst_count = 0, qs_last_start = -1000000;
    };
    std::array<Stream, 2> S;
    SimResult R;
    int cycle = 0;
    bool terminal = false, overflow_terminal = false;

    // Sampler / memory state
    std::vector<SampleObj> samples;
    std::vector<BlockJob> jobs;
    std::vector<Mshr> mshrs;
    std::vector<WalkObj> walks;
    std::vector<BankReq> bankreqs;
    int active_credits = 0;
    int ingress_rr = 0;
    // cache
    struct Way { bool valid = false; int tag = 0, addr = 0, rrpv = 0, mip = 0; };
    std::array<std::array<Way, 4>, 64> cache{};
    int cache_port_free = 0, cache_rr = 0;
    std::deque<int> prefetch_q;
    // TLB / dir cache
    struct TlbE { bool valid = false; int key = 0, val = 0; };
    std::array<TlbE, 16> tlb{}; TreePlru tlb_plru;
    std::array<TlbE, 8> dirc{}; TreePlru dir_plru;
    // banks / bus / fill / blend
    std::array<std::deque<int>, 4> bank_q;
    std::array<int, 4> bank_free{};
    std::deque<int> return_q;
    int bus_free = 0, bus_current = -1, bus_finish = 0;
    std::deque<int> fill_q;
    int fill_free = 0, fill_current = -1, fill_finish = 0, fill_start = 0;
    int blend_free = 0, blend_current = -1, blend_finish = 0, blend_rr = 0;
    int accum_free = 0;
    struct AccumJob { int sample = -1; int lanes_left = 0; int ready = 0; };
    std::deque<AccumJob> accum_jobs;

    // Prefetch history (issuance disabled in this revision of the model parameters)
    struct Hist { bool valid = false; int bx = 0, by = 0, sx = 0, sy = 0, conf = 0; };
    std::array<Hist, 16> hist{};
    struct ProbeItem { BlockDesc desc; int stream = 0; };
    std::deque<ProbeItem> probe_queue;
    int probe_next_cycle = 0;

    Simulator(ConfigView cfg_, const std::array<std::array<std::uint32_t, 1024>, 2>* imem_)
        : cfg(cfg_), imem(imem_) {
        tlb_plru.init(16); dir_plru.init(8);
        for (int s = 0; s < 2; ++s) {
            S[s].core.imem = &(*imem)[s];
            S[s].core.cfg = cfg;
            advance_candidate(s);
        }
    }
    void advance_candidate(int s) {
        Stream& st = S[s];
        if (st.core.finished) { st.has_cand = false; st.no_more = true; return; }
        TraceOp t = st.core.step();
        if (t.halt) { st.has_cand = false; st.no_more = true; return; }
        st.cand = std::move(t); st.has_cand = true;
    }
    bool stream_done(int s) const {
        const Stream& st = S[s];
        return st.no_more && st.rob_head >= static_cast<int>(st.entries.size());
    }

    // -------- cache / TLB helpers --------
    bool cache_lookup(int addr, int* set_out = nullptr) {
        int set = cache_set_of(addr), tag = cache_tag_of(addr);
        if (set_out) *set_out = set;
        for (auto& w : cache[set]) if (w.valid && w.tag == tag && w.addr == addr) {
            w.rrpv = 0; return true;
        }
        return false;
    }
    void cache_insert(int addr, int mip, bool pf_only = false) {
        int set = cache_set_of(addr), tag = cache_tag_of(addr);
        for (auto& w : cache[set]) if (w.valid && w.tag == tag && w.addr == addr) { w.rrpv = 0; w.mip = mip; return; }
        int victim = -1;
        for (int i = 0; i < 4; ++i) if (!cache[set][i].valid) { victim = i; break; }
        if (victim < 0) {
            while (true) {
                for (int i = 0; i < 4; ++i) if (cache[set][i].rrpv >= 3) { victim = i; break; }
                if (victim >= 0) break;
                for (auto& w : cache[set]) w.rrpv = std::min(3, w.rrpv + 1);
            }
        }
        Way& w = cache[set][victim];
        w.valid = true; w.tag = tag; w.addr = addr; w.mip = mip; w.rrpv = pf_only ? 3 : 2;
    }
    int tlb_lookup(int vtile) {
        for (int i = 0; i < 16; ++i) if (tlb[i].valid && tlb[i].key == vtile) { tlb_plru.access(i); return i; }
        return -1;
    }
    void tlb_insert(int vtile, int phys) {
        if (tlb_lookup(vtile) >= 0) return;
        int slot = -1;
        for (int i = 0; i < 16; ++i) if (!tlb[i].valid) { slot = i; break; }
        if (slot < 0) slot = tlb_plru.victim();
        tlb[slot].valid = true; tlb[slot].key = vtile; tlb[slot].val = phys; tlb_plru.access(slot);
    }
    int dir_lookup(int key) {
        for (int i = 0; i < 8; ++i) if (dirc[i].valid && dirc[i].key == key) { dir_plru.access(i); return i; }
        return -1;
    }
    void dir_insert(int key) {
        if (dir_lookup(key) >= 0) return;
        int slot = -1;
        for (int i = 0; i < 8; ++i) if (!dirc[i].valid) { slot = i; break; }
        if (slot < 0) slot = dir_plru.victim();
        dirc[slot].valid = true; dirc[slot].key = key; dirc[slot].val = key << 6; dir_plru.access(slot);
    }
    int active_walks() const { int n = 0; for (auto& w : walks) n += w.active ? 1 : 0; return n; }
    int active_mshrs() const { int n = 0; for (auto& m : mshrs) n += m.active ? 1 : 0; return n; }
    int find_mshr(int addr) const {
        for (int i = 0; i < static_cast<int>(mshrs.size()); ++i) if (mshrs[i].active && mshrs[i].addr == addr) return i;
        return -1;
    }
    void enqueue_bank(BankReq::Kind kind, int id, int addr, int ready) {
        BankReq rq; rq.kind = kind; rq.id = id; rq.addr = addr; rq.bank = bank_of(addr & 0x1ffff);
        rq.ready_time = ready;
        int idx = static_cast<int>(bankreqs.size()); bankreqs.push_back(rq);
        bank_q[rq.bank].push_back(idx);
    }

    void observe_prefetch(int stream, const BlockDesc& b) {
        int idx = (stream << 3) | (b.surf << 1) | (b.mip & 1);
        Hist& h = hist[idx];
        if (!h.valid) { h.valid = true; h.bx = b.bx; h.by = b.by; h.sx = 0; h.sy = 0; h.conf = 0; return; }
        int dx = b.bx - h.bx, dy = b.by - h.by;
        h.bx = b.bx; h.by = b.by;
        bool match = (dx == h.sx && dy == h.sy && (dx || dy));
        if (match) {
            h.conf = std::min(3, h.conf + 1);
            if (h.conf >= P.pf_threshold && static_cast<int>(probe_queue.size()) < P.pf_queue_max) {
                int tx = bound_coord(cfg, b.surf, b.mip, (b.bx + h.sx) * 4);
                int ty = bound_coord(cfg, b.surf, b.mip, (b.by + h.sy) * 4);
                ProbeItem pi; pi.desc = make_block(cfg, b.surf, b.mip, tx, ty); pi.stream = stream;
                probe_queue.push_back(pi);
                if (b.mip < 7 && static_cast<int>(probe_queue.size()) < P.pf_queue_max) {
                    int pbx = pi.desc.bx >> 1, pby = pi.desc.by >> 1;
                    ProbeItem pp; pp.desc = make_block(cfg, b.surf, b.mip + 1, pbx * 4, pby * 4); pp.stream = stream;
                    probe_queue.push_back(pp);
                }
            }
        } else if (h.conf == 0) {
            h.sx = dx; h.sy = dy; h.conf = (dx || dy) ? 1 : 0;
        } else {
            h.conf -= 1;
        }
    }

    // Issue at most one prefetch probe per spacing interval.
    void issue_probe() {
        if (probe_queue.empty() || cycle < probe_next_cycle) return;
        ProbeItem pi = probe_queue.front(); probe_queue.pop_front();
        probe_next_cycle = cycle + P.pf_spacing;
        if (pi.desc.zero) return;
        BlockJob j; j.sample = -1; j.stream = pi.stream; j.prefetch = true; j.desc = pi.desc; j.gen_time = cycle;
        int jid = static_cast<int>(jobs.size());
        if (pi.desc.virt) {
            j.state = BlockJob::Translating; j.trans_time = cycle + P.tlb_latency;
            jobs.push_back(j);
        } else {
            j.state = BlockJob::InPrefetchQ;
            jobs.push_back(j);
            prefetch_q.push_back(jid);
        }
    }

    // -------- per-cycle sampler processing --------
    void check_pass_ready(SampleObj& so) {
        int need = static_cast<int>(so.desc->passes[so.cur_pass].blocks.size());
        if (so.blocks_ready >= need && so.credit) {
            so.credit = false; active_credits--;
            bool fin = so.cur_pass + 1 >= static_cast<int>(so.desc->passes.size());
            if (fin && so.desc->mode == 3) {
            }
        }
        if (so.state != SampleObj::WaitBlocks) return;
        bool final_pass = so.cur_pass + 1 >= static_cast<int>(so.desc->passes.size());
        if (final_pass) {
            if (so.lane_left[0] <= 0) so.state = SampleObj::WaitBlend;
        } else if (so.blocks_ready >= need) {
            so.all_ready_time = cycle;
            so.state = SampleObj::PostPass;
            if (so.desc->mode == 3) {
                so.post_ready_time = cycle + (so.desc->quad ? P.post_aniso_quad : P.post_aniso_scalar);
                {
                    AccumJob aj; aj.sample = int(&so - &samples[0]); aj.lanes_left = so.desc->quad ? 4 : 1; aj.ready = cycle;
                    accum_jobs.push_back(aj);
                }
            } else {
                so.post_ready_time = cycle + P.post_trilin;
            }
        }
        if (so.blocks_ready >= need) so.all_ready_time = cycle;
    }
    void mark_block_ready(int job_id) {
        BlockJob& j = jobs[job_id];
        j.state = BlockJob::Done;
        if (j.sample >= 0) {
            SampleObj& so = samples[j.sample];
            if (so.cur_pass == j.pass) {
                so.blocks_ready++;
                if (j.block_idx >= 0) {
                    int mask = so.desc->passes[so.cur_pass].lane_mask[j.block_idx];
                    for (int l = 0; l < 4; ++l) if (mask & (1 << l)) {
                        if (so.lane_left[l] > 0) { so.lane_left[l]--; so.lane_ready_time[l] = cycle; }
                    }
                }
                check_pass_ready(so);
            }
        }
    }

    void finish_walk_return(int walk_id, bool is_dir) {
        WalkObj& w = walks[walk_id];
        if (is_dir) {
            dir_insert(w.key);
            // page entry read
            int addr = 0x10000 | w.vtile;
            enqueue_bank(BankReq::WalkPage, walk_id, addr, cycle + P.walk_link);
            w.stage = WalkObj::PageMemWait;
        } else {
            // Determine mapped phys from any waiter descriptor (all share vtile)
            int phys = (w.vtile ^ ((w.vtile >> 4) & 15)) & 0x1fff;
            if (!w.waiters.empty()) phys = jobs[w.waiters[0]].desc.phys;
            tlb_insert(w.vtile, phys);
            for (int jid : w.waiters) {
                jobs[jid].state = BlockJob::TranslatedWait;
                jobs[jid].trans_time = cycle;
            }
            w.waiters.clear(); w.active = false;
        }
    }

    void sampler_completions() {
        issue_probe();
        // Bank outputs ready -> return queue
        for (int i = 0; i < static_cast<int>(bankreqs.size()); ++i) {
            BankReq& rq = bankreqs[i];
            if (rq.state == BankReq::WaitOutput && rq.output_time <= cycle) {
                rq.state = BankReq::InReturnQ; return_q.push_back(i);
            }
        }
        // Return bus completion
        if (bus_current >= 0 && cycle >= bus_finish &&
            !(bankreqs[bus_current].kind == BankReq::Fill && static_cast<int>(fill_q.size()) >= 4)) {
            BankReq& rq = bankreqs[bus_current];
            rq.state = BankReq::Done;
            if (rq.kind == BankReq::Fill) fill_q.push_back(rq.id);
            else finish_walk_return(rq.id, rq.kind == BankReq::WalkDir);
            bus_current = -1;
        }
        // Fill fanout completion: cache insertion at finish
        if (fill_current >= 0 && cycle >= fill_finish) {
            Mshr& m = mshrs[fill_current];
            cache_insert(m.addr, m.mip, m.prefetch_only);
            m.active = false; m.requesters.clear();
            fill_current = -1;
        }
        // Block ready events
        for (int i = 0; i < static_cast<int>(jobs.size()); ++i) {
            if (jobs[i].state == BlockJob::WaitReady && jobs[i].ready_time <= cycle) mark_block_ready(i);
        }
        // Post-pass timers -> recirculation ready (state stays PostPass, pass start checks time)
        // Sample completions
        for (auto& so : samples) {
            if (so.state == SampleObj::ReplyWait && so.completion_time <= cycle) {
                so.state = SampleObj::Done;
                Stream& st = S[so.stream];
                if (so.entry >= 0 && so.entry < static_cast<int>(st.entries.size()))
                    st.entries[so.entry].completion = cycle;
                if (so.scalar_dest >= 1) st.scalar_clear[so.scalar_dest] = cycle + 1;
                if (so.quad_dest >= 0) {
                    st.quad_raw[so.quad_dest] = cycle + 1;
                    st.quad_waw[so.quad_dest] = cycle + 1;
                    for (int k = 0; k < 4; ++k) st.lane_ready[so.quad_dest][k] = cycle;
                }
            }
        }
        for (auto& so : samples) {
            if (!so.slot_released && so.slot_release_time <= cycle) {
                so.slot_released = true;
                S[so.stream].outstanding_samples--;
            }
        }
        for (int i = 0; i < static_cast<int>(jobs.size()); ++i) {
            BlockJob& j = jobs[i];
            if (j.state == BlockJob::Translating && j.trans_time <= cycle) {
                if (tlb_lookup(j.desc.vtile) >= 0) {
                    j.state = BlockJob::TranslatedWait; j.trans_time = cycle + 1;
                } else if (j.prefetch) {
                    j.state = BlockJob::Done;
                } else {
                    int found = -1;
                    for (int wi = 0; wi < static_cast<int>(walks.size()); ++wi)
                        if (walks[wi].active && walks[wi].vtile == j.desc.vtile) { found = wi; break; }
                    if (found >= 0) { walks[found].waiters.push_back(i); j.state = BlockJob::WaitingWalk; j.walk = found; }
                    else if (active_walks() < 4) {
                        WalkObj w; w.active = true; w.vtile = j.desc.vtile;
                        w.key = (j.desc.surf << 5) | (j.desc.mip << 2) | (j.desc.ty >> 2);
                        w.stage = WalkObj::DirLookup; w.ready_time = cycle;
                        w.waiters.push_back(i);
                        walks.push_back(w);
                        j.state = BlockJob::WaitingWalk; j.walk = static_cast<int>(walks.size()) - 1;
                    } else { j.state = BlockJob::WaitWalkSlot; }
                }
            } else if (j.state == BlockJob::WaitWalkSlot) {
                // retry as a fresh translation decision next cycle
                j.state = BlockJob::Translating; j.trans_time = cycle + 1;
            }
            if (j.state == BlockJob::TranslatedWait && j.trans_time <= cycle) {
                if (j.prefetch) { j.state = BlockJob::InPrefetchQ; prefetch_q.push_back(i); }
                else if (static_cast<int>(S[j.stream].demand_fifo.size()) < 4) {
                    j.state = BlockJob::InDemandFifo; S[j.stream].demand_fifo.push_back(i);
                    observe_prefetch(j.stream, j.desc);
                }
            }
        }
        // Walk directory lookups and translation decisions
        for (auto& w : walks) {
            if (w.active && w.stage == WalkObj::DirLookup && w.ready_time <= cycle) {
                if (dir_lookup(w.key) >= 0) {
                    int addr = 0x10000 | w.vtile;
                    int wid = int(&w - &walks[0]);
                    enqueue_bank(BankReq::WalkPage, wid, addr, cycle + P.walk_link);
                    w.stage = WalkObj::PageMemWait;
                } else {
                    int addr = 0x18000 | w.key;
                    int wid = int(&w - &walks[0]);
                    enqueue_bank(BankReq::WalkDir, wid, addr, cycle + P.walk_link);
                    w.stage = WalkObj::DirMemWait;
                }
            }
        }
    }

    void start_servers() {
        // Banks
        for (int b = 0; b < 4; ++b) {
            if (cycle < bank_free[b]) continue;
            while (!bank_q[b].empty()) {
                int rid = bank_q[b].front();
                BankReq& rq = bankreqs[rid];
                if (rq.ready_time > cycle) break;
                bank_q[b].pop_front();
                rq.state = BankReq::WaitOutput;
                rq.output_time = cycle + P.bank_latency;
                bank_free[b] = cycle + P.bank_service;
                break;
            }
        }
        // Return bus
        if (bus_current < 0 && cycle >= bus_free && !return_q.empty()) {
            int rid = return_q.front(); return_q.pop_front();
            bus_current = rid;
            int dur = bankreqs[rid].kind == BankReq::Fill ? 2 : 1;
            bus_finish = cycle + dur; bus_free = bus_finish;
            bankreqs[rid].state = BankReq::OnBus;
        }
        // Fill fanout
        if (fill_current < 0 && cycle >= fill_free && !fill_q.empty()) {
            int mid = fill_q.front(); fill_q.pop_front();
            fill_current = mid;
            fill_start = cycle;
            Mshr& m = mshrs[mid];
            int last = cycle + P.fill_base;
            for (int k = 0; k < static_cast<int>(m.requesters.size()); ++k) {
                int jid = m.requesters[k];
                jobs[jid].ready_time = cycle + P.fill_base + k * P.fill_per_req;
                jobs[jid].state = BlockJob::WaitReady;
                last = jobs[jid].ready_time;
            }
            fill_finish = std::max(cycle + 1, last);
            fill_free = fill_finish + 1;
        }
        // Cache port: try streams in round-robin order, then prefetch
        if (cycle >= cache_port_free) {
            bool started = false;
            for (int attempt = 0; attempt < 2 && !started; ++attempt) {
                int s = (cache_rr + attempt) % 2;
                if (S[s].demand_fifo.empty()) continue;
                int jid = S[s].demand_fifo.front();
                started = cache_port_try(jid, false);
                if (started) { S[s].demand_fifo.pop_front(); cache_rr = s + 1; }
            }
            if (!started && !prefetch_q.empty()) {
                int jid = prefetch_q.front();
                if (cache_port_try(jid, true)) prefetch_q.pop_front();
            }
        }
        // Blend: lane-level server, in-order lanes per sample.
        if (cycle >= blend_free && !accum_jobs.empty()) {
            // peek final-blend readiness: serve accum if no final lane is ready older
            bool final_ready = false; int final_ready_time = kInf;
            for (int i = 0; i < static_cast<int>(samples.size()); ++i) {
                SampleObj& t = samples[i];
                if (t.state != SampleObj::WaitBlend && t.state != SampleObj::Blending) continue;
                int lanes = t.desc->quad ? 4 : 1;
                if (t.blend_lane >= lanes) continue;
                if (t.lane_left[t.blend_lane] > 0) continue;
                if (t.lane_ready_time[t.blend_lane] > cycle) continue;
                final_ready = true; final_ready_time = std::min(final_ready_time, t.lane_ready_time[t.blend_lane]);
            }
            if (!final_ready || accum_jobs.front().ready <= final_ready_time) {
                blend_free = cycle + 2 + (accum_jobs.front().lanes_left == 4 ? 1 : 0);
                if (--accum_jobs.front().lanes_left <= 0) accum_jobs.pop_front();
            }
        }
        if (cycle >= blend_free) {
            int best = -1, best_key = kInf, best_pref = 0;
            for (int i = 0; i < static_cast<int>(samples.size()); ++i) {
                SampleObj& t = samples[i];
                if (t.state != SampleObj::WaitBlend && t.state != SampleObj::Blending) continue;
                int lanes = t.desc->quad ? 4 : 1;
                if (t.blend_lane >= lanes) continue;
                if (t.lane_left[t.blend_lane] > 0) continue;
                if (t.lane_ready_time[t.blend_lane] > cycle) continue;
                int pref = (t.stream == (blend_rr & 1)) ? 0 : 1;
                int key = t.lane_ready_time[0] * 8 + t.blend_lane;
                if (best < 0 || pref < best_pref || (pref == best_pref && key < best_key)) {
                    best = i; best_key = key; best_pref = pref;
                }
            }
            if (best >= 0) {
                SampleObj& so = samples[best];
                so.state = SampleObj::Blending;
                blend_free = cycle + (so.desc->mode == 3 ? 2 : 1);
                int lanes = so.desc->quad ? 4 : 1;
                so.blend_lane++;
                if (so.blend_lane >= lanes) {
                    so.state = SampleObj::ReplyWait;
                    int rlat = so.desc->quad ? P.reply_lat_quad : P.reply_lat_scalar;
                    if (so.desc->mode == 3 && so.desc->quad) rlat -= 3;
                    so.completion_time = cycle + rlat;
                    so.slot_release_time = so.completion_time + 1;
                    if (so.scalar_dest >= 1) {
                        Stream& stw = S[so.stream];
                        auto itw = stw.wb_resv.find(so.completion_time);
                        if (itw == stw.wb_resv.end()) stw.wb_resv[so.completion_time] = so.entry;
                        else {
                            so.completion_time += 1;
                            so.slot_release_time += 1;
                            if (!stw.wb_resv.count(so.completion_time)) stw.wb_resv[so.completion_time] = so.entry;
                        }
                    }
                    blend_rr = so.stream + 1;
                }
            }
        }
        // Pass starts (ingress): one per cycle, round robin among s0 new, s1 new, recirc
        if (active_credits < P.pass_credits) {
            for (int attempt = 0; attempt < 3; ++attempt) {
                int src = (ingress_rr + attempt) % 3;
                int sid = -1; bool recirc = false;
                if (src < 2) {
                    Stream& st = S[src];
                    if (!st.texture_fifo.empty()) {
                        int cand = st.texture_fifo.front();
                        if (samples[cand].launch_ready <= cycle && st.sample_link_free <= cycle) { sid = cand; }
                    }
                } else {
                    recirc = true;
                    for (int i = 0; i < static_cast<int>(samples.size()); ++i) {
                        if (samples[i].state == SampleObj::PostPass && samples[i].post_ready_time <= cycle) { sid = i; break; }
                    }
                }
                if (sid >= 0) {
                    SampleObj& so = samples[sid];
                    if (!recirc) {
                        S[so.stream].texture_fifo.pop_front();
                        int linkdur = so.desc->quad ? P.qsample_link_duration : P.sample_link_duration;
                        if (so.desc->quad) {
                            Stream& stq = S[so.stream];
                            if (cycle - stq.qs_last_start > P.qs_burst_reset_idle) stq.qs_burst_count = 0;
                            stq.qs_last_start = cycle;
                            if (++stq.qs_burst_count >= P.qs_burst_len) {
                                stq.qs_burst_count = 0;
                                linkdur = P.qs_burst_gap;
                            }
                        }
                        S[so.stream].sample_link_free = cycle + linkdur;
                    }
                    else so.cur_pass++;
                    so.state = SampleObj::Splitting;
                    so.blocks_ready = 0; so.next_block = 0;
                    so.blend_lane = 0;
                    so.lane_left = {0, 0, 0, 0};
                    for (int m : so.desc->passes[so.cur_pass].lane_mask)
                        for (int l = 0; l < 4; ++l) if (m & (1 << l)) so.lane_left[l]++;
                    std::set<int> tiles, bxs, bys;
                    for (auto& b : so.desc->passes[so.cur_pass].blocks) { tiles.insert(b.vtile); bxs.insert(b.bx); bys.insert(b.by); }
                    int split_extra = (bxs.size() > 1 ? 1 : 0) + (bys.size() > 1 ? 1 : 0);
                    so.next_block_time = cycle + P.split_base + split_extra +
                                         (tiles.size() > 1 ? P.multi_tile_extra : 0);
                    so.pass_start = cycle;
                    so.credit = true; active_credits++;
                    ingress_rr = src + 1;
                    break;
                }
            }
        }
        // Splitting: generate due blocks (single shared splitter: 1 block/cycle)
        bool split_used = false;
        for (int i = 0; i < static_cast<int>(samples.size()); ++i) {
            if (split_used) break;
            SampleObj& so = samples[i];
            if (so.state != SampleObj::Splitting) continue;
            const PassDesc& pd = so.desc->passes[so.cur_pass];
            while (!split_used && so.next_block < static_cast<int>(pd.blocks.size()) && so.next_block_time <= cycle) {
                const BlockDesc& bd = pd.blocks[so.next_block];
                // demand fifo space gates direct blocks; translated blocks queue in translation path
                if (!bd.zero && !bd.virt && static_cast<int>(S[so.stream].demand_fifo.size()) >= 4) break;
                BlockJob j; j.sample = i; j.pass = so.cur_pass; j.stream = so.stream; j.desc = bd; j.gen_time = cycle; j.block_idx = so.next_block;
                int jid = static_cast<int>(jobs.size());
                if (bd.zero) {
                    j.state = BlockJob::WaitReady; j.ready_time = cycle + P.zero_latency;
                    jobs.push_back(j);
                } else if (bd.virt) {
                    j.state = BlockJob::Translating; j.trans_time = cycle + P.tlb_latency;
                    jobs.push_back(j);
                } else {
                    j.state = BlockJob::InDemandFifo;
                    jobs.push_back(j);
                    S[so.stream].demand_fifo.push_back(jid);
                    observe_prefetch(so.stream, bd);
                }
                so.next_block++;
                split_used = true;
                so.next_block_time += P.split_gap;
                if (so.next_block < static_cast<int>(pd.blocks.size()) &&
                    pd.blocks[so.next_block].vtile != bd.vtile)
                    so.next_block_time += P.tile_gen_extra;
            }
            if (so.next_block >= static_cast<int>(pd.blocks.size())) {
                so.state = SampleObj::WaitBlocks;
                check_pass_ready(so);
            }
        }
    }

    bool cache_port_try(int jid, bool is_prefetch) {
        BlockJob& j = jobs[jid];
        int addr = j.desc.addr;
        if (cache_lookup(addr)) {
            cache_port_free = cycle + P.cache_port_service;
            if (is_prefetch) { j.state = BlockJob::Done; }
            else { j.state = BlockJob::WaitReady; j.ready_time = cycle + P.cache_hit_latency; }
            return true;
        }
        int mid = find_mshr(addr);
        if (mid >= 0) {
            Mshr& m = mshrs[mid];
            if (!is_prefetch && static_cast<int>(m.requesters.size()) >= 4) return false;
            cache_port_free = cycle + P.cache_miss_service;
            if (!is_prefetch) {
                m.prefetch_only = false; j.mshr = mid;
                if (fill_current == mid) {
                    int k = static_cast<int>(m.requesters.size());
                    m.requesters.push_back(jid);
                    j.state = BlockJob::WaitReady;
                    j.ready_time = std::max(cycle + 1, fill_start + P.fill_base + k * P.fill_per_req);
                    if (j.ready_time > fill_finish) { fill_finish = j.ready_time; fill_free = fill_finish + 1; }
                } else {
                    m.requesters.push_back(jid); j.state = BlockJob::WaitMshr;
                }
            } else j.state = BlockJob::Done;
            return true;
        }
        if (active_mshrs() >= 8) return false;
        if (static_cast<int>(bank_q[bank_of(addr & 0x1ffff)].size()) >= 4) return false;
        Mshr m; m.active = true; m.addr = addr; m.mip = j.desc.mip; m.prefetch_only = is_prefetch;
        if (!is_prefetch) m.requesters.push_back(jid);
        mshrs.push_back(m);
        mid = static_cast<int>(mshrs.size()) - 1;
        if (!is_prefetch) { jobs[jid].state = BlockJob::WaitMshr; jobs[jid].mshr = mid; }
        else jobs[jid].state = BlockJob::Done;
        enqueue_bank(BankReq::Fill, mid, addr, cycle + P.miss_to_bank);
        cache_port_free = cycle + P.cache_miss_service;
        return true;
    }


    // Reserve the scalar writeback port for an entry. A LODCALC writes from
    // the texture stage (decode+2) and wins over a normal writer scheduled in
    // the same cycle, delaying that writer by one cycle. Other writers that
    // find their writeback cycle already reserved delay themselves.
    bool reserve_wb(int s, int entry_idx, int desired, bool is_lod) {
        Stream& st = S[s];
        int cur = desired;
        for (int guard = 0; guard < 8; ++guard) {
            auto it = st.wb_resv.find(cur);
            if (it == st.wb_resv.end()) { st.wb_resv[cur] = entry_idx; return false; }
            int other = it->second;
            if (other == entry_idx) return false;
            if (is_lod) {
                // Delay the previously reserved writer by one cycle.
                st.entries[other].completion += 1;
                st.wb_resv.erase(it);
                // Re-reserve the delayed writer at cur+1 (it is the older op;
                // if occupied there, push that occupant in turn via loop on a
                // fresh call pattern: simply place it at the next free cycle).
                int nc = cur + 1;
                while (st.wb_resv.count(nc) && st.wb_resv[nc] != other) {
                    int occ = st.wb_resv[nc];
                    st.entries[occ].completion += 1;
                    st.wb_resv.erase(nc);
                    st.wb_resv[nc + 1] = occ; // may overwrite-check handled next iterations rarely
                    nc++;
                    if (nc > cur + 4) break;
                }
                st.wb_resv[cur + 1] = other;
                st.wb_resv[cur] = entry_idx;
                return true;
            } else {
                st.entries[entry_idx].completion += 1;
                cur += 1;
            }
        }
        st.wb_resv[cur] = entry_idx;
        return false;
    }

    // -------- stream decode / retire --------
    bool try_decode(int s) {
        Stream& st = S[s];
        if (!st.has_cand || cycle < st.fetch_ready) return false;
        const TraceOp& t = st.cand;
        int occupancy = static_cast<int>(st.entries.size()) - st.rob_head;
        if (occupancy >= P.rob_size) return false;
        if (t.op == 22) { // FENCE: wait for all prior decoded work to complete
            for (int i = st.rob_head; i < static_cast<int>(st.entries.size()); ++i)
                if (st.entries[i].completion > cycle) return false;
            if (st.outstanding_samples > 0) return false;
        }
        for (int r : t.scalar_srcs) if (r >= 1 && st.scalar_clear[r] > cycle) return false;
        for (int qq : t.quad_srcs) if (st.quad_raw[qq] > cycle) return false;
        if (t.grad_src && st.grad_clear > cycle) return false;
        if (t.scalar_dest >= 1 && st.scalar_clear[t.scalar_dest] > cycle) return false;
        if (t.quad_dest >= 0 && st.quad_waw[t.quad_dest] > cycle) return false;
        if (t.grad_dest && st.grad_clear > cycle) return false;
        if (t.op == 10 && st.res_gradient > cycle) return false;
        if ((t.op == 16 || t.op == 17 || t.op == 18) && st.res_vector > cycle) return false;
        if (t.op == 19 && st.res_reduce > cycle) return false;
        bool is_sample = t.op == 20 || t.op == 21;
        if (is_sample) {
            if (st.outstanding_samples >= P.sample_slots) return false;
            if (static_cast<int>(st.texture_fifo.size()) >= P.texture_fifo) return false;
        }
        // Decode succeeds.
        int entry_idx = static_cast<int>(st.entries.size());
        RobEntry e; e.tag = t.tag; e.value = t.value;
        int comp, ss, sqr, sqw; op_timing(t.op, comp, ss, sqr, sqw);
        if (!is_sample) e.completion = cycle + comp;
        st.entries.push_back(e);
        bool wb_bubble = false;
        if (!is_sample && t.scalar_dest >= 1) {
            int wb = cycle + (t.op == 10 ? 2 : t.op == 19 ? 6 : 3);
            wb_bubble = reserve_wb(s, entry_idx, wb, t.op == 10);
        }
        if (t.op == 10) st.res_gradient = cycle + 3;
        if (t.op == 16 || t.op == 17 || t.op == 18) st.res_vector = cycle + 5;
        if (t.op == 19) st.res_reduce = cycle + 7;
        if (t.grad_dest) st.grad_clear = cycle + 3;
        if (!is_sample) {
            if (t.scalar_dest >= 1) st.scalar_clear[t.scalar_dest] = cycle + ss;
            if (t.quad_dest >= 0) {
                st.quad_raw[t.quad_dest] = cycle + sqr;
                st.quad_waw[t.quad_dest] = cycle + sqw;
                for (int k = 0; k < 4; ++k) st.lane_ready[t.quad_dest][k] = cycle + comp;
            }
        } else {
            SampleObj so;
            so.stream = s; so.entry = entry_idx; so.desc = t.sample;
            so.scalar_dest = t.scalar_dest; so.quad_dest = t.quad_dest;
            so.decode_cycle = cycle; so.launch_ready = cycle + P.sample_launch_delay;
            if (so.scalar_dest >= 1) st.scalar_clear[so.scalar_dest] = kInf;
            if (so.quad_dest >= 0) { st.quad_raw[so.quad_dest] = kInf; st.quad_waw[so.quad_dest] = kInf; }
            int sid = static_cast<int>(samples.size());
            samples.push_back(std::move(so));
            st.texture_fifo.push_back(sid);
            st.outstanding_samples++;
        }
        st.fetch_ready = cycle + (t.taken_branch ? 2 : 1) + (wb_bubble ? 1 : 0);
        advance_candidate(s);
        return true;
    }

    // Retire at most one op for a stream this cycle. Returns true if retired a checkpoint op.
    bool try_retire(int s, bool& made_ckpt, SimResult::Ck& ck) {
        made_ckpt = false;
        Stream& st = S[s];
        if (st.last_retire >= cycle) return false;
        if (st.rob_head >= static_cast<int>(st.entries.size())) return false;
        const RobEntry& e = st.entries[st.rob_head];
        if (e.completion > cycle) return false;
        st.rob_head++;
        st.last_retire = cycle;
        R.ops[s]++;
        R.digests[s] = fnv_update(R.digests[s], e.tag, e.value);
        if (R.ops[s] % 128 == 0) {
            made_ckpt = true;
            ck.stream = std::uint32_t(s); ck.index = std::uint32_t(st.ckpt_idx++);
            ck.cyc = std::uint32_t(cycle - st.last_ckpt_cycle);
            ck.digest = R.digests[s];
            st.last_ckpt_cycle = cycle;
        }
        return true;
    }

    SimResult run() {
        for (cycle = 1; cycle <= kCycleLimit; ++cycle) {
            sampler_completions();
            // retire both streams (stream order within a cycle)
            bool overflow = false;
            for (int s = 0; s < 2; ++s) {
                bool made = false; SimResult::Ck ck{};
                if (try_retire(s, made, ck) && made) {
                    if (static_cast<int>(R.ckpts.size()) < 1024) R.ckpts.push_back(ck);
                    else overflow = true;
                }
            }
            if (overflow) { R.err = true; terminal = true; break; }
            if (stream_done(0) && stream_done(1)) { terminal = true; break; }
            start_servers();
            for (int s = 0; s < 2; ++s) try_decode(s);
            if (stream_done(0) && stream_done(1)) { terminal = true; break; }
        }
        if (!terminal) R.limit = true;
        return R;
    }
};

} // namespace


namespace devsim {
SimOut run_simulation(const std::array<std::array<std::uint32_t, 1024>, 2>& imem,
                      const std::array<std::uint32_t, 4>& surf,
                      const std::array<std::array<std::uint32_t, 8>, 4>& zmask,
                      const std::array<std::uint16_t, 8192>& ptmap,
                      const std::array<bool, 8192>& custom) {
    ConfigView cfg{&surf, &zmask, &ptmap, &custom};
    Simulator sim(cfg, &imem);
    SimResult r = sim.run();
    SimOut out;
    out.ops = r.ops;
    out.digests = r.digests;
    out.limit = r.limit;
    out.err = r.err;
    for (auto& c : r.ckpts) out.ckpts.push_back({c.stream, c.index, c.cyc, c.digest});
    return out;
}
} // namespace devsim
