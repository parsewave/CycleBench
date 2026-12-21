#include "engine.h"
#include <algorithm>
#include <deque>
#include <memory>
#include <unordered_set>
#include <utility>

namespace {
constexpr int kCycleLimit = 262144;
constexpr std::uint32_t kDigestInit = 0x811c9dc5u;

struct Grad {
    int taps = 1;
    int du = 0;
    int dv = 0;
    int lod = 0;
    int lf = 0;
};

struct TraceE {
    int op = 0;
    int rd = -1;
    int ra = -1;
    int rb = -1;
    int qd = -1;
    int qa = -1;
    int qb = -1;
    int uvreg = -1;
    bool taken = false;
    std::uint32_t uv = 0;
    int surf = 0;
    int bias = 0;
    int mode = 0;
    Grad grad;
    std::uint32_t tag = 0;
    std::uint32_t val = 0;
};

struct Config {
    std::array<bool, 4> virt{};
    std::array<bool, 4> clamp{};
    std::array<std::array<std::uint32_t, 8>, 4> zmask{};
    std::array<std::uint32_t, 8192> ptmap{};
    std::array<bool, 8192> ptmap_custom{};
};

int phys_tile(const Config& cfg, int s, int vtile, int ty) {
    if (!cfg.virt[s]) return vtile;
    if (cfg.ptmap_custom[vtile]) return int(cfg.ptmap[vtile]) & 0x1fff;
    return (vtile ^ ty) & 0x1fff;
}

bool tile_zero(const Config& cfg, int s, int tx, int ty) {
    int w = ty >> 1;
    int bit = 16 * (ty & 1) + tx;
    return ((cfg.zmask[s][w] >> bit) & 1u) != 0;
}

int block_addr(const Config& cfg, int s, int m, int x, int y) {
    int tx = x >> 4;
    int ty = y >> 4;
    int vtile = (s << 11) | (m << 8) | (ty << 4) | tx;
    int phys = phys_tile(cfg, s, vtile, ty);
    int bx = x >> 2;
    int by = y >> 2;
    return (phys << 4) | ((by & 3) << 2) | (bx & 3);
}

int texel_bounded(const Config& cfg, int s, int m, int x, int y) {
    int tx = x >> 4;
    int ty = y >> 4;
    if (tile_zero(cfg, s, tx, ty)) return 0;
    int a = block_addr(cfg, s, m, x, y);
    int p = 4 * (y & 3) + (x & 3);
    int w = p >> 2;
    std::uint32_t word = std::uint32_t(((a << 2) | w)) * 0x04010201u + 0x13572468u;
    return int((word >> (8 * (p & 3))) & 255u);
}

std::pair<int, int> bound_coord(const Config& cfg, int s, int m, int x, int y) {
    int dim = 256 >> m;
    if (cfg.clamp[s]) {
        return {std::min(dim - 1, std::max(0, x)), std::min(dim - 1, std::max(0, y))};
    }
    return {x & (dim - 1), y & (dim - 1)};
}

int texel(const Config& cfg, int s, int m, int x, int y) {
    auto b = bound_coord(cfg, s, m, x, y);
    return texel_bounded(cfg, s, m, b.first, b.second);
}

int bilin(const Config& cfg, int s, int m, int x, int y, int fu, int fv) {
    int t00 = texel(cfg, s, m, x, y);
    int t10 = texel(cfg, s, m, x + 1, y);
    int t01 = texel(cfg, s, m, x, y + 1);
    int t11 = texel(cfg, s, m, x + 1, y + 1);
    return (16 - fu) * (16 - fv) * t00 + fu * (16 - fv) * t10 +
           (16 - fu) * fv * t01 + fu * fv * t11;
}

int s16(std::uint32_t x) {
    x &= 0xffffu;
    return x >= 32768u ? int(x) - 65536 : int(x);
}
int signi(int x) { return (x > 0) - (x < 0); }

void lodcalc(std::uint32_t ra, std::uint32_t rb, int& packed, Grad& g) {
    int dudx = s16(ra);
    int dvdx = s16(ra >> 16);
    int dudy = s16(rb);
    int dvdy = s16(rb >> 16);
    auto length = [](int a, int b) {
        int aa = a < 0 ? -a : a;
        int bb = b < 0 ? -b : b;
        return std::max(aa, bb) + (std::min(aa, bb) >> 1);
    };
    int lx = length(dudx, dvdx);
    int ly = length(dudy, dvdy);
    int major = std::max(lx, ly);
    int minor = std::max(16, std::min(lx, ly));
    int t = minor >> 4;
    int log2v = 0;
    while ((t >> (log2v + 1)) != 0) ++log2v;
    int lod = std::min(7, log2v);
    int lf = (minor >> lod) & 15;
    int taps = std::min(8, std::max(1, (major + minor - 1) / minor));
    int gu = lx >= ly ? dudx : dudy;
    int gv = lx >= ly ? dvdx : dvdy;
    g.taps = taps;
    g.du = signi(gu);
    g.dv = signi(gv);
    g.lod = lod;
    g.lf = lf;
    packed = (taps << 11) | ((g.du & 3) << 9) | ((g.dv & 3) << 7) | (lod << 4) | lf;
}

constexpr int kRecip[9] = {0, 256, 128, 85, 64, 51, 42, 36, 32};

// Returns pixels per lane; also taps_used, base mip, sums per lane.
void sample_pixels(const Config& cfg, const Grad& grad, std::uint32_t uv, int s, int bias,
                   int mode, bool quad, std::array<int, 4>& pixels, int& taps_used,
                   int& base_m, std::array<int, 4>& sums) {
    int u = int(uv & 0xfffu);
    int v = int((uv >> 16) & 0xfffu);
    int m = std::min(7, grad.lod + bias);
    base_m = m;
    int lanes = quad ? 4 : 1;
    if (mode == 3) taps_used = grad.taps;
    else if (mode == 2) taps_used = (grad.lf == 0 || m == 7) ? 1 : 2;
    else taps_used = 1;
    for (int k = 0; k < lanes; ++k) {
        auto origin = [&](int h, int& ix, int& iy, int& fu, int& fv) {
            int U = u >> h;
            int V = v >> h;
            ix = (U >> 4) + (k & 1);
            iy = (V >> 4) + (k >> 1);
            fu = U & 15;
            fv = V & 15;
        };
        int ix, iy, fu, fv;
        origin(m, ix, iy, fu, fv);
        if (mode == 0) {
            int pix = texel(cfg, s, m, ix, iy) << 8;
            pixels[k] = pix;
            sums[k] = pix;
        } else if (mode == 1) {
            int pix = bilin(cfg, s, m, ix, iy, fu, fv);
            pixels[k] = pix;
            sums[k] = pix;
        } else if (mode == 2) {
            int p0 = bilin(cfg, s, m, ix, iy, fu, fv);
            int pix = p0;
            if (taps_used != 1) {
                int ix1, iy1, fu1, fv1;
                origin(m + 1, ix1, iy1, fu1, fv1);
                int p1 = bilin(cfg, s, m + 1, ix1, iy1, fu1, fv1);
                pix = ((16 - grad.lf) * p0 + grad.lf * p1) >> 4;
            }
            pixels[k] = pix;
            sums[k] = pix;
        } else {
            int sm = 0;
            for (int j = 0; j < grad.taps; ++j)
                sm += bilin(cfg, s, m, ix + grad.du * j, iy + grad.dv * j, fu, fv);
            pixels[k] = int((std::uint32_t(sm * kRecip[grad.taps]) >> 8) & 0xffffu);
            sums[k] = sm;
        }
    }
}

int sext(std::uint32_t x, int bits) {
    std::uint32_t m = 1u << (bits - 1);
    x &= (bits == 32 ? 0xffffffffu : ((1u << bits) - 1u));
    return int((x ^ m) - m);
}

std::vector<TraceE> build_trace(const Config& cfg, const std::array<std::uint32_t, 1024>& imem) {
    std::vector<TraceE> trace;
    trace.reserve(4096);
    std::array<std::uint32_t, 16> r{};
    std::array<std::uint64_t, 8> q{};
    Grad grad;
    int pc = 0;
    const size_t cap = size_t(kCycleLimit) + 32;
    auto setr = [&](int i, std::uint32_t v) {
        if (i) r[i] = v;
    };
    while (trace.size() < cap) {
        std::uint32_t w = imem[size_t(pc) & 1023u];
        int cur = pc;
        pc = (pc + 1) & 1023;
        int op = int(w >> 26);
        if (op == 23) break;
        TraceE e;
        e.op = op;
        int rd = int((w >> 22) & 15u);
        int ra = int((w >> 18) & 15u);
        int rb = int((w >> 14) & 15u);
        std::uint32_t tag = 0;
        std::uint32_t val = 0;
        if (op <= 4 || op == 9) {
            std::uint32_t a = r[ra];
            std::uint32_t b = r[rb];
            std::uint32_t res = 0;
            if (op == 0) res = a + b;
            else if (op == 1) res = a - b;
            else if (op == 2) res = a & b;
            else if (op == 3) res = a | b;
            else if (op == 4) res = a ^ b;
            else res = a * b;
            setr(rd, res);
            e.rd = rd; e.ra = ra; e.rb = rb;
            if (rd) { tag = 0x40u | std::uint32_t(rd); val = res; }
        } else if (op == 5) {
            int imm = sext((w >> 6) & 0xfffu, 12);
            std::uint32_t res = r[ra] + std::uint32_t(imm);
            setr(rd, res);
            e.rd = rd; e.ra = ra;
            if (rd) { tag = 0x40u | std::uint32_t(rd); val = res; }
        } else if (op == 6 || op == 7) {
            int n = int((w >> 6) & 31u);
            std::uint32_t res = (op == 6) ? std::uint32_t(r[ra] << n) : std::uint32_t(r[ra] >> n);
            setr(rd, res);
            e.rd = rd; e.ra = ra;
            if (rd) { tag = 0x40u | std::uint32_t(rd); val = res; }
        } else if (op == 8) {
            std::uint32_t res = ((w >> 6) & 0xffffu) << 16;
            setr(rd, res);
            e.rd = rd;
            if (rd) { tag = 0x40u | std::uint32_t(rd); val = res; }
        } else if (op == 10) {
            int packed = 0;
            lodcalc(r[ra], r[rb], packed, grad);
            std::uint32_t res = std::uint32_t(packed) << 17;
            setr(rd, res);
            e.rd = rd; e.ra = ra; e.rb = rb; e.grad = grad;
            if (rd) { tag = 0x40u | std::uint32_t(rd); val = res; }
        } else if (op >= 11 && op <= 13) {
            std::uint32_t a = r[ra];
            std::uint32_t b = r[rb];
            bool taken = (op == 11) ? (a == b) : (op == 12) ? (a != b) : (a < b);
            int off = sext((w >> 4) & 0x3ffu, 10);
            if (taken) pc = (cur + off) & 1023;
            e.ra = ra; e.rb = rb; e.taken = taken;
            tag = 0;
            val = (std::uint32_t(taken ? 1 : 0) << 10) | std::uint32_t(pc);
        } else if (op == 14) {
            pc = int(w & 0x3ffu);
            e.taken = true;
            tag = 0;
            val = (1u << 10) | std::uint32_t(pc);
        } else if (op == 15) {
            int qd = rd & 7;
            std::uint64_t res = (std::uint64_t(r[rb]) << 32) | r[ra];
            q[qd] = res;
            e.qd = qd; e.ra = ra; e.rb = rb;
            tag = 0xc0u | std::uint32_t(qd);
            val = std::uint32_t(res >> 32) ^ std::uint32_t(res);
        } else if (op >= 16 && op <= 18) {
            int qd = rd & 7;
            int qa = ra & 7;
            int qb = rb & 7;
            std::uint64_t old = q[qd];
            std::uint64_t res = 0;
            for (int k = 0; k < 4; ++k) {
                std::uint32_t a = std::uint32_t((q[qa] >> (16 * k)) & 0xffffu);
                std::uint32_t b = std::uint32_t((q[qb] >> (16 * k)) & 0xffffu);
                std::uint32_t o = std::uint32_t((old >> (16 * k)) & 0xffffu);
                std::uint32_t v = (op == 16) ? (a + b) : (op == 17) ? (a * b) : (a * b + o);
                res |= std::uint64_t(v & 0xffffu) << (16 * k);
            }
            q[qd] = res;
            e.qd = qd; e.qa = qa; e.qb = qb;
            tag = 0xc0u | std::uint32_t(qd);
            val = std::uint32_t(res >> 32) ^ std::uint32_t(res);
        } else if (op == 19) {
            int qa = ra & 7;
            std::array<std::uint32_t, 4> lanes{};
            for (int k = 0; k < 4; ++k) lanes[k] = std::uint32_t((q[qa] >> (16 * k)) & 0xffffu);
            std::uint32_t res = (((lanes[3] ^ lanes[2]) & 0xffffu) << 16) |
                                ((lanes[1] + lanes[0]) & 0xffffu);
            setr(rd, res);
            e.rd = rd; e.qa = qa;
            if (rd) { tag = 0x40u | std::uint32_t(rd); val = res; }
        } else if (op == 20 || op == 21) {
            bool quad = (op == 21);
            std::uint32_t uv = r[ra];
            int s = int((w >> 16) & 3u);
            int bias = int((w >> 13) & 7u);
            int mode = int((w >> 11) & 3u);
            std::array<int, 4> pixels{};
            std::array<int, 4> sums{};
            int taps_used = 1;
            int base_m = 0;
            sample_pixels(cfg, grad, uv, s, bias, mode, quad, pixels, taps_used, base_m, sums);
            e.uvreg = ra; e.uv = uv; e.surf = s; e.bias = bias; e.mode = mode; e.grad = grad;
            if (quad) {
                int qd = rd & 7;
                std::uint64_t res = 0;
                for (int k = 0; k < 4; ++k)
                    res |= std::uint64_t(std::uint32_t(pixels[k]) & 0xffffu) << (16 * k);
                q[qd] = res;
                e.qd = qd;
                tag = 0xc0u | std::uint32_t(qd);
                val = std::uint32_t(res >> 32) ^ std::uint32_t(res);
            } else {
                std::uint32_t low = (mode == 3) ? (std::uint32_t(sums[0]) & 0xffffffu)
                                                : (std::uint32_t(pixels[0]) & 0xffffffu);
                std::uint32_t res = (std::uint32_t(taps_used & 15) << 28) |
                                    (std::uint32_t(base_m & 7) << 25) | low;
                setr(rd, res);
                e.rd = rd;
                if (rd) { tag = 0x40u | std::uint32_t(rd); val = res; }
            }
        } else if (op == 22) {
            // FENCE: no functional effect
        } else {
            // Unknown opcode: treat as no-op retiring with zero tag/value
        }
        e.tag = tag;
        e.val = val;
        trace.push_back(e);
    }
    return trace;
}

// ----- footprint -----
struct BlockInfo {
    int tx = 0, ty = 0;
    bool zero = false;
    int vtile = 0;
    int bxg = 0, byg = 0;
    int a = 0;
    int mip = 0;
};
struct Pass {
    int mip = 0;
    std::vector<std::vector<std::pair<int, int>>> lanes;
    std::vector<BlockInfo> blocks;
};

std::vector<Pass> sample_footprint(const Config& cfg, const Grad& grad, std::uint32_t uv,
                                   int s, int bias, int mode, bool quad, int& base_m) {
    int u = int(uv & 0xfffu);
    int v = int((uv >> 16) & 0xfffu);
    int m = std::min(7, grad.lod + bias);
    base_m = m;
    std::vector<Pass> passes;
    auto make_pass = [&](int h, int ox, int oy) {
        Pass ps;
        ps.mip = h;
        int U = u >> h;
        int V = v >> h;
        int lanes = quad ? 4 : 1;
        std::vector<std::pair<int, int>> order;
        for (int k = 0; k < lanes; ++k) {
            int ix = (U >> 4) + (k & 1) + ox;
            int iy = (V >> 4) + (k >> 1) + oy;
            std::vector<std::pair<int, int>> raw;
            if (mode == 0) raw = {{ix, iy}};
            else raw = {{ix, iy}, {ix + 1, iy}, {ix, iy + 1}, {ix + 1, iy + 1}};
            std::vector<std::pair<int, int>> coords;
            for (auto& p : raw) {
                auto b = bound_coord(cfg, s, h, p.first, p.second);
                coords.push_back(b);
                std::pair<int, int> key{b.first >> 2, b.second >> 2};
                bool seen = false;
                for (auto& o : order) if (o == key) { seen = true; break; }
                if (!seen) {
                    order.push_back(key);
                    BlockInfo info;
                    int tx = b.first >> 4;
                    int ty = b.second >> 4;
                    info.tx = tx;
                    info.ty = ty;
                    info.zero = tile_zero(cfg, s, tx, ty);
                    info.vtile = (s << 11) | (h << 8) | (ty << 4) | tx;
                    info.a = block_addr(cfg, s, h, b.first, b.second);
                    info.bxg = b.first >> 2;
                    info.byg = b.second >> 2;
                    info.mip = h;
                    ps.blocks.push_back(info);
                }
            }
            ps.lanes.push_back(std::move(coords));
        }
        return ps;
    };
    if (mode == 2) {
        passes.push_back(make_pass(m, 0, 0));
        if (!(grad.lf == 0 || m == 7)) passes.push_back(make_pass(m + 1, 0, 0));
    } else if (mode == 3) {
        for (int j = 0; j < grad.taps; ++j)
            passes.push_back(make_pass(m, grad.du * j, grad.dv * j));
    } else {
        passes.push_back(make_pass(m, 0, 0));
    }
    return passes;
}

// ----- cycle sim -----
bool is_simple(int op) { return op <= 8; }  // ADD..LUI except branches: ops 0..9, simple = 0..8 minus none (MUL=9 separate)

struct Ent {
    int completion = 0;
    int ready = 0;
    bool fencecat = false;
    int idx = 0;
    int wb_time = 0;
    bool has_wb = false;
    int wb_prio = 2;
    int dispatch = 0;
};

struct StreamSim {
    const std::vector<TraceE>* trace = nullptr;
    size_t idx = 0;
    std::deque<std::shared_ptr<Ent>> rob;
    std::vector<std::shared_ptr<Ent>> wb_pending;
    long long retired = 0;
    int last_ckpt_time = 0;
    std::array<int, 16> scalar_ready{};
    std::array<int, 8> quad_ready{};
    std::array<std::array<int, 4>, 8> quad_lane_ready{};
    std::array<int, 8> quad_source_release{};
    std::array<int, 8> quad_reader_start{};
    std::array<int, 8> quad_reduce_start{};
    int grad_ready = 0;
    int grad_next = 0;
    int vector_next = 0;
    int reduce_next = 0;
    int sample_next_issue = 0;
    int next_dispatch_min = 0;
    std::array<int, 6> sample_slots{};
    int sample_slot_ptr = 0;
    int sampler_prev_completion = -1000000000;
    std::vector<char> dispatch_hist;
    std::vector<char> blocked;
};

struct SimOut {
    struct Rec {
        int stream;
        std::uint32_t idx;
        std::uint32_t delta;
        std::uint32_t digest;
    };
    std::vector<Rec> records;
    std::array<std::uint32_t, 2> ops{};
    std::array<std::uint32_t, 2> digests{kDigestInit, kDigestInit};
    int status = 0;  // 0 OK, 1 LIMIT, 2 ERR
};

class CycleSim {
  public:
    CycleSim(const Config& cfg, const std::array<std::vector<TraceE>, 2>& traces)
        : cfg_(cfg), traces_(traces) {
        tlb_slots_.fill(-1);
        for (int s = 0; s < 2; ++s) {
            qwin_flags_[s].assign(traces_[s].size(), 0);
            for (size_t i = 0; i < traces_[s].size(); ++i) {
                const TraceE& e = traces_[s][i];
                if (e.op != 21 || cfg_.virt[e.surf]) continue;
                int bm = 0;
                auto passes = sample_footprint(cfg_, e.grad, e.uv, e.surf, e.bias, e.mode, true, bm);
                std::unordered_set<int> nz;
                if (!passes.empty())
                    for (auto& b : passes[0].blocks)
                        if (!b.zero) nz.insert(b.a);
                qwin_flags_[s][i] = (nz.size() <= 1) ? 1 : 0;
            }
        }
        for (int s = 0; s < 2; ++s) {
            ss_[s].trace = &traces_[s];
            ss_[s].dispatch_hist.assign(size_t(kCycleLimit) + 4, 0);
            ss_[s].blocked.assign(size_t(kCycleLimit) + 4, 0);
        }
    }

    int cache_set_of(int a) {
        int i1 = (((a >> 8) & 1) << 5) | (((a >> 2) & 3) << 3) | (((a >> 4) & 1) << 2) | (a & 3);
        int i2 = (((a >> 12) & 7) << 3) | (((a >> 15) & 3) << 1) | ((a >> 9) & 1);
        return i1 ^ i2;
    }
    void touch_cache(int a) {
        auto& st = cache_sets_[size_t(cache_set_of(a))];
        auto it = std::find(st.begin(), st.end(), a);
        if (it != st.end()) { st.erase(it); st.push_back(a); }
    }
    void insert_cache(int a) {
        if (cache_.count(a)) { touch_cache(a); return; }
        cache_.insert(a);
        auto& st = cache_sets_[size_t(cache_set_of(a))];
        st.push_back(a);
        if (st.size() > 4) {
            int old = st.front();
            st.erase(st.begin());
            cache_.erase(old);
        }
    }

    void plru_touch(int slot) {
        int n = 0;
        for (int level = 0; level < 4; ++level) {
            int bit = (slot >> (3 - level)) & 1;
            plru_[size_t(n)] = 1 - bit;
            n = 2 * n + 1 + bit;
        }
    }
    int plru_victim() {
        int n = 0;
        int slot = 0;
        for (int level = 0; level < 4; ++level) {
            int b = plru_[size_t(n)];
            slot = (slot << 1) | b;
            n = 2 * n + 1 + b;
        }
        return slot;
    }
    void insert_tlb(int v) {
        if (tlb_.count(v)) {
            for (int i = 0; i < 16; ++i)
                if (tlb_slots_[size_t(i)] == v) { plru_touch(i); break; }
            return;
        }
        tlb_.insert(v);
        int slot = plru_victim();
        bool has_empty = false;
        int first_empty = -1;
        for (int i = 0; i < 16; ++i)
            if (tlb_slots_[size_t(i)] < 0) { has_empty = true; first_empty = i; break; }
        if (tlb_slots_[size_t(slot)] >= 0) {
            if (!has_empty) tlb_.erase(tlb_slots_[size_t(slot)]);
            else slot = first_empty;
        }
        tlb_slots_[size_t(slot)] = v;
        plru_touch(slot);
    }

    // returns {latency, service}
    std::pair<int, int> sample_latency(const TraceE& e) {
        bool quad = (e.op == 21);
        int lanes = quad ? 4 : 1;
        int base_m = 0;
        auto passes = sample_footprint(cfg_, e.grad, e.uv, e.surf, e.bias, e.mode, quad, base_m);
        struct Feat {
            int adj = 0;
            int nz = 0;
        };
        std::vector<Feat> feats;
        for (auto& ps : passes) {
            Feat f;
            // return offsets
            std::vector<int> ret(ps.blocks.size(), 0);
            std::vector<std::pair<int, int>> keys;
            int nzidx = 0;
            for (size_t i = 0; i < ps.blocks.size(); ++i) {
                keys.push_back({ps.blocks[i].bxg, ps.blocks[i].byg});
                if (ps.blocks[i].zero) ret[i] = 0;
                else { ret[i] = nzidx * 2; ++nzidx; ++f.nz; }
            }
            int prev = -1;
            int jobs = 0;
            for (auto& lane : ps.lanes) {
                std::vector<std::pair<int, int>> seen;
                for (auto& c : lane) {
                    std::pair<int, int> key{c.first >> 2, c.second >> 2};
                    bool dup = false;
                    for (auto& x : seen) if (x == key) { dup = true; break; }
                    if (dup) continue;
                    seen.push_back(key);
                    ++jobs;
                    int st = 0;
                    for (size_t i = 0; i < keys.size(); ++i) if (keys[i] == key) { st = ret[i]; break; }
                    if (st <= prev) st = prev + 1;
                    prev = st;
                }
            }
            int adj = jobs ? (prev - (lanes - 1)) : 0;
            std::unordered_set<int> cols, rows;
            std::unordered_set<int> tiles;
            for (auto& b : ps.blocks) {
                cols.insert(b.bxg);
                rows.insert(b.byg);
                tiles.insert((b.tx << 12) | (b.ty << 4) | b.mip);
            }
            if (!quad || e.mode == 0) adj += (cols.size() > 1 ? 1 : 0) + (rows.size() > 1 ? 1 : 0);
            if (tiles.size() > 1) adj += 2;
            f.adj = adj;
            feats.push_back(f);
        }
        auto all_zero = [](const Pass& ps) {
            for (auto& b : ps.blocks) if (!b.zero) return false;
            return true;
        };
        bool any_nonzero = false;
        std::unordered_set<int> union_a;
        for (auto& ps : passes)
            for (auto& b : ps.blocks)
                if (!b.zero) { any_nonzero = true; union_a.insert(b.a); }
        int total = (quad ? 22 : 20) + feats[0].adj;
        if (!passes.empty() && all_zero(passes[0])) total -= 2;
        for (size_t i = 1; i < passes.size(); ++i) {
            int adj = feats[i].adj;
            if (e.mode == 2) total += 11 + adj;
            else if (e.mode == 3) total += (quad ? 19 : 13) + adj;
            else total += adj;
            if (all_zero(passes[i])) total -= 2;
        }
        std::vector<int> local_cache;
        std::vector<int> local_tlb;
        bool virt = cfg_.virt[e.surf];
        bool any_tlb_miss = false;
        int miss_total = 0;
        for (auto& ps : passes) {
            std::vector<int> miss_as;
            std::unordered_set<int> seen;
            for (auto& b : ps.blocks) {
                if (b.zero) continue;
                if (seen.count(b.a)) continue;
                seen.insert(b.a);
                if (!cache_.count(b.a) && std::find(local_cache.begin(), local_cache.end(), b.a) == local_cache.end()) miss_as.push_back(b.a);
                else if (cache_.count(b.a)) touch_cache(b.a);
            }
            for (auto& b : ps.blocks) if (!b.zero && std::find(local_cache.begin(), local_cache.end(), b.a) == local_cache.end()) local_cache.push_back(b.a);
            if (!miss_as.empty()) {
                std::array<int, 4> banks{};
                for (int a : miss_as) banks[size_t((a & 3) ^ ((a >> 4) & 3))] += 1;
                int maxbank = *std::max_element(banks.begin(), banks.end());
                miss_total += 13 * maxbank + (maxbank == 1 ? 2 * (int(miss_as.size()) - 1) : 0);
            }
            if (virt) {
                std::vector<int> vtiles;
                std::unordered_set<int> vseen;
                for (auto& b : ps.blocks) {
                    if (b.zero) continue;
                    if (!vseen.count(b.vtile)) { vseen.insert(b.vtile); vtiles.push_back(b.vtile); }
                }
                if (!vtiles.empty()) {
                    std::vector<int> miss_v;
                    for (int v : vtiles) if (!tlb_.count(v) && std::find(local_tlb.begin(), local_tlb.end(), v) == local_tlb.end()) miss_v.push_back(v);
                    for (int v : vtiles) if (std::find(local_tlb.begin(), local_tlb.end(), v) == local_tlb.end()) local_tlb.push_back(v);
                    if (!miss_v.empty()) {
                        any_tlb_miss = true;
                        miss_total += 31 + 13 * (int(miss_v.size()) - 1);
                    }
                }
            }
        }
        if (virt && any_nonzero && !any_tlb_miss) total += 1;
        total += miss_total;
        int svc = 0;
        if (e.mode == 3) {
            int taps = int(passes.size());
            svc = std::max(2 * lanes * (taps - 1) + lanes, 2 * int(union_a.size()));
        } else if (e.mode == 2 && passes.size() > 1) {
            svc = lanes;
            for (auto& f : feats) svc = std::max(svc, 2 * f.nz);
        } else {
            svc = std::max(lanes, 2 * feats[0].nz);
        }
        for (int a : local_cache) if (std::find(pending_cache_.begin(), pending_cache_.end(), a) == pending_cache_.end()) pending_cache_.push_back(a);
        for (int v : local_tlb) if (std::find(pending_tlb_.begin(), pending_tlb_.end(), v) == pending_tlb_.end()) pending_tlb_.push_back(v);
        return {total, svc};
    }

    bool can_dispatch(StreamSim& ss, const TraceE& e, int t) {
        if (t < ss.next_dispatch_min) return false;
        if (ss.rob.size() >= 16) return false;
        int op = e.op;
        // scalar sources
        std::vector<int> srcs;
        if (is_simple(op) || op == 9 || op == 10) {
            if (e.ra >= 0) srcs.push_back(e.ra);
            if (e.rb >= 0) srcs.push_back(e.rb);
        } else if (op >= 11 && op <= 13) {
            srcs = {e.ra, e.rb};
        } else if (op == 15) {
            srcs = {e.ra, e.rb};
        } else if (op == 20 || op == 21) {
            srcs = {e.uvreg};
        }
        for (int r : srcs) {
            if (r == 0) continue;
            if (t < ss.scalar_ready[size_t(r)]) return false;
        }
        // scalar dest WAW
        if (e.rd > 0 && op != 21) {
            if (is_simple(op) || op == 9 || op == 10 || op == 19 || op == 20) {
                if (t < ss.scalar_ready[size_t(e.rd)]) return false;
            }
        }
        // quad sources
        std::vector<int> qsrc;
        if (op >= 16 && op <= 18) {
            qsrc = {e.qa, e.qb};
            if (op == 18) qsrc.push_back(e.qd);
        } else if (op == 19) {
            qsrc = {e.qa};
        }
        for (int q : qsrc) {
            if (op == 19) {
                if (t < ss.quad_reduce_start[size_t(q)]) return false;
            } else {
                if (t < ss.quad_reader_start[size_t(q)]) return false;
            }
        }
        if (op == 15 || (op >= 16 && op <= 18) || op == 21) {
            int qd = e.qd;
            if (t < ss.quad_ready[size_t(qd)]) return false;
            if (t < ss.quad_source_release[size_t(qd)]) return false;
        }
        if (op == 10 && t < ss.grad_next) return false;
        if (op >= 16 && op <= 18 && t < ss.vector_next) return false;
        if (op == 19 && t < ss.reduce_next) return false;
        if (op == 20 || op == 21) {
            if (t < ss.sample_next_issue) return false;
            if (t < ss.grad_ready) return false;
            if (t < ss.sample_slots[size_t(ss.sample_slot_ptr)]) return false;
            if (op == 21 && qwin_.size() >= 13) {
                int sidx = (ss.trace == &traces_[0]) ? 0 : 1;
                if (qwin_flags_[sidx][ss.idx] && t < qwin_.front() + 68) return false;
            }
        }
        if (op == 22) {
            for (auto& ent : ss.rob) {
                if (ent->fencecat && t < ent->ready) return false;
            }
        }
        return true;
    }

    void dispatch(StreamSim& ss, const TraceE& e, int t) {
        int op = e.op;
        int completion_lat = 5;
        int ready = -1;
        bool fencecat = false;
        int wb_time = 0;
        bool has_wb = false;
        int wb_prio = 2;
        std::vector<int> qsrc;
        if (op >= 16 && op <= 18) {
            qsrc = {e.qa, e.qb};
            if (op == 18) qsrc.push_back(e.qd);
        } else if (op == 19) {
            qsrc = {e.qa};
        }
        if (is_simple(op)) {
            completion_lat = 5;
            ready = t + 1;
            if (e.rd != 0) {
                has_wb = true; wb_time = t + 4; wb_prio = 2;
                if (e.rd > 0) ss.scalar_ready[size_t(e.rd)] = ready;
            }
        } else if (op == 9) {
            completion_lat = 5;
            ready = t + 4;
            fencecat = true;
            if (e.rd != 0) {
                has_wb = true; wb_time = t + 4; wb_prio = 1;
                if (e.rd > 0) ss.scalar_ready[size_t(e.rd)] = ready;
            }
        } else if (op == 10) {
            completion_lat = 4;
            ready = t + 3;
            fencecat = true;
            ss.grad_next = t + 3;
            ss.grad_ready = t + 3;
            if (e.rd != 0) {
                has_wb = true; wb_time = t + 3; wb_prio = 1;
                if (e.rd > 0) ss.scalar_ready[size_t(e.rd)] = ready;
            }
        } else if (op >= 11 && op <= 14) {
            completion_lat = 3;
            ss.next_dispatch_min = e.taken ? t + 2 : t + 1;
        } else if (op == 22) {
            completion_lat = 3;
        } else if (op == 15) {
            completion_lat = 3;
            int qd = e.qd;
            ss.quad_ready[size_t(qd)] = t + 2;
            ss.quad_reader_start[size_t(qd)] = t + 2;
            ss.quad_reduce_start[size_t(qd)] = t + 2;
            for (int k = 0; k < 4; ++k) ss.quad_lane_ready[size_t(qd)][size_t(k)] = t + 2;
        } else if (op >= 16 && op <= 18) {
            bool ismul = (op == 17 || op == 18);
            completion_lat = ismul ? 8 : 7;
            fencecat = true;
            ss.vector_next = t + 5;
            int qd = e.qd;
            int rdy = t + (ismul ? 7 : 6);
            ss.quad_ready[size_t(qd)] = rdy;
            for (int k = 0; k < 4; ++k) ss.quad_lane_ready[size_t(qd)][size_t(k)] = rdy - 3 + k;
            ss.quad_reader_start[size_t(qd)] = rdy - 3;
            ss.quad_reduce_start[size_t(qd)] = t + 5;
            for (int q : qsrc)
                ss.quad_source_release[size_t(q)] = std::max(ss.quad_source_release[size_t(q)], t + 5);
        } else if (op == 19) {
            completion_lat = 8;
            ready = t + 7;
            fencecat = true;
            ss.reduce_next = t + 7;
            if (e.rd != 0) {
                has_wb = true; wb_time = t + 7; wb_prio = 1;
                if (e.rd > 0) ss.scalar_ready[size_t(e.rd)] = ready;
            }
            for (int q : qsrc)
                ss.quad_source_release[size_t(q)] = std::max(ss.quad_source_release[size_t(q)], t + 5);
        } else if (op == 20 || op == 21) {
            auto ls = sample_latency(e);
            int comp_abs = std::max(t + ls.first, ss.sampler_prev_completion + ls.second);
            ss.sampler_prev_completion = comp_abs;
            completion_lat = comp_abs - t;
            fencecat = true;
            if (op == 21) {
                int sidx = (ss.trace == &traces_[0]) ? 0 : 1;
                if (qwin_flags_[sidx][ss.idx]) {
                    qwin_.push_back(t);
                    if (qwin_.size() > 13) qwin_.pop_front();
                }
            }
            ss.sample_next_issue = t + (op == 21 ? 4 : 2);
            ss.sample_slots[size_t(ss.sample_slot_ptr)] = t + completion_lat - 1;
            ss.sample_slot_ptr = (ss.sample_slot_ptr + 1) % 6;
            if (op == 20) {
                ready = t + completion_lat - 1;
                if (e.rd != 0) {
                    has_wb = true; wb_time = t + completion_lat - 1; wb_prio = 1;
                    if (e.rd > 0) ss.scalar_ready[size_t(e.rd)] = ready;
                }
            } else {
                int qd = e.qd;
                ss.quad_ready[size_t(qd)] = t + completion_lat - 1;
                ss.quad_reader_start[size_t(qd)] = t + std::max(0, completion_lat - 4);
                ss.quad_reduce_start[size_t(qd)] = t + std::max(0, completion_lat - 4);
                for (int k = 0; k < 4; ++k)
                    ss.quad_lane_ready[size_t(qd)][size_t(k)] = t + std::max(0, completion_lat - 3 + k);
            }
        }
        if (!(op >= 11 && op <= 14)) ss.next_dispatch_min = t + 1;
        auto ent = std::make_shared<Ent>();
        ent->completion = has_wb ? 1000000000 : t + completion_lat;
        ent->ready = (ready >= 0) ? ready : t + completion_lat - 1;
        ent->fencecat = fencecat;
        ent->idx = int(ss.idx);
        ent->wb_time = wb_time;
        ent->has_wb = has_wb;
        ent->wb_prio = wb_prio;
        ent->dispatch = t;
        if (has_wb) ss.wb_pending.push_back(ent);
        ss.rob.push_back(ent);
        ss.idx += 1;
    }

    SimOut run() {
        SimOut out;
        bool finished = false;
        bool overflow = false;
        for (int t = 0; t < kCycleLimit; ++t) {
            // writeback grants
            for (int s = 0; s < 2; ++s) {
                StreamSim& ss = ss_[s];
                std::vector<std::shared_ptr<Ent>> cands;
                for (auto& ent : ss.wb_pending)
                    if (ent->wb_time <= t) cands.push_back(ent);
                if (!cands.empty()) {
                    std::sort(cands.begin(), cands.end(),
                              [](const std::shared_ptr<Ent>& a, const std::shared_ptr<Ent>& b) {
                                  if (a->wb_prio != b->wb_prio) return a->wb_prio < b->wb_prio;
                                  return a->dispatch < b->dispatch;
                              });
                    auto ent = cands[0];
                    ss.wb_pending.erase(std::remove(ss.wb_pending.begin(), ss.wb_pending.end(), ent),
                                        ss.wb_pending.end());
                    ent->completion = t + 1;
                    if (ent->wb_prio == 1) {
                        bool has2 = false;
                        int loser_dispatch = 0;
                        for (auto& c : cands)
                            if (c->wb_prio == 2) {
                                if (!has2 || c->dispatch < loser_dispatch) loser_dispatch = c->dispatch;
                                has2 = true;
                            }
                        if (has2) {
                            bool all = true;
                            for (int i = 1; i <= 3; ++i) {
                                if (t - i < 0 || !ss.dispatch_hist[size_t(t - i)]) all = false;
                            }
                            if (all) ss.blocked[size_t(t)] = 1;
                            for (auto& e2 : ss.wb_pending) {
                                if (e2->dispatch > loser_dispatch && e2->wb_time > t) e2->wb_time += 1;
                            }
                        }
                    }
                }
            }
            // retire
            for (int s = 0; s < 2; ++s) {
                StreamSim& ss = ss_[s];
                if (!ss.rob.empty() && ss.rob.front()->completion <= t) {
                    auto ent = ss.rob.front();
                    ss.rob.pop_front();
                    const TraceE& e = traces_[s][size_t(ent->idx)];
                    std::uint32_t h = out.digests[s];
                    h = (h ^ (e.tag & 255u)) * 0x01000193u;
                    for (int k = 0; k < 4; ++k)
                        h = (h ^ ((e.val >> (8 * k)) & 255u)) * 0x01000193u;
                    out.digests[s] = h;
                    out.ops[s] += 1;
                    ss.retired += 1;
                    if (ss.retired % 128 == 0) {
                        std::uint32_t delta = std::uint32_t(t - ss.last_ckpt_time);
                        ss.last_ckpt_time = t;
                        if (out.records.size() < 1024) {
                            out.records.push_back({s, std::uint32_t(ss.retired / 128 - 1), delta, h});
                        } else {
                            overflow = true;
                        }
                    }
                }
            }
            if (overflow) {
                out.status = 2;
                finished = true;
                break;
            }
            // dispatch
            for (int s = 0; s < 2; ++s) {
                StreamSim& ss = ss_[s];
                if (ss.idx >= traces_[s].size()) continue;
                const TraceE& e = traces_[s][ss.idx];
                if (!ss.blocked[size_t(t)] && can_dispatch(ss, e, t)) {
                    dispatch(ss, e, t);
                    ss.dispatch_hist[size_t(t)] = 1;
                }
            }
            for (int a : pending_cache_) insert_cache(a);
            pending_cache_.clear();
            for (int v : pending_tlb_) insert_tlb(v);
            pending_tlb_.clear();
            bool alldone = true;
            for (int s = 0; s < 2; ++s) {
                if (!(ss_[s].idx >= traces_[s].size() && ss_[s].rob.empty())) alldone = false;
            }
            if (alldone) {
                out.status = 0;
                finished = true;
                break;
            }
        }
        if (!finished) out.status = overflow ? 2 : 1;
        return out;
    }

  private:
    const Config& cfg_;
    const std::array<std::vector<TraceE>, 2>& traces_;
    std::array<StreamSim, 2> ss_;
    std::unordered_set<int> cache_;
    std::unordered_set<int> tlb_;
    std::deque<int> qwin_;
    std::array<std::vector<char>, 2> qwin_flags_;
    std::vector<int> pending_cache_;
    std::array<std::vector<int>, 64> cache_sets_;
    std::vector<int> pending_tlb_;
    std::array<int, 16> tlb_slots_;
    std::array<int, 15> plru_{};
};

}  // namespace

namespace vp_engine {

Output run_engine(const Input& in) {
    Config cfg;
    for (int s = 0; s < 4; ++s) {
        cfg.virt[s] = (in.surf[s] & 1u) != 0;
        cfg.clamp[s] = (in.surf[s] & 2u) != 0;
    }
    cfg.zmask = in.zmask;
    cfg.ptmap = in.ptmap;
    cfg.ptmap_custom = in.ptmap_custom;
    std::array<std::vector<TraceE>, 2> traces;
    for (int s = 0; s < 2; ++s) traces[s] = build_trace(cfg, in.imem[s]);
    CycleSim sim(cfg, traces);
    SimOut out = sim.run();
    Output result;
    result.ops = out.ops;
    result.digests = out.digests;
    result.status = out.status;
    for (auto& r : out.records) {
        Record rec;
        rec.id = (std::uint32_t(r.stream) << 16) | (r.idx & 0xffffu);
        rec.delta = r.delta;
        rec.digest = r.digest;
        result.records.push_back(rec);
    }
    return result;
}

}  // namespace vp_engine
