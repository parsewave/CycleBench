#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include "isa.h"

namespace texvp {

// Standard 2-entry ready/valid skid buffer (1-cycle latency, 0-bubble throughput, cap 2)
template <typename T>
struct SkidBuf {
    std::deque<T> q;

    void reset() { q.clear(); }
    bool empty() const { return q.empty(); }
    bool full() const { return q.size() >= 2; }
    bool can_push() const { return q.size() < 2; }
    const T& front() const { return q.front(); }
    T& front() { return q.front(); }
    void push(const T& v) { q.push_back(v); }
    T pop() {
        T v = q.front();
        q.pop_front();
        return v;
    }
};

struct TexReq {
    std::uint8_t stream = 0;
    std::uint8_t tag = 0;  // 0..5
    bool is_quad = false;
    std::uint32_t uv = 0;
    std::uint8_t surf = 0;
    std::uint8_t bias = 0;
    std::uint8_t mode = 0;
    std::uint16_t grad = 0x0800u;
    std::uint32_t scalar_result = 0;
    std::array<std::uint16_t, 4> quad_result{};
};

struct TexReply {
    std::uint8_t stream = 0;
    std::uint8_t tag = 0;
    bool is_quad = false;
    std::uint8_t lane = 0;
    std::uint32_t scalar_val = 0;
    std::uint16_t lane_val = 0;
};

struct BlockSpec {
    std::uint8_t surf = 0;
    std::uint8_t mip = 0;
    std::uint8_t bx = 0;
    std::uint8_t by = 0;
    std::uint16_t vtile = 0;
    std::uint32_t phys_addr = 0;
    bool zmasked = false;
    bool is_virt = false;
};

struct PassWork {
    std::uint8_t stream = 0;
    std::uint8_t slot_id = 0;
    std::uint8_t pass_idx = 0;
    std::uint8_t total_passes = 1;
    bool is_quad = false;
    std::uint8_t mode = 0;
    std::uint8_t surf = 0;
    std::uint8_t mip = 0;
    std::uint8_t num_blocks = 1;
    bool crosses_tile = false;
    std::array<BlockSpec, 4> blocks{};
    std::array<std::uint8_t, 4> lane_mask{};
    int splitter_rem = 0;
    std::uint8_t drain_idx = 0;
};

struct DemandBlockReq {
    std::uint8_t stream = 0;
    std::uint8_t slot_id = 0;
    std::uint8_t blk_idx = 0;
    std::uint8_t surf = 0;
    std::uint8_t mip = 0;
    std::uint8_t bx = 0;
    std::uint8_t by = 0;
    std::uint16_t vtile = 0;
    std::uint32_t phys_addr = 0;
    bool translated = false;
};

struct BlockReturn {
    std::uint8_t stream = 0;
    std::uint8_t slot_id = 0;
    std::uint8_t blk_idx = 0;
};

struct PrefetchReq {
    std::uint8_t stream = 0;
    std::uint8_t surf = 0;
    std::uint8_t mip = 0;
    std::uint8_t bx = 0;
    std::uint8_t by = 0;
    std::uint16_t vtile = 0;
    std::uint32_t phys_addr = 0;
    bool is_parent = false;
    int delay = 0;
};

struct MemReq {
    bool is_walk = false;
    bool is_prefetch = false;
    bool is_dir = false;
    std::uint8_t mshr_id = 0;
    std::uint8_t gen = 0;
    std::uint32_t addr = 0;
    std::uint8_t bank = 0;
};

struct UpgradeReq {
    std::uint8_t mshr_id = 0;
    std::uint8_t gen = 0;
};

struct FillReturn {
    std::uint8_t mshr_id = 0;
    std::uint8_t gen = 0;
};

struct WalkReturn {
    std::uint8_t walker_id = 0;
    bool is_dir = false;
    std::uint16_t key = 0;
    std::uint16_t val = 0;
};

struct CompletionSlot {
    bool active = false;
    TexReq req{};
    std::uint8_t pass_idx = 0;
    std::uint8_t total_passes = 1;
    std::uint8_t num_blocks = 1;
    std::uint8_t ready_mask = 0;
    std::uint8_t expected_mask = 0;
    std::array<std::uint8_t, 4> lane_mask{};
    std::uint8_t next_lane = 0;
    bool recirc_pending = false;
    int recirc_timer = 0;
    bool wait_recirc_enqueue = false;
    bool pass_issued = false;
    bool final_done = false;
};

struct BlendItem {
    std::uint8_t stream = 0;
    std::uint8_t tag = 0;
    bool is_quad = false;
    std::uint8_t lane = 0;
    std::uint32_t scalar_val = 0;
    std::uint16_t lane_val = 0;
    int rem = 0;
};

inline void compute_sample_functional(const ConfigState& cfg, TexReq& req) {
    static constexpr std::uint32_t kRecip[9] = {0, 256, 128, 85, 64, 51, 42, 36, 32};

    auto fetch_texel = [&](std::uint8_t s, std::uint8_t m, std::int32_t x, std::int32_t y) -> std::uint8_t {
        std::uint32_t bx_c = cfg.bound_coord(s, m, x);
        std::uint32_t by_c = cfg.bound_coord(s, m, y);
        std::uint32_t tx = bx_c >> 4;
        std::uint32_t ty = by_c >> 4;
        if (cfg.is_zmasked(s, tx, ty)) return 0;
        std::uint16_t vtile = static_cast<std::uint16_t>((s << 11) | (m << 8) | (ty << 4) | tx);
        std::uint16_t phys = cfg.surf[s].virt ? cfg.lookup_pt(vtile) : vtile;
        std::uint32_t a = (static_cast<std::uint32_t>(phys) << 4) |
                          (((by_c >> 2) & 3u) << 2) | ((bx_c >> 2) & 3u);
        return backing_texel(a, bx_c, by_c);
    };

    auto bilin = [&](std::uint8_t s, std::uint8_t h, std::int32_t x, std::int32_t y,
                     std::uint32_t fu, std::uint32_t fv) -> std::uint32_t {
        std::uint32_t t00 = fetch_texel(s, h, x, y);
        std::uint32_t t10 = fetch_texel(s, h, x + 1, y);
        std::uint32_t t01 = fetch_texel(s, h, x, y + 1);
        std::uint32_t t11 = fetch_texel(s, h, x + 1, y + 1);
        return (16u - fu) * (16u - fv) * t00 + fu * (16u - fv) * t10 +
               (16u - fu) * fv * t01 + fu * fv * t11;
    };

    std::uint32_t taps_g = (req.grad >> 11) & 0xfu;
    if (taps_g < 1u) taps_g = 1u;
    if (taps_g > 8u) taps_g = 8u;
    std::uint32_t du_bits = (req.grad >> 9) & 3u;
    std::uint32_t dv_bits = (req.grad >> 7) & 3u;
    std::int32_t dir_u = (du_bits == 3u) ? -1 : static_cast<std::int32_t>(du_bits);
    std::int32_t dir_v = (dv_bits == 3u) ? -1 : static_cast<std::int32_t>(dv_bits);
    std::uint32_t lod = (req.grad >> 4) & 7u;
    std::uint32_t lf = req.grad & 0xfu;
    std::uint32_t u = req.uv & 0xfffu;
    std::uint32_t v = (req.uv >> 16) & 0xfffu;
    std::uint8_t m = static_cast<std::uint8_t>(std::min<std::uint32_t>(7u, lod + req.bias));

    auto eval_lane = [&](int k, std::uint32_t& taps_used, std::uint32_t& raw_out) -> std::uint16_t {
        std::uint32_t U = u >> m;
        std::uint32_t V = v >> m;
        std::uint32_t fu = U & 15u;
        std::uint32_t fv = V & 15u;
        std::int32_t ix = static_cast<std::int32_t>(U >> 4) + (k & 1);
        std::int32_t iy = static_cast<std::int32_t>(V >> 4) + (k >> 1);
        if (req.mode == MODE_NEAR) {
            std::uint32_t pix = static_cast<std::uint32_t>(fetch_texel(req.surf, m, ix, iy)) << 8;
            taps_used = 1u;
            raw_out = pix;
            return static_cast<std::uint16_t>(pix);
        } else if (req.mode == MODE_BILIN) {
            std::uint32_t pix = bilin(req.surf, m, ix, iy, fu, fv);
            taps_used = 1u;
            raw_out = pix;
            return static_cast<std::uint16_t>(pix);
        } else if (req.mode == MODE_TRILIN) {
            std::uint32_t p0 = bilin(req.surf, m, ix, iy, fu, fv);
            if (lf == 0u || m == 7u) {
                taps_used = 1u;
                raw_out = p0;
                return static_cast<std::uint16_t>(p0);
            }
            std::uint32_t U1 = u >> (m + 1u);
            std::uint32_t V1 = v >> (m + 1u);
            std::uint32_t fu1 = U1 & 15u;
            std::uint32_t fv1 = V1 & 15u;
            std::int32_t ix1 = static_cast<std::int32_t>(U1 >> 4) + (k & 1);
            std::int32_t iy1 = static_cast<std::int32_t>(V1 >> 4) + (k >> 1);
            std::uint32_t p1 = bilin(req.surf, static_cast<std::uint8_t>(m + 1u), ix1, iy1, fu1, fv1);
            std::uint32_t pix = ((16u - lf) * p0 + lf * p1) >> 4;
            taps_used = 2u;
            raw_out = pix;
            return static_cast<std::uint16_t>(pix);
        } else {
            std::uint32_t sum = 0;
            for (std::uint32_t j = 0; j < taps_g; ++j) {
                sum += bilin(req.surf, m, ix + dir_u * static_cast<std::int32_t>(j),
                             iy + dir_v * static_cast<std::int32_t>(j), fu, fv);
            }
            taps_used = taps_g;
            raw_out = sum & 0xffffffu;
            return static_cast<std::uint16_t>(((sum * kRecip[taps_g]) >> 8) & 0xffffu);
        }
    };

    if (req.is_quad) {
        for (int k = 0; k < 4; ++k) {
            std::uint32_t tu = 1, raw = 0;
            req.quad_result[k] = eval_lane(k, tu, raw);
        }
    } else {
        std::uint32_t tu = 1, raw = 0;
        (void)eval_lane(0, tu, raw);
        req.scalar_result = ((tu & 0xfu) << 28) | ((static_cast<std::uint32_t>(m) & 7u) << 25) |
                            (raw & 0xffffffu);
    }
}

inline std::uint8_t compute_total_passes(const TexReq& req) {
    std::uint32_t lod = (req.grad >> 4) & 7u;
    std::uint32_t lf = req.grad & 0xfu;
    std::uint8_t m = static_cast<std::uint8_t>(std::min<std::uint32_t>(7u, lod + req.bias));
    if (req.mode == MODE_TRILIN) {
        return (lf == 0u || m == 7u) ? 1u : 2u;
    } else if (req.mode == MODE_ANISO) {
        std::uint32_t taps = (req.grad >> 11) & 0xfu;
        return static_cast<std::uint8_t>(std::clamp<std::uint32_t>(taps, 1u, 8u));
    }
    return 1u;
}

inline PassWork expand_pass(const ConfigState& cfg, const TexReq& req,
                            std::uint8_t slot_id, std::uint8_t pass_idx, std::uint8_t total_passes) {
    PassWork pw{};
    pw.stream = req.stream;
    pw.slot_id = slot_id;
    pw.pass_idx = pass_idx;
    pw.total_passes = total_passes;
    pw.is_quad = req.is_quad;
    pw.mode = req.mode;
    pw.surf = req.surf;

    std::uint32_t lod = (req.grad >> 4) & 7u;
    std::uint8_t base_m = static_cast<std::uint8_t>(std::min<std::uint32_t>(7u, lod + req.bias));
    std::uint8_t h = (req.mode == MODE_TRILIN && pass_idx == 1) ? static_cast<std::uint8_t>(base_m + 1u) : base_m;
    pw.mip = h;

    std::uint32_t du_bits = (req.grad >> 9) & 3u;
    std::uint32_t dv_bits = (req.grad >> 7) & 3u;
    std::int32_t dir_u = (du_bits == 3u) ? -1 : static_cast<std::int32_t>(du_bits);
    std::int32_t dir_v = (dv_bits == 3u) ? -1 : static_cast<std::int32_t>(dv_bits);

    std::uint32_t u = req.uv & 0xfffu;
    std::uint32_t v = (req.uv >> 16) & 0xfffu;
    std::uint32_t U = u >> h;
    std::uint32_t V = v >> h;
    std::int32_t base_ix = static_cast<std::int32_t>(U >> 4);
    std::int32_t base_iy = static_cast<std::int32_t>(V >> 4);
    if (req.mode == MODE_ANISO) {
        base_ix += dir_u * static_cast<std::int32_t>(pass_idx);
        base_iy += dir_v * static_cast<std::int32_t>(pass_idx);
    }

    int num_lanes = req.is_quad ? 4 : 1;
    int tap_span = (req.mode == MODE_NEAR) ? 1 : 2;

    std::array<std::pair<std::uint8_t, std::uint8_t>, 4> uniq{};
    std::uint8_t n_uniq = 0;

    auto add_blk = [&](std::uint8_t bx, std::uint8_t by) -> std::uint8_t {
        for (std::uint8_t i = 0; i < n_uniq; ++i) {
            if (uniq[i].first == bx && uniq[i].second == by) return i;
        }
        uniq[n_uniq] = {bx, by};
        return n_uniq++;
    };

    int max_dx = (req.is_quad ? 1 : 0) + (tap_span - 1);
    int max_dy = (req.is_quad ? 1 : 0) + (tap_span - 1);
    for (int dy = 0; dy <= max_dy; ++dy) {
        for (int dx = 0; dx <= max_dx; ++dx) {
            std::uint32_t cx = cfg.bound_coord(req.surf, h, base_ix + dx);
            std::uint32_t cy = cfg.bound_coord(req.surf, h, base_iy + dy);
            add_blk(static_cast<std::uint8_t>(cx >> 2), static_cast<std::uint8_t>(cy >> 2));
        }
    }

    pw.num_blocks = n_uniq;
    std::uint16_t first_vtile = 0;
    pw.crosses_tile = false;
    for (std::uint8_t i = 0; i < n_uniq; ++i) {
        std::uint8_t bx = uniq[i].first;
        std::uint8_t by = uniq[i].second;
        std::uint8_t tx = bx >> 2;
        std::uint8_t ty = by >> 2;
        std::uint16_t vtile = static_cast<std::uint16_t>((req.surf << 11) | (h << 8) | (ty << 4) | tx);
        if (i == 0) first_vtile = vtile;
        else if (vtile != first_vtile) pw.crosses_tile = true;

        BlockSpec bs{};
        bs.surf = req.surf;
        bs.mip = h;
        bs.bx = bx;
        bs.by = by;
        bs.vtile = vtile;
        bs.zmasked = cfg.is_zmasked(req.surf, tx, ty);
        bs.is_virt = cfg.surf[req.surf].virt;
        if (!bs.is_virt) {
            bs.phys_addr = (static_cast<std::uint32_t>(vtile) << 4) |
                           ((static_cast<std::uint32_t>(by & 3u)) << 2) | (bx & 3u);
        }
        pw.blocks[i] = bs;
    }

    pw.lane_mask.fill(0);
    for (int k = 0; k < num_lanes; ++k) {
        std::int32_t lx = base_ix + (k & 1);
        std::int32_t ly = base_iy + (k >> 1);
        std::uint8_t mask = 0;
        for (int dy = 0; dy < tap_span; ++dy) {
            for (int dx = 0; dx < tap_span; ++dx) {
                std::uint32_t cx = cfg.bound_coord(req.surf, h, lx + dx);
                std::uint32_t cy = cfg.bound_coord(req.surf, h, ly + dy);
                std::uint8_t idx = add_blk(static_cast<std::uint8_t>(cx >> 2),
                                           static_cast<std::uint8_t>(cy >> 2));
                mask |= static_cast<std::uint8_t>(1u << idx);
            }
        }
        pw.lane_mask[k] = mask;
    }

    int extra = 0;
    if (n_uniq == 2) extra = 1;
    else if (n_uniq >= 3) extra = 2;
    if (pw.crosses_tile) extra += 2;
    pw.splitter_rem = extra;
    pw.drain_idx = 0;
    return pw;
}

template <int N>
struct TreePLRU {
    std::array<bool, N - 1> bits{};
    void reset() { bits.fill(false); }

    void touch(int idx) {
        int node = 0, span = N, pos = idx;
        while (span > 1) {
            int half = span >> 1;
            if (pos < half) {
                bits[node] = true;
                node = 2 * node + 1;
            } else {
                bits[node] = false;
                node = 2 * node + 2;
                pos -= half;
            }
            span = half;
        }
    }

    int victim() const {
        int node = 0, span = N, idx = 0;
        while (span > 1) {
            int half = span >> 1;
            if (bits[node]) {
                idx += half;
                node = 2 * node + 2;
            } else {
                node = 2 * node + 1;
            }
            span = half;
        }
        return idx;
    }
};

struct TexSystem {
    const ConfigState* cfg = nullptr;

    std::array<SkidBuf<TexReq>, 2> shader_req_skid;
    std::array<SkidBuf<TexReply>, 2> shader_reply_skid;
    std::array<SkidBuf<DemandBlockReq>, 2> demand_blk_skid;
    SkidBuf<BlockReturn> blk_ret_skid;
    SkidBuf<PrefetchReq> prefetch_skid;
    SkidBuf<MemReq> mem_req_skid;
    SkidBuf<UpgradeReq> upgrade_skid;
    SkidBuf<FillReturn> fill_ret_skid;
    SkidBuf<MemReq> walk_req_skid;
    SkidBuf<WalkReturn> walk_ret_skid;

    int credits = 6;
    std::deque<PassWork> recirc_fifo;
    std::uint8_t burst_cnt = 0;
    std::uint8_t ingress_sel = 0;
    std::optional<PassWork> pass_exp;
    std::optional<PassWork> splitter;
    std::deque<PassWork> drain_q;
    std::deque<BlockReturn> zmask_stage;  // 1-cycle zero-bypass -> blk_ret_skid (keeps L1 hit at +2!)
    std::array<CompletionSlot, 12> ctable{};

    std::uint8_t blend_stream_sel = 0;
    int blend_busy = 0;
    std::deque<BlendItem> blend_pipe;

    struct TlbEntry {
        bool valid = false;
        std::uint16_t key = 0;
        std::uint16_t val = 0;
    };
    std::array<TlbEntry, 16> tlb{};
    TreePLRU<16> tlb_plru{};

    struct DirEntry {
        bool valid = false;
        std::uint8_t key = 0;
        std::uint16_t val = 0;
    };
    std::array<DirEntry, 8> dircache{};
    TreePLRU<8> dir_plru{};

    struct WalkerSlot {
        bool active = false;
        DemandBlockReq req{};
        int dir_miss_cnt = 0;
        int pt_delay = 0;
        bool need_dir = false;
        bool dir_issued = false;
        bool pt_issued = false;
        bool pt_done = false;
    };
    std::array<WalkerSlot, 4> walker{};
    std::optional<DemandBlockReq> virt_probe_stage;

    struct FhtEntry {
        bool valid = false;
        std::uint8_t last_bx = 0;
        std::uint8_t last_by = 0;
        std::int8_t stride_x = 0;
        std::int8_t stride_y = 0;
        std::uint8_t conf = 0;
    };
    std::array<FhtEntry, 16> fht{};
    std::optional<PrefetchReq> parent_staging;
    std::deque<PrefetchReq> pf_probe_q;
    int pf_spacing_cnt = 0;

    std::array<std::deque<DemandBlockReq>, 2> demand_fifo;
    struct L1Way {
        bool valid = false;
        std::uint16_t tag = 0;
        std::uint8_t rrpv = 3;
    };
    std::array<std::array<L1Way, 4>, 64> l1{};
    int l1_port_busy = 0;
    std::uint8_t l1_stream_sel = 0;

    struct MshrRequester {
        std::uint8_t stream = 0;
        std::uint8_t slot_id = 0;
        std::uint8_t blk_idx = 0;
    };
    struct Mshr {
        bool active = false;
        std::uint32_t addr = 0;
        std::uint8_t mip = 0;
        bool is_prefetch = false;
        std::uint8_t gen = 0;
        std::uint8_t num_req = 0;
        std::array<MshrRequester, 4> reqs{};
    };
    std::array<Mshr, 8> mshrs{};
    std::deque<FillReturn> fill_ret_fifo;
    struct FanoutState {
        bool active = false;
        std::uint8_t mshr_id = 0;
        std::uint8_t idx = 0;
        std::uint8_t count = 0;
        std::array<MshrRequester, 4> reqs{};
    } fanout{};
    std::optional<BlockReturn> l1_hit_stage;

    struct BankActive {
        bool active = false;
        MemReq req{};
        int access_rem = 0;
        bool ready_for_bus = false;
        int recovery_rem = 0;
    };
    std::array<std::deque<MemReq>, 4> bank_fifo;
    std::array<BankActive, 4> banks{};

    struct MemRecord {
        bool active = false;
        bool completed = false;
        bool upgraded = false;
        std::uint8_t gen = 0;
    };
    std::array<MemRecord, 8> mem_recs{};

    struct ReturnBus {
        bool busy = false;
        MemReq cur{};
        int beats_rem = 0;
        int turnaround_rem = 0;
        int last_bank = -1;
        bool last_was_walk = false;
        std::uint8_t bank_ptr = 0;
        std::uint8_t walk_burst_cnt = 0;
    } rbus{};

    void reset(const ConfigState* config) {
        cfg = config;
        for (auto& s : shader_req_skid) s.reset();
        for (auto& s : shader_reply_skid) s.reset();
        for (auto& s : demand_blk_skid) s.reset();
        blk_ret_skid.reset();
        prefetch_skid.reset();
        mem_req_skid.reset();
        upgrade_skid.reset();
        fill_ret_skid.reset();
        walk_req_skid.reset();
        walk_ret_skid.reset();

        credits = 6;
        recirc_fifo.clear();
        burst_cnt = 0;
        ingress_sel = 0;
        pass_exp.reset();
        splitter.reset();
        drain_q.clear();
        zmask_stage.clear();
        for (auto& c : ctable) c = CompletionSlot{};
        blend_stream_sel = 0;
        blend_busy = 0;
        blend_pipe.clear();

        for (auto& e : tlb) e = TlbEntry{};
        tlb_plru.reset();
        for (auto& e : dircache) e = DirEntry{};
        dir_plru.reset();
        for (auto& w : walker) w = WalkerSlot{};
        virt_probe_stage.reset();

        for (auto& e : fht) e = FhtEntry{};
        parent_staging.reset();
        pf_probe_q.clear();
        pf_spacing_cnt = 0;

        for (auto& f : demand_fifo) f.clear();
        for (auto& set : l1)
            for (auto& w : set) w = L1Way{};
        l1_port_busy = 0;
        l1_stream_sel = 0;
        for (auto& m : mshrs) m = Mshr{};
        fill_ret_fifo.clear();
        fanout = FanoutState{};
        l1_hit_stage.reset();

        for (auto& f : bank_fifo) f.clear();
        for (auto& b : banks) b = BankActive{};
        for (auto& r : mem_recs) r = MemRecord{};
        rbus = ReturnBus{};
    }

    int tlb_lookup(std::uint16_t vtile, bool update_plru) {
        for (int i = 0; i < 16; ++i) {
            if (tlb[i].valid && tlb[i].key == vtile) {
                if (update_plru) tlb_plru.touch(i);
                return i;
            }
        }
        return -1;
    }

    void tlb_install(std::uint16_t vtile, std::uint16_t phys) {
        int existing = tlb_lookup(vtile, true);
        if (existing >= 0) {
            tlb[existing].val = phys;
            return;
        }
        int slot = -1;
        for (int i = 0; i < 16; ++i) {
            if (!tlb[i].valid) { slot = i; break; }
        }
        if (slot < 0) slot = tlb_plru.victim();
        tlb[slot].valid = true;
        tlb[slot].key = vtile;
        tlb[slot].val = phys;
        tlb_plru.touch(slot);
    }

    int dir_lookup(std::uint8_t dkey, bool update_plru) {
        for (int i = 0; i < 8; ++i) {
            if (dircache[i].valid && dircache[i].key == dkey) {
                if (update_plru) dir_plru.touch(i);
                return i;
            }
        }
        return -1;
    }

    void dir_install(std::uint8_t dkey, std::uint16_t val) {
        int existing = dir_lookup(dkey, true);
        if (existing >= 0) {
            dircache[existing].val = val;
            return;
        }
        int slot = -1;
        for (int i = 0; i < 8; ++i) {
            if (!dircache[i].valid) { slot = i; break; }
        }
        if (slot < 0) slot = dir_plru.victim();
        dircache[slot].valid = true;
        dircache[slot].key = dkey;
        dircache[slot].val = val;
        dir_plru.touch(slot);
    }

    int l1_lookup(std::uint32_t addr, bool promote_hit) {
        std::uint32_t set = l1_set_index(addr);
        std::uint16_t tag = static_cast<std::uint16_t>(l1_tag(addr));
        for (int w = 0; w < 4; ++w) {
            if (l1[set][w].valid && l1[set][w].tag == tag) {
                if (promote_hit && l1[set][w].rrpv > 0) l1[set][w].rrpv--;
                return w;
            }
        }
        return -1;
    }

    void l1_install(std::uint32_t addr, std::uint8_t mip, bool is_prefetch) {
        std::uint32_t set = l1_set_index(addr);
        std::uint16_t tag = static_cast<std::uint16_t>(l1_tag(addr));
        std::uint8_t ins_rrpv = is_prefetch ? 3u : (mip >= 2u ? 1u : 2u);
        for (int w = 0; w < 4; ++w) {
            if (l1[set][w].valid && l1[set][w].tag == tag) {
                if (!is_prefetch && l1[set][w].rrpv > ins_rrpv) l1[set][w].rrpv = ins_rrpv;
                return;
            }
        }
        int victim = -1;
        for (int w = 0; w < 4; ++w) {
            if (!l1[set][w].valid) { victim = w; break; }
        }
        while (victim < 0) {
            for (int w = 0; w < 4; ++w) {
                if (l1[set][w].rrpv >= 3u) { victim = w; break; }
            }
            if (victim < 0) {
                for (int w = 0; w < 4; ++w) {
                    if (l1[set][w].rrpv < 3u) l1[set][w].rrpv++;
                }
            }
        }
        l1[set][victim].valid = true;
        l1[set][victim].tag = tag;
        l1[set][victim].rrpv = ins_rrpv;
    }

    void observe_fht(std::uint8_t stream, std::uint8_t surf, std::uint8_t mip,
                     std::uint8_t bx, std::uint8_t by) {
        std::uint8_t idx = static_cast<std::uint8_t>(((stream & 1u) << 3) | ((surf & 3u) << 1) | (mip & 1u));
        auto& e = fht[idx];
        if (!e.valid) {
            e.valid = true;
            e.last_bx = bx;
            e.last_by = by;
            e.stride_x = 0;
            e.stride_y = 0;
            e.conf = 0;
            return;
        }
        int dx = static_cast<int>(bx) - static_cast<int>(e.last_bx);
        int dy = static_cast<int>(by) - static_cast<int>(e.last_by);
        if (dx == 0 && dy == 0) return;
        e.last_bx = bx;
        e.last_by = by;
        if (dx == static_cast<int>(e.stride_x) && dy == static_cast<int>(e.stride_y) &&
            (dx != 0 || dy != 0)) {
            if (e.conf < 3u) e.conf++;
            if (e.conf >= 2u) {
                int bdim = (256 >> mip) >> 2;
                if (bdim < 1) bdim = 1;
                auto bound_b = [&](int c) -> std::uint8_t {
                    if (cfg->surf[surf].clamp) {
                        if (c < 0) return 0;
                        if (c >= bdim) return static_cast<std::uint8_t>(bdim - 1);
                        return static_cast<std::uint8_t>(c);
                    }
                    return static_cast<std::uint8_t>(c & (bdim - 1));
                };
                std::uint8_t nbx = bound_b(static_cast<int>(bx) + dx);
                std::uint8_t nby = bound_b(static_cast<int>(by) + dy);
                std::uint8_t ntx = nbx >> 2;
                std::uint8_t nty = nby >> 2;
                if (!cfg->is_zmasked(surf, ntx, nty)) {
                    PrefetchReq pf{};
                    pf.stream = stream;
                    pf.surf = surf;
                    pf.mip = mip;
                    pf.bx = nbx;
                    pf.by = nby;
                    pf.vtile = static_cast<std::uint16_t>((surf << 11) | (mip << 8) | (nty << 4) | ntx);
                    pf.is_parent = false;
                    pf.delay = 2;
                    if (pf_probe_q.size() < 4) pf_probe_q.push_back(pf);
                }
                if (mip < 7u) {
                    std::uint8_t pm = static_cast<std::uint8_t>(mip + 1u);
                    std::uint8_t pbx = nbx >> 1;
                    std::uint8_t pby = nby >> 1;
                    std::uint8_t ptx = pbx >> 2;
                    std::uint8_t pty = pby >> 2;
                    if (!cfg->is_zmasked(surf, ptx, pty)) {
                        PrefetchReq ppf{};
                        ppf.stream = stream;
                        ppf.surf = surf;
                        ppf.mip = pm;
                        ppf.bx = pbx;
                        ppf.by = pby;
                        ppf.vtile = static_cast<std::uint16_t>((surf << 11) | (pm << 8) | (pty << 4) | ptx);
                        ppf.is_parent = true;
                        ppf.delay = 2;
                        if (!parent_staging.has_value()) parent_staging = ppf;
                    }
                }
            }
        } else {
            if (e.conf == 0u) {
                e.stride_x = static_cast<std::int8_t>(dx);
                e.stride_y = static_cast<std::int8_t>(dy);
                e.conf = 1u;
            } else {
                e.conf--;
            }
        }
    }

    void step(const std::array<bool, 2>& pressure) {
        // ============================================================
        // 0. DRAIN RETURN SKIDS PUSHED IN PREVIOUS CYCLE (1-cycle skid latency!)
        // ============================================================
        if (!fill_ret_skid.empty() && fill_ret_fifo.size() < 4) {
            fill_ret_fifo.push_back(fill_ret_skid.pop());
        }
        std::optional<WalkReturn> arrived_walk_ret;
        if (!walk_ret_skid.empty()) {
            arrived_walk_ret = walk_ret_skid.pop();
        }

        // ============================================================
        // 1. SHARED MEMORY: 64-bit Split Return Bus + 4 SRAM Banks
        // ============================================================
        auto finish_bus_transfer = [&]() -> bool {
            if (rbus.cur.is_walk) {
                if (!walk_ret_skid.can_push()) return false;
                WalkReturn wr{};
                wr.walker_id = rbus.cur.mshr_id;
                wr.is_dir = rbus.cur.is_dir;
                if (rbus.cur.is_dir) {
                    wr.key = static_cast<std::uint16_t>(rbus.cur.addr & 0x7fu);
                    wr.val = static_cast<std::uint16_t>(wr.key << 6);
                } else {
                    wr.key = static_cast<std::uint16_t>(rbus.cur.addr & 0x1fffu);
                    wr.val = cfg->lookup_pt(wr.key);
                }
                walk_ret_skid.push(wr);
            } else {
                if (!fill_ret_skid.can_push()) return false;
                fill_ret_skid.push(FillReturn{rbus.cur.mshr_id, rbus.cur.gen});
                mem_recs[rbus.cur.mshr_id].completed = true;
                mem_recs[rbus.cur.mshr_id].active = false;
            }
            auto& bk = banks[rbus.cur.bank];
            bk.active = false;
            bk.ready_for_bus = false;
            bk.recovery_rem = 4;  // 3 full idle recovery cycles (walk=10+1+3=14, fill=10+2+3=15)
            rbus.last_bank = rbus.cur.bank;
            rbus.last_was_walk = rbus.cur.is_walk;
            rbus.busy = false;
            rbus.turnaround_rem = 2;  // 2 full idle turnaround cycles on bank/class switch
            return true;
        };

        if (rbus.busy) {
            rbus.beats_rem--;
            if (rbus.beats_rem == 0) {
                if (!finish_bus_transfer()) rbus.beats_rem = 1;
            }
        } else {
            bool ta_ready = (rbus.turnaround_rem == 0);
            if (rbus.turnaround_rem > 0) rbus.turnaround_rem--;
            bool any_walk = false, any_fill = false;
            for (int i = 0; i < 4; ++i) {
                if (banks[i].active && banks[i].ready_for_bus) {
                    if (banks[i].req.is_walk) any_walk = true;
                    else any_fill = true;
                }
            }
            bool prefer_walk = any_walk && (!any_fill || rbus.walk_burst_cnt < 3u);
            auto try_pick = [&](bool want_walk) -> int {
                for (int off = 0; off < 4; ++off) {
                    int b = (rbus.bank_ptr + off) & 3;
                    if (banks[b].active && banks[b].ready_for_bus && banks[b].req.is_walk == want_walk) {
                        bool need_ta = (rbus.last_bank >= 0 && (b != rbus.last_bank || want_walk != rbus.last_was_walk));
                        if (!need_ta || ta_ready) return b;
                    }
                }
                return -1;
            };
            int chosen = -1;
            if (prefer_walk) {
                chosen = try_pick(true);
                if (chosen < 0 && any_fill) chosen = try_pick(false);
            } else {
                chosen = try_pick(false);
                if (chosen < 0 && any_walk) chosen = try_pick(true);
            }
            if (chosen >= 0) {
                rbus.busy = true;
                rbus.cur = banks[chosen].req;
                rbus.beats_rem = rbus.cur.is_walk ? 1 : 2;
                int n_rdy_class = 0;
                for (int k = 0; k < 4; ++k) {
                    if (banks[k].active && banks[k].ready_for_bus &&
                        banks[k].req.is_walk == rbus.cur.is_walk) {
                        n_rdy_class++;
                    }
                }
                if (n_rdy_class > 1) {
                    rbus.bank_ptr = static_cast<std::uint8_t>((chosen + 1) & 3);
                }
                if (rbus.cur.is_walk) {
                    if (any_fill && rbus.walk_burst_cnt < 3u) rbus.walk_burst_cnt++;
                } else {
                    rbus.walk_burst_cnt = 0;
                }
                // Consume 1st beat on this cycle
                rbus.beats_rem--;
                if (rbus.beats_rem == 0) {
                    if (!finish_bus_transfer()) rbus.beats_rem = 1;
                }
            }
        }

        // Drain memory-side request skids (1-cycle skid latency) before bank arbitration
        if (!upgrade_skid.empty()) {
            UpgradeReq u = upgrade_skid.pop();
            if (mem_recs[u.mshr_id].active && mem_recs[u.mshr_id].gen == u.gen) {
                mem_recs[u.mshr_id].upgraded = true;
            }
        }
        if (!walk_req_skid.empty()) {
            const auto& wr = walk_req_skid.front();
            if (bank_fifo[wr.bank].size() < 4) bank_fifo[wr.bank].push_back(walk_req_skid.pop());
        }
        if (!mem_req_skid.empty()) {
            const auto& mr = mem_req_skid.front();
            if (bank_fifo[mr.bank].size() < 4) {
                MemReq r = mem_req_skid.pop();
                mem_recs[r.mshr_id].active = true;
                mem_recs[r.mshr_id].completed = false;
                mem_recs[r.mshr_id].upgraded = false;
                mem_recs[r.mshr_id].gen = r.gen;
                bank_fifo[r.bank].push_back(r);
            }
        }

        // Advance 4 SRAM Banks (uniform 10-cycle access for walk and fill)
        for (int b = 0; b < 4; ++b) {
            auto& bk = banks[b];
            if (bk.active) {
                if (!bk.ready_for_bus) {
                    bk.access_rem--;
                    if (bk.access_rem <= 0) bk.ready_for_bus = true;
                }
            } else {
                if (bk.recovery_rem > 0) {
                    bk.recovery_rem--;
                } else if (!bank_fifo[b].empty()) {
                    int pick = 0;
                    for (int i = 0; i < static_cast<int>(bank_fifo[b].size()); ++i) {
                        const auto& mr = bank_fifo[b][i];
                        bool prio = mr.is_walk || !mr.is_prefetch ||
                                    (mr.is_prefetch && mem_recs[mr.mshr_id].upgraded &&
                                     mem_recs[mr.mshr_id].gen == mr.gen);
                        if (prio) { pick = i; break; }
                    }
                    bk.req = bank_fifo[b][pick];
                    bank_fifo[b].erase(bank_fifo[b].begin() + pick);
                    bk.active = true;
                    bk.access_rem = 9;
                    bk.ready_for_bus = false;
                }
            }
        }

        // ============================================================
        // 2. COMPLETION TABLE, BLEND PIPELINE & SHADER REPLY SKIDS
        // ============================================================
        if (!blend_pipe.empty()) {
            for (auto& bi : blend_pipe) {
                if (bi.rem > 0) bi.rem--;
            }
            if (blend_pipe.front().rem == 0) {
                auto& bi = blend_pipe.front();
                if (shader_reply_skid[bi.stream].can_push()) {
                    TexReply rep{};
                    rep.stream = bi.stream;
                    rep.tag = bi.tag;
                    rep.is_quad = bi.is_quad;
                    rep.lane = bi.lane;
                    rep.scalar_val = bi.scalar_val;
                    rep.lane_val = bi.lane_val;
                    shader_reply_skid[bi.stream].push(rep);
                    blend_pipe.pop_front();
                }
            }
        }

        // Intermediate-pass recirculation
        for (int i = 0; i < 12; ++i) {
            auto& cs = ctable[i];
            if (!cs.active) continue;
            bool is_last_pass = (cs.pass_idx + 1u >= cs.total_passes);
            if (!is_last_pass && cs.pass_issued && !cs.recirc_pending && !cs.wait_recirc_enqueue &&
                (cs.ready_mask & cs.expected_mask) == cs.expected_mask) {
                cs.recirc_pending = true;
                cs.recirc_timer = 4;
            }
            if (cs.recirc_pending) {
                cs.recirc_timer--;
                if (cs.recirc_timer <= 0) {
                    cs.recirc_pending = false;
                    cs.wait_recirc_enqueue = true;
                }
            }
            if (cs.wait_recirc_enqueue && recirc_fifo.size() < 6) {
                cs.pass_idx++;
                cs.pass_issued = false;
                cs.ready_mask = 0;
                cs.wait_recirc_enqueue = false;
                PassWork next_pw = expand_pass(*cfg, cs.req, static_cast<std::uint8_t>(i),
                                               cs.pass_idx, cs.total_passes);
                recirc_fifo.push_back(next_pw);
            }
        }

        // Final-pass iterative blend launch (1 lane per cycle; flip blend_stream_sel only on contention!)
        auto has_blend_ready = [&](std::uint8_t s) -> int {
            for (int i = 0; i < 12; ++i) {
                const auto& cs = ctable[i];
                if (!cs.active || cs.req.stream != s) continue;
                bool is_last_pass = (cs.pass_idx + 1u >= cs.total_passes);
                if (!is_last_pass || !cs.pass_issued || cs.final_done) continue;
                int max_lanes = cs.req.is_quad ? 4 : 1;
                if (cs.next_lane < max_lanes) {
                    std::uint8_t need = cs.lane_mask[cs.next_lane];
                    if ((cs.ready_mask & need) == need) return i;
                }
            }
            return -1;
        };
        if (blend_busy > 0) blend_busy--;
        int bpick = -1;
        if (blend_busy == 0) {
            int bs0 = has_blend_ready(0);
            int bs1 = has_blend_ready(1);
            if (bs0 >= 0 && bs1 >= 0) {
                if (pressure[0] && !pressure[1]) bpick = bs0;
                else if (pressure[1] && !pressure[0]) bpick = bs1;
                else bpick = (blend_stream_sel == 0) ? bs0 : bs1;
                blend_stream_sel = static_cast<std::uint8_t>(ctable[bpick].req.stream ^ 1u);
            } else if (bs0 >= 0) {
                bpick = bs0;
            } else if (bs1 >= 0) {
                bpick = bs1;
            }
        }
        if (bpick >= 0) {
            auto& cs = ctable[bpick];
            int max_lanes = cs.req.is_quad ? 4 : 1;
            BlendItem bi{};
            bi.stream = cs.req.stream;
            bi.tag = cs.req.tag;
            bi.is_quad = cs.req.is_quad;
            bi.lane = cs.next_lane;
            bi.scalar_val = cs.req.scalar_result;
            bi.lane_val = cs.req.quad_result[cs.next_lane];
            int tp = static_cast<int>(cs.total_passes);
            int stage0_cyc = (cs.req.mode == MODE_ANISO && tp > 1) ? (2 * tp - 1) : 1;
            bi.rem = 4 + stage0_cyc;
            blend_pipe.push_back(bi);
            blend_busy = stage0_cyc;
            cs.next_lane++;
            if (cs.next_lane >= max_lanes) {
                cs.final_done = true;
                cs.active = false;
            }
        }

        // Deliver blk_ret_skid -> Completion Table
        if (!blk_ret_skid.empty()) {
            BlockReturn br = blk_ret_skid.pop();
            auto& cs = ctable[br.slot_id];
            if (cs.active) cs.ready_mask |= static_cast<std::uint8_t>(1u << br.blk_idx);
        }

        // ============================================================
        // 3. SHARED L1 CACHE, MSHRs, FILL FANOUT & ZMASK BYPASS
        // ============================================================
        bool pushed_blk_ret = false;
        // Zero-tile bypass stage -> blk_ret_skid (doesn't contend with L1 port, shares blk_ret_skid or direct!)
        if (!zmask_stage.empty() && blk_ret_skid.can_push()) {
            blk_ret_skid.push(zmask_stage.front());
            zmask_stage.pop_front();
            pushed_blk_ret = true;
        }
        if (!pushed_blk_ret && l1_hit_stage.has_value() && blk_ret_skid.can_push()) {
            blk_ret_skid.push(*l1_hit_stage);
            l1_hit_stage.reset();
            pushed_blk_ret = true;
        }
        bool was_fanout_active = fanout.active;
        int free_mshr_after_l1 = -1;
        if (!pushed_blk_ret && fanout.active && blk_ret_skid.can_push()) {
            const auto& r = fanout.reqs[fanout.idx];
            blk_ret_skid.push(BlockReturn{r.stream, r.slot_id, r.blk_idx});
            fanout.idx++;
            if (fanout.idx >= fanout.count) {
                fanout.active = false;
                free_mshr_after_l1 = fanout.mshr_id;
            }
            pushed_blk_ret = true;
        }

        if (l1_port_busy > 0) l1_port_busy--;
        if (l1_port_busy == 0) {
            if (!fill_ret_fifo.empty() && !fanout.active) {
                FillReturn fr = fill_ret_fifo.front();
                fill_ret_fifo.pop_front();
                auto& m = mshrs[fr.mshr_id];
                l1_install(m.addr, m.mip, m.is_prefetch);
                l1_port_busy = 2;
                if (m.num_req > 0) {
                    fanout.active = true;
                    fanout.mshr_id = fr.mshr_id;
                    fanout.idx = 0;
                    fanout.count = m.num_req;
                    fanout.reqs = m.reqs;
                } else {
                    m.active = false;
                    m.gen ^= 1u;
                }
            } else {
                bool v0 = !demand_fifo[0].empty();
                bool v1 = !demand_fifo[1].empty();
                int d_pick = -1;
                if (v0 && v1) {
                    if (pressure[0] && !pressure[1]) d_pick = 0;
                    else if (pressure[1] && !pressure[0]) d_pick = 1;
                    else d_pick = l1_stream_sel;
                } else if (v0) d_pick = 0;
                else if (v1) d_pick = 1;

                if (d_pick >= 0 && !l1_hit_stage.has_value() && !was_fanout_active) {
                    const auto& req = demand_fifo[d_pick].front();
                    int way = l1_lookup(req.phys_addr, true);
                    if (way >= 0) {
                        l1_hit_stage = BlockReturn{req.stream, req.slot_id, req.blk_idx};
                        demand_fifo[d_pick].pop_front();
                        l1_port_busy = 2;
                        if (v0 && v1) l1_stream_sel = static_cast<std::uint8_t>(d_pick ^ 1);
                    } else {
                        int match = -1, free_m = -1;
                        for (int i = 0; i < 8; ++i) {
                            if (mshrs[i].active) {
                                if (mshrs[i].addr == req.phys_addr) match = i;
                            } else if (free_m < 0) free_m = i;
                        }
                        if (match >= 0) {
                            auto& m = mshrs[match];
                            if (m.num_req < 4 && (!m.is_prefetch || upgrade_skid.can_push())) {
                                m.reqs[m.num_req++] = MshrRequester{req.stream, req.slot_id, req.blk_idx};
                                if (m.is_prefetch) {
                                    m.is_prefetch = false;
                                    upgrade_skid.push(UpgradeReq{static_cast<std::uint8_t>(match), m.gen});
                                }
                                demand_fifo[d_pick].pop_front();
                                l1_port_busy = 1;
                                if (v0 && v1) l1_stream_sel = static_cast<std::uint8_t>(d_pick ^ 1);
                            }
                        } else if (free_m >= 0 && mem_req_skid.can_push()) {
                            auto& m = mshrs[free_m];
                            m.active = true;
                            m.addr = req.phys_addr;
                            m.mip = req.mip;
                            m.is_prefetch = false;
                            m.num_req = 1;
                            m.reqs[0] = MshrRequester{req.stream, req.slot_id, req.blk_idx};
                            MemReq mr{};
                            mr.is_walk = false;
                            mr.is_prefetch = false;
                            mr.mshr_id = static_cast<std::uint8_t>(free_m);
                            mr.gen = m.gen;
                            mr.addr = req.phys_addr;
                            mr.bank = static_cast<std::uint8_t>(sram_bank(req.phys_addr));
                            mem_req_skid.push(mr);
                            demand_fifo[d_pick].pop_front();
                            l1_port_busy = 2;
                            if (v0 && v1) l1_stream_sel = static_cast<std::uint8_t>(d_pick ^ 1);
                        }
                    }
                } else if (!prefetch_skid.empty()) {
                    const auto& pf = prefetch_skid.front();
                    int way = l1_lookup(pf.phys_addr, false);
                    if (way >= 0) {
                        prefetch_skid.pop();
                        l1_port_busy = 2;
                    } else {
                        int match = -1, free_m = -1;
                        for (int i = 0; i < 8; ++i) {
                            if (mshrs[i].active) {
                                if (mshrs[i].addr == pf.phys_addr) match = i;
                            } else if (free_m < 0) free_m = i;
                        }
                        if (match >= 0) {
                            prefetch_skid.pop();
                            l1_port_busy = 1;
                        } else if (free_m >= 0 && mem_req_skid.can_push()) {
                            auto& m = mshrs[free_m];
                            m.active = true;
                            m.addr = pf.phys_addr;
                            m.mip = pf.mip;
                            m.is_prefetch = true;
                            m.num_req = 0;
                            MemReq mr{};
                            mr.is_walk = false;
                            mr.is_prefetch = true;
                            mr.mshr_id = static_cast<std::uint8_t>(free_m);
                            mr.gen = m.gen;
                            mr.addr = pf.phys_addr;
                            mr.bank = static_cast<std::uint8_t>(sram_bank(pf.phys_addr));
                            mem_req_skid.push(mr);
                            prefetch_skid.pop();
                            l1_port_busy = 2;
                        }
                    }
                }
            }
        }

        if (free_mshr_after_l1 >= 0) {
            mshrs[free_mshr_after_l1].active = false;
            mshrs[free_mshr_after_l1].gen ^= 1u;
        }
        for (int s = 0; s < 2; ++s) {
            if (!demand_blk_skid[s].empty() && demand_fifo[s].size() < 4) {
                demand_fifo[s].push_back(demand_blk_skid[s].pop());
            }
        }

        // ============================================================
        // 4. PREFETCHER PROBE QUEUE & PARENT STAGING SLOT
        // ============================================================
        if (pf_spacing_cnt > 0) pf_spacing_cnt--;
        if (parent_staging.has_value() && pf_probe_q.size() < 4) {
            pf_probe_q.push_back(*parent_staging);
            parent_staging.reset();
        }
        for (auto& pf : pf_probe_q) {
            if (pf.delay > 0) pf.delay--;
        }
        if (!pf_probe_q.empty() && pf_probe_q.front().delay == 0 && pf_spacing_cnt == 0 && prefetch_skid.can_push()) {
            PrefetchReq pf = pf_probe_q.front();
            pf_probe_q.pop_front();
            bool ok = true;
            if (cfg->surf[pf.surf].virt) {
                int ti = tlb_lookup(pf.vtile, true);
                if (ti < 0) ok = false;
                else {
                    std::uint16_t phys = tlb[ti].val;
                    pf.phys_addr = (static_cast<std::uint32_t>(phys) << 4) |
                                   ((static_cast<std::uint32_t>(pf.by & 3u)) << 2) | (pf.bx & 3u);
                }
            } else {
                pf.phys_addr = (static_cast<std::uint32_t>(pf.vtile) << 4) |
                               ((static_cast<std::uint32_t>(pf.by & 3u)) << 2) | (pf.bx & 3u);
            }
            if (ok) {
                prefetch_skid.push(pf);
                pf_spacing_cnt = 4;
            }
        }

        // ============================================================
        // 5. SHARED TRANSLATION: WALKER, DIRCACHE, TLB
        // ============================================================
        std::array<bool, 4> w_was_active{};
        for (int i = 0; i < 4; ++i) w_was_active[i] = walker[i].active;
        bool pushed_walk_req = false;
        std::array<bool, 2> pushed_dem_blk{false, false};

        // Commit arrived walk_ret_skid before advancing walker slots (1-cycle skid latency)
        if (arrived_walk_ret.has_value()) {
            WalkReturn wr = *arrived_walk_ret;
            auto& ws = walker[wr.walker_id];
            if (wr.is_dir) {
                dir_install(static_cast<std::uint8_t>(wr.key), wr.val);
                ws.need_dir = false;
                ws.pt_delay = 1;
            } else {
                tlb_install(wr.key, wr.val);
                ws.pt_done = true;
            }
        }

        for (int i = 0; i < 4; ++i) {
            auto& ws = walker[i];
            if (!ws.active) continue;
            if (ws.pt_done) {
                if (!pushed_dem_blk[ws.req.stream] && demand_blk_skid[ws.req.stream].can_push()) {
                    int ti = tlb_lookup(ws.req.vtile, true);
                    std::uint16_t phys = (ti >= 0) ? tlb[ti].val : cfg->lookup_pt(ws.req.vtile);
                    ws.req.phys_addr = (static_cast<std::uint32_t>(phys) << 4) |
                                       ((static_cast<std::uint32_t>(ws.req.by & 3u)) << 2) | (ws.req.bx & 3u);
                    ws.req.translated = true;
                    observe_fht(ws.req.stream, ws.req.surf, ws.req.mip, ws.req.bx, ws.req.by);
                    demand_blk_skid[ws.req.stream].push(ws.req);
                    pushed_dem_blk[ws.req.stream] = true;
                    ws.active = false;
                }
            } else if (ws.need_dir) {
                if (ws.dir_miss_cnt > 0) {
                    ws.dir_miss_cnt--;
                } else if (!ws.dir_issued && !pushed_walk_req && walk_req_skid.can_push()) {
                    std::uint8_t ty = static_cast<std::uint8_t>((ws.req.vtile >> 4) & 0xfu);
                    std::uint8_t dkey = static_cast<std::uint8_t>(
                        ((ws.req.surf & 3u) << 5) | ((ws.req.mip & 7u) << 2) | ((ty >> 2) & 3u));
                    std::uint32_t waddr = 0x18000u | dkey;
                    MemReq mr{};
                    mr.is_walk = true;
                    mr.is_dir = true;
                    mr.mshr_id = static_cast<std::uint8_t>(i);
                    mr.addr = waddr;
                    mr.bank = static_cast<std::uint8_t>(sram_bank(waddr));
                    walk_req_skid.push(mr);
                    pushed_walk_req = true;
                    ws.dir_issued = true;
                }
            } else if (!ws.pt_issued) {
                if (ws.pt_delay > 0) {
                    ws.pt_delay--;
                } else if (!pushed_walk_req && walk_req_skid.can_push()) {
                    std::uint32_t waddr = 0x10000u | ws.req.vtile;
                    MemReq mr{};
                    mr.is_walk = true;
                    mr.is_dir = false;
                    mr.mshr_id = static_cast<std::uint8_t>(i);
                    mr.addr = waddr;
                    mr.bank = static_cast<std::uint8_t>(sram_bank(waddr));
                    walk_req_skid.push(mr);
                    pushed_walk_req = true;
                    ws.pt_issued = true;
                }
            }
        }

        if (virt_probe_stage.has_value()) {
            const auto& req = *virt_probe_stage;
            int ti = tlb_lookup(req.vtile, true);
            if (ti >= 0) {
                if (!pushed_dem_blk[req.stream] && demand_blk_skid[req.stream].can_push()) {
                    DemandBlockReq out = req;
                    std::uint16_t phys = tlb[ti].val;
                    out.phys_addr = (static_cast<std::uint32_t>(phys) << 4) |
                                    ((static_cast<std::uint32_t>(out.by & 3u)) << 2) | (out.bx & 3u);
                    out.translated = true;
                    observe_fht(out.stream, out.surf, out.mip, out.bx, out.by);
                    demand_blk_skid[out.stream].push(out);
                    pushed_dem_blk[out.stream] = true;
                    virt_probe_stage.reset();
                }
            } else {
                int free_w = -1;
                for (int i = 0; i < 4; ++i) {
                    if (!w_was_active[i]) { free_w = i; break; }
                }
                if (free_w >= 0) {
                    auto& ws = walker[free_w];
                    ws = WalkerSlot{};
                    ws.active = true;
                    ws.req = req;
                    std::uint8_t ty = static_cast<std::uint8_t>((req.vtile >> 4) & 0xfu);
                    std::uint8_t dkey = static_cast<std::uint8_t>(
                        ((req.surf & 3u) << 5) | ((req.mip & 7u) << 2) | ((ty >> 2) & 3u));
                    int di = dir_lookup(dkey, true);
                    if (di >= 0) {
                        ws.need_dir = false;
                        ws.pt_delay = 1;
                    } else {
                        ws.need_dir = true;
                        ws.dir_miss_cnt = 3;
                    }
                    virt_probe_stage.reset();
                }
            }
        }

        // ============================================================
        // 6. FRONT-END: DRAIN QUEUE -> ZMASK / DIRECT / VIRTUAL TLB
        // ============================================================
        if (!drain_q.empty()) {
            auto& pw = drain_q.front();
            const auto& bs = pw.blocks[pw.drain_idx];
            bool sent = false;
            if (bs.zmasked) {
                zmask_stage.push_back(BlockReturn{pw.stream, pw.slot_id, pw.drain_idx});
                sent = true;
            } else if (!bs.is_virt) {
                if (!pushed_dem_blk[pw.stream] && demand_blk_skid[pw.stream].can_push()) {
                    DemandBlockReq dr{};
                    dr.stream = pw.stream;
                    dr.slot_id = pw.slot_id;
                    dr.blk_idx = pw.drain_idx;
                    dr.surf = bs.surf;
                    dr.mip = bs.mip;
                    dr.bx = bs.bx;
                    dr.by = bs.by;
                    dr.vtile = bs.vtile;
                    dr.phys_addr = bs.phys_addr;
                    dr.translated = true;
                    observe_fht(dr.stream, dr.surf, dr.mip, dr.bx, dr.by);
                    demand_blk_skid[pw.stream].push(dr);
                    pushed_dem_blk[pw.stream] = true;
                    sent = true;
                }
            } else {
                if (!virt_probe_stage.has_value()) {
                    DemandBlockReq dr{};
                    dr.stream = pw.stream;
                    dr.slot_id = pw.slot_id;
                    dr.blk_idx = pw.drain_idx;
                    dr.surf = bs.surf;
                    dr.mip = bs.mip;
                    dr.bx = bs.bx;
                    dr.by = bs.by;
                    dr.vtile = bs.vtile;
                    dr.translated = false;
                    virt_probe_stage = dr;
                    sent = true;
                }
            }
            if (sent) {
                pw.drain_idx++;
                if (pw.drain_idx >= pw.num_blocks) drain_q.pop_front();
            }
        }

        // 2D Splitter / Dedup -> Drain Queue
        if (splitter.has_value()) {
            if (splitter->splitter_rem > 0) {
                splitter->splitter_rem--;
            } else if (drain_q.size() < 2) {
                auto& cs = ctable[splitter->slot_id];
                cs.num_blocks = splitter->num_blocks;
                cs.expected_mask = static_cast<std::uint8_t>((1u << splitter->num_blocks) - 1u);
                cs.lane_mask = splitter->lane_mask;
                cs.pass_issued = true;
                drain_q.push_back(*splitter);
                splitter.reset();
            }
        }

        // Pass Expander -> 2D Splitter
        if (pass_exp.has_value() && !splitter.has_value()) {
            splitter = *pass_exp;
            pass_exp.reset();
        }

        // Front-end Ingress Arbiter -> Pass Expander
        if (!pass_exp.has_value()) {
            bool has_recirc = !recirc_fifo.empty();
            auto s_elig = [&](int s) -> bool {
                if (shader_req_skid[s].empty()) return false;
                std::uint8_t tp = compute_total_passes(shader_req_skid[s].front());
                return (tp <= 1u) || (credits > 0);
            };
            bool has_s0 = s_elig(0);
            bool has_s1 = s_elig(1);
            bool has_new = (has_s0 || has_s1);
            int free_slot = -1;
            for (int i = 0; i < 12; ++i) {
                if (!ctable[i].active) { free_slot = i; break; }
            }
            if (free_slot < 0) has_new = false;

            bool pick_recirc = has_recirc && (!has_new || burst_cnt < 3u);
            if (pick_recirc) {
                pass_exp = recirc_fifo.front();
                recirc_fifo.pop_front();
                if (pass_exp->pass_idx + 1u >= pass_exp->total_passes && credits < 6) credits++;
                if (burst_cnt < 7u) burst_cnt++;
            } else if (has_new) {
                int s_pick = -1;
                if (has_s0 && has_s1) {
                    if (pressure[0] && !pressure[1]) s_pick = 0;
                    else if (pressure[1] && !pressure[0]) s_pick = 1;
                    else s_pick = ingress_sel;
                } else if (has_s0) s_pick = 0;
                else s_pick = 1;

                TexReq req = shader_req_skid[s_pick].pop();
                compute_sample_functional(*cfg, req);
                std::uint8_t total_p = compute_total_passes(req);
                auto& cs = ctable[free_slot];
                cs = CompletionSlot{};
                cs.active = true;
                cs.req = req;
                cs.pass_idx = 0;
                cs.total_passes = total_p;
                cs.next_lane = 0;
                pass_exp = expand_pass(*cfg, req, static_cast<std::uint8_t>(free_slot), 0, total_p);
                if (total_p > 1u) credits--;
                burst_cnt = 0;
                if (has_s0 && has_s1) ingress_sel = static_cast<std::uint8_t>(s_pick ^ 1);
            }
        }
    }
};

}  // namespace texvp
