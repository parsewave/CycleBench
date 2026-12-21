#include "sim_core.h"
#include <algorithm>
#include <cstring>

namespace dvp {

namespace {

inline U32 win_boundary(U32 a) {
    if (a < 4096u) return 4096u;
    if (a < 8192u) return 8192u;
    if (a < 65536u) return 65536u;
    return SimCore::MEM_SIZE;
}

inline int8_t s8(uint8_t b) {
    return static_cast<int8_t>(b);
}

enum class MemSrc : uint8_t {
    TILE0_ACT, TILE0_WT, TILE0_IDX,
    TILE1_ACT, TILE1_WT, TILE1_IDX,
    DMA_RD, CACHE0_FILL, CACHE1_FILL
};

enum class MemWrSrc : uint8_t {
    ACC_WR0, ACC_WR1, DMA_WR
};

struct ExtReq {
    bool is_write = false;
    U32 addr = 0;       // 32-byte aligned line address
    uint8_t mask = 0xff;// 8-word mask for writes
    std::array<uint8_t, 32> wdata{};
    MemSrc rd_dst = MemSrc::DMA_RD;
    MemWrSrc wr_src = MemWrSrc::DMA_WR;
    U32 tag_id = 0;     // burst / split group
    U32 seq_in_burst = 0;
    U32 burst_len = 1;
    U32 eng = 0;
    U32 enqueue_cycle = 0;
    bool issued_to_bank = false;
    bool bank_done = false;
    bool bus_done = false;
    bool wake_paid = false;
    U32 ready_cycle = 0;
};

struct BackReq {
    bool is_write = false;
    U32 addr = 0;
    uint8_t mask = 0xff;
    std::array<uint8_t, 32> wdata{};
    MemSrc rd_dst = MemSrc::DMA_RD;
    MemWrSrc wr_src = MemWrSrc::ACC_WR0;
    U32 eng = 0;
    U32 done_cycle = 0;
};

struct CacheWay {
    bool valid = false;
    U32 tag = 0;
    U32 rrpv = 3;
    U32 owner = 0;
    bool shared = false;
    std::array<uint8_t, 32> data{};
};

struct CacheMissCtrl {
    bool active = false;
    bool sent_to_skid = false;
    U32 addr = 0;
    U32 eng = 0;
    bool gather = false;
    MemSrc dst = MemSrc::TILE0_ACT;
    U32 ready_cycle = 0;
};

struct MissSkidItem {
    U32 addr = 0;
    U32 bank = 0;
    U32 eng = 0;
    bool gather = false;
    MemSrc dst = MemSrc::TILE0_ACT;
};

struct AccEntry {
    U32 pixel = 0;
    U32 dest = 0;
    U32 ch_grp = 0;
    U32 post = 0;
    U32 k_ops = 0;
    U32 val = 0;
    bool zero = false;
};

struct ChainWord {
    U32 pos = 0; // 0..7 in line
    U32 val = 0;
    U32 k_ops = 0;
    U32 post_val = 0;
};

struct WriteSkidEntry {
    U32 line_addr = 0;
    uint8_t mask = 0;
    std::array<uint8_t, 32> data{};
    U32 eng = 0;
    U32 ready_cycle = 0; // when post unit finishes
};

struct RobLine {
    bool requested = false;
    bool valid = false;
    U32 line_addr = 0;
    U32 p_tag = 0;
    std::array<uint8_t, 32> data{};
};

struct CoalSlot {
    bool allocated = false;
    bool ready = false;
    U32 line_addr = 0;
    U32 ref_cnt = 0; // active refs in assembly FIFO (max 8 merged)
    U32 alloc_cnt = 0; // total merged into this slot (<= 8)
    std::array<uint8_t, 32> data{};
};

struct AsmItem {
    bool zero = false;
    U32 slot = 0;
    U32 word_sel = 0;
    bool last_of_pixel = false;
    U32 tap_idx = 0;
    U32 pixel_idx = 0;
    U32 row_idx = 0;
};

struct LoopSlot {
    bool valid = false;
    U32 wt = 0;
    U32 k = 0;
    bool comp = false;
    U32 epoch = 0;
    U64 last_used = 0;
    std::array<uint32_t, 8> words{};
};

struct MacBeat {
    bool valid = false;
    bool last_tap_beat = false;
    bool last_pixel = false;
    bool all_zero_pixel = false;
    bool has_nz = false;
    U32 pixel_idx = 0;
    U32 active_lanes = 0;
    int32_t prod = 0;
    U32 out_addr = 0;
    U32 ch_grp = 0;
    U32 post = 0;
    U32 k = 0;
    bool direct = false;
    bool is_first_nz = false;
    int32_t pop_act0 = -1;
    int32_t pop_wt0 = -1;
    int32_t pop_act1 = -1;
    int32_t pop_wt1 = -1;
};

} // namespace

struct SimCore::State {
    SimCore& core;
    U32 cyc = 0;

    // Local store: 2 banks (bit 5)
    bool local_bank_busy[2]{};
    U32 local_rr4[2]{};

    // Read-only cache: 64 sets x 4 ways, 2 banks (set & 1)
    std::array<std::array<CacheWay, 4>, 64> cache_sets{};
    CacheMissCtrl miss_ctrl[2]{};
    std::deque<MissSkidItem> miss_skid;
    U32 cache_inact[2]{};
    bool cache_asleep[2]{};
    U32 cache_wake_rem[2]{};

    // Backing SRAM: single port
    bool back_busy = false;
    BackReq back_cur{};
    bool back_has_cur = false;
    U32 back_free_cycle = 1;
    U32 back_rr = 0;

    // External memory
    std::deque<ExtReq> ext_q;
    struct ExtBank {
        int32_t open_page = -1;
        U32 busy_until = 0;
        U32 page_hits = 0;
        U32 inact = 0;
        bool asleep = false;
        U32 wake_until = 0;
    } ext_banks[4]{};
    bool bus_dir_write = false;
    U32 bus_busy_until = 0;
    U32 bus_turn_until = 0;
    U32 rw_streak = 0;
    U32 next_burst_tag = 1;

    // ACC path & Vector output
    struct AccSramBank {
        U32 busy_until = 0;
    } acc_banks[4]{};
    std::array<U32, 32> acc_sram{};
    std::array<bool, 32> acc_dirty{};
    // Parity scrubber
    U32 scrub_cursor = 0;
    U32 scrub_interval = 0;
    U32 scrub_deferral = 0;
    U32 scrub_busy = 0;
    bool scrub_preempt = false;

    struct EngAccState {
        std::deque<MacBeat> skid; // max 2
        U32 pending_drain_mask = 0;
        std::deque<AccEntry> comp_fifo; // shared 24-entry conceptually or total? Wait: "Completed values enter a 24-entry 72-bit FIFO" - shared!
    } eng_acc[2];
    std::deque<std::pair<U32, AccEntry>> shared_comp_fifo; // (eng, entry), max 24
    bool urgency = false;

    struct ChainBuf {
        bool active = false;
        U32 line_addr = 0;
        U32 ch_grp = 0;
        U32 post = 0;
        U32 age = 0;
        std::vector<ChainWord> words; // up to 4
    } chain[2];

    struct PostUnit {
        bool busy = false;
        U32 rem_cycles = 0;
        WriteSkidEntry pending{};
        std::vector<std::pair<U32, U32>> retire_pixels; // (k_ops, post_val)
    } post_unit;

    std::deque<WriteSkidEntry> wr_skid; // max 2
    U32 vec_rr = 0;

    // Thermal monitor
    U32 act_acc = 0;
    U32 throt_tier = 0;
    U32 throt_phase = 0;

    // Tile engines
    struct TileEng {
        U32 id = 0;
        bool active = false;
        bool draining = false;
        bool drain_acc_pending = false;
        U32 prev_mode_sig = 0;
        bool have_prev_mode = false;
        TileDesc desc{};
        U32 startup_wait = 0;
        U32 wt_wait = 0;
        int last_rd_src = 1;
        bool lb_miss_cur = false;

        // Palette & epoch & loop buffer (persist across descriptors)
        std::array<int8_t, 16> palette{0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6,7,-7,8};
        std::array<U32, 16> pal_busy_until{};
        U32 epoch = 0;
        std::array<LoopSlot, 4> loop_buf{};
        U64 loop_tick = 0;
        bool loop_hit = false;
        int loop_capture_slot = -1;
        U32 loop_captured_words = 0;

        // ROBs
        std::deque<RobLine> act_rob; // max 4
        std::deque<RobLine> wt_rob;  // max 2
        std::deque<RobLine> idx_rob; // max 2
        U32 act_next_r = 0, act_next_line_in_row = 0;
        U32 wt_next_word = 0;
        U32 wt_next_p = 0, wt_next_t = 0;
        U32 idx_next_line = 0;

        // Gather state
        std::array<CoalSlot, 4> coal{};
        std::deque<AsmItem> asm_fifo; // max 16
        U32 gath_insp_j = 0;
        U32 gath_asm_j = 0;

        // COMP state
        struct CompSeg {
            bool requested = false;
            bool valid = false;
            U32 line_addr = 0;
            std::array<uint8_t, 32> data{};
        };
        std::array<CompSeg, 3> comp_ring{};
        U32 comp_head_seg = 0;
        U32 comp_bit_pos = 0;
        U32 comp_next_line_addr = 0;
        U32 comp_rem_vecs = 0;
        U32 comp_zrun_rem = 0;
        U32 comp_sbm_rem_bytes = 0;
        U32 comp_sbm_mask = 0;
        std::array<uint8_t, 4> comp_sbm_bytes{};
        U32 comp_sbm_phase = 0;
        U32 comp_sbm_pop = 0;
        std::deque<uint32_t> comp_dec_q; // max 4 words
        U32 comp_decode_stall = 0;

        // Scanner / MAC / Direct
        U32 scan_p = 0, scan_t = 0;
        std::deque<MacBeat> mac_q;
        MacBeat mac_s1{}, mac_s2{};
        std::deque<MacBeat> direct_wr_q;
        U32 direct_acc = 0;
        bool cur_pix_has_nz = false;
        U32 array_inact = 0;
        bool array_asleep = false;
        U32 array_wake_rem = 0;
        U32 rd_port_rr = 0;
        U32 total_pixels = 0;
        U32 retired_pixels = 0;
    } tile[2];

    // DMA engine
    struct DmaEng {
        bool active = false;
        DmaDesc desc{};
        U32 startup_wait = 0;
        U32 rd_r = 0, rd_l = 0;
        U32 wr_r = 0, wr_l = 0;
        U32 wr_committed = 0;
        U32 wr_total = 0;
        struct FifoLine {
            bool valid = false;
            bool in_flight = false;
            U32 src_addr = 0;
            std::array<uint8_t, 32> data{};
        };
        std::deque<FifoLine> fifo; // max 8
        std::deque<U32> inflight_ext_wr; // pending external writes awaiting drain
    } dma;

    explicit State(SimCore& c) : core(c) {
        tile[0].id = 0;
        tile[1].id = 1;
    }

    void reset_all() {
        cyc = 0;
        std::memset(local_bank_busy, 0, sizeof(local_bank_busy));
        local_rr4[0] = local_rr4[1] = 0;
        for (auto& s : cache_sets) for (auto& w : s) w = CacheWay{};
        miss_ctrl[0] = CacheMissCtrl{};
        miss_ctrl[1] = CacheMissCtrl{};
        miss_skid.clear();
        cache_inact[0] = cache_inact[1] = 0;
        cache_asleep[0] = cache_asleep[1] = false;
        cache_wake_rem[0] = cache_wake_rem[1] = 0;
        back_busy = false;
        back_has_cur = false;
        back_free_cycle = 1;
        back_rr = 0;
        ext_q.clear();
        for (auto& b : ext_banks) b = ExtBank{};
        bus_dir_write = false;
        bus_busy_until = 0;
        bus_turn_until = 0;
        rw_streak = 0;
        next_burst_tag = 1;
        for (auto& b : acc_banks) b = AccSramBank{};
        acc_sram.fill(0);
        acc_dirty.fill(false);
        scrub_cursor = 0;
        scrub_interval = 0;
        scrub_deferral = 0;
        scrub_busy = 0;
        scrub_preempt = false;
        for (int e = 0; e < 2; ++e) {
            eng_acc[e].skid.clear();
            eng_acc[e].pending_drain_mask = 0;
            chain[e] = ChainBuf{};
        }
        shared_comp_fifo.clear();
        urgency = false;
        post_unit = PostUnit{};
        wr_skid.clear();
        vec_rr = 0;
        act_acc = 0;
        throt_tier = 0;
        throt_phase = 0;
        for (int e = 0; e < 2; ++e) {
            tile[e] = TileEng{};
            tile[e].id = e;
        }
        dma = DmaEng{};
    }

    void record_pixel_retire(U32 eng, U32 ops_add, U32 word_val) {
        core.retired[eng] += ops_add;
        uint8_t bytes[4] = {
            uint8_t(word_val & 0xffu),
            uint8_t((word_val >> 8) & 0xffu),
            uint8_t((word_val >> 16) & 0xffu),
            uint8_t((word_val >> 24) & 0xffu)
        };
        U32 st = core.crc_state[eng];
        for (int i = 0; i < 4; ++i) st = SimCore::crc_step(st, bytes[i]);
        core.crc_state[eng] = st;
        U32 new_mult = core.retired[eng] / 128u;
        if (new_mult > core.ckpt_idx[eng]) {
            core.ckpt_idx[eng] = new_mult;
            U32 delta = cyc - core.last_ckpt_cycle[eng];
            core.last_ckpt_cycle[eng] = cyc;
            core.ckpts.push_back({eng, new_mult, delta, st ^ 0xffffffffu});
        }
    }

    void record_dma_line_retire(const uint8_t* data) {
        core.retired[2] += 8u;
        U32 st = core.crc_state[2];
        for (int i = 0; i < 32; ++i) st = SimCore::crc_step(st, data[i]);
        core.crc_state[2] = st;
        U32 new_mult = core.retired[2] / 128u;
        if (new_mult > core.ckpt_idx[2]) {
            core.ckpt_idx[2] = new_mult;
            U32 delta = cyc - core.last_ckpt_cycle[2];
            core.last_ckpt_cycle[2] = cyc;
            core.ckpts.push_back({2u, new_mult, delta, st ^ 0xffffffffu});
        }
    }

    void deliver_read(MemSrc dst, U32 addr, const uint8_t* line_data);
    void deliver_write_done(MemWrSrc src, U32 eng);
    void step();
    bool all_drained() const;
};

void SimCore::State::deliver_read(MemSrc dst, U32 addr, const uint8_t* line_data) {
    auto fill_rob = [&](std::deque<RobLine>& rob) {
        for (auto& rl : rob) {
            if (rl.requested && !rl.valid && rl.line_addr == addr) {
                rl.valid = true;
                std::memcpy(rl.data.data(), line_data, 32);
                return;
            }
        }
    };
    switch (dst) {
    case MemSrc::TILE0_ACT:
        if (tile[0].desc.gather) {
            for (auto& cs : tile[0].coal) {
                if (cs.allocated && !cs.ready && cs.line_addr == addr) {
                    cs.ready = true;
                    std::memcpy(cs.data.data(), line_data, 32);
                    break;
                }
            }
        } else fill_rob(tile[0].act_rob);
        break;
    case MemSrc::TILE1_ACT:
        if (tile[1].desc.gather) {
            for (auto& cs : tile[1].coal) {
                if (cs.allocated && !cs.ready && cs.line_addr == addr) {
                    cs.ready = true;
                    std::memcpy(cs.data.data(), line_data, 32);
                    break;
                }
            }
        } else fill_rob(tile[1].act_rob);
        break;
    case MemSrc::TILE0_WT:
        if (tile[0].desc.comp) {
            for (auto& seg : tile[0].comp_ring) {
                if (seg.requested && !seg.valid && seg.line_addr == addr) {
                    seg.valid = true;
                    std::memcpy(seg.data.data(), line_data, 32);
                    break;
                }
            }
        } else fill_rob(tile[0].wt_rob);
        break;
    case MemSrc::TILE1_WT:
        if (tile[1].desc.comp) {
            for (auto& seg : tile[1].comp_ring) {
                if (seg.requested && !seg.valid && seg.line_addr == addr) {
                    seg.valid = true;
                    std::memcpy(seg.data.data(), line_data, 32);
                    break;
                }
            }
        } else fill_rob(tile[1].wt_rob);
        break;
    case MemSrc::TILE0_IDX:
        fill_rob(tile[0].idx_rob);
        break;
    case MemSrc::TILE1_IDX:
        fill_rob(tile[1].idx_rob);
        break;
    case MemSrc::DMA_RD:
        for (auto& fl : dma.fifo) {
            if (fl.in_flight && !fl.valid && fl.src_addr == addr) {
                fl.valid = true;
                fl.in_flight = false;
                std::memcpy(fl.data.data(), line_data, 32);
                break;
            }
        }
        break;
    case MemSrc::CACHE0_FILL:
    case MemSrc::CACHE1_FILL: {
        U32 cb = (dst == MemSrc::CACHE0_FILL) ? 0u : 1u;
        auto& mc = miss_ctrl[cb];
        U32 set = (mc.addr >> 5) & 63u;
        U32 tag = mc.addr >> 11;
        auto& ways = cache_sets[set];
        int victim = -1;
        for (int i = 0; i < 4; ++i) {
            if (!ways[i].valid) { victim = i; break; }
        }
        while (victim < 0) {
            for (int i = 0; i < 4; ++i) {
                if (ways[i].rrpv >= 3u) { victim = i; break; }
            }
            if (victim < 0) {
                for (int i = 0; i < 4; ++i) ways[i].rrpv = std::min(3u, ways[i].rrpv + 1u);
            }
        }
        ways[victim].valid = true;
        ways[victim].tag = tag;
        ways[victim].rrpv = mc.gather ? 3u : 2u;
        ways[victim].owner = mc.eng;
        ways[victim].shared = false;
        std::memcpy(ways[victim].data.data(), line_data, 32);
        deliver_read(mc.dst, mc.addr, line_data);
        mc.active = false;
        break;
    }
    }
}

void SimCore::State::deliver_write_done(MemWrSrc src, U32 /*eng*/) {
    if (src == MemWrSrc::DMA_WR) {
        if (!dma.inflight_ext_wr.empty()) dma.inflight_ext_wr.pop_front();
    }
}

bool SimCore::State::all_drained() const {
    if (!core.tile_fifo[0].empty() || !core.tile_fifo[1].empty() || !core.dma_fifo.empty()) return false;
    if (tile[0].active || tile[1].active || dma.active) return false;
    if (!dma.fifo.empty() || !dma.inflight_ext_wr.empty()) return false;
    if (miss_ctrl[0].active || miss_ctrl[1].active || !miss_skid.empty()) return false;
    if (back_has_cur || !ext_q.empty()) return false;
    if (!eng_acc[0].skid.empty() || !eng_acc[1].skid.empty()) return false;
    if (eng_acc[0].pending_drain_mask || eng_acc[1].pending_drain_mask) return false;
    if (!shared_comp_fifo.empty()) return false;
    if (chain[0].active || chain[1].active) return false;
    if (post_unit.busy || !wr_skid.empty()) return false;
    for (int b = 0; b < 4; ++b) {
        if (ext_banks[b].busy_until > cyc) return false;
        if (acc_banks[b].busy_until > cyc) return false;
    }
    if (bus_busy_until > cyc) return false;
    return true;
}

void SimCore::State::step() {
    ++cyc;
    local_bank_busy[0] = false;
    local_bank_busy[1] = false;

    // Helper: issue read to Local / Cache / Backing / Ext
    // Note: returns true if accepted on this cycle!
    auto try_issue_read = [&](U32 eng, U32 line_addr, bool bypass, bool gather, MemSrc dst) -> bool {
        if (line_addr < 0x2000u) {
            U32 bank = (line_addr >> 5) & 1u;
            if (local_bank_busy[bank]) return false;
            local_bank_busy[bank] = true;
            deliver_read(dst, line_addr, &core.mem[line_addr]);
            return true;
        }
        if (!bypass) {
            U32 set = (line_addr >> 5) & 63u;
            U32 cb = set & 1u;
            if (cache_asleep[cb]) {
                if (cache_wake_rem[cb] == 0) cache_wake_rem[cb] = 3; // wake sequencer
                return false;
            }
            cache_inact[cb] = 0;
            if (miss_ctrl[cb].active) return false; // blocking miss controller
            U32 tag = line_addr >> 11;
            auto& ways = cache_sets[set];
            for (int i = 0; i < 4; ++i) {
                if (ways[i].valid && ways[i].tag == tag) {
                    if (ways[i].owner != eng) ways[i].shared = true;
                    if (!gather || ways[i].shared) ways[i].rrpv = 0;
                    deliver_read(dst, line_addr, ways[i].data.data());
                    return true;
                }
            }
            // Cache miss!
            if (miss_skid.size() >= 2) return false;
            miss_ctrl[cb].active = true;
            miss_ctrl[cb].sent_to_skid = false;
            miss_ctrl[cb].addr = line_addr;
            miss_ctrl[cb].eng = eng;
            miss_ctrl[cb].gather = gather;
            miss_ctrl[cb].dst = dst;
            miss_skid.push_back({line_addr, cb, eng, gather, cb == 0 ? MemSrc::CACHE0_FILL : MemSrc::CACHE1_FILL});
            return true;
        }
        // Bypass read
        if (line_addr < 0x10000u) {
            if (back_has_cur || cyc < back_free_cycle) return false;
            back_has_cur = true;
            back_cur = {false, line_addr, 0xff, {}, dst, MemWrSrc::ACC_WR0, eng, cyc + 5};
            back_free_cycle = cyc + 6;
            return true;
        }
        // External bypass read
        if (ext_q.size() >= 8) return false;
        ExtReq r;
        r.is_write = false;
        r.addr = line_addr;
        r.rd_dst = dst;
        r.tag_id = next_burst_tag++;
        r.seq_in_burst = 0;
        r.burst_len = 1;
        r.eng = eng;
        r.enqueue_cycle = cyc;
        ext_q.push_back(r);
        return true;
    };

    // 1. Cache wake & miss_skid drain -> Backing / ExtMem
    for (int cb = 0; cb < 2; ++cb) {
        if (cache_asleep[cb] && cache_wake_rem[cb] > 0) {
            if (--cache_wake_rem[cb] == 0) {
                cache_asleep[cb] = false;
                cache_inact[cb] = 0;
            }
        } else if (!cache_asleep[cb] && !miss_ctrl[cb].active) {
            if (++cache_inact[cb] >= 25u) {
                cache_asleep[cb] = true;
            }
        }
    }
    if (!miss_skid.empty()) {
        auto& ms = miss_skid.front();
        if (ms.addr < 0x10000u) {
            if (!back_has_cur && cyc >= back_free_cycle) {
                back_has_cur = true;
                back_cur = {false, ms.addr, 0xff, {}, ms.dst, MemWrSrc::ACC_WR0, ms.eng, cyc + 5};
                back_free_cycle = cyc + 6;
                miss_skid.pop_front();
            }
        } else {
            if (ext_q.size() < 8) {
                ExtReq r;
                r.is_write = false;
                r.addr = ms.addr;
                r.rd_dst = ms.dst;
                r.tag_id = next_burst_tag++;
                r.seq_in_burst = 0;
                r.burst_len = 1;
                r.eng = ms.eng;
                r.enqueue_cycle = cyc;
                ext_q.push_back(r);
                miss_skid.pop_front();
            }
        }
    }

    // 2. Backing SRAM completion & write skid admission
    if (back_has_cur && cyc >= back_cur.done_cycle) {
        back_has_cur = false;
        if (!back_cur.is_write) {
            deliver_read(back_cur.rd_dst, back_cur.addr, &core.mem[back_cur.addr]);
        } else {
            for (int w = 0; w < 8; ++w) {
                if ((back_cur.mask >> w) & 1u) {
                    std::memcpy(&core.mem[back_cur.addr + 4*w], &back_cur.wdata[4*w], 4);
                }
            }
        }
    }

    // Drain write skid -> Backing or External Memory (plus DMA write port!)
    if (!wr_skid.empty()) {
        auto& ws = wr_skid.front();
        if (ws.line_addr < 0x10000u) {
            if (!back_has_cur && cyc >= back_free_cycle) {
                back_has_cur = true;
                back_cur = {true, ws.line_addr, ws.mask, ws.data, MemSrc::DMA_RD,
                            ws.eng == 0 ? MemWrSrc::ACC_WR0 : MemWrSrc::ACC_WR1, ws.eng, cyc + 5};
                back_free_cycle = cyc + 6;
                wr_skid.pop_front();
            }
        } else {
            if (ext_q.size() < 8) {
                ExtReq r;
                r.is_write = true;
                r.addr = ws.line_addr;
                r.mask = ws.mask;
                r.wdata = ws.data;
                r.wr_src = ws.eng == 0 ? MemWrSrc::ACC_WR0 : MemWrSrc::ACC_WR1;
                r.tag_id = next_burst_tag++;
                r.eng = ws.eng;
                r.enqueue_cycle = cyc;
                ext_q.push_back(r);
                wr_skid.pop_front();
            }
        }
    }

    // 3. External memory bank timers, scheduling, and 64-bit bus
    for (int b = 0; b < 4; ++b) {
        auto& bk = ext_banks[b];
        if (bk.asleep) {
            if (bk.wake_until > 0 && cyc >= bk.wake_until) {
                bk.asleep = false;
                bk.wake_until = 0;
                bk.inact = 0;
            }
        } else if (bk.busy_until <= cyc) {
            if (++bk.inact >= 25u) {
                bk.asleep = true;
                bk.open_page = -1;
                bk.page_hits = 0;
            }
        } else {
            bk.inact = 0;
        }
    }

    // Complete ext_q requests whose bus transfer finished (in order per tag / FIFO)
    for (auto& r : ext_q) {
        if (r.bank_done && !r.bus_done) {
            bool can_bus = (cyc >= bus_busy_until) && (cyc >= bus_turn_until);
            if (can_bus && (r.is_write == bus_dir_write || bus_busy_until <= cyc)) {
                if (r.is_write != bus_dir_write) {
                    bus_dir_write = r.is_write;
                    bus_turn_until = cyc + 2; // turnaround
                    if (cyc < bus_turn_until) continue;
                }
                bus_busy_until = cyc + 4; // 32 bytes / 8 bytes per cycle = 4 cycles
                r.bus_done = true;
                r.ready_cycle = bus_busy_until;
                break;
            }
        }
    }
    while (!ext_q.empty() && ext_q.front().bus_done && cyc >= ext_q.front().ready_cycle) {
        auto r = ext_q.front();
        ext_q.pop_front();
        if (r.is_write) {
            for (int w = 0; w < 8; ++w) {
                if ((r.mask >> w) & 1u) {
                    std::memcpy(&core.mem[r.addr + 4*w], &r.wdata[4*w], 4);
                }
            }
            deliver_write_done(r.wr_src, r.eng);
        } else {
            deliver_read(r.rd_dst, r.addr, &core.mem[r.addr]);
        }
    }

    // Issue ext_q requests to idle DRAM banks (FR-FCFS / batching)
    for (auto& r : ext_q) {
        if (r.issued_to_bank) continue;
        U32 b = (r.addr >> 5) & 3u;
        int32_t pg = static_cast<int32_t>(r.addr >> 14);
        auto& bk = ext_banks[b];
        if (bk.asleep) {
            if (bk.wake_until == 0) bk.wake_until = cyc + 7; // wake + activate = ~11
            continue;
        }
        if (bk.busy_until > cyc) continue;
        // Prefer matching bus_dir_write if other requests exist, simple age/direction check
        U32 lat = 4;
        if (bk.open_page == -1) {
            lat += 3;
            bk.open_page = pg;
            bk.page_hits = 0;
        } else if (bk.open_page != pg) {
            lat += 6;
            bk.open_page = pg;
            bk.page_hits = 0;
        } else {
            bk.page_hits++;
        }
        bk.busy_until = cyc + lat;
        bk.inact = 0;
        r.issued_to_bank = true;
        r.ready_cycle = bk.busy_until;
    }
    for (auto& r : ext_q) {
        if (r.issued_to_bank && !r.bank_done && cyc >= r.ready_cycle) {
            r.bank_done = true;
        }
    }

    // 4. Thermal accumulator & throttle state
    bool throt_en = true;
    if (throt_tier == 1) throt_en = (throt_phase & 3u) != 3u;
    else if (throt_tier == 2) throt_en = (throt_phase & 1u) == 0u;
    throt_phase++;

    // Post-unit & Vector Output (ACC path)
    if (post_unit.busy) {
        if (post_unit.rem_cycles > 0) {
            if (throt_en) --post_unit.rem_cycles;
        }
        if (post_unit.rem_cycles == 0 && wr_skid.size() < 2) {
            for (auto& pr : post_unit.retire_pixels) {
                record_pixel_retire(post_unit.pending.eng, pr.first, pr.second);
            }
            wr_skid.push_back(post_unit.pending);
            post_unit.busy = false;
        }
    }

    // Helper: flush chaining buffer into post_unit
    auto try_flush_chain = [&](U32 e) -> bool {
        if (post_unit.busy || !chain[e].active || chain[e].words.empty()) return false;
        auto& cb = chain[e];
        WriteSkidEntry ws;
        ws.line_addr = cb.line_addr;
        ws.eng = e;
        ws.mask = 0;
        ws.data.fill(0);
        post_unit.retire_pixels.clear();
        for (auto& cw : cb.words) {
            ws.mask |= uint8_t(1u << cw.pos);
            int32_t acc = static_cast<int32_t>(cw.val);
            U32 res = cw.val;
            if (cb.post != 0) {
                int32_t s = acc + static_cast<int32_t>((cb.ch_grp ^ 0x15u) - 32u);
                if (s < 0) res = 0;
                else {
                    res = static_cast<U32>(s >> 2);
                    if (cb.post == 2 && res > 255u) res = 255u;
                }
            }
            std::memcpy(&ws.data[4 * cw.pos], &res, 4);
            post_unit.retire_pixels.push_back({cw.k_ops, res});
        }
        post_unit.pending = ws;
        post_unit.rem_cycles = cb.post; // 0 for PASS, 1 for RELU, 2 for QUANT
        post_unit.busy = true;
        cb.active = false;
        cb.words.clear();
        cb.age = 0;
        if (post_unit.rem_cycles == 0 && wr_skid.size() < 2) {
            for (auto& pr : post_unit.retire_pixels) {
                record_pixel_retire(post_unit.pending.eng, pr.first, pr.second);
            }
            wr_skid.push_back(post_unit.pending);
            post_unit.busy = false;
        }
        return true;
    };

    // Chaining age / drain / urgency / FIFO pop
    for (int e = 0; e < 2; ++e) {
        if (chain[e].active) chain[e].age++;
    }
    // Check FIFO pop into chaining buffer
    if (!shared_comp_fifo.empty()) {
        U32 e = shared_comp_fifo.front().first;
        const auto& ae = shared_comp_fifo.front().second;
        U32 line = ae.dest & ~31u;
        U32 pos = (ae.dest >> 2) & 7u;
        bool ctx_diff = chain[e].active && (chain[e].line_addr != line || chain[e].ch_grp != ae.ch_grp || chain[e].post != ae.post || chain[e].words.size() >= 4);
        if (ctx_diff) {
            if (!try_flush_chain(e)) goto skip_fifo_pop;
        }
        if (!chain[e].active) {
            chain[e].active = true;
            chain[e].line_addr = line;
            chain[e].ch_grp = ae.ch_grp;
            chain[e].post = ae.post;
            chain[e].age = 0;
            chain[e].words.clear();
        }
        chain[e].words.push_back({pos, ae.val, ae.k_ops, ae.val});
        eng_acc[e].pending_drain_mask &= ~(1u << (ae.pixel & 15u));
        shared_comp_fifo.pop_front();
        if (chain[e].words.size() >= 4 || (urgency && chain[e].words.size() >= 2)) {
            try_flush_chain(e);
        }
    }
skip_fifo_pop:
    for (int i = 0; i < 2; ++i) {
        U32 e = (vec_rr + i) & 1u;
        if (chain[e].active) {
            bool need_drain = (!tile[e].active && shared_comp_fifo.empty() && eng_acc[e].skid.empty()) ||
                              (tile[e].drain_acc_pending && eng_acc[e].skid.empty() && shared_comp_fifo.empty());
            if (chain[e].age >= 32u || need_drain || (urgency && chain[e].words.size() >= 2)) {
                if (try_flush_chain(e)) { vec_rr = e ^ 1u; break; }
            }
        }
    }
    if (shared_comp_fifo.size() >= 20u) urgency = true;
    else if (shared_comp_fifo.size() <= 8u) urgency = false;

    // 5. DMA Engine
    if (!dma.active && !core.dma_fifo.empty()) {
        dma.desc = core.dma_fifo.front();
        core.dma_fifo.pop_front();
        dma.active = true;
        dma.startup_wait = 1;
        dma.rd_r = dma.rd_l = 0;
        dma.wr_r = dma.wr_l = 0;
        dma.wr_committed = 0;
        dma.wr_total = dma.desc.lines_per_row * dma.desc.rows;
    }
    if (dma.active) {
        if (dma.startup_wait > 0) {
            --dma.startup_wait;
        } else {
            // Read burst up to 4 lines within row and 128-byte boundary
            while (dma.rd_r < dma.desc.rows) {
                U32 rem_in_row = dma.desc.lines_per_row - dma.rd_l;
                U32 base_addr = dma.desc.src + 32u * (dma.rd_r * dma.desc.src_row_stride_lines + dma.rd_l);
                U32 lines_to_128 = 4u - ((base_addr >> 5) & 3u);
                U32 burst = std::min(rem_in_row, lines_to_128);
                if (dma.fifo.size() + burst > 8u || ext_q.size() + burst > 8u) break;
                U32 btag = next_burst_tag++;
                for (U32 k = 0; k < burst; ++k) {
                    U32 a = base_addr + 32u * k;
                    DmaEng::FifoLine fl;
                    fl.in_flight = true;
                    fl.src_addr = a;
                    dma.fifo.push_back(fl);
                    ExtReq r;
                    r.is_write = false;
                    r.addr = a;
                    r.rd_dst = MemSrc::DMA_RD;
                    r.tag_id = btag;
                    r.seq_in_burst = k;
                    r.burst_len = burst;
                    r.eng = 2;
                    r.enqueue_cycle = cyc;
                    ext_q.push_back(r);
                }
                dma.rd_l += burst;
                if (dma.rd_l >= dma.desc.lines_per_row) { dma.rd_l = 0; dma.rd_r++; }
                break; // 1 burst issue per cycle
            }
            // Write from FIFO head
            if (!dma.fifo.empty() && dma.fifo.front().valid && dma.wr_r < dma.desc.rows) {
                U32 da = dma.desc.dst + 32u * (dma.wr_r * dma.desc.dst_row_stride_lines + dma.wr_l);
                if (da < 0x2000u) {
                    U32 bank = (da >> 5) & 1u;
                    if (!local_bank_busy[bank]) {
                        local_bank_busy[bank] = true;
                        auto fl = dma.fifo.front();
                        dma.fifo.pop_front();
                        std::memcpy(&core.mem[da], fl.data.data(), 32);
                        record_dma_line_retire(fl.data.data());
                        dma.wr_l++;
                        if (dma.wr_l >= dma.desc.lines_per_row) { dma.wr_l = 0; dma.wr_r++; }
                    }
                } else {
                    U32 rem_in_row = dma.desc.lines_per_row - dma.wr_l;
                    U32 lines_to_128 = 4u - ((da >> 5) & 3u);
                    U32 burst = std::min(rem_in_row, lines_to_128);
                    // check all burst lines are valid in fifo
                    U32 ready_cnt = 0;
                    for (U32 k = 0; k < burst && k < dma.fifo.size(); ++k) {
                        if (dma.fifo[k].valid) ready_cnt++;
                        else break;
                    }
                    if (ready_cnt == burst && ext_q.size() + burst <= 8u) {
                        U32 btag = next_burst_tag++;
                        for (U32 k = 0; k < burst; ++k) {
                            auto fl = dma.fifo.front();
                            dma.fifo.pop_front();
                            ExtReq r;
                            r.is_write = true;
                            r.addr = da + 32u * k;
                            r.mask = 0xff;
                            r.wdata = fl.data;
                            r.wr_src = MemWrSrc::DMA_WR;
                            r.tag_id = btag;
                            r.seq_in_burst = k;
                            r.burst_len = burst;
                            r.eng = 2;
                            r.enqueue_cycle = cyc;
                            ext_q.push_back(r);
                            dma.inflight_ext_wr.push_back(r.addr);
                            record_dma_line_retire(fl.data.data());
                        }
                        dma.wr_l += burst;
                        if (dma.wr_l >= dma.desc.lines_per_row) { dma.wr_l = 0; dma.wr_r++; }
                    }
                }
            }
            if (dma.wr_r >= dma.desc.rows && dma.fifo.empty() && dma.inflight_ext_wr.empty()) {
                dma.active = false;
            }
        }
    }

    // 6. Tile Engines (0 and 1)
    U32 total_active_lanes_this_cycle = 0;

    // Pass 1: Retire check, descriptor admission, and ROB population
    for (int e = 0; e < 2; ++e) {
        auto& te = tile[e];
        if (te.active) {
            bool was_done = (te.scan_p >= te.total_pixels) && te.mac_q.empty() &&
                            !te.mac_s1.valid && !te.mac_s2.valid &&
                            te.direct_wr_q.empty() && eng_acc[e].skid.empty();
            if (was_done) {
                te.active = false;
            }
        }
        if (!te.active && !core.tile_fifo[e].empty()) {
            const auto& next_d = core.tile_fifo[e].front();
            // Check if switching from ACC to DIRECT -> drain pending ACC commits
            if (te.have_prev_mode && !te.desc.direct && next_d.direct) {
                if (!eng_acc[e].skid.empty() || eng_acc[e].pending_drain_mask || chain[e].active) {
                    te.drain_acc_pending = true;
                } else {
                    te.drain_acc_pending = false;
                }
            } else {
                te.drain_acc_pending = false;
            }
            if (!te.drain_acc_pending) {
                bool had_prev = te.have_prev_mode;
                te.desc = next_d;
                core.tile_fifo[e].pop_front();
                te.active = true;
                te.have_prev_mode = true;
                te.startup_wait = had_prev ? 3u : 2u;
                te.last_rd_src = 1;
                te.total_pixels = te.desc.h * te.desc.w;
                te.retired_pixels = 0;
                te.scan_p = te.scan_t = 0;
                te.direct_acc = 0;
                te.cur_pix_has_nz = false;
                te.act_rob.clear(); te.wt_rob.clear(); te.idx_rob.clear();
                for (auto& cs : te.coal) cs = CoalSlot{};
                te.asm_fifo.clear();
                te.gath_insp_j = te.gath_asm_j = 0;
                te.act_next_r = te.act_next_line_in_row = 0;
                te.wt_next_word = 0;
                te.wt_next_p = 0;
                te.wt_next_t = 0;
                te.idx_next_line = 0;
                te.comp_ring = {};
                te.comp_head_seg = 0;
                te.comp_bit_pos = 0;
                te.comp_next_line_addr = te.desc.wt;
                te.comp_rem_vecs = te.desc.reuse ? te.desc.k : te.desc.h * te.desc.w * te.desc.k;
                te.comp_zrun_rem = 0;
                te.comp_sbm_rem_bytes = 0;
                te.comp_dec_q.clear();
                te.mac_q.clear();
                te.mac_s1 = MacBeat{};
                te.mac_s2 = MacBeat{};
                te.direct_wr_q.clear();

                // Check loop buffer hit/miss
                te.loop_hit = false;
                te.loop_capture_slot = -1;
                te.loop_captured_words = 0;
                if (te.desc.reuse) {
                    U32 ep = te.desc.comp ? te.epoch : 0u;
                    for (int s = 0; s < 4; ++s) {
                        auto& ls = te.loop_buf[s];
                        if (ls.valid && ls.wt == te.desc.wt && ls.k == te.desc.k && ls.comp == te.desc.comp && ls.epoch == ep) {
                            te.loop_hit = true;
                            ls.last_used = ++te.loop_tick;
                            te.loop_capture_slot = s;
                            break;
                        }
                    }
                    if (!te.loop_hit) {
                        int vic = 0;
                        for (int s = 1; s < 4; ++s) {
                            if (!te.loop_buf[s].valid || te.loop_buf[s].last_used < te.loop_buf[vic].last_used) vic = s;
                        }
                        te.loop_buf[vic] = LoopSlot{false, te.desc.wt, te.desc.k, te.desc.comp, ep, ++te.loop_tick, {}};
                        te.loop_capture_slot = vic;
                    }
                }
                te.wt_wait = (!te.loop_hit && te.desc.reuse) ? (te.startup_wait + 2u) : 0u;
            }
        }
        if (!te.active) continue;

        // Populate ROBs / COMP ring
        if (!te.desc.gather) {
            while (te.act_rob.size() < 4 && te.act_next_r < te.desc.h) {
                U32 row_base = te.desc.act + 4u * te.act_next_r * te.desc.act_row_stride_w;
                U32 row_end = row_base + 4u * te.desc.w * te.desc.k;
                U32 first_line = row_base & ~31u;
                U32 last_line = (row_end - 1u) & ~31u;
                U32 line_addr = first_line + 32u * te.act_next_line_in_row;
                if (line_addr <= last_line) {
                    RobLine rl;
                    rl.line_addr = line_addr;
                    te.act_rob.push_back(rl);
                    te.act_next_line_in_row++;
                } else {
                    te.act_next_r++;
                    te.act_next_line_in_row = 0;
                }
            }
        } else {
            U32 total_idx_bytes = 2u * te.desc.h * te.desc.w * te.desc.k;
            while (te.idx_rob.size() < 2 && 32u * te.idx_next_line < total_idx_bytes) {
                RobLine rl;
                rl.line_addr = te.desc.idx + 32u * te.idx_next_line;
                te.idx_rob.push_back(rl);
                te.idx_next_line++;
            }
        }

        if (!te.desc.comp) {
            if (!te.desc.reuse) {
                while (te.wt_rob.size() < 2 && te.wt_next_p < te.total_pixels) {
                    U32 idx = te.wt_next_p * te.desc.k + te.wt_next_t;
                    U32 la = (te.desc.wt + 4u * idx) & ~31u;
                    bool has = false;
                    for (const auto& rl : te.wt_rob) if (rl.line_addr == la) has = true;
                    if (!has) {
                        RobLine rl;
                        rl.line_addr = la;
                        te.wt_rob.push_back(rl);
                    }
                    U32 nw = (la + 32u - te.desc.wt) / 4u;
                    te.wt_next_p = nw / te.desc.k;
                    te.wt_next_t = nw % te.desc.k;
                }
            } else {
                while (te.wt_rob.size() < 2 && te.wt_next_p < te.total_pixels) {
                    if (te.wt_next_t < 8u) {
                        if (te.wt_next_p == 0u && !te.loop_hit) {
                            U32 la = (te.desc.wt + 4u * te.wt_next_t) & ~31u;
                            bool has = false;
                            for (const auto& rl : te.wt_rob) {
                                if (rl.line_addr == la && rl.p_tag == te.wt_next_p) has = true;
                            }
                            if (!has) {
                                RobLine rl;
                                rl.line_addr = la;
                                rl.p_tag = te.wt_next_p;
                                te.wt_rob.push_back(rl);
                            }
                            U32 nt = (la + 32u - te.desc.wt) / 4u;
                            te.wt_next_t = std::min<U32>(8u, nt);
                            if (te.wt_next_t >= te.desc.k) { te.wt_next_p++; te.wt_next_t = 0; }
                        } else {
                            te.wt_next_t = std::min<U32>(8u, te.desc.k);
                            if (te.wt_next_t >= te.desc.k) { te.wt_next_p++; te.wt_next_t = 0; }
                        }
                    } else {
                        U32 la = (te.desc.wt + 4u * te.wt_next_t) & ~31u;
                        bool has = false;
                        for (const auto& rl : te.wt_rob) {
                            if (rl.line_addr == la && rl.p_tag == te.wt_next_p) has = true;
                        }
                        if (!has) {
                            RobLine rl;
                            rl.line_addr = la;
                            rl.p_tag = te.wt_next_p;
                            te.wt_rob.push_back(rl);
                        }
                        U32 nt = (la + 32u - te.desc.wt) / 4u;
                        te.wt_next_t = nt;
                        if (te.wt_next_t >= te.desc.k) { te.wt_next_p++; te.wt_next_t = 0; }
                    }
                }
            }
        } else if (!(te.desc.reuse && te.loop_hit)) {
            U32 w_bound = win_boundary(te.desc.wt);
            for (int off = 0; off < 3; ++off) {
                U32 seg = (te.comp_head_seg + off) % 3u;
                if (!te.comp_ring[seg].requested && te.comp_next_line_addr + 32u <= w_bound) {
                    te.comp_ring[seg].line_addr = te.comp_next_line_addr;
                    te.comp_ring[seg].requested = true;
                    te.comp_ring[seg].valid = false;
                    te.comp_next_line_addr += 32u;
                }
            }
        }
    }

    // Read/Write Arbitration across active Tile Engines
    struct SimpleRdCand {
        bool valid = false;
        int col = 0; // 0=act, 1=wt
        RobLine* rl = nullptr;
        U32 addr = 0;
        int bank = 0;
        MemSrc msrc = MemSrc::TILE0_ACT;
    };
    SimpleRdCand local_rd[2]{};
    SimpleRdCand nonlocal_rd[2]{};
    SimpleRdCand back_rd[2]{};
    bool rd_issued[2]{};

    for (int e = 0; e < 2; ++e) {
        auto& te = tile[e];
        if (!te.active || te.startup_wait > 0 || te.desc.gather || te.desc.comp) continue;
        RobLine* ac = nullptr;
        RobLine* wc = nullptr;
        for (auto& rl : te.act_rob) { if (!rl.requested) { ac = &rl; break; } }
        if (te.wt_wait == 0) {
            for (auto& rl : te.wt_rob) { if (!rl.requested) { wc = &rl; break; } }
        }
        if (!ac && !wc) continue;
        int col = (ac && !wc) ? 0 : ((!ac && wc) ? 1 : (1 - te.last_rd_src));
        RobLine* chosen = (col == 0) ? ac : wc;
        U32 addr = chosen->line_addr;
        MemSrc msrc = (col == 0) ? ((e == 0) ? MemSrc::TILE0_ACT : MemSrc::TILE1_ACT)
                                 : ((e == 0) ? MemSrc::TILE0_WT : MemSrc::TILE1_WT);
        if (addr < 0x2000u) {
            local_rd[e] = {true, col, chosen, addr, int((addr >> 5) & 1u), msrc};
        } else if (te.desc.bypass && addr < 0x10000u) {
            back_rd[e] = {true, col, chosen, addr, 0, msrc};
        } else {
            nonlocal_rd[e] = {true, col, chosen, addr, 0, msrc};
        }
    }

    // Backing SRAM arbitration for bypass < 0x10000u
    if (!back_has_cur && cyc >= back_free_cycle) {
        for (int j = 0; j < 2; ++j) {
            int e = int((back_rr + j) & 1u);
            if (back_rd[e].valid) {
                auto& R = back_rd[e];
                R.rl->requested = true;
                back_has_cur = true;
                back_cur = {false, R.addr, 0xff, {}, R.msrc, MemWrSrc::ACC_WR0, U32(e), cyc + 5};
                back_free_cycle = cyc + 6;
                tile[e].last_rd_src = R.col;
                rd_issued[e] = true;
                back_rr = U32(e ^ 1);
                break;
            }
        }
    }
    // Cached or External non-local simple reads
    for (int e = 0; e < 2; ++e) {
        if (nonlocal_rd[e].valid) {
            auto& R = nonlocal_rd[e];
            R.rl->requested = true;
            if (try_issue_read(U32(e), R.addr, tile[e].desc.bypass, false, R.msrc)) {
                tile[e].last_rd_src = R.col;
                rd_issued[e] = true;
            } else {
                R.rl->requested = false;
            }
        }
    }

    // Direct write candidates & 4-way Local Store Bank Arbitration
    bool has_wr[2]{};
    int wr_bank[2]{};
    for (int e = 0; e < 2; ++e) {
        if (tile[e].active && !tile[e].direct_wr_q.empty()) {
            has_wr[e] = true;
            wr_bank[e] = int((tile[e].direct_wr_q.front().out_addr >> 5) & 1u);
        }
    }
    bool wr_ok[2]{};
    for (int b = 0; b < 2; ++b) {
        if (local_bank_busy[b]) continue;
        bool er[2] = {local_rd[0].valid && local_rd[0].bank == b,
                      local_rd[1].valid && local_rd[1].bank == b};
        bool ew[2] = {has_wr[0] && wr_bank[0] == b,
                      has_wr[1] && wr_bank[1] == b};
        static const int ord[4] = {1, 3, 0, 2}; // E0_WR, E1_WR, E0_RD, E1_RD
        for (int k = 0; k < 4; ++k) {
            int s = int((local_rr4[b] + k) & 3u);
            int id = ord[s];
            int e = id >> 1;
            bool w = (id & 1) != 0;
            if ((w && ew[e]) || (!w && er[e])) {
                local_bank_busy[b] = true;
                if (!w) {
                    auto& R = local_rd[e];
                    R.rl->requested = true;
                    deliver_read(R.msrc, R.addr, &core.mem[R.addr]);
                    tile[e].last_rd_src = R.col;
                    rd_issued[e] = true;
                } else {
                    wr_ok[e] = true;
                }
                local_rr4[b] = U32((s + 1) & 3);
                break;
            }
        }
    }

    // Pass 2: Execute Tile Engine Pipelines
    for (int e = 0; e < 2; ++e) {
        auto& te = tile[e];
        if (!te.active) {
            if (!te.array_asleep && te.array_wake_rem == 0 && te.array_inact < 16u) {
                if (++te.array_inact >= 16u) te.array_asleep = true;
            }
            continue;
        }

        bool v1_pre = te.mac_s1.valid;
        bool wr_stalled = (has_wr[e] && !wr_ok[e]);
        bool waking_now = false;
        if (te.array_wake_rem > 0) {
            te.array_wake_rem--;
            waking_now = true;
            if (te.array_wake_rem == 0) {
                te.array_asleep = false;
                te.array_inact = 0;
            }
        }

        // Complete DIRECT write if won local store arbitration
        if (wr_ok[e]) {
            auto& dw = te.direct_wr_q.front();
            std::memcpy(&core.mem[dw.out_addr], &dw.prod, 4);
            record_pixel_retire(e, dw.k, static_cast<U32>(dw.prod));
            te.retired_pixels++;
            te.direct_wr_q.pop_front();
            if (te.scan_p >= te.total_pixels && te.mac_q.empty() &&
                !te.mac_s1.valid && !te.mac_s2.valid && te.direct_wr_q.empty()) {
                if (te.startup_wait > 0) --te.startup_wait;
                if (te.wt_wait > 0) --te.wt_wait;
                continue;
            }
        }

        // Advance MAC Stage 2 -> Completion (DIRECT unthrottled, ACC follows throttle unless needed)
        if (te.mac_s2.valid && (te.mac_s2.direct || throt_en)) {
            auto b = te.mac_s2;
            bool out_ready = true;
            if (!b.direct) {
                out_ready = (eng_acc[e].skid.size() < 2);
            } else {
                out_ready = te.direct_wr_q.empty();
            }
            if (out_ready) {
                te.mac_s2.valid = false;
                if (b.direct) {
                    if (b.all_zero_pixel) te.direct_acc = 0;
                    else if (b.is_first_nz) te.direct_acc = static_cast<U32>(b.prod);
                    else te.direct_acc += static_cast<U32>(b.prod);
                    if (b.last_pixel) {
                        MacBeat dw = b;
                        dw.prod = b.all_zero_pixel ? 0 : static_cast<int32_t>(te.direct_acc);
                        te.direct_wr_q.push_back(dw);
                    }
                } else {
                    eng_acc[e].skid.push_back(b);
                }
            }
        }

        auto pop_rob_lines = [&](int32_t pa, int32_t pw) {
            if (pa >= 0 && !te.desc.gather && !te.act_rob.empty() && te.act_rob.front().line_addr == U32(pa)) {
                te.act_rob.pop_front();
            }
            if (pw >= 0 && !te.desc.comp && !te.wt_rob.empty() && te.wt_rob.front().line_addr == U32(pw)) {
                te.wt_rob.pop_front();
            }
        };

        // Advance MAC Stage 1 -> Stage 2 and MAC_Q -> Stage 1
        if (throt_en) {
            if (te.mac_s1.valid && !te.mac_s2.valid) {
                pop_rob_lines(te.mac_s1.pop_act0, te.mac_s1.pop_wt0);
                pop_rob_lines(te.mac_s1.pop_act1, te.mac_s1.pop_wt1);
                te.mac_s2 = te.mac_s1;
                te.mac_s1.valid = false;
            }
            if (!te.mac_q.empty() && !te.mac_s1.valid) {
                te.mac_s1 = te.mac_q.front();
                te.mac_q.pop_front();
                if (te.mac_s1.has_nz) {
                    total_active_lanes_this_cycle += te.mac_s1.active_lanes;
                }
            }
        }

        // Drain ACC skid -> ACC SRAM RMW -> shared_comp_fifo
        if (!eng_acc[e].skid.empty()) {
            auto& sb = eng_acc[e].skid.front();
            U32 slot = 16u * e + (sb.pixel_idx & 15u);
            U32 bank = slot & 3u;
            if (sb.all_zero_pixel) {
                if (shared_comp_fifo.size() < 24u && !(eng_acc[e].pending_drain_mask & (1u << (sb.pixel_idx & 15u)))) {
                    if (sb.last_pixel) {
                        eng_acc[e].pending_drain_mask |= (1u << (sb.pixel_idx & 15u));
                        shared_comp_fifo.push_back({U32(e), {sb.pixel_idx, sb.out_addr, sb.ch_grp, sb.post, sb.k, 0, true}});
                        te.retired_pixels++;
                    }
                    eng_acc[e].skid.pop_front();
                }
            } else if (cyc >= acc_banks[bank].busy_until &&
                       (!sb.is_first_nz || !(eng_acc[e].pending_drain_mask & (1u << (sb.pixel_idx & 15u))))) {
                if (sb.is_first_nz) {
                    acc_sram[slot] = static_cast<U32>(sb.prod);
                    acc_dirty[slot] = true;
                    acc_banks[bank].busy_until = cyc + 1;
                } else {
                    acc_sram[slot] += static_cast<U32>(sb.prod);
                    acc_dirty[slot] = true;
                    acc_banks[bank].busy_until = cyc + 2;
                }
                if (sb.last_pixel) {
                    if (shared_comp_fifo.size() < 24u) {
                        eng_acc[e].pending_drain_mask |= (1u << (sb.pixel_idx & 15u));
                        shared_comp_fifo.push_back({U32(e), {sb.pixel_idx, sb.out_addr, sb.ch_grp, sb.post, sb.k, acc_sram[slot], false}});
                        te.retired_pixels++;
                        eng_acc[e].skid.pop_front();
                    }
                } else {
                    eng_acc[e].skid.pop_front();
                }
            }
        }

        if (te.startup_wait > 0) {
            --te.startup_wait;
            if (te.wt_wait > 0) --te.wt_wait;
            if (te.mac_s1.valid && te.mac_s1.has_nz) {
                te.array_inact = 0;
            } else if (!te.array_asleep && te.array_wake_rem == 0) {
                if (++te.array_inact >= 16u) te.array_asleep = true;
            }
            continue;
        }

        // GATHER / COMP Read Port Arbitration
        bool rd_used = rd_issued[e];
        auto try_rd_rob = [&](std::deque<RobLine>& rob, MemSrc msrc, bool gather_origin) -> bool {
            for (auto& rl : rob) {
                if (!rl.requested) {
                    rl.requested = true;
                    if (try_issue_read(e, rl.line_addr, te.desc.bypass, gather_origin, msrc)) {
                        return true;
                    }
                    rl.requested = false;
                    return false;
                }
            }
            return false;
        };

        MemSrc act_msrc = (e == 0) ? MemSrc::TILE0_ACT : MemSrc::TILE1_ACT;
        MemSrc wt_msrc  = (e == 0) ? MemSrc::TILE0_WT  : MemSrc::TILE1_WT;
        MemSrc idx_msrc = (e == 0) ? MemSrc::TILE0_IDX : MemSrc::TILE1_IDX;

        if (te.desc.gather || te.desc.comp) {
            for (int rr = 0; rr < 3 && !rd_used; ++rr) {
                U32 ch = (te.rd_port_rr + rr) % 3u;
                if (ch == 0 && te.desc.gather) {
                    if (try_rd_rob(te.idx_rob, idx_msrc, true)) { rd_used = true; te.rd_port_rr = 1; }
                } else if (ch == 1) {
                    if (te.desc.comp) {
                        for (int off = 0; off < 3; ++off) {
                            U32 seg = (te.comp_head_seg + off) % 3u;
                            auto& cs = te.comp_ring[seg];
                            if (cs.requested && !cs.valid) {
                                if (try_issue_read(e, cs.line_addr, te.desc.bypass, false, wt_msrc)) {
                                    rd_used = true; te.rd_port_rr = 2; break;
                                }
                            }
                        }
                    } else if (te.wt_wait == 0) {
                        if (try_rd_rob(te.wt_rob, wt_msrc, false)) { rd_used = true; te.rd_port_rr = 2; }
                    }
                } else if (ch == 2 && !te.desc.gather) {
                    if (try_rd_rob(te.act_rob, act_msrc, false)) { rd_used = true; te.rd_port_rr = 0; }
                }
            }
        }

        // GATHER: 2-tap index inspection -> coalescing table + assembly FIFO
        if (te.desc.gather) {
            U32 total_taps = te.desc.h * te.desc.w * te.desc.k;
            for (int step2 = 0; step2 < 2 && te.gath_insp_j < total_taps && te.asm_fifo.size() < 16u; ++step2) {
                U32 j = te.gath_insp_j;
                U32 idx_addr = te.desc.idx + 2u * j;
                U32 idx_line = idx_addr & ~31u;
                const RobLine* found_rl = nullptr;
                for (const auto& rl : te.idx_rob) if (rl.valid && rl.line_addr == idx_line) { found_rl = &rl; break; }
                if (!found_rl) break;
                U32 half_off = (idx_addr >> 1) & 15u;
                uint16_t raw = uint16_t(found_rl->data[2*half_off]) | (uint16_t(found_rl->data[2*half_off+1]) << 8);
                U32 r = j / (te.desc.w * te.desc.k);
                U32 p = j / te.desc.k;
                U32 t = j % te.desc.k;
                if (raw == 0xffffu) {
                    te.asm_fifo.push_back({true, 0, 0, t + 1 == te.desc.k, t, p, r});
                    te.gath_insp_j++;
                } else {
                    U32 waddr = te.desc.act + 4u * (r * te.desc.act_row_stride_w + (raw & 0xfffu));
                    U32 laddr = waddr & ~31u;
                    U32 wsel = (waddr >> 2) & 7u;
                    int slot_i = -1;
                    for (int s = 0; s < 4; ++s) {
                        if (te.coal[s].allocated && te.coal[s].line_addr == laddr && te.coal[s].alloc_cnt < 8u) {
                            slot_i = s; break;
                        }
                    }
                    if (slot_i < 0) {
                        for (int s = 0; s < 4; ++s) {
                            if (!te.coal[s].allocated) {
                                if (!rd_used) {
                                    te.coal[s].allocated = true;
                                    te.coal[s].ready = false;
                                    te.coal[s].line_addr = laddr;
                                    te.coal[s].ref_cnt = 0;
                                    te.coal[s].alloc_cnt = 0;
                                    if (try_issue_read(e, laddr, te.desc.bypass, true, act_msrc)) {
                                        rd_used = true;
                                        slot_i = s;
                                    } else {
                                        te.coal[s].allocated = false;
                                    }
                                }
                                break;
                            }
                        }
                    }
                    if (slot_i < 0) break;
                    te.coal[slot_i].ref_cnt++;
                    te.coal[slot_i].alloc_cnt++;
                    te.asm_fifo.push_back({false, U32(slot_i), wsel, t + 1 == te.desc.k, t, p, r});
                    te.gath_insp_j++;
                }
                if (half_off == 15u || te.gath_insp_j == total_taps) {
                    if (!te.idx_rob.empty() && te.idx_rob.front().line_addr == idx_line) {
                        te.idx_rob.pop_front();
                    }
                }
            }
        }

        // COMP decoder: fill comp_dec_q (up to 4 words)
        if (te.desc.comp && !(te.desc.reuse && te.loop_hit)) {
            if (te.comp_decode_stall > 0) {
                --te.comp_decode_stall;
            } else if (te.comp_dec_q.size() < 4 && (te.comp_rem_vecs > 0 || te.comp_zrun_rem > 0 || te.comp_sbm_rem_bytes > 0)) {
                if (te.comp_zrun_rem > 0) {
                    te.comp_dec_q.push_back(0u);
                    te.comp_zrun_rem--;
                    te.comp_rem_vecs--;
                } else if (te.comp_sbm_rem_bytes > 0) {
                    // unpack up to 2 bytes per cycle
                    U32 take = std::min(2u, te.comp_sbm_rem_bytes);
                    te.comp_sbm_rem_bytes -= take;
                    if (te.comp_sbm_rem_bytes == 0) {
                        uint32_t w = 0;
                        int bi = 0;
                        for (int l = 0; l < 4; ++l) {
                            if ((te.comp_sbm_mask >> l) & 1u) {
                                w |= (uint32_t(te.comp_sbm_bytes[bi++]) << (8 * l));
                            }
                        }
                        te.comp_dec_q.push_back(w);
                        te.comp_rem_vecs--;
                    }
                } else {
                    auto peek_avail = [&](U32 n) -> bool {
                        for (U32 b = 0; b < n; ++b) {
                            U32 pos = te.comp_bit_pos + b;
                            U32 seg_off = pos / 256u;
                            if (seg_off >= 3u) return false;
                            U32 seg = (te.comp_head_seg + seg_off) % 3u;
                            if (!te.comp_ring[seg].valid) return false;
                        }
                        return true;
                    };
                    auto peek_bits_u64 = [&](U32 n, U64& val) -> bool {
                        if (!peek_avail(n)) return false;
                        val = 0;
                        for (U32 b = 0; b < n; ++b) {
                            U32 pos = te.comp_bit_pos + b;
                            U32 seg = (te.comp_head_seg + pos / 256u) % 3u;
                            U32 boff = pos % 256u;
                            val |= U64((te.comp_ring[seg].data[boff / 8u] >> (boff % 8u)) & 1u) << b;
                        }
                        return true;
                    };
                    auto advance_bits = [&](U32 n) {
                        te.comp_bit_pos += n;
                        while (te.comp_bit_pos >= 256u) {
                            te.comp_bit_pos -= 256u;
                            te.comp_ring[te.comp_head_seg].requested = false;
                            te.comp_ring[te.comp_head_seg].valid = false;
                            te.comp_head_seg = (te.comp_head_seg + 1u) % 3u;
                        }
                    };
                    U64 tag = 0;
                    if (peek_bits_u64(2, tag)) {
                        if (tag == 0) { // DENSE4
                            if (peek_avail(34)) {
                                U32 w = 0;
                                for (int l = 0; l < 4; ++l) {
                                    U32 b = 0;
                                    for (int j = 0; j < 8; ++j) {
                                        U32 pos = te.comp_bit_pos + 2u + 8u * l + j;
                                        U32 seg = (te.comp_head_seg + pos / 256u) % 3u;
                                        U32 boff = pos % 256u;
                                        b |= ((te.comp_ring[seg].data[boff / 8u] >> (boff % 8u)) & 1u) << j;
                                    }
                                    w |= (b << (8 * l));
                                }
                                advance_bits(34);
                                te.comp_dec_q.push_back(w);
                                te.comp_rem_vecs--;
                            }
                        } else if (tag == 1) { // ZRUN
                            U64 hdr = 0;
                            if (peek_bits_u64(6, hdr)) {
                                U32 run = (U32(hdr >> 2) & 0xfu) + 1u;
                                run = std::min(run, te.comp_rem_vecs);
                                advance_bits(6);
                                te.comp_dec_q.push_back(0u);
                                te.comp_rem_vecs--;
                                te.comp_zrun_rem = run - 1u;
                            }
                        } else if (tag == 2) { // PAL4 or PAL_RELOAD
                            U64 hdr3 = 0;
                            if (peek_bits_u64(3, hdr3)) {
                                if ((hdr3 >> 2) & 1u) { // PAL_RELOAD
                                    U64 b4 = 0;
                                    if (peek_bits_u64(39, b4)) {
                                        U32 base = U32(b4 >> 3) & 0xfu;
                                        for (U32 j = 0; j < 4; ++j) {
                                            U32 bv = 0;
                                            for (int bi = 0; bi < 8; ++bi) {
                                                U32 pos = te.comp_bit_pos + 7u + 8u * j + bi;
                                                U32 seg = (te.comp_head_seg + pos / 256u) % 3u;
                                                U32 boff = pos % 256u;
                                                bv |= ((te.comp_ring[seg].data[boff / 8u] >> (boff % 8u)) & 1u) << bi;
                                            }
                                            U32 entry = (base + j) & 15u;
                                            te.palette[entry] = s8(uint8_t(bv));
                                            te.pal_busy_until[entry] = cyc + (j < 2 ? 1u : 2u);
                                        }
                                        te.epoch = (te.epoch + 1u) & 15u;
                                        advance_bits(39);
                                    }
                                } else { // PAL4
                                    U64 pbits = 0;
                                    if (peek_bits_u64(19, pbits)) {
                                        bool busy = false;
                                        U32 idxs[4];
                                        for (int l = 0; l < 4; ++l) {
                                            idxs[l] = U32(pbits >> (3 + 4 * l)) & 0xfu;
                                            if (cyc < te.pal_busy_until[idxs[l]]) busy = true;
                                        }
                                        if (!busy) {
                                            uint32_t w = 0;
                                            for (int l = 0; l < 4; ++l) {
                                                w |= (uint32_t(uint8_t(te.palette[idxs[l]])) << (8 * l));
                                            }
                                            advance_bits(19);
                                            te.comp_dec_q.push_back(w);
                                            te.comp_rem_vecs--;
                                        }
                                    }
                                }
                            }
                        } else if (tag == 3) { // SBM4
                            U64 hdr6 = 0;
                            if (peek_bits_u64(6, hdr6)) {
                                U32 mask = U32(hdr6 >> 2) & 0xfu;
                                U32 pop = __builtin_popcount(mask);
                                U32 need = 6u + 8u * pop;
                                if (peek_avail(need)) {
                                    for (U32 bi = 0; bi < pop; ++bi) {
                                        U32 bv = 0;
                                        for (int j = 0; j < 8; ++j) {
                                            U32 pos = te.comp_bit_pos + 6u + 8u * bi + j;
                                            U32 seg = (te.comp_head_seg + pos / 256u) % 3u;
                                            U32 boff = pos % 256u;
                                            bv |= ((te.comp_ring[seg].data[boff / 8u] >> (boff % 8u)) & 1u) << j;
                                        }
                                        te.comp_sbm_bytes[bi] = uint8_t(bv);
                                    }
                                    te.comp_sbm_mask = mask;
                                    te.comp_sbm_rem_bytes = pop;
                                    advance_bits(need);
                                    if (pop == 0) {
                                        te.comp_dec_q.push_back(0u);
                                        te.comp_rem_vecs--;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Scanner + Compactor: examine up to 2 taps of the SAME pixel if mac_q is ready
        bool can_scan = (te.desc.gather || te.desc.comp)
            ? (te.mac_q.size() < 4u && throt_en && !waking_now)
            : (te.mac_q.empty() && !(wr_stalled && v1_pre) && !waking_now && throt_en);
        if (te.scan_p < te.total_pixels && can_scan) {
            auto tap_ready = [&](U32 p, U32 t, uint32_t& act_w, uint32_t& wt_w, U32 comp_q_off) -> bool {
                // Activation word
                if (te.desc.gather) {
                    U32 idx_in_fifo = (p * te.desc.k + t) - te.gath_asm_j;
                    if (idx_in_fifo >= te.asm_fifo.size()) return false;
                    const auto& ai = te.asm_fifo[idx_in_fifo];
                    if (ai.zero) act_w = 0u;
                    else {
                        if (!te.coal[ai.slot].ready) return false;
                        std::memcpy(&act_w, &te.coal[ai.slot].data[4 * ai.word_sel], 4);
                    }
                } else {
                    U32 r = p / te.desc.w;
                    U32 c = p % te.desc.w;
                    U32 a_addr = te.desc.act + 4u * (r * te.desc.act_row_stride_w + c * te.desc.k + t);
                    U32 a_line = a_addr & ~31u;
                    bool ok = false;
                    for (const auto& rl : te.act_rob) {
                        if (rl.valid && rl.line_addr == a_line) {
                            std::memcpy(&act_w, &rl.data[4 * ((a_addr >> 2) & 7u)], 4);
                            ok = true;
                            break;
                        }
                    }
                    if (!ok) return false;
                }
                // Weight word
                if (te.desc.reuse && t < 8u) {
                    if (te.loop_hit || t < te.loop_captured_words) {
                        wt_w = te.loop_buf[te.loop_capture_slot].words[t];
                        return true;
                    }
                }
                if (te.desc.comp) {
                    if (te.comp_dec_q.size() <= comp_q_off) return false;
                    wt_w = te.comp_dec_q[comp_q_off];
                    return true;
                } else {
                    U32 w_idx = te.desc.reuse ? t : (p * te.desc.k + t);
                    U32 w_addr = te.desc.wt + 4u * w_idx;
                    U32 w_line = w_addr & ~31u;
                    for (const auto& rl : te.wt_rob) {
                        if (rl.valid && rl.line_addr == w_line && (!te.desc.reuse || rl.p_tag == p)) {
                            std::memcpy(&wt_w, &rl.data[4 * ((w_addr >> 2) & 7u)], 4);
                            return true;
                        }
                    }
                    return false;
                }
            };

            auto get_pops = [&](U32 p, U32 t, int32_t& pa, int32_t& pw) {
                if (te.desc.gather) {
                    pa = -1;
                } else {
                    U32 r = p / te.desc.w;
                    U32 c = p % te.desc.w;
                    U32 a_addr = te.desc.act + 4u * (r * te.desc.act_row_stride_w + c * te.desc.k + t);
                    U32 a_line = a_addr & ~31u;
                    bool retire_act = (((a_addr + 4u) & ~31u) != a_line) || (t + 1 == te.desc.k && c + 1 == te.desc.w);
                    pa = retire_act ? int32_t(a_line) : -1;
                }
                if (te.desc.comp) {
                    pw = -1;
                } else {
                    U32 w_idx = te.desc.reuse ? t : (p * te.desc.k + t);
                    U32 w_addr = te.desc.wt + 4u * w_idx;
                    U32 w_line = w_addr & ~31u;
                    if (!te.desc.reuse) {
                        bool ret = (((w_addr + 4u) & ~31u) != w_line) || (w_idx + 1 == te.total_pixels * te.desc.k);
                        pw = ret ? int32_t(w_line) : -1;
                    } else if (t < 8u) {
                        bool cross = (((w_addr + 4u) & ~31u) != w_line) || (t + 1 == std::min<U32>(8u, te.desc.k));
                        if (t + 1 == 8u && te.desc.k > 8u && ((te.desc.wt + 32u) & ~31u) == w_line) cross = false;
                        pw = (p == 0 && !te.loop_hit && cross) ? int32_t(w_line) : -1;
                    } else {
                        bool ret = (((w_addr + 4u) & ~31u) != w_line) || (t + 1 == te.desc.k);
                        pw = ret ? int32_t(w_line) : -1;
                    }
                }
            };

            auto consume_tap = [&](U32 /*p*/, U32 t, uint32_t wt_w) {
                if (te.desc.gather) {
                    auto ai = te.asm_fifo.front();
                    te.asm_fifo.pop_front();
                    te.gath_asm_j++;
                    if (!ai.zero) {
                        if (--te.coal[ai.slot].ref_cnt == 0) {
                            te.coal[ai.slot].allocated = false;
                            te.coal[ai.slot].ready = false;
                        }
                    }
                }
                if (te.desc.reuse && t < 8u && !te.loop_hit && t == te.loop_captured_words) {
                    te.loop_buf[te.loop_capture_slot].words[t] = wt_w;
                    te.loop_captured_words++;
                    if (te.loop_captured_words == std::min(8u, te.desc.k)) {
                        te.loop_buf[te.loop_capture_slot].valid = true;
                    }
                }
                if (!(te.desc.reuse && t < 8u && (te.loop_hit || t + 1 < te.loop_captured_words))) {
                    if (te.desc.comp) {
                        if (!te.comp_dec_q.empty()) te.comp_dec_q.pop_front();
                    }
                }
            };

            uint32_t aw0 = 0, ww0 = 0;
            if (tap_ready(te.scan_p, te.scan_t, aw0, ww0, 0)) {
                int nz_lanes[4];
                int n_nz = 0;
                for (int l = 0; l < 4; ++l) {
                    int8_t a = s8(uint8_t(aw0 >> (8 * l)));
                    int8_t w = s8(uint8_t(ww0 >> (8 * l)));
                    if (a != 0 && w != 0) nz_lanes[n_nz++] = int(a) * int(w);
                }
                uint32_t aw1 = 0, ww1 = 0;
                int nz1[4], n1 = 0;
                bool can_t1 = false;
                if (n_nz == 0 && te.scan_t + 1 < te.desc.k) {
                    U32 qoff1 = (te.desc.comp && !(te.desc.reuse && te.scan_t < 8u && (te.loop_hit || te.scan_t < te.loop_captured_words))) ? 1u : 0u;
                    can_t1 = tap_ready(te.scan_p, te.scan_t + 1, aw1, ww1, qoff1);
                    if (can_t1) {
                        for (int l = 0; l < 4; ++l) {
                            int8_t a = s8(uint8_t(aw1 >> (8 * l)));
                            int8_t w = s8(uint8_t(ww1 >> (8 * l)));
                            if (a != 0 && w != 0) nz1[n1++] = int(a) * int(w);
                        }
                    }
                }
                bool nz_s = (n_nz > 0) || (can_t1 && n1 > 0);
                if (nz_s && te.array_asleep && !waking_now) {
                    te.array_wake_rem = 2;
                } else {
                    int32_t pa0 = -1, pw0 = -1;
                    get_pops(te.scan_p, te.scan_t, pa0, pw0);
                    if (n_nz == 0) {
                        consume_tap(te.scan_p, te.scan_t, ww0);
                        te.scan_t++;
                        bool emitted_last = false;
                        if (te.scan_t < te.desc.k) {
                            if (can_t1) {
                                int32_t pa1 = -1, pw1 = -1;
                                get_pops(te.scan_p, te.scan_t, pa1, pw1);
                                consume_tap(te.scan_p, te.scan_t, ww1);
                                if (n1 > 0) {
                                    bool is_last_tap = (te.scan_t + 1 == te.desc.k);
                                    bool fnz = !te.cur_pix_has_nz;
                                    te.cur_pix_has_nz = true;
                                    int beats = (n1 <= 2) ? 1 : 2;
                                    for (int bi = 0; bi < beats; ++bi) {
                                        MacBeat mb;
                                        mb.valid = true;
                                        mb.has_nz = true;
                                        mb.pixel_idx = te.scan_p;
                                        mb.out_addr = te.desc.out + 4u * te.scan_p * te.desc.out_stride_w;
                                        mb.ch_grp = te.desc.ch_grp;
                                        mb.post = te.desc.post;
                                        mb.k = te.desc.k;
                                        mb.direct = te.desc.direct;
                                        mb.is_first_nz = fnz && (bi == 0);
                                        mb.last_pixel = is_last_tap && (bi + 1 == beats);
                                        if (mb.last_pixel) emitted_last = true;
                                        mb.active_lanes = (bi == 0) ? std::min(2, n1) : (n1 - 2);
                                        mb.prod = (bi == 0) ? (nz1[0] + (n1 >= 2 ? nz1[1] : 0)) : (nz1[2] + (n1 >= 4 ? nz1[3] : 0));
                                        if (bi == 0) { mb.pop_act0 = pa0; mb.pop_wt0 = pw0; }
                                        if (bi == beats - 1) { mb.pop_act1 = pa1; mb.pop_wt1 = pw1; }
                                        te.mac_q.push_back(mb);
                                    }
                                } else if (te.scan_t + 1 == te.desc.k) {
                                    MacBeat mb;
                                    mb.valid = true;
                                    mb.has_nz = false;
                                    mb.all_zero_pixel = !te.cur_pix_has_nz;
                                    mb.last_pixel = true;
                                    mb.pixel_idx = te.scan_p;
                                    mb.out_addr = te.desc.out + 4u * te.scan_p * te.desc.out_stride_w;
                                    mb.ch_grp = te.desc.ch_grp;
                                    mb.post = te.desc.post;
                                    mb.k = te.desc.k;
                                    mb.direct = te.desc.direct;
                                    mb.pop_act0 = pa0; mb.pop_wt0 = pw0;
                                    mb.pop_act1 = pa1; mb.pop_wt1 = pw1;
                                    te.mac_q.push_back(mb);
                                    emitted_last = true;
                                } else {
                                    pop_rob_lines(pa0, pw0);
                                    pop_rob_lines(pa1, pw1);
                                }
                                te.scan_t++;
                            } else {
                                pop_rob_lines(pa0, pw0);
                            }
                        }
                        if (te.scan_t == te.desc.k) {
                            if (!emitted_last) {
                                MacBeat mb;
                                mb.valid = true;
                                mb.has_nz = false;
                                mb.all_zero_pixel = !te.cur_pix_has_nz;
                                mb.last_pixel = true;
                                mb.pixel_idx = te.scan_p;
                                mb.out_addr = te.desc.out + 4u * te.scan_p * te.desc.out_stride_w;
                                mb.ch_grp = te.desc.ch_grp;
                                mb.post = te.desc.post;
                                mb.k = te.desc.k;
                                mb.direct = te.desc.direct;
                                mb.pop_act1 = pa0; mb.pop_wt1 = pw0;
                                te.mac_q.push_back(mb);
                            }
                            te.scan_p++;
                            te.scan_t = 0;
                            te.cur_pix_has_nz = false;
                        }
                    } else {
                        consume_tap(te.scan_p, te.scan_t, ww0);
                        bool is_last_tap = (te.scan_t + 1 == te.desc.k);
                        bool fnz = !te.cur_pix_has_nz;
                        te.cur_pix_has_nz = true;
                        int beats = (n_nz <= 2) ? 1 : 2;
                        for (int bi = 0; bi < beats; ++bi) {
                            MacBeat mb;
                            mb.valid = true;
                            mb.has_nz = true;
                            mb.pixel_idx = te.scan_p;
                            mb.out_addr = te.desc.out + 4u * te.scan_p * te.desc.out_stride_w;
                            mb.ch_grp = te.desc.ch_grp;
                            mb.post = te.desc.post;
                            mb.k = te.desc.k;
                            mb.direct = te.desc.direct;
                            mb.is_first_nz = fnz && (bi == 0);
                            mb.last_pixel = is_last_tap && (bi + 1 == beats);
                            mb.active_lanes = (bi == 0) ? std::min(2, n_nz) : (n_nz - 2);
                            mb.prod = (bi == 0) ? (nz_lanes[0] + (n_nz >= 2 ? nz_lanes[1] : 0)) : (nz_lanes[2] + (n_nz >= 4 ? nz_lanes[3] : 0));
                            if (bi == beats - 1) { mb.pop_act1 = pa0; mb.pop_wt1 = pw0; }
                            te.mac_q.push_back(mb);
                        }
                        te.scan_t++;
                        if (te.scan_t == te.desc.k) {
                            te.scan_p++;
                            te.scan_t = 0;
                            te.cur_pix_has_nz = false;
                        }
                    }
                }
            }
        }

        if (te.startup_wait > 0) --te.startup_wait;
        if (te.wt_wait > 0) --te.wt_wait;
        if (te.mac_s1.valid && te.mac_s1.has_nz) {
            te.array_inact = 0;
        } else if (!te.array_asleep && te.array_wake_rem == 0) {
            if (++te.array_inact >= 16u) te.array_asleep = true;
        }
    }

    // Update activity accumulator
    int net_act = static_cast<int>(act_acc) + static_cast<int>(total_active_lanes_this_cycle) - 2;
    if (net_act < 0) net_act = 0;
    if (net_act > 1023) net_act = 1023;
    act_acc = static_cast<U32>(net_act);
    if (throt_tier == 0) {
        if (act_acc >= 192u) throt_tier = 1;
    } else if (throt_tier == 1) {
        if (act_acc >= 322u) throt_tier = 2;
        else if (act_acc <= 64u) throt_tier = 0;
    } else if (throt_tier == 2) {
        if (act_acc <= 194u) throt_tier = 1;
    }
}

SimCore::SimCore() : mem(MEM_SIZE, 0) {}

void SimCore::reset() {
    tile_fifo[0].clear();
    tile_fifo[1].clear();
    dma_fifo.clear();
    max_cycles = DEFAULT_LIMIT;
    total_cycles = 0;
    done = false;
    timeout = false;
    retired.fill(0);
    crc_state.fill(0xffffffffu);
    last_ckpt_cycle.fill(0);
    ckpt_idx.fill(0);
    ckpts.clear();
}

void SimCore::write_mem(U32 addr, const uint8_t* data, U32 len) {
    if (len == 0) return;
    std::memcpy(&mem[addr], data, len);
}

void SimCore::push_tile(U32 eng, const uint32_t* w) {
    TileDesc d;
    d.act = w[0];
    d.wt = w[1];
    d.idx = w[2];
    d.out = w[3];
    d.h = (w[4] >> 24) & 0xffu;
    d.w = (w[4] >> 16) & 0xffu;
    d.k = (w[4] >> 8) & 0xffu;
    d.ch_grp = w[4] & 0xffu;
    d.act_row_stride_w = w[5] & 0xffffu;
    d.out_stride_w = (w[5] >> 16) & 0xffffu;
    d.comp = (w[6] & 1u) != 0;
    d.gather = (w[6] & 2u) != 0;
    d.reuse = (w[6] & 4u) != 0;
    d.bypass = (w[6] & 8u) != 0;
    d.direct = (w[6] & 16u) != 0;
    d.post = (w[6] >> 5) & 3u;
    tile_fifo[eng].push_back(d);
}

void SimCore::push_dma(const uint32_t* w) {
    DmaDesc d;
    d.src = w[0];
    d.dst = w[1];
    d.lines_per_row = w[2] & 0xffffu;
    d.rows = (w[2] >> 16) & 0xffffu;
    d.src_row_stride_lines = w[3] & 0xffffu;
    d.dst_row_stride_lines = (w[3] >> 16) & 0xffffu;
    dma_fifo.push_back(d);
}

void SimCore::run() {
    State st(*this);
    st.reset_all();
    crc_state.fill(0xffffffffu);
    retired.fill(0);
    last_ckpt_cycle.fill(0);
    ckpt_idx.fill(0);
    ckpts.clear();
    done = false;
    timeout = false;
    total_cycles = 0;

    while (st.cyc < max_cycles) {
        st.step();
        if (st.all_drained()) {
            done = true;
            total_cycles = st.cyc;
            return;
        }
    }
    timeout = true;
    total_cycles = max_cycles;
}

} // namespace dvp
