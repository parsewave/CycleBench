#pragma once
#include "hw_types.h"

namespace vp {

struct DemBlkReq {
    u8 stream = 0;
    u8 comp_slot = 0;
    u8 blk_idx = 0; // 0..3 inside pass
    u8 surf = 0;
    u8 mip = 0;
    u16 bx = 0;
    u16 by = 0;
    u32 a = 0; // 17-bit physical block address
};

struct BlkReturn {
    u8 stream = 0;
    u8 comp_slot = 0;
    u8 blk_idx = 0;
    u32 a = 0;
};

struct PfReq {
    u8 surf = 0;
    u8 mip = 0;
    u32 a = 0; // 17-bit physical block address
};

struct MemReq {
    bool is_walk = false;
    bool is_prefetch = false;
    u8 mshr_id = 0;
    u8 walk_slot = 0;
    u8 gen = 0;
    u32 addr = 0; // 17-bit texture block or walk address (0x10000|vtile, 0x18000|key)
};

struct MemUpgrade {
    u8 mshr_id = 0;
    u8 gen = 0;
};

struct FillReturn {
    u8 mshr_id = 0;
    u8 gen = 0;
    u32 a = 0;
};

struct WalkReq {
    u8 walk_slot = 0;
    bool is_dir = false;
    u32 addr = 0;
};

struct WalkReturn {
    u8 walk_slot = 0;
    bool is_dir = false;
    u32 addr = 0;
    u16 val = 0;
};

struct TlbLookupReq {
    bool active = false;
    bool is_prefetch = false;
    DemBlkReq dem{};
    u8 pf_surf = 0;
    u8 pf_mip = 0;
    u16 pf_bx = 0;
    u16 pf_by = 0;
    u16 vtile = 0;
};

struct FhtEntry {
    bool valid = false;
    u8 mip = 0;
    i16 bx = 0;
    i16 by = 0;
    i16 dx = 0;
    i16 dy = 0;
    u8 conf = 0;
};

struct PfProbeItem {
    u8 surf = 0;
    u8 mip = 0;
    u16 bx = 0;
    u16 by = 0;
};

struct MshrRequester {
    u8 stream = 0;
    u8 comp_slot = 0;
    u8 blk_idx = 0;
    u8 surf = 0;
    u16 bx = 0;
    u16 by = 0;
};

struct MshrEntry {
    bool valid = false;
    u32 a = 0;
    u8 mip = 0;
    bool is_prefetch = false;
    u8 gen = 0;
    bool upgraded = false;
    bool mem_sent = false;
    bool fill_arrived = false;
    u8 req_count = 0;
    std::array<MshrRequester, 4> reqs{};
};

struct MemSideRecord {
    bool valid = false;
    bool completed = false;
    bool upgraded = false;
    u8 gen = 0;
    u32 addr = 0;
};

struct WalkSlot {
    bool valid = false;
    u16 vtile = 0;
    u8 dir_key = 0;
    enum State { IDLE, INIT_WAIT, NEED_DIR, WAIT_DIR, DIR_TO_PAGE, NEED_PAGE, WAIT_PAGE, DONE_WAIT_PUSH } state = IDLE;
    bool dir_sent = false;
    bool page_sent = false;
    u16 phys_tile = 0;
    u8 req_count = 0;
    u8 wait_timer = 0;
    std::array<DemBlkReq, 4> reqs{};
    std::array<u16, 4> bxs{};
    std::array<u16, 4> bys{};
};

struct SramBankReq {
    bool is_walk = false;
    bool is_prefetch = false;
    u8 id = 0; // mshr_id or walk_slot
    u8 gen = 0;
    u32 addr = 0;
    bool upgraded = false;
};

struct SramBank {
    Fifo<SramBankReq, 4> fifo;
    bool active = false;
    SramBankReq cur{};
    u32 timer = 0; // counts down 15 -> 0; access data ready when timer == 6 (after 9 cycles!)
    bool data_ready = false;
    bool sent_to_bus = false;

    void reset() {
        fifo.reset();
        active = false;
        timer = 0;
        data_ready = false;
        sent_to_bus = false;
    }
};

struct L1Way {
    bool valid = false;
    u16 tag = 0;
    u8 rrpv = 3;
};

struct MemorySubsystem {
    const ConfigSpace* cfg = nullptr;

    // 13 ready/valid links (memory/translation side holds 9 of them; sampler holds sh_req/sh_rep 4)
    std::array<SkidBuffer<DemBlkReq>, 2> skid_dem_blk;
    SkidBuffer<BlkReturn> skid_blk_ret;
    SkidBuffer<PfReq> skid_pf;
    SkidBuffer<MemReq> skid_mem_req;
    SkidBuffer<MemUpgrade> skid_upg;
    SkidBuffer<FillReturn> skid_fill_ret;
    SkidBuffer<WalkReq> skid_walk_req;
    SkidBuffer<WalkReturn> skid_walk_ret;

    // Demand block FIFOs (4 entries per stream)
    std::array<Fifo<DemBlkReq, 4>, 2> dem_fifo;

    // L1 cache: 64 sets x 4 ways
    std::array<std::array<L1Way, 4>, 64> l1{};
    u8 l1_stream_sel = 0;
    u8 l1_port_busy = 0; // cycles tag/data port is occupied

    // MSHRs (8) and fill fanout
    std::array<MshrEntry, 8> mshrs{};
    Fifo<FillReturn, 4> fill_ret_fifo;
    int fanout_mshr = -1;
    int fanout_idx = 0;

    // TLB (16 entries), Directory cache (8 entries), Walker (4 slots)
    TreePLRU<16> tlb;
    TreePLRU<8> dir_cache;
    std::array<WalkSlot, 4> walk_slots{};
    u8 walk_rr = 0;

    // FHT Prefetcher
    std::array<FhtEntry, 16> fht{};
    bool has_parent_stage = false;
    PfProbeItem parent_stage{};
    Fifo<PfProbeItem, 4> pf_probe_q;
    u8 pf_probe_spacing = 0;

    // Memory side
    std::array<MemSideRecord, 8> mem_rec{};
    std::array<SramBank, 4> banks{};
    u8 bank_rr = 0;
    u8 last_bus_bank = 0;
    bool last_bus_was_walk = false;
    u8 walk_burst_cnt = 0;
    bool bus_busy = false;
    u8 bus_beats_left = 0;
    bool bus_is_walk = false;
    SramBankReq bus_cur{};

    // Scoreboard pressure bits and sampler active flags
    std::array<bool, 2> pressure{};
    std::array<bool, 2> sampler_active{};

    // Tunable microarchitectural cycle parameters
    static constexpr u32 BANK_ACCESS_CYC = 7;
    static constexpr u32 BANK_TOTAL_CYC = 15;

    void reset(const ConfigSpace* c) {
        cfg = c;
        for (auto& s : skid_dem_blk) s.reset();
        skid_blk_ret.reset();
        skid_pf.reset();
        skid_mem_req.reset();
        skid_upg.reset();
        skid_fill_ret.reset();
        skid_walk_req.reset();
        skid_walk_ret.reset();
        for (auto& f : dem_fifo) f.reset();
        for (auto& set : l1) {
            for (auto& w : set) { w.valid = false; w.tag = 0; w.rrpv = 3; }
        }
        l1_stream_sel = 0;
        l1_port_busy = 0;
        for (auto& m : mshrs) m = MshrEntry{};
        fill_ret_fifo.reset();
        fanout_mshr = -1;
        fanout_idx = 0;
        tlb.reset();
        dir_cache.reset();
        for (auto& ws : walk_slots) ws = WalkSlot{};
        walk_rr = 0;
        fht.fill(FhtEntry{});
        has_parent_stage = false;
        pf_probe_q.reset();
        pf_probe_spacing = 0;
        for (auto& mr : mem_rec) mr = MemSideRecord{};
        for (auto& b : banks) b.reset();
        bank_rr = 0;
        last_bus_bank = 0;
        last_bus_was_walk = false;
        walk_burst_cnt = 0;
        bus_busy = false;
        bus_beats_left = 0;
        bus_is_walk = false;
        pressure = {false, false};
        sampler_active = {false, false};
    }

    int find_mshr(u32 a) const {
        for (int i = 0; i < 8; ++i) {
            if (mshrs[i].valid && mshrs[i].a == a) return i;
        }
        return -1;
    }

    int alloc_mshr() const {
        for (int i = 0; i < 8; ++i) {
            if (!mshrs[i].valid) return i;
        }
        return -1;
    }

    int find_walk(u16 vtile) const {
        for (int i = 0; i < 4; ++i) {
            if (walk_slots[i].valid && walk_slots[i].vtile == vtile) return i;
        }
        return -1;
    }

    int alloc_walk() const {
        for (int i = 0; i < 4; ++i) {
            if (!walk_slots[i].valid) return i;
        }
        return -1;
    }

    int l1_find(u32 a) {
        u32 set = ConfigSpace::l1_set(a);
        u32 tag = ConfigSpace::l1_tag(a);
        for (int w = 0; w < 4; ++w) {
            if (l1[set][w].valid && l1[set][w].tag == tag) {
                return w;
            }
        }
        return -1;
    }

    void l1_insert(u32 a, u8 mip, bool is_pf) {
        u32 set = ConfigSpace::l1_set(a);
        u32 tag = ConfigSpace::l1_tag(a);
        int hit = l1_find(a);
        if (hit >= 0) {
            if (!is_pf) l1[set][hit].rrpv = 0;
            return;
        }
        int victim = -1;
        for (int w = 0; w < 4; ++w) {
            if (!l1[set][w].valid) { victim = w; break; }
        }
        if (victim < 0) {
            while (true) {
                for (int w = 0; w < 4; ++w) {
                    if (l1[set][w].rrpv >= 3) { victim = w; break; }
                }
                if (victim >= 0) break;
                for (int w = 0; w < 4; ++w) {
                    if (l1[set][w].rrpv < 3) ++l1[set][w].rrpv;
                }
            }
        }
        l1[set][victim].valid = true;
        l1[set][victim].tag = u16(tag);
        l1[set][victim].rrpv = is_pf ? 3 : (mip >= 2 ? 1 : 2);
    }

    void observe_fht(u8 stream, u8 surf, u8 mip, i16 bx, i16 by) {
        u32 idx = ((stream & 1U) << 3) | ((surf & 3U) << 1) | (mip & 1U);
        FhtEntry& e = fht[idx];
        if (!e.valid || e.mip != mip) {
            e.valid = true;
            e.mip = mip;
            e.bx = bx;
            e.by = by;
            e.dx = 0;
            e.dy = 0;
            e.conf = 0;
            return;
        }
        i16 ndx = bx - e.bx;
        i16 ndy = by - e.by;
        if (ndx == 0 && ndy == 0) return;
        e.bx = bx;
        e.by = by;
        if (e.conf == 0) {
            e.dx = ndx;
            e.dy = ndy;
            e.conf = 1;
        } else if (e.dx == ndx && e.dy == ndy) {
            if (e.conf < 3) ++e.conf;
            if (e.conf >= 2) {
                // Spatial prefetch: predicted next block with surface boundary
                i32 px_tex = cfg->bound_coord(surf, mip, i32(bx + e.dx) * 4);
                i32 py_tex = cfg->bound_coord(surf, mip, i32(by + e.dy) * 4);
                u16 pbx = u16(px_tex >> 2);
                u16 pby = u16(py_tex >> 2);
                u32 tx = pbx >> 2;
                u32 ty = pby >> 2;
                if (!cfg->is_zmasked(surf, tx, ty) && !pf_probe_q.full()) {
                    pf_probe_q.push(PfProbeItem{surf, mip, pbx, pby});
                }
                // Parent-mip prefetch
                if (mip < 7 && !has_parent_stage) {
                    u8 pmip = mip + 1;
                    u16 par_bx = pbx >> 1;
                    u16 par_by = pby >> 1;
                    u32 ptx = par_bx >> 2;
                    u32 pty = par_by >> 2;
                    if (!cfg->is_zmasked(surf, ptx, pty)) {
                        has_parent_stage = true;
                        parent_stage = PfProbeItem{surf, pmip, par_bx, par_by};
                    }
                }
            }
        } else {
            e.dx = ndx;
            e.dy = ndy;
            e.conf = 0;
        }
    }

    void begin_cycle() {
        for (auto& s : skid_dem_blk) s.begin_cycle();
        skid_blk_ret.begin_cycle();
        skid_pf.begin_cycle();
        skid_mem_req.begin_cycle();
        skid_upg.begin_cycle();
        skid_fill_ret.begin_cycle();
        skid_walk_req.begin_cycle();
        skid_walk_ret.begin_cycle();
        for (auto& f : dem_fifo) f.begin_cycle();
        fill_ret_fifo.begin_cycle();
        pf_probe_q.begin_cycle();
        for (auto& b : banks) b.fifo.begin_cycle();
    }

    // Step memory subsystem (called once per clock)
    void step() {
        // 1. Move parent staging slot into pf_probe_q if space
        if (has_parent_stage && !pf_probe_q.full()) {
            pf_probe_q.push(parent_stage);
            has_parent_stage = false;
        }

        // 2. Prefetch probe queue -> TLB prefetch port -> skid_pf
        if (pf_probe_spacing > 0) --pf_probe_spacing;
        if (pf_probe_spacing == 0 && pf_probe_q.has_data() && skid_pf.can_push()) {
            const PfProbeItem& pf = pf_probe_q.front();
            u32 tx = pf.bx >> 2;
            u32 ty = pf.by >> 2;
            u32 phys = 0;
            bool ok = true;
            if (cfg->is_virt(pf.surf)) {
                u16 vtile = u16(ConfigSpace::make_vtile(pf.surf, pf.mip, ty, tx));
                int hit = tlb.find(vtile);
                if (hit >= 0) {
                    tlb.touch(hit);
                    phys = tlb.val[hit];
                } else {
                    ok = false; // drop on TLB miss
                }
            } else {
                phys = ConfigSpace::make_vtile(pf.surf, pf.mip, ty, tx);
            }
            if (ok) {
                u32 a = ConfigSpace::phys_block_addr(phys, pf.bx, pf.by);
                skid_pf.push(PfReq{pf.surf, pf.mip, a});
            }
            pf_probe_q.pop();
            pf_probe_spacing = 2;
        }

        // 3. Receive skid_dem_blk[s] into dem_fifo[s]
        for (int s = 0; s < 2; ++s) {
            if (skid_dem_blk[s].has_data() && !dem_fifo[s].full()) {
                dem_fifo[s].push(skid_dem_blk[s].front());
                skid_dem_blk[s].pop();
            }
        }

        // 4. Receive skid_fill_ret into fill_ret_fifo
        if (skid_fill_ret.has_data() && !fill_ret_fifo.full()) {
            fill_ret_fifo.push(skid_fill_ret.front());
            skid_fill_ret.pop();
        }

        // 5. Receive skid_walk_ret into walker
        if (skid_walk_ret.has_data()) {
            const WalkReturn& wr = skid_walk_ret.front();
            WalkSlot& ws = walk_slots[wr.walk_slot];
            if (ws.valid) {
                if (wr.is_dir) {
                    dir_cache.insert(ws.dir_key, wr.val);
                    ws.state = WalkSlot::DIR_TO_PAGE;
                    ws.wait_timer = 6;
                    ws.page_sent = false;
                } else {
                    tlb.insert(ws.vtile, wr.val);
                    ws.phys_tile = wr.val;
                    ws.state = WalkSlot::DONE_WAIT_PUSH;
                    ws.wait_timer = 3;
                }
            }
            skid_walk_ret.pop();
        }

        // 5b. Advance walker internal state timers & push completed walk blocks onto skid_dem_blk
        for (int k = 0; k < 4; ++k) {
            WalkSlot& ws = walk_slots[k];
            if (!ws.valid) continue;
            if (ws.state == WalkSlot::INIT_WAIT) {
                if (ws.wait_timer > 0) --ws.wait_timer;
                if (ws.wait_timer == 0) {
                    int dhit = dir_cache.find(ws.dir_key);
                    if (dhit >= 0) {
                        dir_cache.touch(dhit);
                        ws.state = WalkSlot::NEED_PAGE;
                    } else {
                        ws.state = WalkSlot::NEED_DIR;
                    }
                }
            } else if (ws.state == WalkSlot::DIR_TO_PAGE) {
                if (ws.wait_timer > 0) --ws.wait_timer;
                if (ws.wait_timer == 0) {
                    ws.state = WalkSlot::NEED_PAGE;
                }
            } else if (ws.state == WalkSlot::DONE_WAIT_PUSH) {
                if (ws.wait_timer > 0) {
                    --ws.wait_timer;
                    continue;
                }
                while (ws.req_count > 0) {
                    DemBlkReq dr = ws.reqs[0];
                    dr.a = ConfigSpace::phys_block_addr(ws.phys_tile, ws.bxs[0], ws.bys[0]);
                    if (!skid_dem_blk[dr.stream].can_push()) break;
                    skid_dem_blk[dr.stream].push(dr);
                    for (int j = 0; j + 1 < ws.req_count; ++j) {
                        ws.reqs[j] = ws.reqs[j + 1];
                        ws.bxs[j] = ws.bxs[j + 1];
                        ws.bys[j] = ws.bys[j + 1];
                    }
                    --ws.req_count;
                }
                if (ws.req_count == 0) {
                    ws.valid = false;
                    ws.state = WalkSlot::IDLE;
                }
            }
        }

        // 6. Walker issues walk requests (Dir or Page) -> skid_walk_req
        if (skid_walk_req.can_push()) {
            for (int k = 0; k < 4; ++k) {
                int idx = (walk_rr + k) & 3;
                WalkSlot& ws = walk_slots[idx];
                if (!ws.valid) continue;
                if (ws.state == WalkSlot::NEED_DIR && !ws.dir_sent) {
                    int dhit = dir_cache.find(ws.dir_key);
                    if (dhit >= 0) {
                        dir_cache.touch(dhit);
                        ws.state = WalkSlot::NEED_PAGE;
                        ws.page_sent = false;
                    } else {
                        skid_walk_req.push(WalkReq{u8(idx), true, 0x18000U | ws.dir_key});
                        ws.dir_sent = true;
                        ws.state = WalkSlot::WAIT_DIR;
                        walk_rr = u8((idx + 1) & 3);
                        break;
                    }
                }
                if (ws.state == WalkSlot::NEED_PAGE && !ws.page_sent) {
                    skid_walk_req.push(WalkReq{u8(idx), false, 0x10000U | ws.vtile});
                    ws.page_sent = true;
                    ws.state = WalkSlot::WAIT_PAGE;
                    walk_rr = u8((idx + 1) & 3);
                    break;
                }
            }
        }

        // 7. Fill fanout sequencer (returns merged requesters from completed MSHR)
        if (fanout_mshr >= 0) {
            MshrEntry& m = mshrs[fanout_mshr];
            if (fanout_idx < m.req_count) {
                if (skid_blk_ret.can_push()) {
                    const auto& rq = m.reqs[fanout_idx];
                    skid_blk_ret.push(BlkReturn{rq.stream, rq.comp_slot, rq.blk_idx, m.a});
                    observe_fht(rq.stream, rq.surf, m.mip, i16(rq.bx), i16(rq.by));
                    ++fanout_idx;
                }
            }
            if (fanout_idx >= m.req_count) {
                m.valid = false;
                fanout_mshr = -1;
                fanout_idx = 0;
            }
        }

        // 8. L1 Single Tag/Data Port arbitration:
        //    Priority: Fill from fill_ret_fifo (when fanout free) > Demand (with pressure bit!) > Prefetch
        if (l1_port_busy > 0) --l1_port_busy;
        if (l1_port_busy == 0) {
            if (fill_ret_fifo.has_data() && fanout_mshr < 0) {
                const FillReturn& fr = fill_ret_fifo.front();
                MshrEntry& m = mshrs[fr.mshr_id];
                if (m.valid && m.gen == fr.gen) {
                    l1_insert(m.a, m.mip, m.is_prefetch);
                    if (m.req_count > 0) {
                        fanout_mshr = fr.mshr_id;
                        fanout_idx = 0;
                    } else {
                        m.valid = false;
                    }
                }
                fill_ret_fifo.pop();
                l1_port_busy = 1;
            } else {
                // Choose demand stream: pressure bit overrides RR
                int pick = -1;
                bool p0 = pressure[0] && dem_fifo[0].has_data();
                bool p1 = pressure[1] && dem_fifo[1].has_data();
                if (p0 && !p1) pick = 0;
                else if (p1 && !p0) pick = 1;
                else if (pressure[0] && !pressure[1]) {
                    // Stream 0 is pressured; check if stream 0 has pending un-dispatched blocks
                    bool s0_inflight = (dem_fifo[0].size() > 0) || (skid_dem_blk[0].count > 0) || sampler_active[0];
                    for (int w = 0; w < 4 && !s0_inflight; ++w) {
                        if (walk_slots[w].valid) {
                            for (int j = 0; j < walk_slots[w].req_count; ++j)
                                if (walk_slots[w].reqs[j].stream == 0) s0_inflight = true;
                        }
                    }
                    if (!s0_inflight && dem_fifo[1].has_data()) pick = 1;
                } else if (pressure[1] && !pressure[0]) {
                    bool s1_inflight = (dem_fifo[1].size() > 0) || (skid_dem_blk[1].count > 0) || sampler_active[1];
                    for (int w = 0; w < 4 && !s1_inflight; ++w) {
                        if (walk_slots[w].valid) {
                            for (int j = 0; j < walk_slots[w].req_count; ++j)
                                if (walk_slots[w].reqs[j].stream == 1) s1_inflight = true;
                        }
                    }
                    if (!s1_inflight && dem_fifo[0].has_data()) pick = 0;
                } else {
                    for (int k = 0; k < 2; ++k) {
                        int s = (l1_stream_sel + k) & 1;
                        if (dem_fifo[s].has_data()) {
                            pick = s;
                            l1_stream_sel = u8(s ^ 1);
                            break;
                        }
                    }
                }
                if (pick >= 0) {
                    const DemBlkReq& dr = dem_fifo[pick].front();
                    int way = l1_find(dr.a);
                    if (way >= 0) {
                        if (skid_blk_ret.can_push()) {
                            u32 set = ConfigSpace::l1_set(dr.a);
                            l1[set][way].rrpv = 0;
                            skid_blk_ret.push(BlkReturn{dr.stream, dr.comp_slot, dr.blk_idx, dr.a});
                            observe_fht(dr.stream, dr.surf, dr.mip, i16(dr.bx), i16(dr.by));
                            dem_fifo[pick].pop();
                            l1_port_busy = 1;
                        }
                    } else {
                        int mi = find_mshr(dr.a);
                        if (mi >= 0) {
                            MshrEntry& m = mshrs[mi];
                            if (m.req_count < 4) {
                                bool can_upg = !m.is_prefetch || skid_upg.can_push();
                                if (can_upg) {
                                    if (m.is_prefetch) {
                                        m.is_prefetch = false;
                                        m.upgraded = true;
                                        skid_upg.push(MemUpgrade{u8(mi), m.gen});
                                    }
                                    m.reqs[m.req_count++] = MshrRequester{dr.stream, dr.comp_slot, dr.blk_idx, dr.surf, dr.bx, dr.by};
                                    dem_fifo[pick].pop();
                                    l1_port_busy = 1;
                                }
                            }
                        } else {
                            int nm = alloc_mshr();
                            if (nm >= 0 && skid_mem_req.can_push()) {
                                MshrEntry& m = mshrs[nm];
                                m = MshrEntry{};
                                m.valid = true;
                                m.a = dr.a;
                                m.mip = dr.mip;
                                m.is_prefetch = false;
                                m.gen ^= 1;
                                m.mem_sent = true;
                                m.req_count = 1;
                                m.reqs[0] = MshrRequester{dr.stream, dr.comp_slot, dr.blk_idx, dr.surf, dr.bx, dr.by};
                                skid_mem_req.push(MemReq{false, false, u8(nm), 0, m.gen, dr.a});
                                dem_fifo[pick].pop();
                                l1_port_busy = 1;
                            }
                        }
                    }
                } else if (skid_pf.has_data()) {
                    const PfReq& pr = skid_pf.front();
                    int way = l1_find(pr.a);
                    if (way >= 0) {
                        // Already in L1 -> drop prefetch
                        skid_pf.pop();
                        l1_port_busy = 1;
                    } else {
                        int mi = find_mshr(pr.a);
                        if (mi >= 0) {
                            // Already in MSHR -> drop prefetch
                            skid_pf.pop();
                            l1_port_busy = 1;
                        } else {
                            int nm = alloc_mshr();
                            if (nm >= 0 && skid_mem_req.can_push()) {
                                MshrEntry& m = mshrs[nm];
                                m = MshrEntry{};
                                m.valid = true;
                                m.a = pr.a;
                                m.mip = pr.mip;
                                m.is_prefetch = true;
                                m.gen ^= 1;
                                m.mem_sent = true;
                                m.req_count = 0;
                                skid_mem_req.push(MemReq{false, true, u8(nm), 0, m.gen, pr.a});
                                skid_pf.pop();
                                l1_port_busy = 1;
                            }
                        }
                    }
                }
            }
        }

        // 9. Memory-side: accept skid_upg, skid_mem_req, skid_walk_req into SRAM banks
        if (skid_upg.has_data()) {
            const MemUpgrade& up = skid_upg.front();
            MemSideRecord& mr = mem_rec[up.mshr_id];
            if (mr.valid && mr.gen == up.gen) {
                mr.upgraded = true;
                // Also mark in bank FIFO if still queued
                u32 bk = ConfigSpace::sram_bank(mr.addr);
                for (int i = 0; i < banks[bk].fifo.size(); ++i) {
                    auto& bq = banks[bk].fifo.at_mut(i);
                    if (!bq.is_walk && bq.id == up.mshr_id && bq.gen == up.gen) {
                        bq.is_prefetch = false;
                        bq.upgraded = true;
                    }
                }
                if (banks[bk].active && !banks[bk].cur.is_walk &&
                    banks[bk].cur.id == up.mshr_id && banks[bk].cur.gen == up.gen) {
                    banks[bk].cur.is_prefetch = false;
                    banks[bk].cur.upgraded = true;
                }
            }
            skid_upg.pop();
        }

        // Enqueue fill & walk requests into banks
        // Walk vs fill bank enqueue
        if (skid_walk_req.has_data()) {
            const WalkReq& wr = skid_walk_req.front();
            u32 bk = ConfigSpace::sram_bank(wr.addr);
            if (!banks[bk].fifo.full()) {
                banks[bk].fifo.push(SramBankReq{true, false, wr.walk_slot, 0, wr.addr, false});
                skid_walk_req.pop();
            }
        }
        if (skid_mem_req.has_data()) {
            const MemReq& mr = skid_mem_req.front();
            u32 bk = ConfigSpace::sram_bank(mr.addr);
            if (!banks[bk].fifo.full()) {
                mem_rec[mr.mshr_id] = MemSideRecord{true, false, false, mr.gen, mr.addr};
                banks[bk].fifo.push(SramBankReq{false, mr.is_prefetch, mr.mshr_id, mr.gen, mr.addr, false});
                skid_mem_req.pop();
            }
        }

        // 10. Advance 4 SRAM banks
        for (int b = 0; b < 4; ++b) {
            SramBank& bk = banks[b];
            if (!bk.active && bk.fifo.has_data()) {
                // Prioritize: (1) pressured demand MSHR, (2) non-prefetch (demand/walk), (3) prefetch
                auto is_pressured_req = [&](const SramBankReq& r) -> bool {
                    if (r.is_walk || r.is_prefetch) return false;
                    const MshrEntry& m = mshrs[r.id];
                    if (!m.valid || m.gen != r.gen) return false;
                    for (int j = 0; j < m.req_count; ++j) {
                        if (pressure[m.reqs[j].stream]) return true;
                    }
                    return false;
                };
                int pick_idx = -1;
                for (int i = 0; i < bk.fifo.avail; ++i) {
                    if (is_pressured_req(bk.fifo.at(i))) { pick_idx = i; break; }
                }
                if (pick_idx < 0) {
                    for (int i = 0; i < bk.fifo.avail; ++i) {
                        if (!bk.fifo.at(i).is_prefetch) { pick_idx = i; break; }
                    }
                }
                if (pick_idx < 0) pick_idx = 0;
                bk.cur = bk.fifo.at(pick_idx);
                // Remove pick_idx from fifo
                for (int i = pick_idx; i + 1 < bk.fifo.size(); ++i) {
                    bk.fifo.at_mut(i) = bk.fifo.at(i + 1);
                }
                --bk.fifo.count;
                if (bk.fifo.avail > 0) --bk.fifo.avail;
                bool is_dir = bk.cur.is_walk && ((bk.cur.addr & 0x18000U) == 0x18000U);
                bk.active = true;
                bk.timer = is_dir ? (BANK_TOTAL_CYC + 1) : BANK_TOTAL_CYC;
                bk.data_ready = false;
                bk.sent_to_bus = false;
            }
            if (bk.active) {
                --bk.timer;
                if (bk.timer == ((bk.cur.is_walk && ((bk.cur.addr & 0x18000U) == 0x18000U))
                                    ? (BANK_TOTAL_CYC + 1 - BANK_ACCESS_CYC)
                                    : (BANK_TOTAL_CYC - BANK_ACCESS_CYC))) {
                    bk.data_ready = true;
                }
                if (bk.timer == 0 && bk.sent_to_bus) {
                    bk.active = false;
                }
            }
        }

        // 11. Shared 64-bit split return bus
        if (bus_busy) {
            --bus_beats_left;
            if (bus_beats_left == 0) {
                // Deliver transfer
                if (bus_is_walk) {
                    if (skid_walk_ret.can_push()) {
                        bool is_dir = (bus_cur.addr & 0x18000U) == 0x18000U;
                        u16 val = is_dir ? u16((bus_cur.addr & 0x7fU) << 6)
                                         : u16(cfg->lookup_ptmap(bus_cur.addr & 0x1fffU));
                        skid_walk_ret.push(WalkReturn{bus_cur.id, is_dir, bus_cur.addr, val});
                        bus_busy = false;
                    } else {
                        bus_beats_left = 1; // stall on skid
                    }
                } else {
                    if (skid_fill_ret.can_push()) {
                        mem_rec[bus_cur.id].completed = true;
                        skid_fill_ret.push(FillReturn{bus_cur.id, bus_cur.gen, bus_cur.addr});
                        bus_busy = false;
                    } else {
                        bus_beats_left = 1;
                    }
                }
            }
        }
        if (!bus_busy) {
            // Arbitrate across 4 banks with data_ready && !sent_to_bus
            int chosen = -1;
            // Walk burst vs demand fill vs prefetch fill
            for (int k = 0; k < 4; ++k) {
                int b = (bank_rr + k) & 3;
                if (banks[b].active && banks[b].data_ready && !banks[b].sent_to_bus) {
                    if (chosen < 0) chosen = b;
                    else {
                        // Prioritize non-prefetch over prefetch; walk if burst < 2
                        bool c_pf = banks[chosen].cur.is_prefetch;
                        bool b_pf = banks[b].cur.is_prefetch;
                        if (c_pf && !b_pf) chosen = b;
                        else if (c_pf == b_pf) {
                            if (walk_burst_cnt < 2 && !banks[chosen].cur.is_walk && banks[b].cur.is_walk) {
                                chosen = b;
                            }
                        }
                    }
                }
            }
            if (chosen >= 0) {
                SramBank& bk = banks[chosen];
                bk.sent_to_bus = true;
                if (bk.timer == 0) bk.active = false;
                bus_busy = true;
                bus_is_walk = bk.cur.is_walk;
                bus_cur = bk.cur;
                bus_beats_left = bus_is_walk ? 1 : 2;
                last_bus_bank = u8(chosen);
                last_bus_was_walk = bus_is_walk;
                walk_burst_cnt = bus_is_walk ? std::min<u8>(3, walk_burst_cnt + 1) : 0;
                bank_rr = u8((chosen + 1) & 3);
            }
        }
    }

    void end_cycle() {
        for (auto& s : skid_dem_blk) s.end_cycle();
        skid_blk_ret.end_cycle();
        skid_pf.end_cycle();
        skid_mem_req.end_cycle();
        skid_upg.end_cycle();
        skid_fill_ret.end_cycle();
        skid_walk_req.end_cycle();
        skid_walk_ret.end_cycle();
    }
};

} // namespace vp
