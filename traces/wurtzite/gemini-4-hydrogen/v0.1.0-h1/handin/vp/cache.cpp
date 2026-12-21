#include "cache.h"

namespace vp {

void SharedCache::reset() {
    for (auto& s : sets) {
        s.plru = 0;
        for (auto& w : s.ways) {
            w = Way{};
        }
    }
    ports[0] = PortSlot{};
    ports[1] = PortSlot{};
    arb_turn = 0;
    arb_run = 0;
    refill_active = false;
    refill_port = 0;
    refill_set = 0;
    refill_way = 0;
    refill_tag = 0;
    refill_word_pos = 0;
    refill_buf.fill(0);
    refill_req_sent = false;
    refill_all_recvd = false;
    refill_finish_delay = 0;
    refill_resp_pending = false;
    refill_resp_port = 0;
    refill_resp_val = CachePortResp{};
    wb_active = false;
    wb_p_base = 0;
    wb_data.fill(0);
    wb_cursor = 0;
}

bool SharedCache::try_accept(int port, const CachePortReq& req) {
    if (ports[port].valid) return false;
    ports[port].valid = true;
    ports[port].req = req;
    ports[port].age_in_slot = 0;
    ports[port].waiting_miss = false;
    return true;
}

int SharedCache::find_way(uint8_t set_idx, uint16_t tag) const {
    for (int w = 0; w < 4; ++w) {
        if (sets[set_idx].ways[w].valid && sets[set_idx].ways[w].tag == tag) {
            return w;
        }
    }
    return -1;
}

uint8_t SharedCache::choose_victim(uint8_t set_idx) const {
    const auto& s = sets[set_idx];
    for (uint8_t w = 0; w < 4; ++w) {
        if (!s.ways[w].valid) return w;
    }
    bool b0 = (s.plru >> 0) & 1;
    if (!b0) {
        bool b1 = (s.plru >> 1) & 1;
        return b1 ? 1 : 0;
    } else {
        bool b2 = (s.plru >> 2) & 1;
        return b2 ? 3 : 2;
    }
}

void SharedCache::update_plru(uint8_t set_idx, uint8_t way) {
    auto& plru = sets[set_idx].plru;
    if (way < 2) {
        plru |= 1u; // b0 = 1 (point right)
        if (way == 0) plru |= 2u;  // b1 = 1 (point 1)
        else          plru &= ~2u; // b1 = 0 (point 0)
    } else {
        plru &= ~1u; // b0 = 0 (point left)
        if (way == 2) plru |= 4u;  // b2 = 1 (point 3)
        else          plru &= ~4u; // b2 = 0 (point 2)
    }
}

void SharedCache::apply_store(uint8_t set_idx, uint8_t way, uint8_t off, uint8_t mask, uint32_t wdata) {
    auto& line = sets[set_idx].ways[way];
    uint32_t old = line.data[off];
    uint32_t merged = old;
    for (int b = 0; b < 4; ++b) {
        if (mask & (1u << b)) {
            uint32_t bm = 0xffu << (8 * b);
            merged = (merged & ~bm) | (wdata & bm);
        }
    }
    line.data[off] = merged;
    line.dirty = true;
}

void SharedCache::tick(uint32_t /*cycle*/,
                       MemorySystem& mem,
                       const DramResp& dram_resp,
                       bool /*port2_refill_accepted*/,
                       std::array<CachePortResp, 2>& out_resps) {
    out_resps[0] = CachePortResp{};
    out_resps[1] = CachePortResp{};

    // 0. Deliver pending refill response from previous cycle's install
    if (refill_resp_pending) {
        out_resps[refill_resp_port] = refill_resp_val;
        ports[refill_resp_port].valid = false;
        ports[refill_resp_port].waiting_miss = false;
        refill_resp_pending = false;
    }

    // 1. Stream one write-back word into Port 2 staging buffer if active
    if (wb_active && wb_cursor < 4) {
        if (mem.push_wb_word(wb_p_base, wb_cursor, wb_data[wb_cursor])) {
            wb_cursor++;
            if (wb_cursor == 4) {
                wb_active = false;
            }
        }
    }

    // 2. Receive refill response from DRAM
    if (refill_active && dram_resp.valid) {
        if (refill_word_pos < 4) {
            refill_buf[refill_word_pos++] = dram_resp.data;
            if (refill_word_pos == 4) {
                refill_all_recvd = true;
                refill_finish_delay = 2;
            }
        }
    }

    // 3. Complete active refill after finish delay (frees refill engine 1 cycle before port resp!)
    if (refill_active && refill_all_recvd) {
        if (refill_finish_delay > 0) {
            refill_finish_delay--;
        }
        if (refill_finish_delay == 0) {
            auto& way = sets[refill_set].ways[refill_way];
            way.valid = true;
            way.dirty = false;
            way.tag = refill_tag;
            way.data = refill_buf;

            auto& p = ports[refill_port];
            uint8_t off = p.req.p_addr & 3u;
            if (p.req.is_write) {
                apply_store(refill_set, refill_way, off, p.req.mask, p.req.wdata);
                refill_resp_val = {true, true, 0};
            } else {
                refill_resp_val = {true, false, way.data[off]};
            }
            update_plru(refill_set, refill_way);
            refill_resp_pending = true;
            refill_resp_port = refill_port;
            refill_active = false;
        }
    }

    // 4. Process port hits (or identify misses)
    bool miss_req[2] = {false, false};
    for (int i = 0; i < 2; ++i) {
        auto& ps = ports[i];
        if (!ps.valid) continue;
        // Skip the port currently being refilled or pending completion response
        if (refill_active && refill_port == i) continue;
        if (refill_resp_pending && refill_resp_port == i) continue;

        uint32_t p_line = ps.req.p_addr & ~3u;
        // Track conflict with buffered WB line (or active refill line!)
        if (wb_active && wb_p_base == p_line) {
            continue;
        }
        if (refill_active && ((static_cast<uint32_t>(refill_tag) << 5) | (static_cast<uint32_t>(refill_set) << 2)) == p_line) {
            continue;
        }

        uint8_t off = ps.req.p_addr & 3u;
        uint8_t set_idx = (ps.req.p_addr >> 2) & 7u;
        uint16_t tag = (ps.req.p_addr >> 5) & 0x7ffu;

        int way = find_way(set_idx, tag);
        if (way >= 0) {
            // Cache hit!
            if (ps.req.is_write) {
                apply_store(set_idx, static_cast<uint8_t>(way), off, ps.req.mask, ps.req.wdata);
                out_resps[i] = {true, true, 0};
            } else {
                out_resps[i] = {true, false, sets[set_idx].ways[way].data[off]};
            }
            update_plru(set_idx, static_cast<uint8_t>(way));
            ps.valid = false;
            ps.waiting_miss = false;
        } else {
            ps.waiting_miss = true;
            miss_req[i] = true;
        }
    }

    // 5. Weighted miss arbiter -> launch refill if refill engine & WB buffer & port2 refill are free
    if (!refill_active && !wb_active && !mem.port2_refill_req.valid) {
        int chosen = -1;
        if (miss_req[0] && miss_req[1]) {
            chosen = arb_turn;
            arb_run++;
            uint8_t limit = 2;
            if (arb_run >= limit) {
                arb_turn ^= 1;
                arb_run = 0;
            }
        } else if (miss_req[0]) {
            chosen = 0;
        } else if (miss_req[1]) {
            chosen = 1;
        }

        if (chosen >= 0) {
            const auto& req = ports[chosen].req;
            uint8_t set_idx = (req.p_addr >> 2) & 7u;
            uint16_t tag = (req.p_addr >> 5) & 0x7ffu;
            uint8_t vic = choose_victim(set_idx);
            auto& victim_way = sets[set_idx].ways[vic];

            if (victim_way.valid && victim_way.dirty) {
                wb_active = true;
                wb_p_base = (static_cast<uint32_t>(victim_way.tag) << 5) |
                            (static_cast<uint32_t>(set_idx) << 2);
                wb_data = victim_way.data;
                wb_cursor = 0;
            }
            // Invalidate victim while refilling
            victim_way.valid = false;
            victim_way.dirty = false;

            refill_active = true;
            refill_port = chosen;
            refill_set = set_idx;
            refill_way = vic;
            refill_tag = tag;
            refill_word_pos = 0;
            refill_buf.fill(0);
            refill_all_recvd = false;
            refill_finish_delay = 0;

            mem.port2_refill_req.valid = true;
            mem.port2_refill_req.source = 2;
            mem.port2_refill_req.p_base = req.p_addr & ~3u;
            mem.port2_refill_req.is_write = false;
            mem.port2_refill_req.is_burst = true;
        }
    }
}

} // namespace vp
