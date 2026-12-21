#pragma once
#include "sim_types.h"
#include <array>

namespace vp {

struct DataCache {
    static constexpr int NUM_SETS = 8;
    static constexpr int NUM_WAYS = 4;

    struct Line {
        bool valid = false;
        bool dirty = false;
        uint32_t tag = 0; // p[15:5] (11 bits)
        std::array<uint32_t, 4> words{};
    };

    struct Set {
        std::array<Line, NUM_WAYS> ways{};
        uint8_t plru = 0; // bit 0: root, bit 1: left, bit 2: right
    };

    std::array<Set, NUM_SETS> sets{};

    // Two ports, each with a single pending request slot
    struct PortSlot {
        bool valid = false;
        bool is_write = false;
        uint32_t phys_word = 0;
        uint8_t byte_mask = 0;
        uint32_t wdata = 0;
    };
    std::array<PortSlot, 2> ports{};

    // Weighted miss arbiter: 2:1 favoring Core 0 on contests
    uint8_t arb_turn = 0; // 0 or 1
    uint8_t arb_run = 0;  // 0 or 1

    // One refill engine
    struct Refill {
        bool active = false;
        bool req_sent = false;
        bool ready_to_install = false;
        uint8_t owner_port = 0;
        uint8_t set_idx = 0;
        uint8_t way_idx = 0;
        uint32_t tag = 0;
        uint32_t line_phys = 0;
        uint8_t word_pos = 0;
        std::array<uint32_t, 4> buf{};
    } refill{};

    // One-line write-back buffer (WBB)
    struct Wbb {
        bool active = false;
        uint32_t line_phys = 0;
        uint8_t cursor = 0; // 0..3
        std::array<uint32_t, 4> words{};
    } wbb{};

    void reset() {
        for (auto& s : sets) {
            for (auto& w : s.ways) {
                w.valid = false;
                w.dirty = false;
                w.tag = 0;
                w.words.fill(0);
            }
            s.plru = 0;
        }
        ports[0] = PortSlot{};
        ports[1] = PortSlot{};
        arb_turn = 0;
        arb_run = 0;
        refill = Refill{};
        wbb = Wbb{};
    }

    bool is_idle() const {
        return !ports[0].valid && !ports[1].valid && !refill.active && !wbb.active;
    }

    int find_hit(uint32_t set_idx, uint32_t tag) const {
        const auto& s = sets[set_idx];
        for (int w = 0; w < NUM_WAYS; ++w) {
            if (s.ways[w].valid && s.ways[w].tag == tag) return w;
        }
        return -1;
    }

    int select_victim(uint32_t set_idx) const {
        const auto& s = sets[set_idx];
        for (int w = 0; w < NUM_WAYS; ++w) {
            if (!s.ways[w].valid) return w;
        }
        uint8_t b0 = (s.plru >> 0) & 1u;
        uint8_t b1 = (s.plru >> 1) & 1u;
        uint8_t b2 = (s.plru >> 2) & 1u;
        if (b0 == 0) return (b1 == 0) ? 0 : 1;
        return (b2 == 0) ? 2 : 3;
    }

    void update_plru(uint32_t set_idx, int way) {
        uint8_t p = sets[set_idx].plru;
        if (way == 0) {
            p = (p & ~0x3u) | 0x3u; // b0=1, b1=1
        } else if (way == 1) {
            p = (p & ~0x3u) | 0x1u; // b0=1, b1=0
        } else if (way == 2) {
            p = (p & ~0x5u) | 0x4u; // b0=0, b2=1
        } else {
            p = (p & ~0x5u) | 0x0u; // b0=0, b2=0
        }
        sets[set_idx].plru = p;
    }

    static uint32_t merge_word(uint32_t old_w, uint32_t wdata, uint8_t mask) {
        uint32_t res = old_w;
        for (int i = 0; i < 4; ++i) {
            if (mask & (1u << i)) {
                res = (res & ~(0xffu << (8 * i))) | (wdata & (0xffu << (8 * i)));
            }
        }
        return res;
    }

    void prepare_dram_offers(CacheRefillReq& out_refill, CacheWbBeat& out_wb) const {
        out_refill = CacheRefillReq{};
        out_wb = CacheWbBeat{};
        if (refill.active && !refill.req_sent) {
            out_refill.valid = true;
            out_refill.line_phys = refill.line_phys;
        }
        if (wbb.active) {
            out_wb.valid = true;
            out_wb.line_phys = wbb.line_phys;
            out_wb.word_idx = wbb.cursor;
            out_wb.data = wbb.words[wbb.cursor];
        }
    }

    void step(const std::array<PortReq, 2>& core_offers,
              std::array<bool, 2>& core_accepted,
              std::array<PortResp, 2>& core_resps,
              bool refill_req_accepted,
              bool wb_beat_accepted,
              const CacheRefillBeat& refill_beat) {
        core_accepted = {false, false};
        core_resps = {PortResp{}, PortResp{}};

        // 1. Service cache HITS on existing pending port slots (both ports can hit simultaneously!)
        for (int c = 0; c < 2; ++c) {
            if (!ports[c].valid) continue;
            uint32_t p = ports[c].phys_word;
            uint32_t woff = p & 3u;
            uint32_t set_idx = (p >> 2) & 7u;
            uint32_t tag = (p >> 5) & 0x7ffu;
            int way = find_hit(set_idx, tag);
            if (way >= 0) {
                auto& line = sets[set_idx].ways[way];
                if (ports[c].is_write) {
                    line.words[woff] = merge_word(line.words[woff], ports[c].wdata, ports[c].byte_mask);
                    line.dirty = true;
                    core_resps[c] = PortResp{true, true, 0};
                } else {
                    core_resps[c] = PortResp{true, false, line.words[woff]};
                }
                update_plru(set_idx, way);
                ports[c] = PortSlot{};
            }
        }

        // 2. Advance WBB streaming (if Port 2 staging buffer accepted current beat)
        if (wbb.active && wb_beat_accepted) {
            if (wbb.cursor == 3) {
                wbb.active = false;
                wbb.cursor = 0;
            } else {
                wbb.cursor += 1;
            }
        }

        // 3. Advance Refill Engine
        if (refill.active && refill.ready_to_install) {
            auto& line = sets[refill.set_idx].ways[refill.way_idx];
            line.valid = true;
            line.dirty = false;
            line.tag = refill.tag;
            line.words = refill.buf;
            update_plru(refill.set_idx, refill.way_idx);
            refill = Refill{};
        }
        if (refill.active) {
            if (!refill.req_sent && refill_req_accepted) {
                refill.req_sent = true;
            }
            if (refill_beat.valid) {
                refill.buf[refill_beat.word_idx] = refill_beat.data;
                refill.word_pos = refill_beat.word_idx + 1;
                if (refill_beat.word_idx == 3) {
                    refill.ready_to_install = true;
                }
            }
        }

        // 4. If Refill Engine is now idle, arbitrate among ports that STILL miss (after step 3 install!)
        if (!refill.active) {
            std::array<bool, 2> miss_elig = {false, false};
            for (int c = 0; c < 2; ++c) {
                if (!ports[c].valid) continue;
                uint32_t p = ports[c].phys_word;
                uint32_t set_idx = (p >> 2) & 7u;
                uint32_t tag = (p >> 5) & 0x7ffu;
                // Exclude lines that just became hits via step 3 install!
                if (find_hit(set_idx, tag) >= 0) continue;
                uint32_t line_phys = p & ~3u;
                // Check WBB conflict: cannot refill a line currently in WBB!
                if (wbb.active && wbb.line_phys == line_phys) continue;
                // Check if victim is dirty and WBB is already busy!
                int victim = select_victim(set_idx);
                if (sets[set_idx].ways[victim].valid && sets[set_idx].ways[victim].dirty && wbb.active) {
                    continue;
                }
                miss_elig[c] = true;
            }

            int winner = -1;
            if (miss_elig[0] && miss_elig[1]) {
                // Contest! Use 2:1 weighted arbiter favoring Core 0!
                winner = arb_turn;
                if (arb_turn == 0) {
                    if (arb_run == 0) {
                        arb_run = 1;
                    } else {
                        arb_turn = 1;
                        arb_run = 0;
                    }
                } else {
                    arb_turn = 0;
                    arb_run = 0;
                }
            } else if (miss_elig[0]) {
                winner = 0;
            } else if (miss_elig[1]) {
                winner = 1;
            }

            if (winner >= 0) {
                uint32_t p = ports[winner].phys_word;
                uint32_t set_idx = (p >> 2) & 7u;
                uint32_t tag = (p >> 5) & 0x7ffu;
                uint32_t line_phys = p & ~3u;
                int victim = select_victim(set_idx);
                auto& vline = sets[set_idx].ways[victim];
                if (vline.valid && vline.dirty) {
                    wbb.active = true;
                    wbb.line_phys = (vline.tag << 5) | (set_idx << 2);
                    wbb.cursor = 0;
                    wbb.words = vline.words;
                }
                vline.valid = false;
                vline.dirty = false;

                refill.active = true;
                refill.req_sent = false;
                refill.ready_to_install = false;
                refill.owner_port = static_cast<uint8_t>(winner);
                refill.set_idx = static_cast<uint8_t>(set_idx);
                refill.way_idx = static_cast<uint8_t>(victim);
                refill.tag = tag;
                refill.line_phys = line_phys;
                refill.word_pos = 0;
                refill.buf.fill(0);
            }
        }

        // 5. Accept new core offers into free ports!
        for (int c = 0; c < 2; ++c) {
            if (!ports[c].valid && core_offers[c].valid && core_offers[c].path == MemPath::CACHED) {
                core_accepted[c] = true;
                ports[c].valid = true;
                ports[c].is_write = core_offers[c].is_write;
                ports[c].phys_word = core_offers[c].phys_word;
                ports[c].byte_mask = core_offers[c].byte_mask;
                ports[c].wdata = core_offers[c].wdata;
            }
        }
    }
};

} // namespace vp
