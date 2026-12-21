#include "sim_core.h"
#include <algorithm>
#include <cstring>
#include <deque>
#include <limits>

namespace devsim {

namespace {

inline DecodedInst decode_word(u32 w) {
    DecodedInst d{};
    d.raw = w;
    d.op = static_cast<u8>((w >> 26) & 0x3Fu);
    if (d.op <= OP_REMU) {
        d.rd = static_cast<u8>((w >> 22) & 0xFu);
        d.ra = static_cast<u8>((w >> 18) & 0xFu);
        d.rb = static_cast<u8>((w >> 14) & 0xFu);
    } else if (d.op <= OP_LRW) { // ADDI, LDW, LDH, LRW
        d.rd = static_cast<u8>((w >> 22) & 0xFu);
        d.ra = static_cast<u8>((w >> 18) & 0xFu);
        u32 uimm = w & 0xFFFu;
        d.imm = (uimm & 0x800u) ? static_cast<i32>(uimm | 0xFFFFF000u) : static_cast<i32>(uimm);
    } else if (d.op == OP_LUI) {
        d.rd = static_cast<u8>((w >> 22) & 0xFu);
        d.imm = static_cast<i32>(w & 0xFFFFu);
    } else if (d.op == OP_STW || d.op == OP_STH) {
        d.rb = static_cast<u8>((w >> 22) & 0xFu);
        d.ra = static_cast<u8>((w >> 18) & 0xFu);
        u32 uimm = w & 0xFFFu;
        d.imm = (uimm & 0x800u) ? static_cast<i32>(uimm | 0xFFFFF000u) : static_cast<i32>(uimm);
    } else if (d.op == OP_FENCE) {
        // no operands
    } else if (d.op == OP_SCW) {
        d.rd = static_cast<u8>((w >> 22) & 0xFu);
        d.ra = static_cast<u8>((w >> 18) & 0xFu);
        d.rb = static_cast<u8>((w >> 14) & 0xFu);
        u32 uimm = w & 0xFFFu;
        d.imm = (uimm & 0x800u) ? static_cast<i32>(uimm | 0xFFFFF000u) : static_cast<i32>(uimm);
    } else if (d.op <= OP_BLTU) { // BEQ, BNE, BLTU
        d.ra = static_cast<u8>((w >> 22) & 0xFu);
        d.rb = static_cast<u8>((w >> 18) & 0xFu);
        d.target = static_cast<u16>(w & 0x3FFu);
    } else if (d.op == OP_JMP || d.op == OP_CALL) {
        d.target = static_cast<u16>(w & 0x3FFu);
        if (d.op == OP_CALL) d.rd = 14;
    } else if (d.op == OP_RET) {
        d.ra = 14;
    }
    return d;
}

inline bool is_complex(u8 op) {
    return op == OP_SHADD || op == OP_ROTXOR || op == OP_MUL16 || op == OP_SRLV;
}
inline bool is_div(u8 op) {
    return op == OP_DIVU || op == OP_REMU;
}
inline bool is_mem(u8 op) {
    return op == OP_LDW || op == OP_LDH || op == OP_LRW ||
           op == OP_STW || op == OP_STH || op == OP_FENCE || op == OP_SCW;
}
inline bool is_load_like(u8 op) {
    return op == OP_LDW || op == OP_LDH || op == OP_LRW || op == OP_SCW;
}
inline bool is_cond_br(u8 op) {
    return op == OP_BEQ || op == OP_BNE || op == OP_BLTU;
}
inline bool is_ctrl(u8 op) {
    return op >= OP_BEQ && op <= OP_RET;
}

inline u8 dest_reg(const DecodedInst& d) {
    u8 r = 0;
    if (d.op <= OP_LUI || d.op == OP_SCW || d.op == OP_CALL) {
        r = d.rd;
    }
    return (r == 0 || r == 15) ? 0 : r;
}

inline void src_regs(const DecodedInst& d, u8& r1, u8& r2) {
    r1 = 0; r2 = 0;
    if (d.op <= OP_REMU) {
        r1 = d.ra; r2 = d.rb;
    } else if (d.op <= OP_LRW) { // ADDI, LDW, LDH, LRW
        r1 = d.ra;
    } else if (d.op == OP_STW || d.op == OP_STH || d.op == OP_SCW) {
        r1 = d.ra; r2 = d.rb;
    } else if (d.op >= OP_BEQ && d.op <= OP_BLTU) {
        r1 = d.ra; r2 = d.rb;
    } else if (d.op == OP_RET) {
        r1 = 14;
    }
}

inline u32 bit_length32(u32 v) {
    if (v == 0) return 0;
    return 32u - static_cast<u32>(__builtin_clz(v));
}

inline u32 div_countdown(u32 x, u32 y) {
    if (y == 0 || x < y) return 2; // iters = 0 -> countdown = 2 -> total busy = 3
    u32 diff = bit_length32(x) - bit_length32(y);
    u32 iters = (diff >> 1) + 1;
    return iters + 2; // 3..18 -> total busy = 4..19
}

inline u32 read_word_from_line(const LineData& line, u32 byte_off) {
    u32 off = byte_off & 0xCu;
    return static_cast<u32>(line[off]) |
           (static_cast<u32>(line[off + 1]) << 8) |
           (static_cast<u32>(line[off + 2]) << 16) |
           (static_cast<u32>(line[off + 3]) << 24);
}

inline u32 read_half_from_line(const LineData& line, u32 byte_off) {
    u32 off = byte_off & 0xEu;
    return static_cast<u32>(line[off]) | (static_cast<u32>(line[off + 1]) << 8);
}

inline void write_bytes_to_line(LineData& line, u32 byte_off, u32 data, u8 mask) {
    u32 base = byte_off & 0xCu;
    for (u32 j = 0; j < 4; ++j) {
        if (mask & (1u << j)) {
            line[base + j] = static_cast<u8>((data >> (8u * j)) & 0xFFu);
        }
    }
}

// ============================================================================
// Shared Divider (verified 42/42 exact!)
// ============================================================================
struct SharedDivider {
    struct Req {
        bool valid = false;
        u32 x = 0;
        u32 y = 0;
        u8 op = 0;
    };
    std::array<Req, NUM_CORES> req{};
    std::array<bool, NUM_CORES> resp_valid{};
    std::array<u32, NUM_CORES> resp_val{};
    std::array<u32, NUM_CORES> deficit{};
    bool busy = false;
    u32 owner = 0;
    u32 countdown = 0;
    u32 cursor = 0;
    u32 result = 0;

    void step() {
        if (busy) {
            countdown -= 1;
            if (deficit[owner] > 0) deficit[owner] -= 1;
            for (u32 c = 0; c < NUM_CORES; ++c) {
                if (c != owner && req[c].valid) {
                    if (deficit[c] < 63) deficit[c] += 1;
                }
            }
            if (countdown == 0) {
                resp_valid[owner] = true;
                resp_val[owner] = result;
                req[owner].valid = false;
                busy = false;
            }
        } else {
            int best = -1;
            u32 best_def = 0;
            for (u32 i = 0; i < NUM_CORES; ++i) {
                u32 c = (cursor + 1 + i) % NUM_CORES;
                if (req[c].valid) {
                    if (best < 0 || deficit[c] > best_def) {
                        best = static_cast<int>(c);
                        best_def = deficit[c];
                    }
                }
            }
            if (best >= 0) {
                u32 w = static_cast<u32>(best);
                cursor = w;
                owner = w;
                busy = true;
                u32 x = req[w].x;
                u32 y = req[w].y;
                countdown = div_countdown(x, y);
                if (req[w].op == OP_DIVU) {
                    result = (y == 0) ? 0xFFFFFFFFu : (x / y);
                } else {
                    result = (y == 0) ? x : (x % y);
                }
            }
        }
    }
};

// ============================================================================
// 4-Port 3-VC Credit-Based Interconnect
// ============================================================================
struct Interconnect {
    static constexpr u32 PORTS = 4; // 0,1,2 = cores, 3 = dir
    static constexpr u32 VCS = 3;
    static constexpr size_t Q_DEPTH = 2;
    static constexpr size_t RX_DEPTH = 2;

    struct QueuedMsg {
        NocMsg msg;
        u32 ready_tick = 0;
    };

    // Depth-2 queue per (src, dst, vc)
    std::array<std::array<std::array<std::deque<QueuedMsg>, VCS>, PORTS>, PORTS> outq{};
    // 12 receive FIFOs: (dst, vc), depth 2, 2 credits each
    std::array<std::array<std::deque<NocMsg>, VCS>, PORTS> rxfifo{};
    std::array<std::array<u32, VCS>, PORTS> credits{};
    std::array<u32, PORTS> dst_cursor{};
    std::array<bool, PORTS> src_offered_this_tick{};

    Interconnect() {
        for (u32 d = 0; d < PORTS; ++d) {
            dst_cursor[d] = 0;
            for (u32 v = 0; v < VCS; ++v) credits[d][v] = RX_DEPTH;
        }
    }

    void begin_tick() {
        src_offered_this_tick.fill(false);
    }

    bool can_offer(u32 src, u32 dst, u32 vc) const {
        if (src_offered_this_tick[src]) return false;
        return outq[src][dst][vc].size() < Q_DEPTH;
    }

    bool offer(const NocMsg& m, u32 cur_tick, u32 hop_lat) {
        if (!can_offer(m.src, m.dst, m.vc)) return false;
        src_offered_this_tick[m.src] = true;
        outq[m.src][m.dst][m.vc].push_back({m, cur_tick + hop_lat});
        return true;
    }

    bool rx_empty(u32 dst, u32 vc) const {
        return rxfifo[dst][vc].empty();
    }

    const NocMsg& rx_front(u32 dst, u32 vc) const {
        return rxfifo[dst][vc].front();
    }

    NocMsg rx_pop(u32 dst, u32 vc) {
        NocMsg m = rxfifo[dst][vc].front();
        rxfifo[dst][vc].pop_front();
        credits[dst][vc] += 1;
        return m;
    }

    // Deliver at most 1 message per destination per tick
    void step(u32 cur_tick) {
        for (u32 dst = 0; dst < PORTS; ++dst) {
            bool delivered = false;
            // Priority: VC_RESP (2) > VC_FWD (1) > VC_REQ (0)
            for (int v = 2; v >= 0 && !delivered; --v) {
                u32 vc = static_cast<u32>(v);
                if (credits[dst][vc] == 0) continue;
                for (u32 i = 0; i < PORTS; ++i) {
                    u32 src = (dst_cursor[dst] + i) % PORTS;
                    auto& q = outq[src][dst][vc];
                    if (!q.empty() && q.front().ready_tick <= cur_tick) {
                        NocMsg m = q.front().msg;
                        q.pop_front();
                        rxfifo[dst][vc].push_back(m);
                        credits[dst][vc] -= 1;
                        dst_cursor[dst] = (src + 1) % PORTS;
                        delivered = true;
                        break;
                    }
                }
            }
        }
    }
};

// ============================================================================
// Memory Controller (PAR-BS + tFAW + Bus Turnaround) + 4-Bank Open-Row DRAM
// ============================================================================
struct McReq {
    bool is_write = false;
    u16 line = 0;
    u8 src_core = 0;     // 0..2, or 3 for scrub/wbb
    u8 dir_mshr = 0;     // for reads: dir MSHR idx; for writes: wbb slot idx
    LineData data{};
    u32 ready_tick = 0;
};

struct McResp {
    bool is_write_ack = false;
    u16 line = 0;
    u8 dir_mshr = 0;
    LineData data{};
    u32 ready_tick = 0;
};

struct MemoryController {
    const SimConfig& cfg;
    std::array<u8, MEM_BYTES> dram{};

    // 2-entry req skid -> 6-entry marked batching queue
    std::deque<McReq> req_skid;
    struct QueueEntry {
        McReq req;
        bool marked = false;
        u32 arrive_tick = 0;
    };
    std::vector<QueueEntry> queue; // max 6

    // 8-entry response FIFO -> 2-entry resp skid
    std::deque<McResp> resp_fifo;
    std::deque<McResp> resp_skid;

    // 4 banks
    struct Bank {
        bool row_open = false;
        u8 open_row = 0;
        u32 busy_until = 0;
        u32 last_act = 0;
        bool ref_precharged = false; // committed to REF after PRE
    };
    std::array<Bank, 4> banks{};

    // Bus & timing
    int bus_dir = 0; // 0=none, 1=read, 2=write
    u32 bus_busy_until = 0;
    u32 turnaround_until = 0;
    std::array<u32, 4> act_hist{}; // 4 timestamps for tFAW
    u32 act_hist_cnt = 0;
    u32 bank_cursor = 0;

    // PAR-BS batching
    std::array<u32, 4> batch_load{};
    bool write_drain_mode = false;

    // Staggered refresh
    u32 ref_timer = 0;
    u32 ref_bank_ptr = 0;
    std::array<u32, 4> ref_debt{};

    // Pending data completions (from DRAM RD/WR command to resp_fifo)
    struct InflightDram {
        McResp resp;
        u32 complete_tick = 0;
    };
    std::deque<InflightDram> inflight;

    explicit MemoryController(const SimConfig& c, const std::array<u8, MEM_BYTES>& init)
        : cfg(c), dram(init) {}

    bool can_accept_req() const { return req_skid.size() < 2; }

    void push_req(McReq r, u32 cur_tick, u32 extra_delay = 0) {
        r.ready_tick = cur_tick + 1 + extra_delay;
        req_skid.push_back(r);
    }

    bool has_resp(u32 cur_tick) const {
        return !resp_skid.empty() && resp_skid.front().ready_tick <= cur_tick;
    }

    McResp pop_resp() {
        McResp r = resp_skid.front();
        resp_skid.pop_front();
        return r;
    }

    bool any_marked() const {
        for (const auto& e : queue) if (e.marked) return true;
        return false;
    }

    void form_batch() {
        batch_load.fill(0);
        for (auto& e : queue) {
            if (!e.req.is_write) {
                e.marked = true;
                if (e.req.src_core < 4) batch_load[e.req.src_core]++;
            }
        }
    }

    bool faw_ok(u32 cur_tick) const {
        if (act_hist_cnt < 4) return true;
        u32 oldest = act_hist[act_hist_cnt % 4];
        return cur_tick >= oldest + cfg.t_faw;
    }

    void record_act(u32 cur_tick) {
        act_hist[act_hist_cnt % 4] = cur_tick;
        act_hist_cnt++;
    }

    void step(u32 cur_tick) {
        // 1. Complete inflight DRAM ops -> resp_fifo (max 8)
        while (!inflight.empty() && inflight.front().complete_tick <= cur_tick && resp_fifo.size() < 8) {
            McResp r = inflight.front().resp;
            inflight.pop_front();
            r.ready_tick = cur_tick + 1;
            resp_fifo.push_back(r);
        }

        // 2. Move resp_fifo -> resp_skid (max 2; ready for L2 fill on cur_tick = MC RD + 6!)
        if (!resp_fifo.empty() && resp_fifo.front().ready_tick <= cur_tick && resp_skid.size() < 2) {
            McResp r = resp_fifo.front();
            resp_fifo.pop_front();
            r.ready_tick = cur_tick;
            resp_skid.push_back(r);
        }

        // 3. Move req_skid -> 6-entry queue (ready for scheduling next tick!)
        if (!req_skid.empty() && req_skid.front().ready_tick <= cur_tick && queue.size() < 6) {
            McReq r = req_skid.front();
            req_skid.pop_front();
            queue.push_back({r, false, cur_tick + 1});
        }

        // 4. Staggered refresh 8-bit timer
        ref_timer++;
        if (ref_timer >= cfg.refresh_period) {
            ref_timer = 0;
            if (ref_debt[ref_bank_ptr] < 7) ref_debt[ref_bank_ptr]++;
            ref_bank_ptr = (ref_bank_ptr + 1) & 3u;
        }

        // 5. Write drain hysteresis in MC queue
        u32 w_cnt = 0, r_cnt = 0;
        for (const auto& e : queue) {
            if (e.req.is_write) w_cnt++; else r_cnt++;
        }
        if (w_cnt >= 4 || (w_cnt > 0 && r_cnt == 0)) write_drain_mode = true;
        else if (w_cnt == 0) write_drain_mode = false;

        // Ensure batch exists if reads are present
        if (r_cnt > 0 && !any_marked()) form_batch();

        // 6. Single command port arbitration!
        // Priority:
        //   (a) Urgent refresh (debt >= refresh_urgent_debt)
        //   (b) Normal reads / writes (depending on write_drain_mode)
        //   (c) Opportunistic refresh (debt > 0 on an idle bank when no ready request targets that bank — or beats closed/conflict!)
        bool cmd_issued = false;

        auto try_refresh = [&](bool urgent_only) -> bool {
            for (u32 i = 0; i < 4; ++i) {
                u32 b = (bank_cursor + i) & 3u;
                if (ref_debt[b] == 0) continue;
                bool must_finish_ref = banks[b].ref_precharged;
                if (urgent_only && !must_finish_ref && ref_debt[b] < cfg.refresh_urgent_debt) continue;
                if (cur_tick < banks[b].busy_until) continue;
                if (!urgent_only && !must_finish_ref) {
                    // Opportunistic: only yield if a READY queued request is an open-row hit on bank b right now
                    bool has_hit = false;
                    for (const auto& e : queue) {
                        if (e.arrive_tick > cur_tick) continue;
                        u32 eb = e.req.line & 3u;
                        u8 er = static_cast<u8>((e.req.line >> 6) & 0x3Fu);
                        if (eb == b && banks[b].row_open && banks[b].open_row == er) {
                            has_hit = true;
                            break;
                        }
                    }
                    if (has_hit) continue;
                }
                if (banks[b].row_open) {
                    // Close row first (PRE), commit to REF right after tRP!
                    banks[b].row_open = false;
                    banks[b].ref_precharged = true;
                    banks[b].busy_until = cur_tick + cfg.t_rp;
                } else {
                    // Issue REF
                    banks[b].ref_precharged = false;
                    banks[b].busy_until = cur_tick + cfg.t_rfc;
                    ref_debt[b]--;
                }
                bank_cursor = (b + 1) & 3u;
                return true;
            }
            return false;
        };

        cmd_issued = try_refresh(true);

        if (!cmd_issued && !queue.empty()) {
            // Check bus availability for a given direction (1=read, 2=write)
            auto bus_ready_for = [&](int dir) -> bool {
                if (cur_tick < bus_busy_until) return false;
                if (bus_dir != 0 && bus_dir != dir && cur_tick < turnaround_until) return false;
                return true;
            };

            // Choose best ready command across queue entries:
            // Order:
            //   1. Row-hit CAS (RD or WR matching preferred direction)
            //   2. ACT for closed bank (respecting tFAW)
            //   3. PRE for row conflict
            // Within same class: PAR-BS marked > smaller batch_load > older arrive_tick > bank_cursor
            int best_idx = -1;
            int best_cmd = 0; // 3=CAS, 2=ACT, 1=PRE
            auto is_better = [&](int idx, int cmd) -> bool {
                if (best_idx < 0) return true;
                const auto& a = queue[idx];
                const auto& b = queue[best_idx];
                // Direction preference: in write_drain_mode prefer writes; else prefer reads
                bool a_pref = (write_drain_mode ? a.req.is_write : !a.req.is_write);
                bool b_pref = (write_drain_mode ? b.req.is_write : !b.req.is_write);
                if (a_pref != b_pref) return a_pref;
                // PAR-BS marked priority for reads before CAS/ACT/PRE
                if (a.marked != b.marked) return a.marked;
                // Row-hit CAS beats ACT/PRE within same marked class
                if (cmd != best_cmd) return cmd > best_cmd;
                if (a.marked && b.marked) {
                    u32 la = (a.req.src_core < 4) ? batch_load[a.req.src_core] : 99u;
                    u32 lb = (b.req.src_core < 4) ? batch_load[b.req.src_core] : 99u;
                    if (la != lb) return la < lb;
                }
                if (a.arrive_tick != b.arrive_tick) return a.arrive_tick < b.arrive_tick;
                u32 ba = (a.req.line & 3u);
                u32 bb = (b.req.line & 3u);
                u32 da = (ba + 4 - bank_cursor) & 3u;
                u32 db = (bb + 4 - bank_cursor) & 3u;
                return da < db;
            };

            for (int i = 0; i < static_cast<int>(queue.size()); ++i) {
                const auto& e = queue[i];
                if (e.arrive_tick > cur_tick) continue;
                u32 b = e.req.line & 3u;
                u8 r = static_cast<u8>((e.req.line >> 6) & 0x3Fu);
                if (cur_tick < banks[b].busy_until) continue;
                int dir = e.req.is_write ? 2 : 1;
                int cmd = 0;
                if (banks[b].row_open && banks[b].open_row == r) {
                    if (!bus_ready_for(dir)) continue;
                    cmd = 3; // CAS (RD/WR)
                } else if (!banks[b].row_open) {
                    if (!faw_ok(cur_tick)) continue;
                    cmd = 2; // ACT
                } else {
                    // Row conflict: do not preempt if another ready entry hits this bank's open row
                    bool other_hit = false;
                    for (int j = 0; j < static_cast<int>(queue.size()); ++j) {
                        if (j == i || queue[j].arrive_tick > cur_tick) continue;
                        u32 jb = queue[j].req.line & 3u;
                        u8 jr = static_cast<u8>((queue[j].req.line >> 6) & 0x3Fu);
                        if (jb == b && banks[b].open_row == jr) {
                            other_hit = true;
                            break;
                        }
                    }
                    if (other_hit) continue;
                    cmd = 1; // PRE
                }
                if (is_better(i, cmd)) {
                    best_idx = i;
                    best_cmd = cmd;
                }
            }

            if (best_idx >= 0) {
                auto e = queue[best_idx];
                u32 b = e.req.line & 3u;
                u8 r = static_cast<u8>((e.req.line >> 6) & 0x3Fu);
                if (best_cmd == 3) {
                    // Issue RD or WR
                    queue.erase(queue.begin() + best_idx);
                    if (e.marked && e.req.src_core < 4 && batch_load[e.req.src_core] > 0) {
                        batch_load[e.req.src_core]--;
                    }
                    u32 addr = static_cast<u32>(e.req.line) * LINE_BYTES;
                    if (!e.req.is_write) {
                        McResp resp{};
                        resp.is_write_ack = false;
                        resp.line = e.req.line;
                        resp.dir_mshr = e.req.dir_mshr;
                        std::memcpy(resp.data.data(), dram.data() + addr, LINE_BYTES);
                        inflight.push_back({resp, cur_tick + cfg.t_cl});
                        banks[b].busy_until = cur_tick + cfg.t_rtp;
                        bus_dir = 1;
                        bus_busy_until = cur_tick + cfg.t_ccd;
                        turnaround_until = cur_tick + cfg.t_ccd + cfg.t_rtw;
                    } else {
                        std::memcpy(dram.data() + addr, e.req.data.data(), LINE_BYTES);
                        McResp resp{};
                        resp.is_write_ack = true;
                        resp.line = e.req.line;
                        resp.dir_mshr = e.req.dir_mshr;
                        inflight.push_back({resp, cur_tick + cfg.t_wr});
                        banks[b].busy_until = cur_tick + cfg.t_wr_pre;
                        bus_dir = 2;
                        bus_busy_until = cur_tick + cfg.t_ccd;
                        turnaround_until = cur_tick + cfg.t_ccd + cfg.t_wtr;
                        if (w_cnt - 1 <= 1 && r_cnt > 0) write_drain_mode = false;
                    }
                    bank_cursor = (b + 1) & 3u;
                    cmd_issued = true;
                } else if (best_cmd == 2) {
                    banks[b].row_open = true;
                    banks[b].open_row = r;
                    banks[b].busy_until = cur_tick + cfg.t_rcd;
                    banks[b].last_act = cur_tick;
                    record_act(cur_tick);
                    bank_cursor = (b + 1) & 3u;
                    cmd_issued = true;
                } else if (best_cmd == 1) {
                    banks[b].row_open = false;
                    banks[b].busy_until = cur_tick + cfg.t_rp;
                    bank_cursor = (b + 1) & 3u;
                    cmd_issued = true;
                }
            }
        }

        if (!cmd_issued) {
            try_refresh(false);
        }
    }
};

// ============================================================================
// Inclusive Shared L2 Cache (4 KiB: 64x4x16B), Directory, WBB, ECC Scrub
// ============================================================================
enum DirState : u8 { DIR_I = 0, DIR_S = 1, DIR_E = 2, DIR_M = 3 };

struct SharedL2Dir {
    const SimConfig& cfg;
    Interconnect& noc;
    MemoryController& mc;

    static constexpr u32 SETS = 64;
    static constexpr u32 WAYS = 4;

    struct L2Line {
        bool valid = false;
        bool dirty = false;
        bool ref = false;
        bool pinned = false;
        u8 tag = 0;          // 6-bit [15:10]
        u8 rrpv = 3;         // 2-bit
        DirState dstate = DIR_I;
        u8 sharers = 0;      // 3-bit mask
        u8 owner = 0;        // 2-bit
        LineData data{};
    };
    std::array<std::array<L2Line, WAYS>, SETS> cache{};

    // DRRIP set dueling
    u32 psel = 512;          // 10-bit (0..1023), >=512 => SRRIP, <512 => BRRIP
    u32 bip_ctr = 0;         // 4-bit (% 16 == 0 => RRPV=2, else 3)

    // Directory authoritative reservations (3 cores)
    struct DirRes {
        bool valid = false;
        u16 line = 0;
        u32 starvation = 0;  // 4-bit (0..15)
        u32 lease_timer = 0; // 5-bit (0..31)
    };
    std::array<DirRes, NUM_CORES> res{};

    // 8 pending entries with 5-bit ages
    struct PendingEntry {
        bool valid = false;
        NocMsg msg;
        u32 age = 0; // 5-bit (0..31)
    };
    std::array<PendingEntry, 8> pending{};
    std::array<u32, NUM_CORES> deficit{}; // 6-bit deficit per core
    u32 arb_cursor = 0;

    // 4-entry snoopable WBB
    struct WbbEntry {
        bool valid = false;
        bool ready = false;   // true once dirty data is present
        bool sent_mc = false;
        u16 line = 0;
        u32 ready_tick = 0;
        u32 mc_delay = 0;
        LineData data{};
    };
    std::array<WbbEntry, 4> wbb{};
    bool wbb_urgent = false;

    // 4 active miss records (MSHRs)
    enum MshrPhase : u8 {
        MP_IDLE = 0,
        MP_WAIT_SNOOP,     // waiting for peer inv/fwd acks (hit path)
        MP_WAIT_DRAM,      // waiting for DRAM read (and optional parallel back-inv!)
        MP_WAIT_FILL_PORT, // DRAM or FwdResp/InvAck ready to acquire L2 fill/write port
        MP_FINISH_DELAY,   // waiting to push DIR RESP into 1-tick resp_queue & release MSHR
        MP_DIRTY_WB_HOLD,  // dirty FwdResp L2 writeback holds MSHR 1 extra tick until T_resp
    };
    struct DirMshr {
        bool valid = false;
        MshrPhase phase = MP_IDLE;
        NocMsg req;
        u16 line = 0;
        u32 set = 0;
        u32 way = 0;
        bool has_victim = false;
        u16 vic_line = 0;
        int wbb_slot = -1;
        u8 pending_inv_send = 0; // bitmask of cores still needing Inv/Fwd sent
        u8 pending_acks = 0;     // bitmask of cores we're waiting ack/fwd_resp from
        u32 fwd_send_tick = 0;   // tick when Dir offers Fwd/Inv onto NoC
        bool fwd_is_gets = false;
        bool fwd_is_getx = false;
        bool got_dram = false;
        bool from_wbb = false;
        bool req_dirty = false;
        bool scw_failed = false;
        LineData data{};
        u32 fill_ready_tick = 0;
        u32 ready_tick = 0;
    };
    std::array<DirMshr, 4> mshrs{};

    // Outbound 1-tick response queue (frees MSHR 1 tick before NoC offer!)
    struct QueuedResp {
        NocMsg msg;
        u32 ready_tick = 0;
    };
    std::deque<QueuedResp> resp_queue;

    // Deferred outbound NoC responses (for WB_ACK)
    std::deque<QueuedResp> wb_ack_queue;

    // ECC Scrub patrol & L2 service port busy tracking
    u32 scrub_timer = 0;
    u32 scrub_pending = 0;   // 3-bit (0..7)
    u32 scrub_set = 0;       // 0..63
    u32 scrub_way = 0;       // 0..3
    u32 acc_busy_until = 0;
    u32 fill_busy_until = 0;
    u32 scrub_busy_until = 0;

    SharedL2Dir(const SimConfig& c, Interconnect& n, MemoryController& m)
        : cfg(c), noc(n), mc(m) {}

    static inline u32 line_set(u16 line) { return line & 0x3Fu; }
    static inline u8  line_tag(u16 line) { return static_cast<u8>((line >> 6) & 0x3Fu); }
    static inline bool is_srrip_leader(u32 s) { return s < 32 && (s & 7u) == 0; }
    static inline bool is_brrip_leader(u32 s) { return s < 32 && (s & 7u) == 4; }

    int find_line(u16 line) const {
        u32 s = line_set(line);
        u8 t = line_tag(line);
        for (u32 w = 0; w < WAYS; ++w) {
            if (cache[s][w].valid && cache[s][w].tag == t) return static_cast<int>(w);
        }
        return -1;
    }

    int find_wbb(u16 line) const {
        for (int i = 0; i < 4; ++i) {
            if (wbb[i].valid && wbb[i].line == line) return i;
        }
        return -1;
    }

    int alloc_wbb() {
        for (int i = 0; i < 4; ++i) {
            if (!wbb[i].valid) return i;
        }
        return -1;
    }

    u32 wbb_count() const {
        u32 c = 0;
        for (const auto& e : wbb) if (e.valid) c++;
        return c;
    }

    u32 free_mshr_count() const {
        u32 c = 0;
        for (const auto& m : mshrs) if (!m.valid) c++;
        return c;
    }

    bool line_in_mshr(u16 line) const {
        for (const auto& m : mshrs) {
            if (m.valid && (m.line == line || (m.has_victim && m.vic_line == line))) return true;
        }
        return false;
    }

    // Check if another core holds an active progress lease on `line`
    bool blocked_by_lease(u32 req_core, u16 line) const {
        for (u32 c = 0; c < NUM_CORES; ++c) {
            if (c != req_core && res[c].valid && res[c].line == line && res[c].lease_timer > 0) {
                return true;
            }
        }
        return false;
    }

    void break_reservations(u16 line, int except_core) {
        for (u32 c = 0; c < NUM_CORES; ++c) {
            if (static_cast<int>(c) == except_core) continue;
            if (res[c].valid && res[c].line == line) {
                res[c].valid = false;
                res[c].lease_timer = 0;
                if (res[c].starvation < 15) res[c].starvation++;
            }
        }
    }

    void register_reservation(u32 core, u16 line) {
        res[core].valid = true;
        res[core].line = line;
        if (res[core].starvation >= cfg.dir_starve_thresh) {
            res[core].lease_timer = cfg.dir_lease_ticks;
        } else {
            res[core].lease_timer = 0;
        }
    }

    int select_victim(u32 s) {
        // First invalid unpinned way
        for (u32 w = 0; w < WAYS; ++w) {
            if (!cache[s][w].valid && !cache[s][w].pinned) return static_cast<int>(w);
        }
        // SRRIP scan for unpinned way with RRPV==3
        for (int iter = 0; iter < 4; ++iter) {
            for (u32 w = 0; w < WAYS; ++w) {
                if (!cache[s][w].pinned && cache[s][w].rrpv == 3) return static_cast<int>(w);
            }
            bool any_unpinned = false;
            for (u32 w = 0; w < WAYS; ++w) {
                if (!cache[s][w].pinned) {
                    any_unpinned = true;
                    if (cache[s][w].rrpv < 3) cache[s][w].rrpv++;
                }
            }
            if (!any_unpinned) return -1;
        }
        return -1;
    }

    u8 insertion_rrpv(u32 s) {
        bool use_brrip = false;
        if (is_srrip_leader(s)) {
            if (psel > 0) psel--; // miss on SRRIP leader pushes PSEL toward BRRIP (<512)
            use_brrip = false;
        } else if (is_brrip_leader(s)) {
            if (psel < 1023) psel++; // miss on BRRIP leader pushes PSEL toward SRRIP (>=512)
            use_brrip = true;
        } else {
            use_brrip = (psel < 512);
        }
        if (!use_brrip) return 2;
        u8 r = ((bip_ctr & 15u) == 0) ? 2 : 3;
        bip_ctr = (bip_ctr + 1) & 15u;
        return r;
    }

    void step(u32 cur_tick) {
        // 1. ECC scrub 7-bit timer
        scrub_timer++;
        if (scrub_timer >= cfg.scrub_period) {
            scrub_timer = 0;
            if (scrub_pending < 7) scrub_pending++;
        }

        // 2. Age pending entries
        for (auto& pe : pending) {
            if (pe.valid && pe.age < 31) pe.age++;
        }

        // 3. Process MC responses (DRAM read data & WBB writeback acks)
        if (mc.has_resp(cur_tick)) {
            McResp r = mc.pop_resp();
            if (r.is_write_ack) {
                u8 slot = r.dir_mshr;
                if (slot < 4 && wbb[slot].valid) {
                    wbb[slot].valid = false;
                    wbb[slot].ready = false;
                    wbb[slot].sent_mc = false;
                }
            } else {
                u8 mid = r.dir_mshr;
                if (mid < 4 && mshrs[mid].valid) {
                    auto& m = mshrs[mid];
                    m.data = r.data;
                    m.got_dram = true;
                    if (m.pending_acks == 0 && m.pending_inv_send == 0) {
                        m.phase = MP_WAIT_FILL_PORT;
                        m.fill_ready_tick = cur_tick;
                    }
                }
            }
        }

        // 4. Process incoming NoC VC_RESP (InvAck / FwdResp from cores)
        if (!noc.rx_empty(3, VC_RESP)) {
            NocMsg m = noc.rx_pop(3, VC_RESP);
            if (m.dir_mshr < 4 && mshrs[m.dir_mshr].valid) {
                auto& ms = mshrs[m.dir_mshr];
                ms.pending_acks &= static_cast<u8>(~(1u << m.src));
                if (ms.has_victim && m.line == ms.vic_line) {
                    // Response to inclusive eviction back-invalidation
                    if (m.dirty_data && ms.wbb_slot >= 0) {
                        wbb[ms.wbb_slot].data = m.data;
                        wbb[ms.wbb_slot].ready = true;
                    }
                    if (ms.pending_acks == 0 && ms.pending_inv_send == 0) {
                        // Victim back-invalidation is completely finished -> unlock victim line!
                        ms.has_victim = false;
                        if (ms.got_dram) {
                            ms.phase = MP_WAIT_FILL_PORT;
                            ms.fill_ready_tick = cur_tick + ((ms.from_wbb && ms.wbb_slot >= 0) ? 1u : 0u);
                        }
                    }
                } else {
                    // Response to coherence FwdGetS / FwdGetX / Inv on target line
                    if (m.dirty_data) {
                        ms.data = m.data;
                        ms.req_dirty = true;
                    } else if (m.type == MSG_FWD_RESP) {
                        ms.data = m.data;
                    }
                    if (ms.pending_acks == 0 && ms.pending_inv_send == 0) {
                        ms.phase = MP_WAIT_FILL_PORT;
                        ms.fill_ready_tick = cur_tick;
                    }
                }
            }
        }

        // 5. Dequeue incoming NoC VC_REQ into 8 pending entries (or handle lightweight async msgs)
        if (!noc.rx_empty(3, VC_REQ)) {
            const NocMsg& front = noc.rx_front(3, VC_REQ);
            if (front.type == MSG_REG_RES) {
                NocMsg m = noc.rx_pop(3, VC_REQ);
                register_reservation(m.src, m.line);
            } else if (front.type == MSG_CLEAR_RES) {
                NocMsg m = noc.rx_pop(3, VC_REQ);
                if (res[m.src].valid && res[m.src].line == m.line) {
                    res[m.src].valid = false;
                    res[m.src].lease_timer = 0;
                    res[m.src].starvation = 0;
                }
            } else if (front.type == MSG_PUTCLEAN) {
                NocMsg m = noc.rx_pop(3, VC_REQ);
                int w = find_line(m.line);
                if (w >= 0) {
                    auto& ln = cache[line_set(m.line)][w];
                    ln.sharers &= static_cast<u8>(~(1u << m.src));
                    if (ln.sharers == 0) ln.dstate = DIR_I;
                    else if (ln.dstate == DIR_E && ln.owner == m.src) ln.dstate = DIR_I;
                }
            } else {
                // Find free pending slot
                for (auto& pe : pending) {
                    if (!pe.valid) {
                        pe.msg = noc.rx_pop(3, VC_REQ);
                        pe.valid = true;
                        pe.age = 0;
                        break;
                    }
                }
            }
        }

        // 6. Decrement directory progress lease timers (after MSG_REG_RES, before L2 fill/hit!)
        for (u32 c = 0; c < NUM_CORES; ++c) {
            if (res[c].lease_timer > 0) res[c].lease_timer--;
        }

        // 7. Send outbound NoC messages (at most 1 message per tick offered from Dir [src=3]!)
        bool dir_sent = false;

        // Priority 1: Outbound completed MSHR responses from 1-tick resp_queue (FIFO!)
        if (!dir_sent && !resp_queue.empty() && resp_queue.front().ready_tick <= cur_tick) {
            const NocMsg& m = resp_queue.front().msg;
            if (noc.offer(m, cur_tick, cfg.noc_hop_latency)) {
                resp_queue.pop_front();
                dir_sent = true;
            }
        }

        // Priority 2: Outbound WB_ACKs (lower priority than DATA responses!)
        if (!dir_sent && !wb_ack_queue.empty() && wb_ack_queue.front().ready_tick <= cur_tick) {
            const NocMsg& m = wb_ack_queue.front().msg;
            if (noc.offer(m, cur_tick, cfg.noc_hop_latency)) {
                wb_ack_queue.pop_front();
                dir_sent = true;
            }
        }

        // Priority 2: Pending Fwd / Inv sends from active MSHRs
        for (u32 i = 0; i < 4 && !dir_sent; ++i) {
            auto& ms = mshrs[i];
            if (!ms.valid || ms.pending_inv_send == 0 || cur_tick < ms.fwd_send_tick) continue;
            for (u32 c = 0; c < NUM_CORES; ++c) {
                if (!(ms.pending_inv_send & (1u << c))) continue;
                NocMsg fwd{};
                fwd.src = 3;
                fwd.dst = static_cast<u8>(c);
                fwd.vc = VC_FWD;
                fwd.dir_mshr = static_cast<u8>(i);
                if (ms.has_victim && ms.phase == MP_WAIT_DRAM) {
                    fwd.type = MSG_INV;
                    fwd.line = ms.vic_line;
                } else {
                    fwd.line = ms.line;
                    if (ms.fwd_is_gets) fwd.type = MSG_FWD_GETS;
                    else if (ms.fwd_is_getx) fwd.type = MSG_FWD_GETX;
                    else fwd.type = MSG_INV;
                }
                if (noc.offer(fwd, cur_tick, cfg.noc_hop_latency)) {
                    ms.pending_inv_send &= static_cast<u8>(~(1u << c));
                    dir_sent = true;
                }
                break;
            }
        }

        // 7b. Retire MSHRs completing MP_FINISH_DELAY -> push to 1-tick resp_queue & free MSHR!
        // Tie-break simultaneous completions by ascending core ID (verified p97a W85 & p98b W91!)
        for (u32 cid_order = 0; cid_order < NUM_CORES; ++cid_order) {
            for (u32 i = 0; i < 4; ++i) {
                auto& ms = mshrs[i];
                if (!ms.valid || ms.phase != MP_FINISH_DELAY || cur_tick < ms.ready_tick) continue;
                if (ms.req.src != cid_order) continue;
                NocMsg resp{};
                resp.src = 3;
                resp.dst = ms.req.src;
                resp.vc = VC_RESP;
                resp.line = ms.line;
                resp.is_prefetch = ms.req.is_prefetch;
                resp.is_lrw = ms.req.is_lrw;
                resp.is_scw = ms.req.is_scw;
                resp.data = ms.data;
                if (ms.scw_failed) {
                    resp.type = MSG_SC_FAIL;
                } else if (ms.req.type == MSG_GETX || ms.req.type == MSG_UPGRADE) {
                    resp.type = MSG_DATA_M;
                } else {
                    auto& ln = cache[ms.set][ms.way];
                    resp.type = (ln.dstate == DIR_E && ln.owner == ms.req.src && !ms.req.is_prefetch)
                                ? MSG_DATA_E : MSG_DATA_S;
                }
                resp_queue.push_back({resp, cur_tick + 1});
                if (ms.req_dirty) {
                    ms.phase = MP_DIRTY_WB_HOLD;
                    ms.ready_tick = cur_tick + 1;
                } else {
                    ms.valid = false;
                    ms.phase = MP_IDLE;
                }
            }
        }

        // 8. WBB Drain to MC (high/low watermark hysteresis + background when MC ready)
        u32 wc = wbb_count();
        if (wc >= cfg.wbb_high_wm) wbb_urgent = true;
        else if (wc <= cfg.wbb_low_wm) wbb_urgent = false;

        if (mc.can_accept_req()) {
            for (int i = 0; i < 4; ++i) {
                if (wbb[i].valid && wbb[i].ready && !wbb[i].sent_mc && cur_tick >= wbb[i].ready_tick) {
                    McReq wr{};
                    wr.is_write = true;
                    wr.line = wbb[i].line;
                    wr.src_core = 3;
                    wr.dir_mshr = static_cast<u8>(i);
                    wr.data = wbb[i].data;
                    mc.push_req(wr, cur_tick, wbb[i].mc_delay);
                    wbb[i].sent_mc = true;
                    break;
                }
            }
        }

        // 9. L2/Directory main service port:
        //    Priority: Urgent Scrub > L2 Fill / FwdResp completion > Non-urgent Scrub (when Dir idle) > New DIR ACC
        auto run_scrub = [&]() {
            scrub_pending--;
            acc_busy_until = std::max(acc_busy_until, cur_tick + cfg.scrub_duration);
            fill_busy_until = std::max(fill_busy_until, cur_tick + cfg.scrub_duration);
            scrub_busy_until = std::max(scrub_busy_until, cur_tick + cfg.scrub_duration + 1);
            auto& ln = cache[scrub_set][scrub_way];
            if (ln.valid && !ln.pinned) {
                if (ln.ref) {
                    ln.ref = false;
                } else {
                    if (ln.rrpv < 3) ln.rrpv++;
                }
                // Proactive cleaning of unshared dirty data into WBB
                if (ln.dirty && ln.sharers == 0) {
                    u16 sline = static_cast<u16>((static_cast<u16>(ln.tag) << 6) | scrub_set);
                    if (find_wbb(sline) < 0 && !line_in_mshr(sline)) {
                        int ws = alloc_wbb();
                        if (ws >= 0) {
                            wbb[ws].valid = true;
                            wbb[ws].ready = true;
                            wbb[ws].sent_mc = false;
                            wbb[ws].line = sline;
                            wbb[ws].ready_tick = cur_tick + 2; // pushed to MC at end of 2-tick scrub
                            wbb[ws].mc_delay = 1;
                            wbb[ws].data = ln.data;
                            ln.dirty = false;
                        }
                    }
                }
            }
            // Advance (set, way) cursor: way inner, set outer
            scrub_way++;
            if (scrub_way >= WAYS) {
                scrub_way = 0;
                scrub_set = (scrub_set + 1) % SETS;
            }
        };

        // 9a. Urgent ECC scrub (pending >= scrub_urgent_cnt) preempts fills and new requests!
        if (scrub_pending >= cfg.scrub_urgent_cnt && cur_tick >= scrub_busy_until) {
            run_scrub();
            return;
        }

        // 9b. Pending L2 Fill (from DRAM/WBB) or FwdResp/InvAck completion (beats new DIR ACC!)
        if (cur_tick >= fill_busy_until) {
            for (u32 i = 0; i < 4; ++i) {
                auto& ms = mshrs[i];
                if (!ms.valid || ms.phase != MP_WAIT_FILL_PORT || cur_tick < ms.fill_ready_tick) continue;
                auto& ln = cache[ms.set][ms.way];
                if (ms.got_dram) {
                    // Fill L2 line from DRAM / WBB
                    ln.valid = true;
                    ln.tag = line_tag(ms.line);
                    ln.data = ms.data;
                    ln.dirty = (ms.req.type == MSG_GETX);
                    ln.ref = true;
                    ln.rrpv = insertion_rrpv(ms.set);
                    ln.pinned = false;
                    if (ms.req.type == MSG_GETX) {
                        ln.dstate = DIR_M;
                        ln.owner = ms.req.src;
                        ln.sharers = static_cast<u8>(1u << ms.req.src);
                        break_reservations(ms.line, ms.req.src);
                    } else if (ms.req.type == MSG_PREFETCH) {
                        ln.dstate = DIR_S;
                        ln.sharers = static_cast<u8>(1u << ms.req.src);
                    } else { // MSG_GETS (single sharer -> Exclusive!)
                        ln.dstate = DIR_E;
                        ln.owner = ms.req.src;
                        ln.sharers = static_cast<u8>(1u << ms.req.src);
                        if (ms.req.is_lrw) register_reservation(ms.req.src, ms.line);
                    }
                } else {
                    // Update L2 line after coherence FwdResp / InvAck
                    if (ms.req_dirty) {
                        ln.data = ms.data;
                        ln.dirty = true;
                    }
                    if (ms.req.type == MSG_GETS || ms.req.type == MSG_PREFETCH) {
                        ln.dstate = DIR_S;
                        ln.sharers |= static_cast<u8>(1u << ms.req.src);
                        if (ms.req.is_lrw) register_reservation(ms.req.src, ms.line);
                    } else {
                        if (ms.req.is_scw && (!res[ms.req.src].valid || res[ms.req.src].line != ms.line)) {
                            ms.scw_failed = true;
                            ln.sharers = static_cast<u8>(1u << ms.req.src);
                            ln.dstate = DIR_S;
                        } else {
                            break_reservations(ms.line, ms.req.src);
                            if (ms.req.is_scw) {
                                res[ms.req.src].valid = false;
                                res[ms.req.src].lease_timer = 0;
                                res[ms.req.src].starvation = 0;
                            }
                            ln.dstate = DIR_M;
                            ln.owner = ms.req.src;
                            ln.sharers = static_cast<u8>(1u << ms.req.src);
                            ln.dirty = true;
                        }
                    }
                    ln.pinned = false;
                }
                ms.phase = MP_FINISH_DELAY;
                ms.ready_tick = cur_tick + 2; // pushes resp_queue at +2, sends DIR RESP at +3!
                // If this fill/write was delayed by an earlier L2 direct hit (cur_tick > fill_ready_tick),
                // it contends with that hit's final cycle, delaying the hit by 1 tick (verified p97a W86 & p98b W92!)
                if (cur_tick > ms.fill_ready_tick) {
                    for (u32 j = 0; j < 4; ++j) {
                        if (j != i && mshrs[j].valid && mshrs[j].phase == MP_FINISH_DELAY && mshrs[j].ready_tick == cur_tick + 2) {
                            mshrs[j].ready_tick++;
                        }
                    }
                }
                acc_busy_until = std::max(acc_busy_until, cur_tick + 1);
                fill_busy_until = std::max(fill_busy_until, cur_tick + 1);
                scrub_busy_until = std::max(scrub_busy_until, cur_tick + 2);
                return;
            }
        }

        // 9c. Non-urgent ECC scrub (only when Directory has no active MSHRs or outbound resps!)
        bool dir_is_idle = (free_mshr_count() == 4 && resp_queue.empty() && wb_ack_queue.empty());
        if (scrub_pending > 0 && dir_is_idle && cur_tick >= scrub_busy_until) {
            run_scrub();
            return;
        }

        // Release MSHRs finishing dirty FwdResp L2 writeback on T_resp (after scrub idle check, before new DIR ACC!)
        for (u32 i = 0; i < 4; ++i) {
            if (mshrs[i].valid && mshrs[i].phase == MP_DIRTY_WB_HOLD && cur_tick >= mshrs[i].ready_tick) {
                mshrs[i].valid = false;
                mshrs[i].phase = MP_IDLE;
            }
        }

        // 9d. Port busy check & pre-urgent scrub gate (blocks new DIR ACC at t=64k-1 when next tick hits urgent)
        if (cur_tick < acc_busy_until) return;
        if (scrub_pending + 1 >= cfg.scrub_urgent_cnt && scrub_timer == cfg.scrub_period - 1) return;

        // 10. Four-tier arbitration across the 8 pending entries
        // Tier 0 (highest): PutM / Writeback, or promoted aged entry (age >= dir_age_promo)
        // Tier 1: Urgent (SCW / LRW / Upgrade / urgent SB drain)
        // Tier 2: Normal Demand (GetS / GetX)
        // Tier 3: Prefetch
        int best_pe = -1;
        u32 best_tier = 99;
        u32 best_score = 0;

        auto eligible = [&](const PendingEntry& pe) -> bool {
            const auto& m = pe.msg;
            if (m.type == MSG_PUTM) {
                return !line_in_mshr(m.line);
            }
            if (line_in_mshr(m.line)) return false;
            if (free_mshr_count() == 0) return false;
            // Prefetch admission accounts for free MSHRs and WBB occupancy
            if (m.type == MSG_PREFETCH) {
                if (free_mshr_count() <= 1 || wbb_count() >= 3) return false;
            }
            // Competing write blocked by another core's progress lease
            if ((m.type == MSG_GETX || m.type == MSG_UPGRADE) && blocked_by_lease(m.src, m.line)) {
                return false;
            }
            // Check if miss needs a victim & WBB capacity
            int way = find_line(m.line);
            if (way < 0) {
                if (find_wbb(m.line) < 0 && !mc.can_accept_req()) return false;
                if (wbb_count() >= 4) return false;
            }
            return true;
        };

        auto entry_tier = [&](const PendingEntry& pe) -> u32 {
            const auto& m = pe.msg;
            u32 tier = 2;
            if (m.type == MSG_PUTM) tier = 0;
            else if (m.is_scw || m.is_lrw || m.type == MSG_UPGRADE || m.urgent) tier = 1;
            else if (m.type == MSG_PREFETCH) tier = 3;
            else tier = 2;
            // Dynamic promotion by 5-bit age
            if (tier > 0 && pe.age >= cfg.dir_age_promo) tier--;
            return tier;
        };

        for (int i = 0; i < 8; ++i) {
            if (!pending[i].valid) continue;
            if (!eligible(pending[i])) continue;
            u32 t = entry_tier(pending[i]);
            u32 c = pending[i].msg.src;
            u32 def = (c < NUM_CORES) ? deficit[c] : 0;
            bool take = false;
            if (best_pe < 0) take = true;
            else if (t < best_tier) take = true;
            else if (t == best_tier) {
                if (def > best_score) take = true;
                else if (def == best_score) {
                    u32 bc = pending[best_pe].msg.src;
                    u32 da = (c + NUM_CORES - arb_cursor) % NUM_CORES;
                    u32 db = (bc + NUM_CORES - arb_cursor) % NUM_CORES;
                    if (da < db || (da == db && pending[i].age > pending[best_pe].age)) take = true;
                }
            }
            if (take) {
                best_pe = i;
                best_tier = t;
                best_score = def;
            }
        }

        if (best_pe < 0) {
            return;
        }

        // Service selected pending entry!
        NocMsg req = pending[best_pe].msg;
        pending[best_pe].valid = false;
        if (req.src < NUM_CORES) {
            if (deficit[req.src] > 0) deficit[req.src]--;
            for (u32 c = 0; c < NUM_CORES; ++c) {
                if (c == req.src) continue;
                bool has_wait = false;
                for (const auto& pe : pending) if (pe.valid && pe.msg.src == c) has_wait = true;
                if (has_wait && deficit[c] < 63) deficit[c]++;
            }
            arb_cursor = (req.src + 1) % NUM_CORES;
        }

        // Handle PutM (L1 dirty eviction writeback)
        if (req.type == MSG_PUTM) {
            int w = find_line(req.line);
            if (w >= 0) {
                auto& ln = cache[line_set(req.line)][w];
                // Overtaken write-backs cannot overwrite newer data!
                if ((ln.dstate == DIR_M || ln.dstate == DIR_E) && ln.owner == req.src) {
                    ln.data = req.data;
                    ln.dirty = true;
                    ln.sharers &= static_cast<u8>(~(1u << req.src));
                    ln.dstate = (ln.sharers == 0) ? DIR_I : DIR_S;
                } else {
                    ln.sharers &= static_cast<u8>(~(1u << req.src));
                }
            }
            NocMsg ack{};
            ack.type = MSG_WB_ACK;
            ack.src = 3;
            ack.dst = req.src;
            ack.vc = VC_RESP;
            ack.line = req.line;
            wb_ack_queue.push_back({ack, cur_tick + 2});
            acc_busy_until = std::max(acc_busy_until, cur_tick + 1);
            fill_busy_until = std::max(fill_busy_until, cur_tick + 1);
            scrub_busy_until = std::max(scrub_busy_until, cur_tick + 1);
            return;
        }

        // Allocate a free MSHR
        int mid = -1;
        for (int i = 0; i < 4; ++i) if (!mshrs[i].valid) { mid = i; break; }
        auto& ms = mshrs[mid];
        ms = DirMshr{};
        ms.valid = true;
        ms.req = req;
        ms.line = req.line;
        ms.set = line_set(req.line);

        int way = find_line(req.line);
        if (way >= 0) {
            // === L2 HIT ===
            ms.way = static_cast<u32>(way);
            auto& ln = cache[ms.set][ms.way];
            ln.rrpv = 0; // HP hit promotion (verified P77!)
            ln.ref = true;
            ms.data = ln.data;

            u8 other_sharers = static_cast<u8>(ln.sharers & ~(1u << req.src));

            if (req.type == MSG_GETS || req.type == MSG_PREFETCH) {
                if ((ln.dstate == DIR_M || ln.dstate == DIR_E) && other_sharers != 0) {
                    // Need FwdGetS to owner! (2-tick snoop start)
                    ln.pinned = true;
                    ms.phase = MP_WAIT_SNOOP;
                    ms.fwd_is_gets = true;
                    ms.pending_inv_send = static_cast<u8>(1u << ln.owner);
                    ms.pending_acks = static_cast<u8>(1u << ln.owner);
                    ms.fwd_send_tick = cur_tick + 4;
                    acc_busy_until = std::max(acc_busy_until, cur_tick + 2);
                    fill_busy_until = std::max(fill_busy_until, cur_tick + 2);
                    scrub_busy_until = std::max(scrub_busy_until, cur_tick + 2);
                } else {
                    // Direct L2 hit! (3-tick port busy vs DIR ACC, 2-tick vs Fill)
                    if (ln.sharers == 0 && !req.is_prefetch) {
                        ln.dstate = DIR_E;
                        ln.owner = req.src;
                        ln.sharers = static_cast<u8>(1u << req.src);
                    } else {
                        ln.dstate = DIR_S;
                        ln.sharers |= static_cast<u8>(1u << req.src);
                    }
                    if (req.is_lrw) register_reservation(req.src, req.line);
                    ms.phase = MP_FINISH_DELAY;
                    ms.ready_tick = cur_tick + (cfg.dir_hit_delay - 1);
                    acc_busy_until = std::max(acc_busy_until, cur_tick + 3);
                    fill_busy_until = std::max(fill_busy_until, cur_tick + 2);
                    scrub_busy_until = std::max(scrub_busy_until, cur_tick + 3);
                }
            } else {
                // MSG_GETX or MSG_UPGRADE
                if (req.is_scw && (!res[req.src].valid || res[req.src].line != req.line)) {
                    // Authoritative reservation check failed at directory (no MSHR hold, 3 ticks total!)
                    NocMsg resp{};
                    resp.src = 3;
                    resp.dst = req.src;
                    resp.vc = VC_RESP;
                    resp.line = req.line;
                    resp.is_scw = true;
                    resp.type = MSG_SC_FAIL;
                    resp_queue.push_back({resp, cur_tick + 3});
                    ms.valid = false;
                    ms.phase = MP_IDLE;
                    acc_busy_until = std::max(acc_busy_until, cur_tick + 1);
                    fill_busy_until = std::max(fill_busy_until, cur_tick + 1);
                    scrub_busy_until = std::max(scrub_busy_until, cur_tick + 1);
                } else if (other_sharers != 0) {
                    ln.pinned = true;
                    ms.phase = MP_WAIT_SNOOP;
                    if (ln.dstate == DIR_M || ln.dstate == DIR_E) {
                        ms.fwd_is_getx = true;
                        ms.pending_inv_send = static_cast<u8>(1u << ln.owner);
                        ms.pending_acks = static_cast<u8>(1u << ln.owner);
                    } else {
                        ms.pending_inv_send = other_sharers;
                        ms.pending_acks = other_sharers;
                    }
                    ms.fwd_send_tick = cur_tick + 4;
                    acc_busy_until = std::max(acc_busy_until, cur_tick + 2);
                    fill_busy_until = std::max(fill_busy_until, cur_tick + 3);
                    scrub_busy_until = std::max(scrub_busy_until, cur_tick + 2);
                } else {
                    // No other sharers -> immediate exclusive/modified grant!
                    break_reservations(req.line, req.src);
                    if (req.is_scw) {
                        res[req.src].valid = false;
                        res[req.src].lease_timer = 0;
                        res[req.src].starvation = 0;
                    }
                    ln.dstate = DIR_M;
                    ln.owner = req.src;
                    ln.sharers = static_cast<u8>(1u << req.src);
                    ln.dirty = true;
                    ms.phase = MP_FINISH_DELAY;
                    ms.ready_tick = cur_tick + (cfg.dir_hit_delay - 1);
                    acc_busy_until = std::max(acc_busy_until, cur_tick + 3);
                    fill_busy_until = std::max(fill_busy_until, cur_tick + 2);
                    scrub_busy_until = std::max(scrub_busy_until, cur_tick + 3);
                }
            }
        } else {
            // === L2 MISS ===
            // Select and pin victim!
            int vway = select_victim(ms.set);
            if (vway < 0) {
                // All ways pinned -> put back into pending!
                ms.valid = false;
                pending[best_pe].valid = true;
                return;
            }
            ms.way = static_cast<u32>(vway);
            auto& vln = cache[ms.set][ms.way];
            vln.pinned = true;

            if (vln.valid) {
                ms.has_victim = true;
                ms.vic_line = static_cast<u16>((static_cast<u16>(vln.tag) << 6) | ms.set);
                // Inclusive eviction breaks reservations on victim line!
                break_reservations(ms.vic_line, -1);
                if (vln.dirty || vln.dstate == DIR_M) {
                    int ws = alloc_wbb();
                    ms.wbb_slot = ws;
                    wbb[ws].valid = true;
                    wbb[ws].line = ms.vic_line;
                    wbb[ws].sent_mc = false;
                    wbb[ws].ready_tick = 0;
                    wbb[ws].mc_delay = 0;
                    if (vln.dstate == DIR_M && vln.sharers != 0) {
                        // Wait for owner's dirty data via back-inv!
                        wbb[ws].ready = false;
                    } else {
                        wbb[ws].data = vln.data;
                        wbb[ws].ready = true;
                    }
                }
                if (vln.sharers != 0) {
                    ms.pending_inv_send = vln.sharers;
                    ms.pending_acks = vln.sharers;
                    ms.fwd_send_tick = cur_tick + 4;
                }
                vln.valid = false;
                vln.dirty = false;
                vln.sharers = 0;
                vln.dstate = DIR_I;
            }

            // Check snoopable WBB for target line!
            int ws_hit = find_wbb(req.line);
            if (ws_hit >= 0 && wbb[ws_hit].ready) {
                ms.data = wbb[ws_hit].data;
                ms.got_dram = true;
                ms.from_wbb = true;
                ms.phase = MP_WAIT_DRAM;
                if (ms.pending_acks == 0 && ms.pending_inv_send == 0) {
                    // Immediate WBB fill (no back-inv)
                    auto& ln = cache[ms.set][ms.way];
                    ln.valid = true;
                    ln.tag = line_tag(ms.line);
                    ln.data = ms.data;
                    ln.dirty = (ms.req.type == MSG_GETX);
                    ln.ref = true;
                    ln.rrpv = insertion_rrpv(ms.set);
                    ln.pinned = false;
                    if (ms.req.type == MSG_GETX) {
                        ln.dstate = DIR_M;
                        ln.owner = ms.req.src;
                        ln.sharers = static_cast<u8>(1u << ms.req.src);
                        break_reservations(ms.line, ms.req.src);
                    } else if (ms.req.type == MSG_PREFETCH) {
                        ln.dstate = DIR_S;
                        ln.sharers = static_cast<u8>(1u << ms.req.src);
                    } else {
                        ln.dstate = DIR_E;
                        ln.owner = ms.req.src;
                        ln.sharers = static_cast<u8>(1u << ms.req.src);
                        if (ms.req.is_lrw) register_reservation(ms.req.src, ms.line);
                    }
                    ms.phase = MP_FINISH_DELAY;
                    ms.ready_tick = cur_tick + (cfg.dir_hit_delay - 1);
                    acc_busy_until = std::max(acc_busy_until, cur_tick + 3);
                    fill_busy_until = std::max(fill_busy_until, cur_tick + 2);
                    scrub_busy_until = std::max(scrub_busy_until, cur_tick + 3);
                } else {
                    acc_busy_until = std::max(acc_busy_until, cur_tick + 2);
                    fill_busy_until = std::max(fill_busy_until, cur_tick + 3);
                    scrub_busy_until = std::max(scrub_busy_until, cur_tick + 2);
                }
            } else {
                // Launch DRAM read! (1-tick miss allocation)
                ms.phase = MP_WAIT_DRAM;
                ms.got_dram = false;
                McReq mr{};
                mr.is_write = false;
                mr.line = req.line;
                mr.src_core = req.src;
                mr.dir_mshr = static_cast<u8>(mid);
                mc.push_req(mr, cur_tick, cfg.dir_miss_delay);
                acc_busy_until = std::max(acc_busy_until, cur_tick + 1);
                fill_busy_until = std::max(fill_busy_until, cur_tick + 1);
                scrub_busy_until = std::max(scrub_busy_until, cur_tick + 1);
            }
        }
    }
};

// ============================================================================
// Private L1D Cache + 2-Entry Skid + 6-Entry Store Buffer + Stride Prefetcher + LL/SC
// ============================================================================
enum L1State : u8 { L1_I = 0, L1_S = 1, L1_E = 2, L1_M = 3 };

struct LsuOp {
    u8 op = 0;
    u16 addr = 0;
    u32 wdata = 0;
    u8 byte_mask = 0; // 4-bit mask within aligned 4-byte word
    u32 ready_tick = 0;
};

struct PrivateCache {
    u32 cid;
    const SimConfig& cfg;
    Interconnect& noc;

    static constexpr u32 SETS = 16;
    static constexpr u32 WAYS = 4;

    struct L1Line {
        L1State state = L1_I;
        u8 tag = 0;       // 8-bit [15:8]
        u8 rrpv = 3;      // 2-bit
        bool pf_unused = false; // prefetch-use flag!
        LineData data{};
    };
    std::array<std::array<L1Line, WAYS>, SETS> cache{};

    // 2-entry skid buffer from LSU
    std::deque<LsuOp> skid;
    bool lsu_resp_valid = false;
    u32 lsu_resp_data = 0;
    u32 lsu_resp_tick = 0;

    // 6-entry age-ordered Store Buffer
    struct SbEntry {
        u16 addr = 0;      // word-aligned address (addr & 0xFFFC)
        u32 data = 0;
        u8 byte_mask = 0;  // 4-bit mask within word
    };
    std::deque<SbEntry> sb;
    bool sb_urgent = false;

    // 1 demand MSHR (tracks active load/store-drain/lrw/scw miss or upgrade)
    struct DemandMshr {
        bool valid = false;
        bool is_sb_drain = false;
        LsuOp op{};
        u16 line = 0;
        u32 pinned_way = 0;
        bool has_pinned_way = false;
        bool need_write = false;
        bool is_upgrade = false;
        bool sent_req = false;
    } mshr{};

    // 1-entry snoopable dirty victim latch
    struct VictimLatch {
        bool valid = false;
        bool sent_putm = false;
        u16 line = 0;
        LineData data{};
    } victim{};

    // 4-entry Stride Prefetcher
    struct StrideEntry {
        bool valid = false;
        u16 last_line = 0; // 12-bit
        i8 stride = 0;     // signed 4-bit (-4..+4)
        u8 conf = 0;       // 2-bit (0..3)
        u8 lru = 0;        // 2-bit
    };
    std::array<StrideEntry, 4> stride_tbl{};
    u32 pf_lru_tick = 0;

    struct PfMshr {
        bool valid = false;
        u16 line = 0;
        bool sent_req = false;
        bool merged_demand = false;
        LsuOp demand_op{};
        u32 launch_tick = 0;
    } pf_mshr{};

    bool pending_deg2_valid = false;
    u16 pending_deg2_line = 0;

    // 16-prefetch tumbling accuracy window + degree regime + 5-bit cooldown
    u32 pf_win_issued = 0;
    u32 pf_win_used = 0;
    u32 pf_degree = 1;       // 1 or 2
    u32 pf_cooldown = 0;     // 5-bit (0..31)

    // Local LL/SC reservation & exponential backoff
    bool res_valid = false;
    u16 res_line = 0;
    u32 sc_fail_cnt = 0;     // 4-bit (0..15)
    u32 backoff_timer = 0;   // 6-bit (0..63)

    // Outbound async messages (RegRes / ClearRes / PutM) & L1D snoop port busy timer
    std::deque<NocMsg> async_reqs;
    u32 snoop_busy_until = 0;
    struct PendingSnoopResp {
        NocMsg msg;
        u32 ready_tick = 0;
    };
    std::deque<PendingSnoopResp> snoop_resps;

    PrivateCache(u32 id, const SimConfig& c, Interconnect& n)
        : cid(id), cfg(c), noc(n) {}

    static inline u32 line_set(u16 line) { return line & 0xFu; }
    static inline u8  line_tag(u16 line) { return static_cast<u8>((line >> 4) & 0xFFu); }

    int find_line(u16 line) const {
        u32 s = line_set(line);
        u8 t = line_tag(line);
        for (u32 w = 0; w < WAYS; ++w) {
            if (cache[s][w].state != L1_I && cache[s][w].tag == t) return static_cast<int>(w);
        }
        return -1;
    }

    int select_victim(u32 s) {
        for (u32 w = 0; w < WAYS; ++w) {
            if (cache[s][w].state == L1_I) return static_cast<int>(w);
        }
        for (int iter = 0; iter < 4; ++iter) {
            for (u32 w = 0; w < WAYS; ++w) {
                if (cache[s][w].rrpv == 3) return static_cast<int>(w);
            }
            for (u32 w = 0; w < WAYS; ++w) {
                if (cache[s][w].rrpv < 3) cache[s][w].rrpv++;
            }
        }
        return 0;
    }

    bool can_accept_lsu() const { return skid.size() < 2; }

    void offer_lsu(LsuOp op, u32 cur_tick) {
        op.ready_tick = cur_tick + 1;
        skid.push_back(op);
    }

    void record_pf_issue() {
        pf_win_issued++;
        if (pf_win_issued >= 16) {
            if (pf_win_used >= cfg.pf_deg2_thresh) {
                pf_degree = 2;
            } else if (pf_win_used < cfg.pf_cool_thresh) {
                pf_degree = 1;
                pf_cooldown = cfg.pf_cooldown_ticks;
            } else {
                pf_degree = 1;
            }
            pf_win_issued = 0;
            pf_win_used = 0;
        }
    }

    void train_prefetcher(u16 line, u32 cur_tick) {
        // Ignore repeat miss to the same line already tracked (no duplicate entry!)
        for (int i = 0; i < 4; ++i) {
            if (stride_tbl[i].valid && stride_tbl[i].last_line == line) {
                return;
            }
        }
        // Match existing entry within signed stride [-4..+4]\0
        int match = -1;
        for (int i = 0; i < 4; ++i) {
            if (!stride_tbl[i].valid) continue;
            i32 diff = static_cast<i32>(line) - static_cast<i32>(stride_tbl[i].last_line);
            if (diff != 0 && diff >= -4 && diff <= 4) {
                match = i;
                break;
            }
        }
        if (match >= 0) {
            auto& e = stride_tbl[match];
            i8 diff = static_cast<i8>(static_cast<i32>(line) - static_cast<i32>(e.last_line));
            e.last_line = line;
            if (e.stride == diff) {
                if (e.conf < 3) e.conf++;
            } else {
                e.stride = diff;
                e.conf = 1;
            }
            // 2-bit SRRIP hit promotion -> RRPV = 0!
            e.lru = 0;

            if (e.conf >= 2 && pf_cooldown == 0) {
                i32 pf1 = static_cast<i32>(line) + static_cast<i32>(e.stride);
                if (pf1 >= 0 && pf1 < static_cast<i32>(NUM_LINES)) {
                    u16 pf1_l = static_cast<u16>(pf1);
                    if (find_line(pf1_l) < 0 && !pf_mshr.valid && !(mshr.valid && mshr.line == pf1_l)) {
                        bool do_deg2 = (pf_degree == 2);
                        pf_mshr.valid = true;
                        pf_mshr.line = pf1_l;
                        pf_mshr.sent_req = false;
                        pf_mshr.merged_demand = false;
                        pf_mshr.launch_tick = cur_tick + 1; // launches 1 tick after demand miss (verified P50!)

                        if (do_deg2) {
                            i32 pf2 = pf1 + static_cast<i32>(e.stride);
                            if (pf2 >= 0 && pf2 < static_cast<i32>(NUM_LINES)) {
                                pending_deg2_valid = true;
                                pending_deg2_line = static_cast<u16>(pf2);
                            }
                        }
                    }
                }
            }
        } else {
            // Allocate victim entry using 2-bit SRRIP (first invalid, else scan 0..3 for RRPV==3, insert at RRPV=2!)
            int slot = -1;
            for (int i = 0; i < 4; ++i) {
                if (!stride_tbl[i].valid) { slot = i; break; }
            }
            if (slot < 0) {
                for (int iter = 0; iter < 4 && slot < 0; ++iter) {
                    for (int i = 0; i < 4; ++i) {
                        if (stride_tbl[i].lru == 3) { slot = i; break; }
                    }
                    if (slot < 0) {
                        for (int i = 0; i < 4; ++i) {
                            if (stride_tbl[i].lru < 3) stride_tbl[i].lru++;
                        }
                    }
                }
                if (slot < 0) slot = 0;
            }
            stride_tbl[slot] = {true, line, 0, 0, 2};
        }
    }

    void set_lsu_resp(u32 val, u32 cur_tick) {
        lsu_resp_valid = true;
        lsu_resp_data = val;
        lsu_resp_tick = cur_tick + 1;
    }

    void complete_lsu_load(const LsuOp& op, const LineData& data, u32 cur_tick) {
        u32 val = 0;
        if (op.op == OP_LDH) val = read_half_from_line(data, op.addr & 0xFu);
        else val = read_word_from_line(data, op.addr & 0xFu);
        set_lsu_resp(val, cur_tick);
    }

    void evict_way_now(u32 s, u32 way) {
        auto& ln = cache[s][way];
        if (ln.state == L1_I) return;
        u16 vline = static_cast<u16>((static_cast<u16>(ln.tag) << 4) | s);
        if (res_valid && res_line == vline) res_valid = false;
        if (ln.state == L1_M) {
            victim.valid = true;
            victim.sent_putm = false;
            victim.line = vline;
            victim.data = ln.data;
        }
        // Clean L1 evictions are silent drops (no MSG_PUTCLEAN traffic)!
        ln.state = L1_I;
        ln.pf_unused = false;
    }

    bool can_alloc_way_for_miss(u16 line, int& out_way) {
        u32 s = line_set(line);
        int w = find_line(line);
        if (w >= 0) { out_way = w; return true; }
        int vw = select_victim(s);
        if (cache[s][vw].state == L1_M && victim.valid) return false;
        out_way = vw;
        return true;
    }

    void step(u32 cur_tick) {
        // 1. Store buffer watermark hysteresis (verified P42: HIGH=4, LOW=1!)
        const size_t sb_size_start = sb.size();
        if (sb_size_start >= cfg.sb_high_wm) sb_urgent = true;
        else if (sb_size_start <= cfg.sb_low_wm) sb_urgent = false;
        bool dec_backoff = (backoff_timer > 0);
        bool dec_pf_cool = (pf_cooldown > 0);

        // 3. Outbound NoC traffic from this core (at most 1 offer per tick!)
        // Priority: Snoop Resp (handled right away below) > Async RegRes/ClearRes > PutM > Demand Miss > Prefetch
        bool cache_busy = (cur_tick < snoop_busy_until);

        // 3a. Highest priority on cache port: SNOOP / FWD / INV from Dir (VC_FWD)
        if (!cache_busy && !noc.rx_empty(cid, VC_FWD)) {
            const NocMsg& fwd = noc.rx_front(cid, VC_FWD);
            NocMsg resp{};
            resp.src = static_cast<u8>(cid);
            resp.dst = 3;
            resp.vc = VC_RESP;
            resp.line = fwd.line;
            resp.dir_mshr = fwd.dir_mshr;
            resp.type = (fwd.type == MSG_INV) ? MSG_INV_ACK : MSG_FWD_RESP;

            if (noc.can_offer(cid, 3, VC_RESP)) {
                NocMsg f = noc.rx_pop(cid, VC_FWD);
                cache_busy = true;
                int w = find_line(f.line);
                if (w >= 0) {
                    auto& ln = cache[line_set(f.line)][w];
                    resp.data = ln.data;
                    if (ln.state == L1_M) resp.dirty_data = true;
                    if (f.type == MSG_FWD_GETS) {
                        ln.state = L1_S;
                        // Read by another core does NOT break reservation!
                    } else {
                        // FwdGetX or Inv: invalidate and break reservation!
                        ln.state = L1_I;
                        ln.pf_unused = false;
                        if (res_valid && res_line == f.line) res_valid = false;
                    }
                } else if (victim.valid && victim.line == f.line) {
                    // Snoop hit dirty victim latch!
                    resp.data = victim.data;
                    resp.dirty_data = true;
                    if (f.type != MSG_FWD_GETS && res_valid && res_line == f.line) {
                        res_valid = false;
                    }
                } else {
                    if (f.type != MSG_FWD_GETS && res_valid && res_line == f.line) {
                        res_valid = false;
                    }
                }
                // Dirty snoop reads data array (2 ticks); clean snoop updates tag only (1 tick).
                // Inclusive back-inv (MSG_INV) hitting L1_M takes 1 extra tick to return dirty data vs victim latch.
                bool inv_l1m_dirty = (f.type == MSG_INV && w >= 0 && resp.dirty_data);
                snoop_busy_until = cur_tick + (resp.dirty_data ? 2u : 1u);
                noc.offer(resp, cur_tick, inv_l1m_dirty ? 1u : 0u);
            }
        }

        // 3b. Next priority: FILL / RESP from Dir (VC_RESP)
        if (!cache_busy && !noc.rx_empty(cid, VC_RESP)) {
            const NocMsg& front = noc.rx_front(cid, VC_RESP);
            if (front.type == MSG_WB_ACK) {
                noc.rx_pop(cid, VC_RESP);
                victim.valid = false;
                victim.sent_putm = false;
            } else if (front.type == MSG_SC_FAIL) {
                noc.rx_pop(cid, VC_RESP);
                cache_busy = true;
                if (mshr.valid && mshr.op.op == OP_SCW) {
                    mshr.valid = false;
                    res_valid = false;
                    if (sc_fail_cnt < 15) sc_fail_cnt++;
                    u32 shift = std::min<u32>(sc_fail_cnt, 5u);
                    backoff_timer = std::min<u32>(cfg.local_backoff_cap, 1u << shift);
                    dec_backoff = false;
                    set_lsu_resp(1, cur_tick);
                }
            } else {
                // Data fill (MSG_DATA_S, MSG_DATA_E, MSG_DATA_M)
                bool is_pf_resp = (pf_mshr.valid && pf_mshr.line == front.line && front.is_prefetch);
                bool is_dem_resp = (mshr.valid && mshr.line == front.line && !front.is_prefetch);
                // Check if victim latch is needed for eviction (demand miss may already have evicted its victim at alloc!)
                int existing_w = find_line(front.line);
                bool need_evict = (existing_w < 0);
                int vway = existing_w;
                bool vic_dirty = false;
                if (is_dem_resp && mshr.has_pinned_way) {
                    vway = static_cast<int>(mshr.pinned_way);
                    need_evict = (cache[line_set(front.line)][vway].state != L1_I &&
                                  cache[line_set(front.line)][vway].tag != line_tag(front.line));
                    vic_dirty = need_evict && (cache[line_set(front.line)][vway].state == L1_M);
                } else if (need_evict) {
                    vway = select_victim(line_set(front.line));
                    vic_dirty = (cache[line_set(front.line)][vway].state == L1_M);
                }
                if (!(need_evict && vic_dirty && victim.valid)) {
                    NocMsg r = noc.rx_pop(cid, VC_RESP);
                    cache_busy = true;
                    u32 s = line_set(r.line);
                    auto& ln = cache[s][vway];
                    if (need_evict && ln.state != L1_I) {
                        evict_way_now(s, static_cast<u32>(vway));
                    }

                    // Install line!
                    ln.tag = line_tag(r.line);
                    if (r.type == MSG_DATA_M) ln.state = L1_M;
                    else if (r.type == MSG_DATA_E) ln.state = L1_E;
                    else ln.state = L1_S;

                    if (!is_dem_resp || !mshr.is_upgrade) {
                        ln.data = r.data;
                    }

                    if (is_pf_resp) {
                        ln.rrpv = 3; // prefetch-aware SRRIP (verified P53a!)
                        ln.pf_unused = !pf_mshr.merged_demand;
                        if (pf_mshr.merged_demand) {
                            ln.rrpv = 0;
                            pf_win_used++;
                            complete_lsu_load(pf_mshr.demand_op, ln.data, cur_tick);
                            if (pf_mshr.demand_op.op == OP_LRW) {
                                res_valid = true;
                                res_line = r.line;
                            }
                        }
                        pf_mshr.valid = false;
                        // Check degree-2 pending second-line latch!
                        if (pending_deg2_valid && pf_cooldown == 0) {
                            u16 l2 = pending_deg2_line;
                            pending_deg2_valid = false;
                            if (find_line(l2) < 0 && !(mshr.valid && mshr.line == l2)) {
                                pf_mshr.valid = true;
                                pf_mshr.line = l2;
                                pf_mshr.sent_req = false;
                                pf_mshr.merged_demand = false;
                                pf_mshr.launch_tick = cur_tick + 2;
                            }
                        }
                    } else if (is_dem_resp) {
                        ln.rrpv = 2;
                        ln.pf_unused = false;
                        if (mshr.is_sb_drain) {
                            // Apply head of store buffer now!
                            const auto& se = sb.front();
                            write_bytes_to_line(ln.data, se.addr & 0xFu, se.data, se.byte_mask);
                            ln.state = L1_M;
                            sb.pop_front();
                        } else if (mshr.op.op == OP_SCW) {
                            write_bytes_to_line(ln.data, mshr.op.addr & 0xFu, mshr.op.wdata, 0xFu);
                            ln.state = L1_M;
                            res_valid = false;
                            sc_fail_cnt = 0;
                            backoff_timer = 0;
                            set_lsu_resp(0, cur_tick);
                        } else {
                            if (mshr.op.op == OP_LRW) {
                                res_valid = true;
                                res_line = r.line;
                            }
                            complete_lsu_load(mshr.op, ln.data, cur_tick);
                        }
                        mshr.valid = false;
                    }
                }
            }
        }

        // Helper: launch SB head drain to L1D (consumes cache_busy if attempted)
        auto try_sb_drain = [&]() -> bool {
            if (sb.empty() || mshr.valid) return false;
            const auto& se = sb.front();
            u16 line = se.addr >> 4;
            int w = find_line(line);
            if (w >= 0 && (cache[line_set(line)][w].state == L1_E || cache[line_set(line)][w].state == L1_M)) {
                auto& ln = cache[line_set(line)][w];
                write_bytes_to_line(ln.data, se.addr & 0xFu, se.data, se.byte_mask);
                ln.state = L1_M;
                ln.rrpv = 0;
                if (ln.pf_unused) { ln.pf_unused = false; pf_win_used++; }
                sb.pop_front();
                cache_busy = true;
                return true;
            }
            // Miss or S->M upgrade needed!
            int alloc_w = -1;
            if (w < 0) {
                if (!can_alloc_way_for_miss(line, alloc_w)) return false;
                evict_way_now(line_set(line), static_cast<u32>(alloc_w));
            } else {
                alloc_w = w;
            }
            mshr = DemandMshr{};
            mshr.valid = true;
            mshr.is_sb_drain = true;
            mshr.line = line;
            mshr.pinned_way = static_cast<u32>(alloc_w);
            mshr.has_pinned_way = true;
            mshr.need_write = true;
            mshr.is_upgrade = (w >= 0 && cache[line_set(line)][w].state == L1_S);
            mshr.sent_req = false;
            cache_busy = true;
            return true;
        };

        // 3c. Urgent SB drain beats demand loads!
        if (!cache_busy && sb_urgent) {
            try_sb_drain();
        }

        // 3d. Demand op from LSU 2-entry skid buffer
        // Note: STW/STH enqueuing into SB does not require the L1D cache SRAM port (!cache_busy),
        // but checks registered SB occupancy at start of tick (sb_size_start < 6).
        if (!skid.empty() && skid.front().ready_tick <= cur_tick && !lsu_resp_valid &&
            (skid.front().op == OP_STW || skid.front().op == OP_STH)) {
            const LsuOp& op = skid.front();
            if (sb_size_start < 6) {
                SbEntry se{};
                se.addr = static_cast<u16>(op.addr & 0xFFFCu);
                u32 shift = (op.addr & 2u) * 8u;
                if (op.op == OP_STH) {
                    se.data = (op.wdata & 0xFFFFu) << shift;
                    se.byte_mask = static_cast<u8>(0x3u << (op.addr & 2u));
                } else {
                    se.data = op.wdata;
                    se.byte_mask = 0xFu;
                }
                sb.push_back(se);
                skid.pop_front();
                set_lsu_resp(0, cur_tick);
                cache_busy = true;
            }
        } else if (!cache_busy && !skid.empty() && skid.front().ready_tick <= cur_tick && !lsu_resp_valid) {
            const LsuOp& op = skid.front();
            if (op.op == OP_FENCE) {
                if (sb.empty() && !mshr.valid) {
                    skid.pop_front();
                    set_lsu_resp(0, cur_tick);
                    cache_busy = true;
                }
            } else if (op.op == OP_LRW) {
                // LRW orders prior buffered stores and respects local exponential backoff!
                if (sb.empty() && !mshr.valid && backoff_timer == 0) {
                    u16 line = op.addr >> 4;
                    int w = find_line(line);
                    if (w >= 0) {
                        auto& ln = cache[line_set(line)][w];
                        ln.rrpv = 0;
                        if (ln.pf_unused) { ln.pf_unused = false; pf_win_used++; }
                        res_valid = true;
                        res_line = line;
                        // Register reservation asynchronously at directory even on hit!
                        NocMsg rr{};
                        rr.type = MSG_REG_RES;
                        rr.src = static_cast<u8>(cid);
                        rr.dst = 3;
                        rr.vc = VC_REQ;
                        rr.line = line;
                        async_reqs.push_back(rr);
                        complete_lsu_load(op, ln.data, cur_tick);
                        skid.pop_front();
                        cache_busy = true;
                    } else {
                        // LRW miss (non-atomic only trains prefetcher -> LRW does NOT train prefetcher!)
                        int alloc_w = -1;
                        if (can_alloc_way_for_miss(line, alloc_w)) {
                            evict_way_now(line_set(line), static_cast<u32>(alloc_w));
                            mshr = DemandMshr{};
                            mshr.valid = true;
                            mshr.is_sb_drain = false;
                            mshr.op = op;
                            mshr.line = line;
                            mshr.pinned_way = static_cast<u32>(alloc_w);
                            mshr.has_pinned_way = true;
                            mshr.need_write = false;
                            mshr.is_upgrade = false;
                            mshr.sent_req = false;
                            skid.pop_front();
                            cache_busy = true;
                        }
                    }
                }
            } else if (op.op == OP_SCW) {
                // SCW orders prior buffered stores!
                if (sb.empty() && !mshr.valid) {
                    u16 line = op.addr >> 4;
                    if (!res_valid || res_line != line) {
                        // Immediate local failure!
                        res_valid = false;
                        if (sc_fail_cnt < 15) sc_fail_cnt++;
                        u32 shift = std::min<u32>(sc_fail_cnt, 5u);
                        backoff_timer = std::min<u32>(cfg.local_backoff_cap, 1u << shift);
                        dec_backoff = false;
                        skid.pop_front();
                        set_lsu_resp(1, cur_tick);
                        cache_busy = true;
                    } else {
                        int w = find_line(line);
                        if (w >= 0 && (cache[line_set(line)][w].state == L1_E || cache[line_set(line)][w].state == L1_M)) {
                            // Local exclusive hit -> immediate success!
                            auto& ln = cache[line_set(line)][w];
                            write_bytes_to_line(ln.data, op.addr & 0xFu, op.wdata, 0xFu);
                            ln.state = L1_M;
                            ln.rrpv = 0;
                            res_valid = false;
                            sc_fail_cnt = 0;
                            backoff_timer = 0;
                            NocMsg cr{};
                            cr.type = MSG_CLEAR_RES;
                            cr.src = static_cast<u8>(cid);
                            cr.dst = 3;
                            cr.vc = VC_REQ;
                            cr.line = line;
                            async_reqs.push_back(cr);
                            skid.pop_front();
                            set_lsu_resp(0, cur_tick);
                            cache_busy = true;
                        } else {
                            // S->M upgrade (or rare miss) at directory
                            mshr = DemandMshr{};
                            mshr.valid = true;
                            mshr.is_sb_drain = false;
                            mshr.op = op;
                            mshr.line = line;
                            mshr.need_write = true;
                            mshr.is_upgrade = (w >= 0 && cache[line_set(line)][w].state == L1_S);
                            mshr.sent_req = false;
                            skid.pop_front();
                            cache_busy = true;
                        }
                    }
                }
            } else {
                // LDW / LDH: check store buffer first!
                u16 waddr = static_cast<u16>(op.addr & 0xFFFCu);
                u8 req_mask = (op.op == OP_LDH) ? static_cast<u8>(0x3u << (op.addr & 2u)) : 0xFu;
                int newest_ov = -1;
                for (int i = static_cast<int>(sb.size()) - 1; i >= 0; --i) {
                    if (sb[i].addr == waddr && (sb[i].byte_mask & req_mask) != 0) {
                        newest_ov = i;
                        break;
                    }
                }
                if (newest_ov >= 0) {
                    if ((sb[newest_ov].byte_mask & req_mask) == req_mask) {
                        // Single-entry full-coverage forwarding! (verified P37a, P38a, P38b!)
                        u32 val = sb[newest_ov].data;
                        if (op.op == OP_LDH) {
                            val = (val >> ((op.addr & 2u) * 8u)) & 0xFFFFu;
                        }
                        skid.pop_front();
                        set_lsu_resp(val, cur_tick);
                        cache_busy = true;
                    } else {
                        // Partial overlap: must wait for overlapping store(s) to drain!
                        // (fall through to allow background SB drain!)
                    }
                } else if (!mshr.valid) {
                    u16 line = op.addr >> 4;
                    int w = find_line(line);
                    if (w >= 0) {
                        auto& ln = cache[line_set(line)][w];
                        ln.rrpv = 0; // HP hit promotion
                        if (ln.pf_unused) {
                            ln.pf_unused = false;
                            pf_win_used++;
                        }
                        complete_lsu_load(op, ln.data, cur_tick);
                        skid.pop_front();
                        cache_busy = true;
                    } else if (pf_mshr.valid && pf_mshr.line == line && !pf_mshr.merged_demand) {
                        // Demand merge into active prefetch MSHR! (verified P50!)
                        pf_mshr.merged_demand = true;
                        pf_mshr.demand_op = op;
                        skid.pop_front();
                        cache_busy = true;
                    } else {
                        // Demand load miss!
                        int alloc_w = -1;
                        if (can_alloc_way_for_miss(line, alloc_w)) {
                            evict_way_now(line_set(line), static_cast<u32>(alloc_w));
                            mshr = DemandMshr{};
                            mshr.valid = true;
                            mshr.is_sb_drain = false;
                            mshr.op = op;
                            mshr.line = line;
                            mshr.pinned_way = static_cast<u32>(alloc_w);
                            mshr.has_pinned_way = true;
                            mshr.need_write = false;
                            mshr.is_upgrade = false;
                            mshr.sent_req = false;
                            skid.pop_front();
                            cache_busy = true;
                            // Train stride prefetcher on non-atomic demand miss!
                            train_prefetcher(line, cur_tick);
                        }
                    }
                }
            }
        }

        // 3e. Background SB drain if cache port free!
        if (!cache_busy && !sb.empty()) {
            try_sb_drain();
        }

        // 4. Decrement timers (only timers that were already >0 at tick start!)
        if (dec_backoff && backoff_timer > 0) backoff_timer--;
        if (dec_pf_cool && pf_cooldown > 0) pf_cooldown--;

        // 5. Offer outbound NoC VC_REQ message from this core (at most 1 per tick!)
        // Priority: Demand MSHR > Async RegRes/ClearRes > Dirty Victim PutM > Prefetch MSHR
        if (mshr.valid && !mshr.sent_req) {
            NocMsg req{};
            req.src = static_cast<u8>(cid);
            req.dst = 3;
            req.vc = VC_REQ;
            req.line = mshr.line;
            req.is_lrw = (!mshr.is_sb_drain && mshr.op.op == OP_LRW);
            req.is_scw = (!mshr.is_sb_drain && mshr.op.op == OP_SCW);
            req.urgent = (mshr.is_sb_drain && sb_urgent);
            if (mshr.is_upgrade) req.type = MSG_UPGRADE;
            else if (mshr.need_write) req.type = MSG_GETX;
            else req.type = MSG_GETS;
            if (noc.offer(req, cur_tick, cfg.noc_hop_latency)) {
                mshr.sent_req = true;
                return;
            }
        }
        if (!async_reqs.empty()) {
            if (noc.offer(async_reqs.front(), cur_tick, cfg.noc_hop_latency)) {
                async_reqs.pop_front();
                return;
            }
        }
        if (victim.valid && !victim.sent_putm) {
            NocMsg pm{};
            pm.type = MSG_PUTM;
            pm.src = static_cast<u8>(cid);
            pm.dst = 3;
            pm.vc = VC_REQ;
            pm.line = victim.line;
            pm.data = victim.data;
            pm.dirty_data = true;
            if (noc.offer(pm, cur_tick, cfg.noc_hop_latency)) {
                victim.sent_putm = true;
                return;
            }
        }
        if (pf_mshr.valid && !pf_mshr.sent_req && cur_tick >= pf_mshr.launch_tick) {
            NocMsg req{};
            req.type = MSG_PREFETCH;
            req.src = static_cast<u8>(cid);
            req.dst = 3;
            req.vc = VC_REQ;
            req.line = pf_mshr.line;
            req.is_prefetch = true;
            if (noc.offer(req, cur_tick, cfg.noc_hop_latency)) {
                pf_mshr.sent_req = true;
                record_pf_issue();
                return;
            }
        }
    }
};

// ============================================================================
// Core Pipeline (5 stages + E2 + Tournament BP + BTB + RAS)
// ============================================================================
struct PipeInst {
    bool valid = false;
    u16 pc = 0;
    u16 next_pc = 0;
    DecodedInst d{};
    u32 x = 0;
    u32 y = 0;
    u32 val = 0;
    u16 eff_addr = 0;
    bool ready = false;
    // Branch prediction snapshots
    bool pred_taken = false;
    u16 pred_pc = 0;
    u8 ghr_snap = 0;
    std::array<u16, 4> ras_snap{};
    u8 ras_top_snap = 0;
    u8 ras_depth_snap = 0;
};

struct Core {
    u32 cid;
    const std::array<u32, IMEM_WORDS>& imem;
    u32 imem_len;
    u32 ops_target;
    SharedDivider& div;
    PrivateCache& l1;

    std::array<u32, 16> regs{};
    u16 pc = 0;

    // Branch predictor
    u8 ghr = 0;
    std::array<u8, 64> bimodal{};
    std::array<u8, 256> gshare{};
    std::array<u8, 64> chooser{};
    struct BtbEntry {
        bool valid = false;
        u8 tag = 0;
        u16 target = 0;
        u8 type = 0; // 0=BR, 1=JMP, 2=CALL, 3=RET
    };
    std::array<BtbEntry, 16> btb{};
    std::array<u16, 4> ras{};
    u8 ras_top = 0;
    u8 ras_depth = 0;

    PipeInst if_id{}, id_ex{}, ex_mem{}, mem_wb{};
    bool div_waiting = false;
    bool mem_waiting = false;

    u32 retired = 0;
    u32 ticks = 0;
    u32 last_ckpt_tick = 0;
    bool done = false;
    bool exec_error = false;
    std::vector<Checkpoint> ckpts;

    Core(u32 id, const std::array<u32, IMEM_WORDS>& im, u32 ilen, u32 ops,
         SharedDivider& d, PrivateCache& c)
        : cid(id), imem(im), imem_len(ilen), ops_target(ops), div(d), l1(c) {
        regs.fill(0);
        regs[15] = cid;
        bimodal.fill(1);
        gshare.fill(1);
        chooser.fill(2);
    }

    u32 read_reg(u8 r) const {
        if (r == 0) return 0;
        if (r == 15) return cid;
        return regs[r];
    }

    u32 alu_exec(const DecodedInst& d, u32 x, u32 y, u16 ipc) const {
        switch (d.op) {
            case OP_ADD:    return x + y;
            case OP_SUB:    return x - y;
            case OP_AND:    return x & y;
            case OP_OR:     return x | y;
            case OP_XOR:    return x ^ y;
            case OP_SLT:    return (static_cast<i32>(x) < static_cast<i32>(y)) ? 1u : 0u;
            case OP_SHADD:  return (x << 2) + y;
            case OP_ROTXOR: return ((x >> 7) | (x << 25)) ^ y;
            case OP_MUL16:  return (x & 0xFFFFu) * (y & 0xFFFFu);
            case OP_SRLV:   return x >> (y & 31u);
            case OP_ADDI:   return x + static_cast<u32>(d.imm);
            case OP_LUI:    return static_cast<u32>(d.imm & 0xFFFF) << 16;
            case OP_CALL:   return static_cast<u32>((ipc + 1u) & 0x3FFu);
            default:        return 0;
        }
    }

    void step(u32 cur_tick) {
        if (done || exec_error) return;
        ticks++;

        // 1. WB stage
        if (mem_wb.valid) {
            u8 rd = dest_reg(mem_wb.d);
            if (rd != 0) regs[rd] = mem_wb.val;
            retired++;
            if ((retired % 128u) == 0) {
                Checkpoint ck{};
                ck.core = cid;
                ck.idx = (retired / 128u) - 1u;
                ck.dt = ticks - last_ckpt_tick;
                last_ckpt_tick = ticks;
                ck.digest = Simulator::reg_digest(regs, mem_wb.next_pc);
                ckpts.push_back(ck);
            }
            if (retired == ops_target) {
                done = true;
                // Clear younger in-flight requests from divider so stopped core doesn't interfere
                if (div_waiting) {
                    div.req[cid].valid = false;
                    div.resp_valid[cid] = false;
                    div_waiting = false;
                }
                return;
            }
        }

        // 2. M / E2 stage
        bool stall_mem = false;
        PipeInst next_mem_wb{};
        if (ex_mem.valid) {
            PipeInst e = ex_mem;
            if (is_complex(e.d.op)) {
                e.val = alu_exec(e.d, e.x, e.y, e.pc);
                e.ready = true;
                next_mem_wb = e;
            } else if (is_mem(e.d.op)) {
                if (!mem_waiting) {
                    if (l1.can_accept_lsu()) {
                        LsuOp lop{};
                        lop.op = e.d.op;
                        lop.addr = e.eff_addr;
                        lop.wdata = e.y;
                        l1.offer_lsu(lop, cur_tick);
                        mem_waiting = true;
                    }
                    stall_mem = true;
                } else {
                    if (l1.lsu_resp_valid && l1.lsu_resp_tick <= cur_tick) {
                        e.val = l1.lsu_resp_data;
                        l1.lsu_resp_valid = false;
                        e.ready = true;
                        mem_waiting = false;
                        next_mem_wb = e;
                    } else {
                        stall_mem = true;
                    }
                }
            } else {
                next_mem_wb = e;
            }
        }

        // 3. E1 stage (frozen if M stalls! Verified P39e!)
        bool redirect = false;
        u16 redirect_pc = 0;
        bool stall_ex = false;
        PipeInst next_ex_mem{};

        if (stall_mem) {
            next_ex_mem = ex_mem;
            stall_ex = true;
        } else if (id_ex.valid) {
            PipeInst e = id_ex;
            u8 op = e.d.op;

            auto get_op = [&](u8 r) -> u32 {
                if (r == 0) return 0;
                if (r == 15) return cid;
                if (ex_mem.valid && dest_reg(ex_mem.d) == r && ex_mem.ready) return ex_mem.val;
                if (mem_wb.valid && dest_reg(mem_wb.d) == r) return mem_wb.val;
                return read_reg(r);
            };

            if (is_div(op)) {
                if (retired + (ex_mem.valid ? 1u : 0u) >= ops_target) {
                    // Younger than the N-th instruction (ex_mem is guaranteed to retire) -> do not issue to shared divider!
                    stall_ex = true;
                } else if (!div_waiting) {
                    u8 ra, rb;
                    src_regs(e.d, ra, rb);
                    u32 x = get_op(ra);
                    u32 y = get_op(rb);
                    id_ex.x = x;
                    id_ex.y = y;
                    div.req[cid] = {true, x, y, op};
                    div_waiting = true;
                    stall_ex = true;
                } else if (div.resp_valid[cid]) {
                    e.val = div.resp_val[cid];
                    div.resp_valid[cid] = false;
                    e.ready = true;
                    e.next_pc = static_cast<u16>((e.pc + 1u) & 0x3FFu);
                    div_waiting = false;
                    next_ex_mem = e;
                } else {
                    stall_ex = true;
                }
            } else {
                u8 ra, rb;
                src_regs(e.d, ra, rb);
                u32 x = get_op(ra);
                u32 y = get_op(rb);
                e.x = x;
                e.y = y;
                if (is_complex(op)) {
                    e.ready = false;
                    e.val = 0;
                } else if (is_mem(op)) {
                    u32 ea = (x + static_cast<u32>(e.d.imm)) & 0xFFFFu;
                    if (op == OP_LDH || op == OP_STH) ea &= 0xFFFEu;
                    else if (op != OP_FENCE) ea &= 0xFFFCu;
                    e.eff_addr = static_cast<u16>(ea);
                    e.ready = !is_load_like(op);
                    e.val = 0;
                } else {
                    e.val = alu_exec(e.d, x, y, e.pc);
                    e.ready = true;
                }

                bool actual_taken = false;
                u16 actual_target = static_cast<u16>((e.pc + 1u) & 0x3FFu);
                if (op == OP_BEQ) {
                    actual_taken = (x == y);
                    if (actual_taken) actual_target = e.d.target;
                } else if (op == OP_BNE) {
                    actual_taken = (x != y);
                    if (actual_taken) actual_target = e.d.target;
                } else if (op == OP_BLTU) {
                    actual_taken = (x < y);
                    if (actual_taken) actual_target = e.d.target;
                } else if (op == OP_JMP || op == OP_CALL) {
                    actual_taken = true;
                    actual_target = e.d.target;
                } else if (op == OP_RET) {
                    actual_taken = true;
                    actual_target = static_cast<u16>(x & 0x3FFu);
                }
                e.next_pc = actual_target;

                if (is_ctrl(op)) {
                    u16 ipc = e.pc;
                    if (is_cond_br(op)) {
                        u8 gs = e.ghr_snap;
                        u32 bidx = ipc & 0x3Fu;
                        u32 gidx = (ipc & 0xFFu) ^ gs;
                        u32 cidx = gs & 0x3Fu;
                        bool bpred = bimodal[bidx] >= 2;
                        bool gpred = gshare[gidx] >= 2;
                        if (actual_taken) {
                            if (bimodal[bidx] < 3) bimodal[bidx]++;
                            if (gshare[gidx] < 3) gshare[gidx]++;
                        } else {
                            if (bimodal[bidx] > 0) bimodal[bidx]--;
                            if (gshare[gidx] > 0) gshare[gidx]--;
                        }
                        if (bpred != gpred) {
                            if (gpred == actual_taken) {
                                if (chooser[cidx] < 3) chooser[cidx]++;
                            } else {
                                if (chooser[cidx] > 0) chooser[cidx]--;
                            }
                        }
                        if (actual_taken) {
                            btb[ipc & 0xFu] = {true, static_cast<u8>((ipc >> 4) & 0x3Fu), actual_target, 0};
                        }
                    } else if (op == OP_JMP) {
                        btb[ipc & 0xFu] = {true, static_cast<u8>((ipc >> 4) & 0x3Fu), actual_target, 1};
                    } else if (op == OP_CALL) {
                        btb[ipc & 0xFu] = {true, static_cast<u8>((ipc >> 4) & 0x3Fu), actual_target, 2};
                    } else if (op == OP_RET) {
                        btb[ipc & 0xFu] = {true, static_cast<u8>((ipc >> 4) & 0x3Fu), actual_target, 3};
                    }

                    if (e.pred_pc != actual_target || e.pred_taken != actual_taken) {
                        redirect = true;
                        redirect_pc = actual_target;
                        ghr = e.ghr_snap;
                        if (is_cond_br(op)) {
                            ghr = static_cast<u8>(((ghr << 1) | (actual_taken ? 1u : 0u)) & 0xFFu);
                        }
                        ras = e.ras_snap;
                        ras_top = e.ras_top_snap;
                        ras_depth = e.ras_depth_snap;
                        if (op == OP_CALL) {
                            ras[ras_top] = static_cast<u16>((ipc + 1u) & 0x3FFu);
                            ras_top = static_cast<u8>((ras_top + 1u) & 3u);
                            if (ras_depth < 4) ras_depth++;
                        } else if (op == OP_RET) {
                            if (ras_depth > 0) {
                                ras_top = static_cast<u8>((ras_top + 3u) & 3u);
                                ras_depth--;
                            }
                        }
                    }
                }
                next_ex_mem = e;
            }
        }

        // 4. Decode stage (with scoreboard hazard check)
        bool stall_decode = false;
        PipeInst next_id_ex{};
        if (stall_ex) {
            next_id_ex = id_ex;
            stall_decode = true;
        } else if (!redirect && if_id.valid) {
            PipeInst d = if_id;
            u8 ra, rb;
            src_regs(d.d, ra, rb);
            auto hazard = [&](u8 r) -> bool {
                if (r == 0 || r == 15) return false;
                if (next_ex_mem.valid && dest_reg(next_ex_mem.d) == r && !next_ex_mem.ready) return true;
                return false;
            };
            if (hazard(ra) || hazard(rb)) {
                stall_decode = true;
            } else {
                d.x = read_reg(ra);
                d.y = read_reg(rb);
                next_id_ex = d;
            }
        }

        // 5. Fetch stage
        PipeInst next_if_id{};
        if (redirect) {
            next_if_id.valid = false;
            next_id_ex.valid = false;
            pc = redirect_pc;
        } else if (stall_decode) {
            next_if_id = if_id;
        } else {
            if (pc < imem_len) {
                u16 ipc = pc;
                DecodedInst di = decode_word(imem[ipc]);
                u8 gs = ghr;
                auto rs = ras;
                u8 rt = ras_top;
                u8 rd = ras_depth;

                const auto& be = btb[ipc & 0xFu];
                bool bhit = be.valid && be.tag == static_cast<u8>((ipc >> 4) & 0x3Fu);
                bool ptaken = false;
                u16 ppc = static_cast<u16>((ipc + 1u) & 0x3FFu);

                if (bhit) {
                    if (be.type == 0) {
                        bool bpred = bimodal[ipc & 0x3Fu] >= 2;
                        bool gpred = gshare[(ipc & 0xFFu) ^ ghr] >= 2;
                        bool use_g = chooser[ghr & 0x3Fu] >= 2;
                        if (use_g ? gpred : bpred) {
                            ptaken = true;
                            ppc = be.target;
                        }
                    } else if (be.type == 1) {
                        ptaken = true;
                        ppc = be.target;
                    } else if (be.type == 2) {
                        ptaken = true;
                        ppc = be.target;
                        ras[ras_top] = static_cast<u16>((ipc + 1u) & 0x3FFu);
                        ras_top = static_cast<u8>((ras_top + 1u) & 3u);
                        if (ras_depth < 4) ras_depth++;
                    } else if (be.type == 3) {
                        if (ras_depth > 0) {
                            ras_top = static_cast<u8>((ras_top + 3u) & 3u);
                            ras_depth--;
                            ptaken = true;
                            ppc = ras[ras_top];
                        }
                    }
                }

                if (is_cond_br(di.op)) {
                    ghr = static_cast<u8>(((ghr << 1) | ((bhit && be.type == 0 && ptaken) ? 1u : 0u)) & 0xFFu);
                }

                next_if_id.valid = true;
                next_if_id.pc = ipc;
                next_if_id.d = di;
                next_if_id.pred_taken = ptaken;
                next_if_id.pred_pc = ppc;
                next_if_id.ghr_snap = gs;
                next_if_id.ras_snap = rs;
                next_if_id.ras_top_snap = rt;
                next_if_id.ras_depth_snap = rd;
                pc = ppc;
            } else {
                // Only an execution error if we actually try to retire past stream (pipeline empty and not done)
                next_if_id.valid = false;
            }
        }

        if_id = next_if_id;
        id_ex = next_id_ex;
        ex_mem = next_ex_mem;
        mem_wb = next_mem_wb;

        if (!if_id.valid && !id_ex.valid && !ex_mem.valid && !mem_wb.valid && !done && pc >= imem_len) {
            exec_error = true;
        }
    }
};

} // namespace

// ============================================================================
// Simulator public methods
// ============================================================================
Simulator::Simulator() {
    reset_images();
}

void Simulator::reset_images() {
    for (auto& im : imem) im.fill(0);
    imem_len.fill(0);
    init_mem.fill(0);
}

u32 Simulator::crc32(const u8* data, size_t len) {
    u32 acc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        acc ^= static_cast<u32>(data[i]);
        for (int b = 0; b < 8; ++b) {
            if (acc & 1u) acc = (acc >> 1) ^ 0xEDB88320u;
            else acc >>= 1;
        }
    }
    return acc ^ 0xFFFFFFFFu;
}

u32 Simulator::reg_digest(const std::array<u32, 16>& regs, u32 next_pc) {
    u8 buf[60];
    for (u32 r = 1; r <= 14; ++r) {
        u32 v = regs[r];
        u32 o = (r - 1u) * 4u;
        buf[o + 0] = static_cast<u8>(v & 0xFFu);
        buf[o + 1] = static_cast<u8>((v >> 8) & 0xFFu);
        buf[o + 2] = static_cast<u8>((v >> 16) & 0xFFu);
        buf[o + 3] = static_cast<u8>((v >> 24) & 0xFFu);
    }
    u32 npc = next_pc & 0x3FFu;
    buf[56] = static_cast<u8>(npc & 0xFFu);
    buf[57] = static_cast<u8>((npc >> 8) & 0xFFu);
    buf[58] = static_cast<u8>((npc >> 16) & 0xFFu);
    buf[59] = static_cast<u8>((npc >> 24) & 0xFFu);
    return crc32(buf, 60);
}

RunResult Simulator::run() {
    RunResult res{};
    if (ops_target == 0 || ops_target > 4096 || (ops_target % 128u) != 0 || run_cap == 0) {
        res.error = true;
        return res;
    }

    SharedDivider div{};
    Interconnect noc{};
    MemoryController mc(cfg, init_mem);
    SharedL2Dir l2(cfg, noc, mc);
    std::array<PrivateCache, NUM_CORES> l1s = {
        PrivateCache(0, cfg, noc),
        PrivateCache(1, cfg, noc),
        PrivateCache(2, cfg, noc),
    };
    std::array<Core, NUM_CORES> cores = {
        Core(0, imem[0], imem_len[0], ops_target, div, l1s[0]),
        Core(1, imem[1], imem_len[1], ops_target, div, l1s[1]),
        Core(2, imem[2], imem_len[2], ops_target, div, l1s[2]),
    };

    for (u32 tick = 1; tick <= run_cap; ++tick) {
        noc.begin_tick();

        // Step memory hierarchy + cores + divider (cores before div so retired==N clears div req before grant!)
        mc.step(tick);
        l2.step(tick);
        for (u32 c = 0; c < NUM_CORES; ++c) l1s[c].step(tick);
        noc.step(tick);
        for (u32 c = 0; c < NUM_CORES; ++c) cores[c].step(tick);
        div.step();

        if (cores[0].exec_error || cores[1].exec_error || cores[2].exec_error) {
            res.error = true;
            return res;
        }
        if (cores[0].done && cores[1].done && cores[2].done) {
            res.ok = true;
            res.timeout = false;
            for (u32 c = 0; c < NUM_CORES; ++c) {
                res.totals[c] = cores[c].ticks;
                for (const auto& ck : cores[c].ckpts) res.ckpts.push_back(ck);
            }
            res.elapsed_ticks = std::max({res.totals[0], res.totals[1], res.totals[2]});

            // Coherently drain dirty state into final memory image!
            std::array<u8, MEM_BYTES> final_mem = mc.dram;
            // 1. In-flight MC writes
            for (const auto& qe : mc.queue) {
                if (qe.req.is_write) {
                    std::memcpy(final_mem.data() + static_cast<u32>(qe.req.line) * LINE_BYTES,
                                qe.req.data.data(), LINE_BYTES);
                }
            }
            for (const auto& sr : mc.req_skid) {
                if (sr.is_write) {
                    std::memcpy(final_mem.data() + static_cast<u32>(sr.line) * LINE_BYTES,
                                sr.data.data(), LINE_BYTES);
                }
            }
            // 2. WBB ready dirty entries
            for (const auto& we : l2.wbb) {
                if (we.valid && we.ready) {
                    std::memcpy(final_mem.data() + static_cast<u32>(we.line) * LINE_BYTES,
                                we.data.data(), LINE_BYTES);
                }
            }
            // 3. Dirty L2 lines
            for (u32 s = 0; s < SharedL2Dir::SETS; ++s) {
                for (u32 w = 0; w < SharedL2Dir::WAYS; ++w) {
                    const auto& ln = l2.cache[s][w];
                    if (ln.valid && ln.dirty) {
                        u32 line = (static_cast<u32>(ln.tag) << 6) | s;
                        std::memcpy(final_mem.data() + line * LINE_BYTES, ln.data.data(), LINE_BYTES);
                    }
                }
            }
            // 4. In-flight PutM / dirty FwdResp / InvAck messages in NoC
            auto apply_msg = [&](const NocMsg& m) {
                if (m.dirty_data && (m.type == MSG_PUTM || m.type == MSG_FWD_RESP || m.type == MSG_INV_ACK)) {
                    std::memcpy(final_mem.data() + static_cast<u32>(m.line) * LINE_BYTES,
                                m.data.data(), LINE_BYTES);
                }
            };
            for (u32 s = 0; s < 4; ++s) {
                for (u32 d = 0; d < 4; ++d) {
                    for (u32 v = 0; v < 3; ++v) {
                        for (const auto& qm : noc.outq[s][d][v]) apply_msg(qm.msg);
                    }
                }
                for (u32 v = 0; v < 3; ++v) {
                    for (const auto& m : noc.rxfifo[s][v]) apply_msg(m);
                }
            }
            for (u32 c = 0; c < NUM_CORES; ++c) {
                for (const auto& sr : l1s[c].snoop_resps) apply_msg(sr.msg);
            }
            for (const auto& pe : l2.pending) {
                if (pe.valid) apply_msg(pe.msg);
            }
            // 5. Dirty victim latches & dirty private L1D lines
            for (u32 c = 0; c < NUM_CORES; ++c) {
                if (l1s[c].victim.valid) {
                    std::memcpy(final_mem.data() + static_cast<u32>(l1s[c].victim.line) * LINE_BYTES,
                                l1s[c].victim.data.data(), LINE_BYTES);
                }
                for (u32 s = 0; s < PrivateCache::SETS; ++s) {
                    for (u32 w = 0; w < PrivateCache::WAYS; ++w) {
                        const auto& ln = l1s[c].cache[s][w];
                        if (ln.state == L1_M) {
                            u32 line = (static_cast<u32>(ln.tag) << 4) | s;
                            std::memcpy(final_mem.data() + line * LINE_BYTES, ln.data.data(), LINE_BYTES);
                        }
                    }
                }
            }
            // 6. Store buffers (in age order per core!)
            for (u32 c = 0; c < NUM_CORES; ++c) {
                for (const auto& se : l1s[c].sb) {
                    for (u32 j = 0; j < 4; ++j) {
                        if (se.byte_mask & (1u << j)) {
                            final_mem[se.addr + j] = static_cast<u8>((se.data >> (8u * j)) & 0xFFu);
                        }
                    }
                }
            }
            res.mem_crc = crc32(final_mem.data(), MEM_BYTES);
            return res;
        }
    }

    // Timeout reached
    res.ok = false;
    res.timeout = true;
    res.elapsed_ticks = run_cap;
    for (u32 c = 0; c < NUM_CORES; ++c) {
        for (const auto& ck : cores[c].ckpts) res.ckpts.push_back(ck);
    }
    return res;
}

} // namespace devsim
