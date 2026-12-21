#include "device_vp.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <optional>
#include <queue>
#include <set>
#include <utility>
#include <vector>

namespace {
using u32 = std::uint32_t;
using u64 = std::uint64_t;
constexpr int NC = 3;
constexpr int IMEM = 1024;
constexpr int MEMSZ = 65536;
constexpr int LINESZ = 16;
constexpr int NLINES = MEMSZ / LINESZ;

u32 crc32_update(u32 crc, const unsigned char* p, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        crc ^= p[i];
        for (int k = 0; k < 8; ++k) {
            u32 m = static_cast<u32>(-static_cast<std::int32_t>(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & m);
        }
    }
    return crc;
}
u32 crc_bytes(const std::vector<unsigned char>& v) {
    return crc32_update(0xFFFFFFFFu, v.data(), v.size()) ^ 0xFFFFFFFFu;
}
u32 crc_mem(const std::array<unsigned char, MEMSZ>& v) {
    return crc32_update(0xFFFFFFFFu, v.data(), v.size()) ^ 0xFFFFFFFFu;
}
int bitlen32(u32 x) { int n = 0; while (x) { ++n; x >>= 1; } return n; }
std::int32_t sext12(u32 w) {
    u32 v = w & 0xFFFu;
    return (v & 0x800u) ? static_cast<std::int32_t>(v) - 4096 : static_cast<std::int32_t>(v);
}

// Preloaded images / config / results
std::array<std::array<u32, IMEM>, NC> g_imem{};
std::array<int, NC> g_imem_len{};
std::array<unsigned char, MEMSZ> g_init_mem{};
u32 g_target = 0;
u32 g_cap = 300000;
struct Rec { int core = 0; int idx = 0; u32 dt = 0; u32 digest = 0; };
std::vector<Rec> g_records;
std::array<u32, NC> g_totals{};
u32 g_mem_crc = 0;
int g_status = 0; //1 done 2 timeout
u64 g_elapsed = 0;

// ---------------- Simulation state ----------------
struct RasState {
    std::array<std::uint16_t, 4> v{};
    int top = 0; // index next push? we maintain stack logical: top points to most recent if depth>0 handling below
    int depth = 0;
};
void ras_push(RasState& r, std::uint16_t x) {
    // circular: advance then store? Logical stack semantics only matter up to depth behaviour on overflow.
    // Implement as circular buffer where top is index of newest.
    if (r.depth == 0) { r.top = 0; r.v[0] = x; r.depth = 1; return; }
    r.top = (r.top + 1) & 3;
    r.v[static_cast<std::size_t>(r.top)] = x;
    if (r.depth < 4) ++r.depth;
}
std::uint16_t ras_top(const RasState& r) { return r.v[static_cast<std::size_t>(r.top)]; }
void ras_pop(RasState& r) {
    if (r.depth == 0) return;
    --r.depth;
    if (r.depth > 0) r.top = (r.top + 3) & 3;
}

struct Instr {
    bool valid = false;
    int core = 0;
    std::uint16_t pc = 0;
    u32 word = 0;
    int op = 0;
    int dest = -1;
    int src[2] = {-1, -1};
    u32 srcval[2] = {0, 0};
    u32 result = 0;
    bool result_ready_val = false; // value known (for load at fill time)
    std::uint16_t predicted_next = 0;
    std::uint16_t actual_next = 0;
    bool btb_hit = false;
    int btb_type = -1; //0 branch 1 jump 2 call 3 ret (our encoding)
    bool dir_pred = false;
    bool bim_pred = false;
    bool g_pred = false;
    bool choose_global = false;
    std::uint8_t ghr_before = 0;
    RasState ras_before{};
    bool fetched_as_branch = false;
    bool resolved = false;
    bool mispredict = false;
    bool entered_e = false;
    bool entered_m = false;
    bool mem_started = false;
    bool lookup_done = false;
    int e_entry = -1;
    int m_entry = -1;
    int m_exit = -1; // first cycle in W (can leave M at end of m_exit-1)
    int e_exit = -1; // first cycle in M
    bool div_requested = false;
    bool div_granted = false;
    int div_service = 0;
    u32 eff_addr = 0;
    u32 store_data = 0;
    int line = 0;
    bool offstream = false;
    bool beyond = false;
};

struct L1Line {
    bool valid = false;
    int tag = -1; // line >>4 (addr[15:8])
    int state = 0; //0 I 1 S 2 E 3 M
    int rrpv = 0;
    bool prefetched = false;
    bool prefetch_used = false;
};
struct L2Line {
    bool valid = false;
    int tag = -1; // line>>6
    bool dirty = false;
    unsigned sharers = 0;
    int owner = -1; // core owner if in M/E in a private cache, -1 if L2 itself / shared
    int rrpv = 0;
    bool referenced = false;
};
struct StoreEnt {
    u32 addr = 0;
    u32 data = 0;
    unsigned mask = 0; // byte mask within word-aligned? store addr aligned word/half; store bytes absolute: addr is byte addr, size 4 or2
    int size = 4;
    int line = 0;
    int post_time = 0;
    bool draining = false;
    bool slot_counted = true;
    bool was_miss = false;
    int drain_done = -1;
    std::uint64_t seq = 0;
};
struct PendingFill {
    int core = 0;
    int line = 0;
    int fill_time = 0;
    bool prefetch = false;
    bool done = false;
    bool is_write = false;
};
struct Event {
    int time = 0;
    std::uint64_t seq = 0;
    int kind = 0; //0 install L1 fill,1 store drain complete,2 invalidate line core,3 prefetch fill install
    int core = 0;
    int line = 0;
    int state = 1;
    std::uint64_t aux = 0; // store seq
    bool prefetched = false;
    u32 addr = 0;
    u32 data = 0;
};
struct EventCmp {
    bool operator()(const Event& a, const Event& b) const {
        if (a.time != b.time) return a.time > b.time;
        return a.seq > b.seq;
    }
};

struct CoreSim {
    int id = 0;
    std::array<u32, 16> regs{};
    u32 pending_val[16] = {};
    bool finished = false;
    bool faulted = false;
    int retired = 0;
    int last_ckpt_time = 0;
    u32 total = 0;
    std::uint16_t fetch_pc = 0;
    // stages F D E M W
    std::optional<Instr> st[5];
    // predictor
    std::uint8_t ghr = 0;
    std::array<std::uint8_t, 64> bim{};
    std::array<std::uint8_t, 256> gtab{};
    std::array<std::uint8_t, 64> chooser{};
    struct Btb { bool valid = false; int tag = -1; std::uint16_t target = 0; int type = 0; };
    std::array<Btb, 16> btb{};
    RasState ras{};
    // caches: sets 16 ways4
    L1Line l1[16][4];
    std::deque<StoreEnt> sbuf;
    bool drain_active = false;
    std::uint64_t drain_issue_seq = 0;
    int sbuf_empty_since = -1000000;
    std::uint64_t next_store_seq = 1;
    // reservation
    bool resv_valid = false;
    int resv_line = -1;
    // stride predictor entries
    struct StreamEnt { bool valid = false; int last = 0; int stride = 0; int conf = 0; int rrpv = 0; };
    std::array<StreamEnt, 4> streams{};
    int stream_victim = 0;
    // prefetch statistics placeholder
    int pf_window = 0; int pf_issued_hist = 0; int pf_used_hist = 0; int pf_cooldown_until = -1;
    int pf_degree = 1; int pf_second = -1;
    int victim_free = 0;
    int miss_free = 0;
    bool drain_retry_scheduled = false;
    bool defer_pf_install = false;
    std::vector<std::pair<int,int>> deferred_pf;
};

std::array<CoreSim, NC> C;
L2Line L2C[64][4];
std::array<unsigned char, MEMSZ> MEM;
int NOW = 0;
std::priority_queue<Event, std::vector<Event>, EventCmp> EQ;
std::uint64_t g_seq = 1;
std::vector<PendingFill> pending_fills;
// directory / memory resource bookkeeping
std::array<int, NLINES> line_free_at{}; // next order time for same line coherence transaction (data ready at dir)
std::array<int, NLINES> line_txn_done{}; // when current txn fully completes (requester M exit approx)
int dram_bus_free = 0;
std::array<int, 4> bank_open_row{};
std::array<int, 4> bank_last_act{};
std::array<int, 4> bank_busy_until{};
std::array<int, 4> bank_ready{};
std::array<int, 4> refresh_next_event{};
std::array<int, 4> refresh_debt{};
std::array<int, 4> refresh_oldest{};
int l2_xfer_free = 0; // shared L2->L1 transfer/responses server end time (simple)
std::array<int, 4> dir_rec_free{};
int dir_free = 0;
// divider
std::array<int, NLINES> line_write_free{};
int div_busy_until = 0;
int div_owner = -1;
int div_cursor = 1;
std::array<int, NC> div_balance{}; // least attained service for now
// directory reservations
bool dir_resv_valid[NC] = {};
int dir_resv_line[NC] = {};

int l1_set_of(int line) { return line & 15; }
int l1_tag_of(int line) { return line >> 4; }
int l2_set_of(int line) { return line & 63; }
int l2_tag_of(int line) { return line >> 6; }
int bank_of_line(int line) { return line & 3; }
int row_of_line(int line) { return line >> 6; }

void push_event(Event e) { e.seq = g_seq++; EQ.push(e); }

L1Line* l1_find(int core, int line) {
    int s = l1_set_of(line), t = l1_tag_of(line);
    for (int w = 0; w < 4; ++w) if (C[core].l1[s][w].valid && C[core].l1[s][w].tag == t) return &C[core].l1[s][w];
    return nullptr;
}
L2Line* l2_find(int line) {
    int s = l2_set_of(line), t = l2_tag_of(line);
    for (int w = 0; w < 4; ++w) if (L2C[s][w].valid && L2C[s][w].tag == t) return &L2C[s][w];
    return nullptr;
}
void l2_evict_way(int s, int w);
L2Line* l2_allocate(int line) {
    if (auto* p = l2_find(line)) return p;
    int s = l2_set_of(line);
    int way = -1;
    for (int w = 0; w < 4; ++w) if (!L2C[s][w].valid) { way = w; break; }
    if (way < 0) {
        // SRRIP-ish: find rrpv==3, else increment all
        for (;;) {
            for (int w = 0; w < 4; ++w) if (L2C[s][w].rrpv >= 3) { way = w; break; }
            if (way >= 0) break;
            for (int w = 0; w < 4; ++w) L2C[s][w].rrpv++;
        }
        l2_evict_way(s, way);
    }
    L2Line& L = L2C[s][way];
    L.valid = true; L.tag = l2_tag_of(line); L.dirty = false; L.sharers = 0; L.owner = -1; L.rrpv = 2; L.referenced = false;
    return &L;
}
void invalidate_l1_line(int core, int line, bool break_resv = true) {
    if (auto* p = l1_find(core, line)) { p->valid = false; p->state = 0; }
    if (break_resv && C[core].resv_valid && C[core].resv_line == line) {
        C[core].resv_valid = false; dir_resv_valid[core] = false;
    }
}
void l2_evict_way(int s, int w) {
    L2Line& L = L2C[s][w];
    if (!L.valid) return;
    int line = (L.tag << 6) | s;
    // inclusive: invalidate private copies (data already in global MEM if dirty owner wrote it)
    for (int c = 0; c < NC; ++c) invalidate_l1_line(c, line);
    L.valid = false; L.sharers = 0; L.owner = -1; L.dirty = false;
}
int l1_victim_way(CoreSim& cs, int set) {
    for (int w = 0; w < 4; ++w) if (!cs.l1[set][w].valid) return w;
    for (;;) {
        for (int w = 0; w < 4; ++w) if (cs.l1[set][w].rrpv >= 3) return w;
        for (int w = 0; w < 4; ++w) cs.l1[set][w].rrpv++;
    }
}
void l1_install(int core, int line, int state, bool prefetched) {
    CoreSim& cs = C[core];
    if (prefetched) {
        for (int c = 0; c < NC; ++c) if (c != core) {
            if (auto* pl = l1_find(c, line)) if (pl->state == 3) pl->state = 1;
        }
        if (auto* l2 = l2_find(line)) if (l2->owner >= 0 && l2->owner != core) l2->owner = -1;
    }
    if (auto* p = l1_find(core, line)) {
        // upgrade state if stronger
        if (state > p->state) p->state = state;
        if (prefetched && p->state == state) { /* already present */ }
        return;
    }
    int s = l1_set_of(line);
    int w = l1_victim_way(cs, s);
    L1Line& old = cs.l1[s][w];
    if (old.valid) {
        int oldline = (old.tag << 4) | s;
        if (old.state == 3) {
            // dirty eviction to L2: L2 becomes dirty, owner cleared, sharer bit removed for this core
            if (auto* l2 = l2_find(oldline)) {
                l2->dirty = true;
                l2->sharers &= ~(1u << core);
                if (l2->owner == core) l2->owner = -1;
            }
        } else {
            // clean silent eviction: directory sharer bit intentionally retained
        }
        if (cs.resv_valid && cs.resv_line == oldline) { cs.resv_valid = false; dir_resv_valid[core] = false; }
    }
    old.valid = true; old.tag = l1_tag_of(line); old.state = state;
    old.rrpv = prefetched ? 3 : 2;
    old.prefetched = prefetched; old.prefetch_used = false;
}

// Memory bytes helpers (global coherent image)
void write_mem_bytes(u32 a, u32 data, int size) {
    for (int i = 0; i < size; ++i) MEM[a + static_cast<u32>(i)] = static_cast<unsigned char>((data >> (8*i)) & 0xFF);
}
// Apply store-buffer overlay of a core for a load. Returns byte from newest covering store or -1.
int sbuf_byte(const CoreSim& cs, u32 addr) {
    for (auto it = cs.sbuf.rbegin(); it != cs.sbuf.rend(); ++it) {
        if (addr >= it->addr && addr < it->addr + static_cast<u32>(it->size)) {
            int off = static_cast<int>(addr - it->addr);
            return static_cast<int>((it->data >> (8*off)) & 0xFF);
        }
    }
    return -1;
}
bool sbuf_covers(const CoreSim& cs, u32 addr, int size) {
    for (int i = 0; i < size; ++i) if (sbuf_byte(cs, addr + static_cast<u32>(i)) < 0) return false;
    return true;
}
bool sbuf_any_overlap(const CoreSim& cs, u32 addr, int size) {
    for (int i = 0; i < size; ++i) if (sbuf_byte(cs, addr + static_cast<u32>(i)) >= 0) return true;
    return false;
}
u32 load_value_with_sbuf(const CoreSim& cs, u32 addr, int size) {
    u32 v = 0;
    for (int i = 0; i < size; ++i) {
        int b = sbuf_byte(cs, addr + static_cast<u32>(i));
        unsigned char byte = (b >= 0) ? static_cast<unsigned char>(b) : MEM[addr + static_cast<u32>(i)];
        v |= u32(byte) << (8*i);
    }
    return v;
}
struct PendingWrite { u32 addr; u32 data; int size; int time; int core; };
std::vector<PendingWrite> pending_writes;
// Value of a load whose data is supplied at sample_time: own buffer overlay plus any
// peer writes already ordered to complete by then.
u32 load_value_at(const CoreSim& cs, u32 addr, int size, int sample_time) {
    u32 v = 0;
    for (int i = 0; i < size; ++i) {
        u32 a = addr + static_cast<u32>(i);
        int b = sbuf_byte(cs, a);
        unsigned char byte;
        if (b >= 0) byte = static_cast<unsigned char>(b);
        else {
            int best_t = -1; int best_b = -1;
            for (int c = 0; c < NC; ++c) {
                if (c == cs.id) continue;
                for (auto& e : C[c].sbuf) {
                    if (e.drain_done < 0 || e.drain_done > sample_time) continue;
                    if (a >= e.addr && a < e.addr + static_cast<u32>(e.size)) {
                        if (e.drain_done >= best_t) { best_t = e.drain_done; best_b = static_cast<int>((e.data >> (8 * static_cast<int>(a - e.addr))) & 0xFF); }
                    }
                }
            }
            for (auto& w : pending_writes) {
                if (w.core == cs.id || w.time > sample_time) continue;
                if (a >= w.addr && a < w.addr + static_cast<u32>(w.size)) {
                    if (w.time >= best_t) { best_t = w.time; best_b = static_cast<int>((w.data >> (8 * static_cast<int>(a - w.addr))) & 0xFF); }
                }
            }
            byte = (best_b >= 0) ? static_cast<unsigned char>(best_b) : MEM[a];
        }
        v |= u32(byte) << (8*i);
    }
    return v;
}

// --- Transaction scheduler ---
// Returns M-exit cycle (first W cycle) for a demand load miss transaction, and schedules line install.
// kind: 0 load read, 1 RFO/upgrade (for store drain, completion interpreted differently by caller)
struct TxnResult { int done = 0; int data_ready_dir = 0; int cls = 0; };
// cls: 1 L2hit self/unshared,2 peer,3 DRAM row hit,4 DRAM closed,5 DRAM conflict
TxnResult schedule_fill(int core, int line, int t0, bool for_write, bool is_prefetch = false) {
    // Four active directory miss records shared by all cores.
    int rec_slot = 0;
    for (int i = 1; i < 4; ++i) if (dir_rec_free[static_cast<std::size_t>(i)] < dir_rec_free[static_cast<std::size_t>(rec_slot)]) rec_slot = i;
    if (dir_rec_free[static_cast<std::size_t>(rec_slot)] > t0) t0 = dir_rec_free[static_cast<std::size_t>(rec_slot)];
    // Directory order time: after L1 lookup (approx t0+2) and after previous same-line txn data ready.
    int order = std::max(t0 + 2, line_free_at[static_cast<std::size_t>(line)]);
    // classify based on current state (state at t0; events before NOW already applied)
    L2Line* l2 = l2_find(line);
    int cls;
    // Known uncontended total M durations from t0: L2hit12, peer17, row21, closed26, conflict31.
    int uncontended_total;
    bool peer_present = false;
    if (l2) {
        unsigned others = l2->sharers & ~(1u << core);
        if (l2->owner >= 0 && l2->owner != core) peer_present = true;
        if (for_write && others) peer_present = true;
        if (l2->owner == core) peer_present = false;
    }
    int bank = bank_of_line(line);
    int row = row_of_line(line);
    int refresh_wait_until = t0 + 8; (void)is_prefetch;
    if (!l2) {
        int ct = t0 + 8;
        std::size_t bi = static_cast<std::size_t>(bank);
        while (refresh_next_event[bi] <= ct) {
            if (refresh_debt[bi] == 0) refresh_oldest[bi] = refresh_next_event[bi];
            refresh_debt[bi]++;
            refresh_next_event[bi] += 512;
        }
        while (refresh_debt[bi] > 0 && (bank_busy_until[bi] <= ct || refresh_debt[bi] >= 4)) {
            int start = std::max(refresh_oldest[bi], bank_busy_until[bi]);
            int dur = (bank_open_row[bi] >= 0) ? 18 : 13;
            int end = start + dur;
            bank_open_row[bi] = -1;
            bank_busy_until[bi] = end;
            bank_ready[bi] = std::max(bank_ready[bi], end);
            refresh_debt[bi]--;
            refresh_oldest[bi] = (refresh_debt[bi] > 0) ? (refresh_oldest[bi] + 512) : INT32_MAX;
            refresh_wait_until = std::max(refresh_wait_until, end);
            if (end > ct && refresh_debt[bi] > 0) {
                // further pending refreshes would be serviced after this one if urgent/idle before the (delayed) request
                if (refresh_debt[bi] < 4) break;
            }
        }
    }
    if (l2 && !peer_present) { cls = 1; uncontended_total = 12; }
    else if (l2 && peer_present) { cls = 2; uncontended_total = 17; }
    else {
        if (bank_open_row[static_cast<std::size_t>(bank)] == row) { cls = 3; uncontended_total = 21; }
        else if (bank_open_row[static_cast<std::size_t>(bank)] < 0) { cls = 4; uncontended_total = 26; }
        else { cls = 5; uncontended_total = 31; }
    }
    int done = t0 + uncontended_total;
    int extra_wait = 0;
    {
        int arrival = t0 + 5;
        int wstart = (arrival / 128) * 128;
        if (!for_write && wstart >= 128 && arrival > wstart && arrival < wstart + 3) extra_wait += (wstart + 3 - arrival);
    }
    {
        const int DIRSVC = 4;
        int arrival = t0 + 5;
        int dstart = std::max(arrival, dir_free);
        dir_free = dstart + DIRSVC;
        extra_wait += (dstart - arrival);
    }
    done += extra_wait;
    (void)refresh_wait_until;
    // Same-line queue: if order was pushed by line_free_at, we become an L2/peer-like follow-up:
    // completion = data_ready_dir_of_prev + 12? Empirically same-line second (simultaneous) done = first done +9.
    // Model: if we had to wait for a prior txn on same line, service after its data_ready takes 12 cycles to our M exit,
    // where data_ready_dir for a DRAM txn is done-3 (i.e. prev_done-3) giving +9.
    if (line_free_at[static_cast<std::size_t>(line)] > t0 + 2) {
        int fu = (line_write_free[static_cast<std::size_t>(line)] == line_free_at[static_cast<std::size_t>(line)]) ? 13 : 12;
        // A load arriving at the directory after an in-flight write has effectively
        // completed there is served as a fresh peer-forward, not a queued follow-up.
        if (fu == 13 && !for_write && t0 + 5 >= line_free_at[static_cast<std::size_t>(line)] + 3) {
            done = std::max(done, t0 + 17);
        } else {
            done = std::max(done, line_free_at[static_cast<std::size_t>(line)] + fu);
        }
        cls = 2; // follow-up supplied via dir/L2/peer path
    } else if (!for_write && cls == 1) {
        // In-flight peer write fill not yet installed: served as peer forward.
        for (auto& pf : pending_fills) {
            if (!pf.done && pf.is_write && pf.core != core && pf.line == line && pf.fill_time + 3 > t0) { done = std::max(done, t0 + 17); cls = 2; break; }
        }
    }
    // DRAM bank service timeline + data bus serialization (only if not same-line follow-up)
    int data_ready = done - 3;
    if (cls >= 3) {
        std::size_t bi = static_cast<std::size_t>(bank);
        int svc = (cls == 3) ? 10 : (cls == 4 ? 15 : 20);
        int occ = (cls == 3) ? 4 : (cls == 4 ? 9 : 14);
        int cmd = t0 + 8 + extra_wait;
        int start = std::max(cmd, bank_ready[bi]);
        int burst_end = start + svc;
        int burst_start = std::max(burst_end - 4, dram_bus_free);
        burst_end = burst_start + 4;
        dram_bus_free = burst_end;
        done = burst_end + 3;
        data_ready = burst_end;
        bank_ready[bi] = start + occ;
        bank_open_row[bi] = row;
        bank_busy_until[bi] = burst_end;
    }
    (void)order;
    line_free_at[static_cast<std::size_t>(line)] = std::max(line_free_at[static_cast<std::size_t>(line)], data_ready);
    line_txn_done[static_cast<std::size_t>(line)] = done;
    if (for_write) line_write_free[static_cast<std::size_t>(line)] = std::max(line_write_free[static_cast<std::size_t>(line)], data_ready);
    // Update directory/L2 state at completion via immediate bookkeeping + install event.
    // For state classification of later requests on other lines, L2 existence can be marked now; same-line gated by line_free_at.
    if (!l2) l2 = l2_allocate(line);
    if (l2) {
        l2->referenced = true; l2->rrpv = 0;
        if (for_write) {
            // will become exclusive owner at completion; invalidate peers at completion (events scheduled by caller if store drain)
        }
    }
    dir_rec_free[static_cast<std::size_t>(rec_slot)] = data_ready;
    TxnResult r; r.done = done; r.data_ready_dir = data_ready; r.cls = cls;
    return r;
}

int l1_peek_victim_way(CoreSim& cs, int set) {
    for (int w = 0; w < 4; ++w) if (!cs.l1[set][w].valid) return w;
    int r[4]; for (int w = 0; w < 4; ++w) r[w] = cs.l1[set][w].rrpv;
    for (;;) {
        for (int w = 0; w < 4; ++w) if (r[w] >= 3) return w;
        for (int w = 0; w < 4; ++w) r[w]++;
    }
}
int schedule_install(int core, int line, int state, int fill_time, bool prefetched) {
    CoreSim& cs = C[core];
    if (!l1_find(core, line)) {
        int s = l1_set_of(line);
        int w = l1_peek_victim_way(cs, s);
        L1Line& old = cs.l1[s][w];
        if (old.valid && old.state == 3) {
            int ready = std::max(fill_time, cs.victim_free);
            cs.victim_free = ready + 0;
            fill_time = ready;
            line_free_at[static_cast<std::size_t>(line)] = std::max(line_free_at[static_cast<std::size_t>(line)], fill_time);
        }
    }
    Event e; e.time = fill_time; e.kind = 0; e.core = core; e.line = line; e.state = state; e.prefetched = prefetched;
    push_event(e);
    pending_fills.push_back(PendingFill{core, line, fill_time, prefetched, false, state == 3});
    return fill_time;
}

// Store drain engine
void start_next_drain(int core);
void train_stride_and_prefetch(int core, int line, int t0);
void on_store_drain_done(int core, std::uint64_t seq) {
    CoreSim& cs = C[core];
    int done_line = -1; bool done_was_miss = false;
    for (auto it = cs.sbuf.begin(); it != cs.sbuf.end(); ++it) {
        if (it->seq == seq) {
            done_line = it->line; done_was_miss = it->was_miss;
            if (!l1_find(core, it->line)) l1_install(core, it->line, 3, false);
            else { auto* p = l1_find(core, it->line); p->state = 3; }
            if (auto* l2 = l2_find(it->line)) {
                l2->owner = core; l2->dirty = false;
                l2->sharers = (1u << core);
            }
            write_mem_bytes(it->addr, it->data, it->size);
            cs.sbuf.erase(it);
            break;
        }
    }
    // Entries for the same line waiting on this fill are accepted into the cache write
    // pipeline now (buffer slot frees), but their writes complete one per cycle.
    if (done_line >= 0 && done_was_miss) {
        int stagger = 0;
        for (auto& e : cs.sbuf) if (e.line == done_line && !e.draining) {
            e.draining = true;
            ++stagger;
            e.drain_done = NOW + stagger;
            Event ev; ev.time = e.drain_done; ev.kind = 1; ev.core = core; ev.line = e.line; ev.aux = e.seq; push_event(ev);
        }
    }
    if (cs.sbuf.empty()) cs.sbuf_empty_since = NOW;
    if (cs.drain_issue_seq == seq) { cs.drain_issue_seq = 0; cs.drain_active = false; }
    start_next_drain(core);
}
void start_next_drain(int core) {
    CoreSim& cs = C[core];
    if (cs.drain_issue_seq != 0 || cs.sbuf.empty()) return;
    // Find first unissued entry (entries are issued in age order).
    auto cand = cs.sbuf.end();
    for (auto it = cs.sbuf.begin(); it != cs.sbuf.end(); ++it) if (!it->draining) { cand = it; break; }
    if (cand == cs.sbuf.end()) return;
    // Do not issue an entry whose line matches an earlier still-uncompleted entry.
    for (auto it = cs.sbuf.begin(); it != cand; ++it) if (it->line == cand->line) return;
    bool has_earlier = (cand != cs.sbuf.begin());
    StoreEnt& e = *cand;
    auto* hit = l1_find(core, e.line);
    bool simple_hit = (hit && (hit->state == 3 || hit->state == 2));
    if (has_earlier && simple_hit) return; // hits drain only after older entries complete
    if (!simple_hit && NOW < cs.miss_free) {
        if (!cs.drain_retry_scheduled) {
            cs.drain_retry_scheduled = true;
            Event ev; ev.time = cs.miss_free; ev.kind = 7; ev.core = core; push_event(ev);
        }
        return;
    }
    e.draining = true;
    cs.drain_active = true;
    cs.drain_issue_seq = e.seq;
    int t0 = NOW;
    int done;
    if (simple_hit) {
        done = t0 + 1;
    } else {
        bool upgrade = (hit && hit->state == 1);
        if (upgrade && hit->prefetched && !hit->prefetch_used) { hit->prefetch_used = true; cs.pf_used_hist++; }
        e.was_miss = true;
        if (!upgrade) { cs.defer_pf_install = true; train_stride_and_prefetch(core, e.line, t0); cs.defer_pf_install = false; }
        TxnResult r = schedule_fill(core, e.line, t0, true);
        cs.miss_free = std::max(cs.miss_free, r.data_ready_dir);
        if (upgrade) {
            done = std::max(t0 + 3, r.done);
        } else {
            done = std::max(t0 + 3, r.done);
            int ifill = schedule_install(core, e.line, 3, std::max(t0, r.done - 3), false);
            done = std::max(done, ifill + 3);
            cs.miss_free = std::max(cs.miss_free, ifill);
            for (auto& dp : cs.deferred_pf) schedule_install(core, dp.first, 1, dp.second, true);
            cs.deferred_pf.clear();
        }
        for (int c = 0; c < NC; ++c) if (c != core) {
            Event ev; ev.time = done; ev.kind = 2; ev.core = c; ev.line = e.line; push_event(ev);
        }
        // The miss record frees when fill data returns, before the buffer entry itself completes:
        // a following different-line drain miss may be issued then.
        int issue_free = std::max(t0 + 1, r.data_ready_dir + 1);
        if (issue_free < done) {
            Event ev; ev.time = issue_free; ev.kind = 3; ev.core = core; ev.line = e.line; ev.aux = e.seq; push_event(ev);
        }
    }
    e.drain_done = done;
    Event ev; ev.time = done; ev.kind = 1; ev.core = core; ev.line = e.line; ev.aux = e.seq; push_event(ev);
}

// Prefetch
void maybe_issue_prefetch(int core, int trigger_line, int t0);
void train_stride_and_prefetch(int core, int line, int t0) {
    CoreSim& cs = C[core];
    // find a matching stream: entry whose last is within signed 4-bit delta, prefer exact continuation / smallest |delta|
    int best = -1; int bestdelta = 0; int bestscore = 100;
    for (int i = 0; i < 4; ++i) {
        auto& e = cs.streams[static_cast<std::size_t>(i)];
        if (!e.valid) continue;
        int d = line - e.last;
        if (d < -8 || d > 7) continue;
        int score = (d < 0 ? -d : d);
        if (e.stride != 0 && d == e.stride) score = -1;
        if (score < bestscore) { bestscore = score; best = i; bestdelta = d; }
    }
    if (best < 0) {
        // allocate victim by round-robin/rrpv placeholder
        int v = cs.stream_victim; cs.stream_victim = (cs.stream_victim + 1) & 3;
        auto& e = cs.streams[static_cast<std::size_t>(v)];
        e.valid = true; e.last = line; e.stride = 0; e.conf = 0; e.rrpv = 0;
        return;
    }
    auto& e = cs.streams[static_cast<std::size_t>(best)];
    int d = bestdelta;
    bool issue = false;
    if (d != 0 && e.stride != 0 && d == e.stride) {
        if (e.conf < 3) ++e.conf;
        if (e.conf >= 1) issue = true;
    } else if (d != 0) {
        e.stride = d; e.conf = 0;
    }
    e.last = line;
    if (issue) {
        int deg = cs.pf_degree;
        maybe_issue_prefetch(core, line + e.stride, t0);
        if (deg == 2) cs.pf_second = line + 2 * e.stride;
    }
}
void pf_register_issued(int core) {
    CoreSim& cs = C[core];
    if (++cs.pf_issued_hist >= 16) {
        cs.pf_issued_hist = 0;
        cs.pf_degree = (cs.pf_used_hist >= 12) ? 2 : 1;
        if (cs.pf_used_hist <= 4) cs.pf_cooldown_until = NOW + 32;
        cs.pf_used_hist = 0;
        for (auto& e : cs.streams) e.valid = false;
    }
}
void maybe_issue_prefetch(int core, int pline, int t0) {
    if (pline < 0 || pline >= NLINES) return;
    if (NOW < C[core].pf_cooldown_until) return;
    if (l1_find(core, pline)) return;
    {
        CoreSim& cs = C[core];
        int s = l1_set_of(pline);
        int w = l1_peek_victim_way(cs, s);
        if (cs.l1[s][w].valid && cs.l1[s][w].state == 3) {
            // Prefetch is issued to DRAM but its fill is dropped: it still
            // occupies the data bus (and opens its row), delaying demand bursts.
            if (!l2_find(pline)) {
                int bank = bank_of_line(pline); int row = row_of_line(pline);
                std::size_t bi = static_cast<std::size_t>(bank);
                bool hit = bank_open_row[bi] == row;
                bool closed = bank_open_row[bi] < 0;
                int svc = hit ? 10 : (closed ? 15 : 20);
                int occ = hit ? 4 : (closed ? 9 : 14);
                int start = std::max(t0 + 8, bank_ready[bi]);
                int be = start + svc;
                int bs = std::max(be - 4, dram_bus_free);
                dram_bus_free = bs + 4;
                bank_ready[bi] = start + occ;
                bank_open_row[bi] = row;
                bank_busy_until[bi] = bs + 4;
            }
            pf_register_issued(core);
            return;
        }
    }

    for (auto& pf : pending_fills) if (!pf.done && pf.core == core && pf.prefetch) return; // one prefetch miss record
    // schedule as a fill starting at t0 (approx tie-in with demand)
    TxnResult r = schedule_fill(core, pline, t0, false, true);
    int fill_time = std::max(t0 + 1, r.done - 3);
    if (C[core].defer_pf_install) C[core].deferred_pf.push_back({pline, fill_time});
    else schedule_install(core, pline, 1, fill_time, true);
    // Prefetch becomes a sharer in L2 at fill
    if (auto* l2 = l2_allocate(pline)) { l2->sharers |= (1u << core); }
    pf_register_issued(core);
}

u32 reg_read(CoreSim& cs, int r) {
    if (r == 0) return 0;
    if (r == 15) return static_cast<u32>(cs.id);
    // pending_val reflects latest older producer that has entered E (or loaded), set for dest regs.
    return cs.pending_val[r];
}
void decode_instr(Instr& in) {
    u32 w = in.word;
    int op = static_cast<int>(w >> 26);
    in.op = op;
    int d = static_cast<int>((w >> 22) & 15);
    int a = static_cast<int>((w >> 18) & 15);
    int b = static_cast<int>((w >> 14) & 15);
    in.dest = -1; in.src[0] = -1; in.src[1] = -1;
    if (op <= 0x0B) { in.dest = d; in.src[0] = a; in.src[1] = b; }
    else if (op == 0x0C) { in.dest = d; in.src[0] = a; }
    else if (op == 0x0D || op == 0x0E || op == 0x0F) { in.dest = d; in.src[0] = a; }
    else if (op == 0x10) { in.dest = d; }
    else if (op == 0x11 || op == 0x12) { in.src[0] = a; in.src[1] = d; } // d field holds b (data)
    else if (op == 0x13) {}
    else if (op == 0x14) { in.dest = d; in.src[0] = a; in.src[1] = b; }
    else if (op >= 0x15 && op <= 0x17) { in.src[0] = d; in.src[1] = a; }
    else if (op == 0x18) {}
    else if (op == 0x19) { in.dest = 14; }
    else if (op == 0x1A) { in.src[0] = 14; }
}
bool is_complex_op(int op) { return op == 0x06 || op == 0x07 || op == 0x08 || op == 0x09; }
bool is_div_op(int op) { return op == 0x0A || op == 0x0B; }
bool is_mem_op(int op) { return op == 0x0D || op == 0x0E || op == 0x0F || op == 0x11 || op == 0x12 || op == 0x13 || op == 0x14; }
bool is_load_op(int op) { return op == 0x0D || op == 0x0E || op == 0x0F; }
int ready_stage(const Instr& in) { //0 = ready when in M, 1 = ready when in W
    if (is_complex_op(in.op)) return 1;
    if (is_load_op(in.op) || in.op == 0x14) return 1;
    return 0;
}
int div_service_cycles(u32 x, u32 y) {
    if (y == 0 || x < y) return 3;
    int nb = bitlen32(x) - bitlen32(y) + 1;
    int iter = (nb + 1) / 2;
    return 3 + iter;
}

Instr make_fetch(CoreSim& cs, std::uint16_t pc) {
    Instr in;
    in.valid = true; in.core = cs.id; in.pc = pc;
    in.word = (pc < IMEM) ? g_imem[static_cast<std::size_t>(cs.id)][pc] : 0;
    in.offstream = (pc >= g_imem_len[static_cast<std::size_t>(cs.id)]);
    decode_instr(in);
    in.ghr_before = cs.ghr;
    in.ras_before = cs.ras;
    std::uint16_t fall = static_cast<std::uint16_t>((pc + 1) & 0x3FF);
    in.predicted_next = fall;
    int bidx = pc & 15;
    int tag = (pc >> 4) & 63;
    auto& btb = cs.btb[static_cast<std::size_t>(bidx)];
    bool hit = btb.valid && btb.tag == tag;
    in.btb_hit = hit;
    in.btb_type = hit ? btb.type : -1;
    bool opcode_is_branch = (in.op >= 0x15 && in.op <= 0x17);
    // Tournament lookup for branches (BTB-hit branches, and we also peek opcode for BTB-miss branches)
    if ((hit && btb.type == 0) || opcode_is_branch) {
        in.fetched_as_branch = true;
        int bi = pc & 63;
        int gi = (pc & 255) ^ cs.ghr;
        int ci = cs.ghr & 63;
        in.bim_pred = cs.bim[static_cast<std::size_t>(bi)] >= 2;
        in.g_pred = cs.gtab[static_cast<std::size_t>(gi)] >= 2;
        in.choose_global = cs.chooser[static_cast<std::size_t>(ci)] >= 2;
        in.dir_pred = in.choose_global ? in.g_pred : in.bim_pred;
        if (hit && btb.type == 0 && in.dir_pred) in.predicted_next = btb.target;
        // speculative history shift with predicted direction
        cs.ghr = static_cast<std::uint8_t>(((cs.ghr << 1) | (in.dir_pred ? 1 : 0)) & 0xFF);
    } else if (hit) {
        if (btb.type == 1) { // jump
            in.predicted_next = btb.target;
        } else if (btb.type == 2) { // call
            in.predicted_next = btb.target;
            ras_push(cs.ras, fall);
        } else if (btb.type == 3) { // ret
            if (cs.ras.depth > 0) { in.predicted_next = ras_top(cs.ras); ras_pop(cs.ras); }
            else in.predicted_next = fall;
        }
    }
    cs.fetch_pc = in.predicted_next;
    return in;
}

void resolve_control(CoreSim& cs, Instr& in) {
    in.resolved = true;
    int op = in.op;
    bool is_branch = (op >= 0x15 && op <= 0x17);
    bool taken = false;
    std::uint16_t target = static_cast<std::uint16_t>(in.word & 0x3FF);
    std::uint16_t fall = static_cast<std::uint16_t>((in.pc + 1) & 0x3FF);
    if (is_branch) {
        u32 x = in.srcval[0], y = in.srcval[1];
        if (op == 0x15) taken = (x == y);
        else if (op == 0x16) taken = (x != y);
        else taken = (x < y);
        in.actual_next = taken ? target : fall;
    } else if (op == 0x18) { taken = true; in.actual_next = target; }
    else if (op == 0x19) { taken = true; in.actual_next = target; }
    else if (op == 0x1A) { taken = true; in.actual_next = static_cast<std::uint16_t>(in.srcval[0] & 0x3FF); }
    else { in.actual_next = fall; return; }
    in.mispredict = (in.actual_next != in.predicted_next);
    // Train BTB
    int type = is_branch ? 0 : (op == 0x18 ? 1 : (op == 0x19 ? 2 : 3));
    {
        int bidx = in.pc & 15; int tag = (in.pc >> 4) & 63;
        auto& e = cs.btb[static_cast<std::size_t>(bidx)];
        e.valid = true; e.tag = tag; e.type = type;
        e.target = is_branch ? target : in.actual_next;
    }
    // Train direction predictors for branches
    if (is_branch) {
        std::uint8_t h = in.ghr_before;
        int bi = in.pc & 63;
        int gi = (in.pc & 255) ^ h;
        int ci = h & 63;
        auto sat = [](std::uint8_t v, bool up) -> std::uint8_t {
            if (up) return v >= 3 ? 3 : static_cast<std::uint8_t>(v + 1);
            return v == 0 ? 0 : static_cast<std::uint8_t>(v - 1);
        };
        cs.bim[static_cast<std::size_t>(bi)] = sat(cs.bim[static_cast<std::size_t>(bi)], taken);
        cs.gtab[static_cast<std::size_t>(gi)] = sat(cs.gtab[static_cast<std::size_t>(gi)], taken);
        if (in.bim_pred != in.g_pred) {
            bool global_correct = (in.g_pred == taken);
            cs.chooser[static_cast<std::size_t>(ci)] = sat(cs.chooser[static_cast<std::size_t>(ci)], global_correct);
        }
    }
    if (in.mispredict) {
        // Roll back speculative predictor state to this instruction's snapshot, then apply actual.
        cs.ras = in.ras_before;
        if (is_branch) {
            cs.ghr = static_cast<std::uint8_t>(((in.ghr_before << 1) | (taken ? 1 : 0)) & 0xFF);
        } else {
            cs.ghr = in.ghr_before;
            if (op == 0x19) ras_push(cs.ras, fall);
            else if (op == 0x1A) ras_pop(cs.ras);
        }
        cs.fetch_pc = in.actual_next;
        // flush younger F/D at movement phase (marked by this instr mispredict; handled in cycle loop)
    }
}

void execute_at_e(CoreSim& cs, Instr& in) {
    in.entered_e = true;
    in.e_entry = NOW;
    {
        int ordinal = cs.retired + (cs.st[3] ? 1 : 0) + (cs.st[4] ? 1 : 0) + 1;
        if (static_cast<u32>(ordinal) > g_target) {
            in.beyond = true;
            in.actual_next = static_cast<std::uint16_t>((in.pc + 1) & 0x3FF);
            in.e_exit = NOW + 1;
            return;
        }
    }
    for (int i = 0; i < 2; ++i) if (in.src[i] >= 0) in.srcval[i] = reg_read(cs, in.src[i]);
    int op = in.op;
    u32 x = in.srcval[0];
    u32 y = in.srcval[1];
    std::uint16_t fall = static_cast<std::uint16_t>((in.pc + 1) & 0x3FF);
    in.actual_next = fall;
    bool has_result = true;
    u32 res = 0;
    switch (op) {
        case 0x00: res = x + y; break;
        case 0x01: res = x - y; break;
        case 0x02: res = x & y; break;
        case 0x03: res = x | y; break;
        case 0x04: res = x ^ y; break;
        case 0x05: res = (static_cast<std::int32_t>(x) < static_cast<std::int32_t>(y)) ? 1 : 0; break;
        case 0x06: res = (x << 2) + y; break;
        case 0x07: res = (((x >> 7) | (x << 25)) ^ y); break;
        case 0x08: res = (x & 0xFFFFu) * (y & 0xFFFFu); break;
        case 0x09: res = x >> (y & 31u); break;
        case 0x0A: res = (y == 0) ? 0xFFFFFFFFu : (x / y); in.div_service = div_service_cycles(x, y); break;
        case 0x0B: res = (y == 0) ? x : (x % y); in.div_service = div_service_cycles(x, y); break;
        case 0x0C: res = x + static_cast<u32>(sext12(in.word)); break;
        case 0x10: res = (in.word & 0xFFFFu) << 16; break;
        case 0x19: res = fall; break; // link to r14
        default: has_result = false; break;
    }
    // address for mem ops: src[0] is a for loads/stores/sc; for stores src[1] is data reg, loads src0 a.
    if (op == 0x0D || op == 0x0F || op == 0x11 || op == 0x14) {
        in.eff_addr = (x + static_cast<u32>(sext12(in.word))) & 0xFFFCu;
    } else if (op == 0x0E || op == 0x12) {
        in.eff_addr = (x + static_cast<u32>(sext12(in.word))) & 0xFFFEu;
    }
    if (op == 0x11 || op == 0x12) in.store_data = in.srcval[1];
    if (op == 0x14) in.store_data = in.srcval[1];
    in.line = static_cast<int>((in.eff_addr >> 4) & 0xFFF);
    if (op >= 0x15 && op <= 0x1A) {
        resolve_control(cs, in);
        has_result = (op == 0x19);
        if (has_result) res = fall;
    }
    if (has_result && in.dest >= 0) {
        in.result = res;
        in.result_ready_val = true;
        if (in.dest != 0 && in.dest != 15) cs.pending_val[in.dest] = res;
    }
    in.e_exit = NOW + 1;
    if (in.offstream) cs.faulted = true;
}

void break_all_reservations_for_write(int writer_core, int line) {
    // A remote transfer of write ownership breaks other cores' reservations to this line.
    for (int c = 0; c < NC; ++c) if (c != writer_core) {
        if (C[c].resv_valid && C[c].resv_line == line) { C[c].resv_valid = false; dir_resv_valid[c] = false; }
    }
}

// Start memory operation at M entry: set m_exit and result (for loads value at W-time approximated by value read now
// but from global image excluding this core's sbuf overlay computed later at exit? We capture at M entry for hits;
// for misses we will refresh value at time m_exit-1 in process_events_before_retire step via a flag evaluation in W? Simpler:
// value is sampled at M entry from coherent image + sbuf. For races where a peer store drains during this load's miss,
// directory line locking in schedule_fill should have serialized same-line txns; different sampling may differ in corner cases.)
void start_at_m(CoreSim& cs, Instr& in) {
    if (!in.entered_m) { in.entered_m = true; in.m_entry = NOW; }
    int op = in.op;
    if (in.beyond) { in.mem_started = true; in.m_exit = NOW + 1; return; }
    if (is_div_op(op)) {
        in.mem_started = true;
        in.div_requested = true;
        in.div_granted = false;
        in.m_exit = INT32_MAX;
        return;
    }
    if (!is_mem_op(op)) { in.mem_started = true; in.m_exit = in.m_entry + 1; return; }
    int core = cs.id;
    if (op == 0x11 || op == 0x12) { // store: post to sbuf when a slot is free
        int counted = 0; for (auto& e : cs.sbuf) if (e.slot_counted) ++counted;
        if (counted >= 6) { in.m_exit = INT32_MAX; start_next_drain(core); return; }
        in.mem_started = true;
        in.m_exit = NOW + 3;
        StoreEnt e;
        e.addr = in.eff_addr; e.data = in.store_data; e.size = (op == 0x11 ? 4 : 2);
        e.line = in.line; e.post_time = NOW; e.seq = cs.next_store_seq++;
        cs.sbuf.push_back(e);
        start_next_drain(core);
        return;
    }
    if (op == 0x13) { // fence: completes when sbuf empty (checked dynamically in movement)
        in.mem_started = true;
        in.m_exit = INT32_MAX;
        start_next_drain(core);
        return;
    }
    // Loads, LRW, SCW: first, LR/SC and (for loads partial overlap) may need sbuf interaction.
    int size = (op == 0x0E) ? 2 : 4;
    int access_t0 = NOW;
    if ((op == 0x0F || op == 0x14) && !cs.sbuf.empty()) {
        start_next_drain(core);
        in.m_exit = INT32_MAX;
        return;
    }
    if (is_load_op(op) && !cs.sbuf.empty() && sbuf_any_overlap(cs, in.eff_addr, size) && !sbuf_covers(cs, in.eff_addr, size)) {
        start_next_drain(core);
        in.m_exit = INT32_MAX;
        return;
    }
    in.mem_started = true;
    if (is_load_op(op)) {
        // full forwarding from sbuf (own) -> hit-like
        if (!cs.sbuf.empty() && sbuf_covers(cs, in.eff_addr, size)) {
            in.result = load_value_with_sbuf(cs, in.eff_addr, size);
            in.result_ready_val = true;
            if (in.dest > 0 && in.dest < 15) cs.pending_val[in.dest] = in.result;
            in.m_exit = NOW + 3;
            if (op == 0x0F) { /* LR forwarded: still reserve line */ }
            if (op == 0x0F) { cs.resv_valid = true; cs.resv_line = in.line; dir_resv_valid[core] = true; dir_resv_line[core] = in.line; }
            return;
        }
        auto* hitline = l1_find(core, in.line);
        if (hitline) {
            hitline->rrpv = 0;
            if (hitline->prefetched && !hitline->prefetch_used) { hitline->prefetch_used = true; cs.pf_used_hist++; }
            in.result = load_value_with_sbuf(cs, in.eff_addr, size);
            in.result_ready_val = true;
            if (in.dest > 0 && in.dest < 15) cs.pending_val[in.dest] = in.result;
            in.m_exit = access_t0 + 3;
            if (op == 0x0F) { cs.resv_valid = true; cs.resv_line = in.line; dir_resv_valid[core] = true; dir_resv_line[core] = in.line; }
            return;
        }
        // pending own drain-fill merge (same line): completes a few cycles after the fill lands
        {
            int wf_fill = -1;
            for (auto& pf : pending_fills) if (!pf.done && pf.core == core && pf.line == in.line && pf.is_write && !pf.prefetch) wf_fill = pf.fill_time;
            if (wf_fill >= 0) {
                in.result = load_value_at(cs, in.eff_addr, size, wf_fill);
                in.result_ready_val = true;
                if (in.dest > 0 && in.dest < 15) cs.pending_val[in.dest] = in.result;
                in.m_exit = std::max(access_t0 + 3, wf_fill + 5);
                if (op == 0x0F) { cs.resv_valid = true; cs.resv_line = in.line; dir_resv_valid[core] = true; dir_resv_line[core] = in.line; }
                return;
            }
        }
        // pending prefetch merge
        int pf_fill = -1;
        for (auto& pf : pending_fills) if (!pf.done && pf.core == core && pf.line == in.line && pf.prefetch) pf_fill = pf.fill_time;
        if (pf_fill >= 0) {
            cs.pf_used_hist++;
            // demand merge: data available at pf_fill, then hit-like completion (approx pf_fill+2 cycles in M?)
            in.result = load_value_at(cs, in.eff_addr, size, pf_fill);
            in.result_ready_val = true;
            if (in.dest > 0 && in.dest < 15) cs.pending_val[in.dest] = in.result;
            in.m_exit = std::max(access_t0 + 3, pf_fill + 3);
            if (op == 0x0F) { cs.resv_valid = true; cs.resv_line = in.line; dir_resv_valid[core] = true; dir_resv_line[core] = in.line; }
            return;
        }
        // demand miss (single miss record: may have to wait for an outstanding drain fill)
        int t0e = std::max(access_t0, cs.miss_free);
        if (cs.miss_free >= access_t0) t0e += 2; // miss-record handoff after a drain fill
        TxnResult r = schedule_fill(core, in.line, t0e, false);
        int state_for_load = 1; // S default
        // sole reader from DRAM/L2 unshared may get E; peer gets S. Use cls to decide
        if (r.cls == 1 || r.cls >= 3) {
            // check if any other sharer will remain (classification already: cls1 unshared/self)
            // For DRAM cold, no sharers => E
            state_for_load = 2;
            if (r.cls == 1) {
                if (auto* l2 = l2_find(in.line)) {
                    unsigned oth = l2->sharers & ~(1u << core);
                    if (oth || (l2->owner >= 0 && l2->owner != core)) state_for_load = 1;
                }
            }
        } else state_for_load = 1;
        int ifill = schedule_install(core, in.line, state_for_load, std::max(t0e, r.done - 3), false);
        r.done = std::max(r.done, ifill + 3);
        cs.miss_free = std::max(cs.miss_free, ifill);
        if (auto* l2 = l2_allocate(in.line)) {
            l2->sharers |= (1u << core);
            if (state_for_load == 2) l2->owner = core;
            else if (l2->owner == core) l2->owner = -1;
            // if peer was M owner, a read downgrades it to S at fill: approximate immediately in bookkeeping but keep data global.
            if (r.cls == 2 && l2->owner >= 0 && l2->owner != core) {
                int oc = l2->owner;
                if (auto* pl = l1_find(oc, in.line)) if (pl->state == 3) pl->state = 1;
                l2->owner = -1;
                l2->dirty = false;
            }
        }
        in.result = load_value_at(cs, in.eff_addr, size, r.data_ready_dir);
        in.result_ready_val = true;
        if (in.dest > 0 && in.dest < 15) cs.pending_val[in.dest] = in.result;
        in.m_exit = r.done;
        if (op == 0x0F) { cs.resv_valid = true; cs.resv_line = in.line; dir_resv_valid[core] = true; dir_resv_line[core] = in.line; }
        // stride prefetch trains on non-atomic demand misses (LDW/LDH, not LRW)
        if (op == 0x0D || op == 0x0E) train_stride_and_prefetch(core, in.line, t0e);
        return;
    }
    if (op == 0x14) { // SCW
        bool have_resv = cs.resv_valid && cs.resv_line == in.line && dir_resv_valid[core] && dir_resv_line[core] == in.line;
        if (have_resv && line_write_free[static_cast<std::size_t>(in.line)] > access_t0) have_resv = false;
        if (have_resv) for (auto& w : pending_writes) if (w.core != core && (w.addr >> 4) == static_cast<u32>(in.line)) { have_resv = false; break; }
        auto* hitline = l1_find(core, in.line);
        if (!have_resv) {
            in.result = 1; in.result_ready_val = true;
            if (in.dest > 0 && in.dest < 15) cs.pending_val[in.dest] = 1;
            in.m_exit = access_t0 + 3;
            return;
        }
        if (hitline && (hitline->state == 3 || hitline->state == 2)) {
            // success: write becomes visible at completion
            { Event ev; ev.time = access_t0 + 2; ev.kind = 6; ev.core = core; ev.line = in.line; ev.addr = in.eff_addr; ev.data = in.store_data; push_event(ev); pending_writes.push_back(PendingWrite{in.eff_addr, in.store_data, 4, access_t0 + 2, core}); }
            hitline->state = 3; hitline->rrpv = 0;
            if (auto* l2 = l2_allocate(in.line)) { l2->owner = core; l2->sharers = (1u << core); }
            break_all_reservations_for_write(core, in.line);
            cs.resv_valid = false; dir_resv_valid[core] = false;
            in.result = 0; in.result_ready_val = true;
            if (in.dest > 0 && in.dest < 15) cs.pending_val[in.dest] = 0;
            in.m_exit = access_t0 + 3;
            return;
        }
        // Need upgrade/fill for write: schedule. Success if reservation still valid at ownership time (approx: check now;
        // same-line competing transactions are serialized by line_free_at, and a competitor scheduled earlier would have
        // broken reservations via its invalidation events -- we approximate by rechecking have_resv now and succeeding).
        int t0e = std::max(access_t0, cs.miss_free);
        TxnResult r = schedule_fill(core, in.line, t0e, true);
        int own_done = std::max(access_t0 + 3, r.done - 3);
        cs.miss_free = std::max(cs.miss_free, own_done);
        for (int c = 0; c < NC; ++c) if (c != core) { Event ev; ev.time = own_done; ev.kind = 2; ev.core = c; ev.line = in.line; push_event(ev); }
        if (!hitline) { int ifill = schedule_install(core, in.line, 3, own_done, false); r.done = std::max(r.done, ifill + 3); }
        else { /* S line becomes M at own_done: approximate now */ hitline->state = 3; }
        { Event ev; ev.time = own_done; ev.kind = 6; ev.core = core; ev.line = in.line; ev.addr = in.eff_addr; ev.data = in.store_data; push_event(ev); pending_writes.push_back(PendingWrite{in.eff_addr, in.store_data, 4, own_done, core}); }
        if (auto* l2 = l2_allocate(in.line)) { l2->owner = core; l2->sharers = (1u << core); }
        break_all_reservations_for_write(core, in.line);
        cs.resv_valid = false; dir_resv_valid[core] = false;
        in.result = 0; in.result_ready_val = true;
        if (in.dest > 0 && in.dest < 15) cs.pending_val[in.dest] = 0;
        in.m_exit = r.done;
        return;
    }
    in.m_exit = NOW + 3;
}

void process_events() {
    while (!EQ.empty() && EQ.top().time <= NOW) {
        Event e = EQ.top(); EQ.pop();
        if (e.kind == 0) {
            l1_install(e.core, e.line, e.state, e.prefetched);
            for (auto& pf : pending_fills) if (pf.core == e.core && pf.line == e.line && pf.fill_time == e.time) pf.done = true;
            if (e.prefetched && C[e.core].pf_second >= 0) {
                int sl = C[e.core].pf_second; C[e.core].pf_second = -1;
                maybe_issue_prefetch(e.core, sl, NOW + 2);
            }
        } else if (e.kind == 1) {
            on_store_drain_done(e.core, e.aux);
        } else if (e.kind == 3) {
            CoreSim& cs = C[e.core];
            if (cs.drain_issue_seq == e.aux) { cs.drain_issue_seq = 0; cs.drain_active = false; }
            start_next_drain(e.core);
        } else if (e.kind == 7) {
            C[e.core].drain_retry_scheduled = false;
            start_next_drain(e.core);
        } else if (e.kind == 6) {
            write_mem_bytes(e.addr, e.data, 4);
            pending_writes.erase(std::remove_if(pending_writes.begin(), pending_writes.end(), [&](const PendingWrite& w){ return w.core == e.core && w.addr == e.addr && w.time == e.time; }), pending_writes.end());
        } else if (e.kind == 2) {
            invalidate_l1_line(e.core, e.line);
            if (auto* l2 = l2_find(e.line)) {
                // invalidation due to a writer: remove sharer (the writer's completion will set owner)
                l2->sharers &= ~(1u << e.core);
            }
        }
    }
    // garbage collect old pending fills occasionally
    if (pending_fills.size() > 512) {
        pending_fills.erase(std::remove_if(pending_fills.begin(), pending_fills.end(), [](const PendingFill& p){ return p.done; }), pending_fills.end());
    }
}

u32 digest_regs(CoreSim& cs, std::uint16_t nextpc) {
    std::vector<unsigned char> buf;
    auto put = [&](u32 v){ for (int i = 0; i < 4; ++i) buf.push_back(static_cast<unsigned char>((v >> (8*i)) & 0xFF)); };
    for (int r = 1; r <= 14; ++r) put(cs.regs[static_cast<std::size_t>(r)]);
    put(nextpc);
    return crc_bytes(buf);
}

void retire_instr(CoreSim& cs, Instr& in) {
    if (in.dest > 0 && in.dest < 15 && in.result_ready_val) {
        cs.regs[static_cast<std::size_t>(in.dest)] = in.result;
    }
    ++cs.retired;
    int tstamp = NOW + 1;
    if (cs.retired % 128 == 0) {
        int idx = cs.retired / 128 - 1;
        u32 dt = static_cast<u32>(tstamp - cs.last_ckpt_time);
        cs.last_ckpt_time = tstamp;
        u32 dg = digest_regs(cs, in.actual_next);
        // store per-core record temporarily in g_records (sorted later)
        g_records.push_back(Rec{cs.id, idx, dt, dg});
    }
    if (static_cast<u32>(cs.retired) >= g_target) {
        cs.finished = true;
        cs.total = static_cast<u32>(tstamp);
    }
}

// Determine whether src reg producer in stages ahead allows D->E move next cycle.
// next_stage_of_current: for an instr currently in stage s (2=E,3=M,4=W), where will it be next cycle (5=retired)
bool operand_ready_next(CoreSim& cs, int reg, const int next_stage[5]) {
    if (reg == 0 || reg == 15 || reg < 0) return true;
    // search youngest older first: E (2), then M (3), then W(4)
    for (int s = 2; s <= 4; ++s) {
        if (cs.st[s] && cs.st[s]->dest == reg) {
            int ns = next_stage[s];
            if (ns >= 5) return true; // retired
            if (is_div_op(cs.st[s]->op)) {
                if (ns >= 4) return true;
                // ready when consumer's E cycle (NOW+1) is divider producer's final M cycle
                return s == 3 && ns == 3 && cs.st[s]->m_exit <= NOW + 2;
            }
            int need = ready_stage(*cs.st[s]); //0 need M,1 need W
            int need_stage = (need == 0 ? 3 : 4);
            return ns >= need_stage;
        }
    }
    return true;
}

void simulate() {
    // reset
    NOW = 0; g_seq = 1;
    while (!EQ.empty()) EQ.pop();
    pending_fills.clear();
    MEM = g_init_mem;
    for (int s = 0; s < 64; ++s) for (int w = 0; w < 4; ++w) L2C[s][w] = L2Line{};
    line_free_at.fill(0); line_txn_done.fill(0); line_write_free.fill(0); pending_writes.clear();
    dram_bus_free = 0; bank_open_row.fill(-1); bank_busy_until.fill(0); bank_ready.fill(0); bank_last_act.fill(-100000);
    for (int b = 0; b < 4; ++b) { refresh_next_event[static_cast<std::size_t>(b)] = 128 + 128*b; refresh_debt[static_cast<std::size_t>(b)] = 0; refresh_oldest[static_cast<std::size_t>(b)] = INT32_MAX; }
    l2_xfer_free = 0; dir_free = 0; dir_rec_free.fill(0);
    div_busy_until = 0; div_owner = -1; div_cursor = 1; div_balance.fill(0);
    for (int c = 0; c < NC; ++c) { dir_resv_valid[c] = false; dir_resv_line[c] = -1; }
    g_records.clear(); g_totals.fill(0); g_mem_crc = 0; g_status = 0; g_elapsed = 0;
    for (int c = 0; c < NC; ++c) {
        C[c] = CoreSim{};
        C[c].id = c;
        C[c].bim.fill(1);
        C[c].gtab.fill(1);
        C[c].chooser.fill(2);
        C[c].fetch_pc = 0;
        // place first fetch in F for cycle 0
        C[c].st[0] = make_fetch(C[c], 0);
    }
    int cap = static_cast<int>(g_cap);
    bool all_done = false;
    for (NOW = 0; NOW < cap; ++NOW) {
        process_events();
        // Stage entry actions: E and M entries flagged by movement at end of previous cycle / initial
        for (int c = 0; c < NC; ++c) {
            CoreSim& cs = C[c];
            if (cs.finished || cs.faulted) continue;
            if (cs.st[2] && !cs.st[2]->entered_e) execute_at_e(cs, *cs.st[2]);
            if (cs.st[3] && !cs.st[3]->mem_started) start_at_m(cs, *cs.st[3]);
        }
        // Divider arbitration if free at NOW: among cores with a div in M requested & not granted.
        // Balance accrues +1 per cycle while a divider request waits in M (done at end of cycle);
        // at grant, balance is charged service+1, floored at 0. Pick max balance, cursor tie-break.
        if (NOW >= div_busy_until) {
            auto requesting = [&](int c) -> bool {
                CoreSim& cs = C[c];
                return cs.st[3] && cs.st[3]->div_requested && !cs.st[3]->div_granted;
            };
            int best = -1;
            int bestbal = INT32_MIN;
            for (int k = 0; k < NC; ++k) {
                int c = (div_cursor + k) % NC;
                if (requesting(c) && div_balance[static_cast<std::size_t>(c)] > bestbal) { bestbal = div_balance[static_cast<std::size_t>(c)]; best = c; }
            }
            if (best >= 0) {
                CoreSim& cs = C[best];
                Instr& in = *cs.st[3];
                in.div_granted = true;
                div_owner = best;
                div_busy_until = NOW + in.div_service;
                in.m_exit = NOW + in.div_service + 1;
                int nb = div_balance[static_cast<std::size_t>(best)] - (in.div_service + 1);
                div_balance[static_cast<std::size_t>(best)] = nb < 0 ? 0 : nb;
                div_cursor = (best + 1) % NC;
            } else div_owner = -1;
        }
        // Movement decisions per core
        struct Move { bool w_retire=false,m_to_w=false,e_to_m=false,d_to_e=false,f_to_d=false,fetch_new=false,flush=false; };
        std::array<Move, NC> mv{};
        for (int c = 0; c < NC; ++c) {
            CoreSim& cs = C[c];
            Move& m = mv[static_cast<std::size_t>(c)];
            if (cs.faulted) { continue; }
            if (cs.finished) { continue; }
            // W retires always if present
            m.w_retire = cs.st[4].has_value();
            // M -> W if m_exit <= NOW+1 (it has spent cycles through NOW, moves for NOW+1)
            if (cs.st[3] && cs.st[3]->op == 0x13) {
                m.m_to_w = cs.st[3]->entered_m && (NOW + 1 >= cs.st[3]->m_entry + 3) && cs.sbuf.empty() && (cs.sbuf_empty_since < cs.st[3]->m_entry || NOW > cs.sbuf_empty_since);
            } else {
                m.m_to_w = cs.st[3] && cs.st[3]->entered_m && cs.st[3]->mem_started && cs.st[3]->m_exit <= NOW + 1;
            }
            // A store in M needs sbuf room to post: our start_at_m posts immediately; cap occupancy postponement:
            // (handled loosely: if sbuf was >=6+? start_at_m already posted; to avoid overflow effects ignored in v1)
            // E -> M
            bool e_done = cs.st[2] && cs.st[2]->entered_e && cs.st[2]->e_exit <= NOW + 1;
            m.e_to_m = e_done && (!cs.st[3] || m.m_to_w);
            // next stage mapping for operand readiness
            int next_stage[5] = {0,1,2,3,4};
            next_stage[4] = 5;
            next_stage[3] = m.m_to_w ? 4 : 3;
            next_stage[2] = m.e_to_m ? 3 : 2;
            bool ops_ready = true;
            if (cs.st[1]) {
                for (int i = 0; i < 2; ++i) if (!operand_ready_next(cs, cs.st[1]->src[i], next_stage)) ops_ready = false;
            }
            m.d_to_e = cs.st[1] && ops_ready && (!cs.st[2] || m.e_to_m);
            // control resolve flush: if E instr resolved this cycle (entered E this cycle) and mispredict, flush D/F instead of moving them
            bool flush = false;
            if (cs.st[2] && cs.st[2]->resolved && cs.st[2]->mispredict && cs.st[2]->e_entry == NOW) flush = true;
            m.flush = flush;
            if (flush) { m.d_to_e = false; }
            m.f_to_d = !flush && cs.st[0] && (!cs.st[1] || m.d_to_e);
            m.fetch_new = (!cs.st[0] || m.f_to_d || flush);
        }
        // Apply retirements and movements (per core independent)
        for (int c = 0; c < NC; ++c) {
            CoreSim& cs = C[c];
            Move& m = mv[static_cast<std::size_t>(c)];
            if (cs.faulted || cs.finished) {
                // Once finished at a retirement in a previous cycle, clear younger stages.
                continue;
            }
            if (m.w_retire) {
                retire_instr(cs, *cs.st[4]);
                cs.st[4].reset();
                if (cs.finished) {
                    // freeze: younger have no architectural effects. Clear pipeline.
                    for (int s = 0; s < 5; ++s) cs.st[s].reset();
                    continue;
                }
            }
            std::optional<Instr> nW, nM, nE, nD, nF;
            // W
            if (m.m_to_w) nW = cs.st[3];
            // M
            if (m.e_to_m) nM = cs.st[2];
            else if (cs.st[3] && !m.m_to_w) nM = cs.st[3];
            // E
            if (m.d_to_e) nE = cs.st[1];
            else if (cs.st[2] && !m.e_to_m) nE = cs.st[2];
            // D / F with flush
            if (m.flush) {
                nD.reset(); nF.reset();
            } else {
                if (m.f_to_d) nD = cs.st[0];
                else if (cs.st[1] && !m.d_to_e) nD = cs.st[1];
                if (cs.st[0] && !m.f_to_d) nF = cs.st[0];
            }
            cs.st[4] = nW; cs.st[3] = nM; cs.st[2] = nE; cs.st[1] = nD; cs.st[0] = nF;
            if (m.fetch_new && !cs.finished && !cs.faulted) {
                if (!cs.st[0]) cs.st[0] = make_fetch(cs, cs.fetch_pc);
            }
        }
        // End-of-cycle divider balance accrual for requests waiting in M.
        for (int c = 0; c < NC; ++c) {
            CoreSim& cs = C[c];
            if (cs.st[3] && cs.st[3]->div_requested && !cs.st[3]->div_granted) {
                if (div_balance[static_cast<std::size_t>(c)] < 100) div_balance[static_cast<std::size_t>(c)]++;
            }
        }
        all_done = true;
        for (int c = 0; c < NC; ++c) if (!C[c].finished) all_done = false;
        if (all_done) { ++NOW; break; }
        // If a core faulted, it will never finish: still run to cap (others may produce checkpoints). Continue.
        // Stall watchdog not needed; cap bounds.
    }
    if (all_done) {
        g_status = 1;
        u32 mx = 0;
        for (int c = 0; c < NC; ++c) { g_totals[static_cast<std::size_t>(c)] = C[c].total; mx = std::max(mx, C[c].total); }
        g_elapsed = mx;
        // Drain remaining store buffers and events for final memory (not counted)
        // Continue processing drain events; start drains for any remaining.
        for (int guard = 0; guard < 200000; ++guard) {
            bool any = false;
            for (int c = 0; c < NC; ++c) if (!C[c].sbuf.empty()) { any = true; start_next_drain(c); }
            if (!any && EQ.empty()) break;
            if (!EQ.empty()) { NOW = std::max(NOW, EQ.top().time); process_events(); }
            else if (any) { ++NOW; process_events(); }
        }
        g_mem_crc = crc_mem(MEM);
    } else {
        g_status = 2;
        g_elapsed = g_cap;
        for (int c = 0; c < NC; ++c) g_totals[static_cast<std::size_t>(c)] = C[c].finished ? C[c].total : 0;
    }
    // sort records by (core, idx)
    std::sort(g_records.begin(), g_records.end(), [](const Rec& a, const Rec& b){
        if (a.core != b.core) return a.core < b.core;
        return a.idx < b.idx;
    });
}

} // namespace

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    socket.register_b_transport(this, &DeviceVp::transport);
    g_imem = {};
    g_imem_len = {};
    g_init_mem = {};
    g_target = 0; g_cap = 300000; g_records.clear(); g_totals.fill(0); g_mem_crc = 0; g_status = 0; g_elapsed = 0;
}

void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    auto cmd = tx.get_command();
    std::uint64_t addr = tx.get_address();
    unsigned char* ptr = tx.get_data_ptr();
    unsigned len = tx.get_data_length();
    if (ptr == nullptr || len != 4 || (addr & 3u) != 0) {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        return;
    }
    auto rd32 = [&]() -> u32 { return u32(ptr[0]) | (u32(ptr[1]) << 8) | (u32(ptr[2]) << 16) | (u32(ptr[3]) << 24); };
    auto wr32 = [&](u32 v) { ptr[0] = v & 0xFF; ptr[1] = (v >> 8) & 0xFF; ptr[2] = (v >> 16) & 0xFF; ptr[3] = (v >> 24) & 0xFF; };
    bool ok = false;
    if (cmd == tlm::TLM_WRITE_COMMAND) {
        u32 v = rd32();
        if (addr < 0x3000) {
            unsigned c = static_cast<unsigned>(addr / 0x1000);
            unsigned i = static_cast<unsigned>((addr % 0x1000) / 4);
            g_imem[c][i] = v;
            if (static_cast<int>(i) + 1 > g_imem_len[c]) g_imem_len[c] = static_cast<int>(i) + 1;
            ok = true;
        } else if (addr >= 0x10000 && addr < 0x20000) {
            unsigned a = static_cast<unsigned>(addr - 0x10000);
            for (int j = 0; j < 4; ++j) g_init_mem[a + static_cast<unsigned>(j)] = static_cast<unsigned char>((v >> (8*j)) & 0xFF);
            ok = true;
        } else if (addr == 0x20000) { g_target = v & 0xFFFFu; ok = true; }
        else if (addr == 0x20004) {
            if (v & 1u) {
                simulate();
                delay += sc_core::sc_time(static_cast<double>(g_elapsed) * 10.0, sc_core::SC_NS);
            }
            ok = true;
        } else if (addr == 0x2000C) { g_cap = v; ok = true; }
    } else if (cmd == tlm::TLM_READ_COMMAND) {
        u32 v = 0;
        if (addr == 0x20008) {
            u32 st = (g_status == 1) ? (1u << 16) : ((g_status == 2) ? (2u << 16) : 0u);
            v = st | static_cast<u32>(g_records.size() & 0xFFFFu);
            ok = true;
        } else if (addr == 0x2000C) { v = g_cap; ok = true; }
        else if (addr >= 0x20010 && addr <= 0x20018) { v = g_totals[static_cast<std::size_t>((addr - 0x20010) / 4)]; ok = true; }
        else if (addr == 0x2001C) { v = g_mem_crc; ok = true; }
        else if (addr >= 0x30000 && addr < 0x30000 + 16u * 96u) {
            unsigned i = static_cast<unsigned>((addr - 0x30000) / 16);
            unsigned f = static_cast<unsigned>(((addr - 0x30000) % 16) / 4);
            if (i < g_records.size()) {
                const Rec& r = g_records[i];
                v = (f == 0) ? static_cast<u32>(r.core) : (f == 1) ? static_cast<u32>(r.idx) : (f == 2) ? r.dt : r.digest;
            } else v = 0;
            ok = true;
        }
        if (ok) wr32(v);
    }
    tx.set_response_status(ok ? tlm::TLM_OK_RESPONSE : tlm::TLM_ADDRESS_ERROR_RESPONSE);
}
