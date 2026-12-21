#include "device_vp.h"
#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <set>

namespace {
constexpr int INF_INT = 1000000000;
uint32_t crc32_bytes(const uint8_t* p, size_t n) {
    static uint32_t table[256];
    static bool ready = false;
    if (!ready) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            table[i] = c;
        }
        ready = true;
    }
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}
bool is_complex_op(int o) { return o == 6 || o == 7 || o == 8 || o == 9; }
bool is_mem_op(int o) { return o == 13 || o == 14 || o == 15 || o == 17 || o == 18 || o == 19 || o == 20; }

struct StaticInstr {
    int op = 0, d = 0, a = 0, b = 0;
    int imm = 0;
    int target = 0;
    std::vector<int> srcs() const {
        int o = op;
        if (o <= 11) return {a, b};
        if (o == 12) return {a};
        if (o == 13 || o == 14 || o == 15) return {a};
        if (o == 16) return {};
        if (o == 17 || o == 18) return {a, d};
        if (o == 19) return {};
        if (o == 20) return {a, b};
        if (o >= 21 && o <= 23) return {d, a};
        if (o == 24 || o == 25) return {};
        if (o == 26) return {14};
        return {};
    }
    int dest() const {
        if (op <= 16) return d;
        if (op == 20) return d;
        if (op == 25) return 14;
        return -1;
    }
};
StaticInstr decode_word(uint32_t w) {
    StaticInstr s;
    s.op = int(w >> 26);
    s.d = int((w >> 22) & 15u);
    s.a = int((w >> 18) & 15u);
    s.b = int((w >> 14) & 15u);
    int imm12 = int(w & 4095u);
    if (imm12 >= 2048) imm12 -= 4096;
    if (s.op == 16) s.imm = int(w & 65535u);
    else s.imm = imm12;
    s.target = int(w & 1023u);
    return s;
}

struct Tx;
struct StoreEntry;
struct Dyn {
    StaticInstr st;
    int pc = 0, core = 0;
    int pred_next = 0; bool pred_taken = false, pred_is_control = false;
    bool sub_bim = false, sub_gsh = false, sel_gsh = false;
    int snap_ghr = 0; std::vector<int> snap_ras; bool btb_hit = false; int btb_type = -1;
    int fetch_tick = 0, x_tick = 0, s_tick = 0;
    uint32_t result = 0; int result_ready = INF_INT; bool dest_val_ready = false;
    int actual_next = 0; bool actual_taken = false, is_control = false;
    uint32_t addr = 0, store_data = 0;
    bool x_done = false, s_done = false; int x_exit = INF_INT, s_exit = INF_INT;
    int div_iters = 0;
    int service_start = 0, local_end = 0, need = 0, line = 0;
    int mem_state = 0; //0 local 1 wait_mode 2 wait_txn 3 done
    bool waited_mode = false;
    std::shared_ptr<StoreEntry> wait_entry;
    int fence_delay_until = -1;
    std::shared_ptr<Tx> txn;
    std::map<int,uint32_t> src_vals;
};
struct StoreEntry {
    int addr = 0, size = 0, line = 0, enqueue = 0;
    std::array<uint8_t,4> data{};
    bool miss_pending = false;
    std::shared_ptr<Tx> txn;
};
enum class Stage { Pending, Front, Mid, MemPrep, BankCmd, BusWait, Bus, L2Fill, Return, Done };
struct Tx {
    int tid = 0, core = 0;
    int kind = 0; //0 load 1 rfo 2 upgrade 3 scup 4 prefetch
    int line = 0;
    std::shared_ptr<Dyn> dyn;
    std::shared_ptr<StoreEntry> entry;
    int arrival = 0; Stage stage = Stage::Pending; int eligible = 0; int stage_end = -1;
    int outcome = 0; //0 none 1 L2 2 DRAM 3 OWNER 4 UPGRADE 5 SHARERS
    bool allocated = false;
    int complete_tick = INF_INT;
    std::array<uint8_t,16> data{}; bool has_data = false;
    std::vector<int> peers; int owner = -1;
    int bank = 0, row = 0; int next_cmd = 0; //0 none 1 ACT 2 READ
    int victim_line = -1; bool effect_done = false; int front_start = -1;
    bool is_sc = false, is_drain = false, waited_rfo = false, fast_mid = false, waited_pref = false;
    bool from_drain = false;
    bool slow_pref = false;
};

struct Predictor {
    int ghr = 0;
    std::array<int,64> bim{};
    std::array<int,256> gsh{};
    std::array<int,64> cho{};
    struct Btb { bool valid=false; int tag=0, target=0, type=0; };
    std::array<Btb,16> btb{};
    std::vector<int> ras;
    Predictor() { bim.fill(1); gsh.fill(1); cho.fill(2); }
    int lookup(Dyn& dyn) {
        int pc = dyn.pc;
        dyn.snap_ghr = ghr; dyn.snap_ras = ras;
        const Btb& ent = btb[pc & 15];
        bool hit = ent.valid && ent.tag == ((pc >> 4) & 63);
        dyn.btb_hit = hit;
        bool bim_p = bim[pc & 63] >= 2;
        bool gsh_p = gsh[(pc & 255) ^ ghr] >= 2;
        bool sel_g = cho[ghr & 63] >= 2;
        dyn.sub_bim = bim_p; dyn.sub_gsh = gsh_p; dyn.sel_gsh = sel_g;
        dyn.pred_next = pc + 1; dyn.pred_taken = false; dyn.pred_is_control = false;
        if (!hit) return dyn.pred_next;
        dyn.btb_type = ent.type;
        if (ent.type == 0) {
            bool dir = sel_g ? gsh_p : bim_p;
            dyn.pred_is_control = true; dyn.pred_taken = dir;
            if (dir) dyn.pred_next = ent.target;
            ghr = ((ghr << 1) | (dir ? 1 : 0)) & 255;
            return dyn.pred_next;
        } else if (ent.type == 1) {
            dyn.pred_is_control = true; dyn.pred_taken = true; dyn.pred_next = ent.target; return ent.target;
        } else if (ent.type == 2) {
            dyn.pred_is_control = true; dyn.pred_taken = true; dyn.pred_next = ent.target;
            ras.push_back(pc + 1); if ((int)ras.size() > 4) ras.erase(ras.begin());
            return ent.target;
        } else {
            dyn.pred_is_control = true;
            if (!ras.empty()) { dyn.pred_taken = true; dyn.pred_next = ras.back(); ras.pop_back(); }
            else { dyn.pred_taken = false; dyn.pred_next = pc + 1; }
            return dyn.pred_next;
        }
    }
    void train(const Dyn& dyn) {
        int pc = dyn.pc; int op = dyn.st.op;
        if (op >= 21 && op <= 23) {
            bool taken = dyn.actual_taken;
            auto upd = [&](int& v){ v = taken ? std::min(3, v+1) : std::max(0, v-1); };
            upd(bim[pc & 63]); upd(gsh[(pc & 255) ^ dyn.snap_ghr]);
            if (dyn.sub_bim != dyn.sub_gsh) {
                int idx = dyn.snap_ghr & 63;
                bool gcorrect = (dyn.sub_gsh == taken);
                cho[idx] = gcorrect ? std::min(3, cho[idx]+1) : std::max(0, cho[idx]-1);
            }
            btb[pc & 15] = Btb{true, (pc >> 4) & 63, dyn.st.target, 0};
        } else if (op == 24) btb[pc & 15] = Btb{true, (pc >> 4) & 63, dyn.st.target, 1};
        else if (op == 25) btb[pc & 15] = Btb{true, (pc >> 4) & 63, dyn.st.target, 2};
        else if (op == 26) btb[pc & 15] = Btb{true, (pc >> 4) & 63, dyn.actual_next, 3};
    }
    void restore_and_actual(const Dyn& dyn) {
        ghr = dyn.snap_ghr; ras = dyn.snap_ras;
        int op = dyn.st.op;
        if (op >= 21 && op <= 23) ghr = ((ghr << 1) | (dyn.actual_taken ? 1 : 0)) & 255;
        else if (op == 25) { ras.push_back(dyn.pc + 1); if ((int)ras.size() > 4) ras.erase(ras.begin()); }
        else if (op == 26) { if (!ras.empty()) ras.pop_back(); }
    }
};

struct Divider {
    int busy_until = -1;
    std::vector<std::shared_ptr<Dyn>> queue;
    int cursor = 1;
    std::array<int,3> balance{};
    std::shared_ptr<Dyn> owner;
    void request(const std::shared_ptr<Dyn>& d) { queue.push_back(d); }
    void tick_update(int tick) {
        if (tick <= busy_until) {
            bool seen[3] = {false,false,false};
            for (auto& d : queue) seen[d->core] = true;
            for (int c = 0; c < 3; ++c) if (seen[c]) balance[c] = std::min(63, balance[c] + 1);
        }
        if (tick > busy_until && !queue.empty()) {
            std::shared_ptr<Dyn> chosen;
            int best_score = -1, best_rank = 99;
            bool have[3] = {false,false,false};
            for (auto& d : queue) {
                if (have[d->core]) continue;
                have[d->core] = true;
                int rank = (d->core - cursor + 3) % 3;
                int score = balance[d->core];
                if (score > best_score || (score == best_score && rank < best_rank)) {
                    best_score = score; best_rank = rank; chosen = d;
                }
            }
            queue.erase(std::remove(queue.begin(), queue.end(), chosen), queue.end());
            balance[chosen->core] = std::max(0, balance[chosen->core] - (chosen->div_iters + 2));
            int svc = 3 + chosen->div_iters;
            busy_until = tick + svc - 1;
            owner = chosen;
            chosen->s_exit = tick + svc;
            chosen->result_ready = chosen->s_exit;
            cursor = (chosen->core + 1) % 3;
        }
    }
};

struct L2Ent { std::set<int> sharers; int owner = -1; };
struct Ckpt { int idx=0, dt=0; uint32_t digest=0; };

struct CoreState {
    int cid = 0;
    std::array<uint32_t,16> regs{};
    int fetch_pc = 0;
    std::shared_ptr<Dyn> F,D,X,S,W;
    Predictor pred;
    int retired = 0; bool done = false; int done_tick = 0; int arch_next_pc = 0;
    std::vector<Ckpt> ckpts; int last_ckpt_tick = 0;
    std::shared_ptr<Dyn> flush_pending;
    std::vector<std::shared_ptr<StoreEntry>> store_buffer;
    int reservation = -1; int fail_count = 0; int backoff_start = 0;
    std::shared_ptr<StoreEntry> drain_current;
    std::shared_ptr<Tx> drain_txn;
    int drain_next_tick = 0; int drain_write_tick = -1; bool has_drain_write = false;
    bool drain_mode = false;
    int last_lr_line = -999; int last_lr_exit = 0;
};

struct Sim {
    int target = 0;
    std::array<uint8_t,65536> mem{};
    std::array<std::array<StaticInstr,1024>,3> text;
    std::array<int,3> text_len{};
    CoreState cores[3];
    Divider divider;
    int tick = 0;
    std::map<int,char> l1[3];
    std::map<int,std::vector<int>> l1_order[3];
    std::map<int,L2Ent> l2;
    std::map<int,std::vector<int>> l2_order;
    int dram_open[4];
    int bank_ready[4]{};
    std::vector<std::shared_ptr<Tx>> txns; int txn_seq = 0;
    int l2_port_next = 0, cmd_next = 0, bus_next = 0;
    int refresh_next = 128, refresh_bank = 0;
    int scrub_next = 64, scrub_pending = 0;
    std::map<int,int> refresh_pending;
    int dir_res[3];
    std::vector<std::array<int,3>> pref_streams[3];
    int pref_repl[3]{};
    std::set<int> pref_unused[3];
    Sim(int tgt, const std::array<uint8_t,65536>& init_mem,
        const std::array<std::array<uint32_t,1024>,3>& imem,
        const std::array<int,3>& lens) : target(tgt) {
        mem = init_mem;
        for (int c = 0; c < 3; ++c) {
            for (int i = 0; i < 1024; ++i) text[c][i] = decode_word(imem[c][i]);
            text_len[c] = lens[c];
            cores[c].cid = c; cores[c].regs.fill(0); cores[c].regs[15] = uint32_t(c);
            dir_res[c] = -1;
        }
        for (int i = 0; i < 4; ++i) dram_open[i] = -1;
    }
    uint32_t reg_val(CoreState& core, int r, const Dyn* consumer) {
        if (r == 0) return 0;
        if (r == 15) return uint32_t(core.cid);
        for (auto* slot : {&core.S, &core.W}) {
            auto& d = *slot;
            if (d && d.get() != consumer && d->st.dest() == r && d->dest_val_ready) return d->result;
        }
        return core.regs[r];
    }
    int src_ready_tick(CoreState& core, const Dyn& dyn) {
        int rt = 0;
        for (int r : dyn.st.srcs()) {
            if (r == 0 || r == 15) continue;
            Dyn* prod = nullptr;
            for (auto* slot : {&core.X, &core.S, &core.W}) {
                auto& d = *slot;
                if (d && d->st.dest() == r) { prod = d.get(); break; }
            }
            if (prod) rt = std::max(rt, prod->result_ready);
        }
        return rt;
    }
    void fetch(CoreState& core) {
        if (core.done || core.F) return;
        int pc = core.fetch_pc;
        StaticInstr st = (pc >= 0 && pc < text_len[core.cid]) ? text[core.cid][pc] : decode_word(0);
        auto dyn = std::make_shared<Dyn>();
        dyn->st = st; dyn->pc = pc; dyn->core = core.cid; dyn->fetch_tick = tick;
        int nxt = core.pred.lookup(*dyn);
        core.fetch_pc = nxt;
        core.F = dyn;
    }
    void execute_x(CoreState& core, Dyn& dyn) {
        const StaticInstr& st = dyn.st; dyn.x_tick = tick;
        for (int r : st.srcs()) dyn.src_vals[r] = reg_val(core, r, &dyn);
        auto v = [&](int r)->uint32_t{ auto it = dyn.src_vals.find(r); return it == dyn.src_vals.end() ? 0 : it->second; };
        int o = st.op; uint32_t result = 0; bool dest_ready = true;
        dyn.actual_next = dyn.pc + 1; dyn.actual_taken = false; dyn.is_control = false;
        dyn.x_exit = tick;
        if (o <= 11) {
            uint32_t x = v(st.a), y = v(st.b);
            if (o == 0) result = x + y;
            else if (o == 1) result = x - y;
            else if (o == 2) result = x & y;
            else if (o == 3) result = x | y;
            else if (o == 4) result = x ^ y;
            else if (o == 5) result = (int32_t(x) < int32_t(y)) ? 1 : 0;
            else if (o == 6) result = (x << 2) + y;
            else if (o == 7) result = ((x >> 7) | (x << 25)) ^ y;
            else if (o == 8) result = (x & 0xFFFFu) * (y & 0xFFFFu);
            else if (o == 9) result = x >> (y & 31u);
            else if (o == 10) result = (y == 0) ? 0xFFFFFFFFu : x / y;
            else if (o == 11) result = (y == 0) ? x : x % y;
            if (o == 10 || o == 11) {
                int it = 0;
                if (!(x == 0 || y == 0 || x < y)) {
                    int blx = 32 - __builtin_clz(x), bly = 32 - __builtin_clz(y);
                    it = (blx - bly + 2) / 2;
                }
                dyn.div_iters = it;
                dyn.result_ready = INF_INT;
            } else if (is_complex_op(o)) dyn.result_ready = INF_INT;
            else dyn.result_ready = tick + 1;
        } else if (o == 12) { result = v(st.a) + uint32_t(st.imm); dyn.result_ready = tick + 1; }
        else if (o >= 13 && o <= 15) { dyn.addr = v(st.a) + uint32_t(st.imm); dest_ready = false; dyn.result_ready = INF_INT; }
        else if (o == 16) { result = uint32_t(st.imm) << 16; dyn.result_ready = tick + 1; }
        else if (o == 17 || o == 18) { dyn.addr = v(st.a) + uint32_t(st.imm); dyn.store_data = v(st.d); }
        else if (o == 19) {}
        else if (o == 20) { dyn.addr = v(st.a) + uint32_t(st.imm); dyn.store_data = v(st.b); dest_ready = false; dyn.result_ready = INF_INT; }
        else if (o >= 21 && o <= 23) {
            dyn.is_control = true; uint32_t x = v(st.d), y = v(st.a);
            bool taken = (o == 21) ? (x == y) : (o == 22) ? (x != y) : (x < y);
            dyn.actual_taken = taken; dyn.actual_next = taken ? st.target : dyn.pc + 1; dyn.result_ready = tick + 1;
        } else if (o == 24) { dyn.is_control = true; dyn.actual_taken = true; dyn.actual_next = st.target; }
        else if (o == 25) { dyn.is_control = true; dyn.actual_taken = true; dyn.actual_next = st.target; result = uint32_t((dyn.pc + 1) & 1023); dyn.result_ready = tick + 1; }
        else if (o == 26) { dyn.is_control = true; dyn.actual_taken = true; dyn.actual_next = int(v(14) & 1023u); }
        dyn.result = result; dyn.dest_val_ready = dest_ready; dyn.x_done = true;
        if (dyn.is_control) {
            bool actual_taken_control = dyn.actual_taken || o == 24 || o == 25 || o == 26;
            bool mispred = false;
            if (dyn.pred_taken != actual_taken_control) mispred = true;
            else if (actual_taken_control && dyn.pred_next != dyn.actual_next) mispred = true;
            if (mispred) core.flush_pending = core.X;
        }
    }
    // cache helpers
    int l1_state(int cid, int line) { auto it = l1[cid].find(line); return it == l1[cid].end() ? 0 : it->second; }
    void l1_touch(int cid, int line) {
        auto& lst = l1_order[cid][line & 15];
        lst.erase(std::remove(lst.begin(), lst.end(), line), lst.end());
        lst.push_back(line);
    }
    void l1_remove(int cid, int line) {
        pref_unused[cid].erase(line);
        if (l1[cid].erase(line)) {
            auto& lst = l1_order[cid][line & 15];
            lst.erase(std::remove(lst.begin(), lst.end(), line), lst.end());
        }
        CoreState& c = cores[cid];
        if (c.reservation == line) { c.reservation = -1; if (dir_res[cid] == line) dir_res[cid] = -1; }
        auto it = l2.find(line);
        if (it != l2.end()) { it->second.sharers.erase(cid); if (it->second.owner == cid) it->second.owner = -1; }
    }
    void l1_install(int cid, int line, char state) {
        if (l1[cid].count(line)) { l1[cid][line] = state; l1_touch(cid, line); return; }
        auto& lst = l1_order[cid][line & 15];
        if ((int)lst.size() >= 4) { int victim = lst[0]; l1_remove(cid, victim); }
        l1[cid][line] = state; l1_touch(cid, line);
    }
    void l2_touch(int line) {
        auto& lst = l2_order[line & 63];
        lst.erase(std::remove(lst.begin(), lst.end(), line), lst.end());
        lst.push_back(line);
    }
    void l2_evict(int line) {
        auto it = l2.find(line);
        L2Ent ent; bool had = it != l2.end();
        if (had) { ent = it->second; l2.erase(it); }
        auto& lst = l2_order[line & 63];
        lst.erase(std::remove(lst.begin(), lst.end(), line), lst.end());
        if (had) {
            for (int cid : ent.sharers) l1_remove(cid, line);
            if (ent.owner >= 0) l1_remove(ent.owner, line);
        }
    }
    L2Ent& l2_install(int line) {
        auto it = l2.find(line);
        if (it != l2.end()) { l2_touch(line); return it->second; }
        auto& lst = l2_order[line & 63];
        if ((int)lst.size() >= 4) l2_evict(lst[0]);
        auto& e = l2[line]; e = L2Ent{}; l2_touch(line); return e;
    }
    std::array<uint8_t,4> overlay_data(CoreState& core, int addr, int need) {
        std::array<uint8_t,4> b{};
        for (int i = 0; i < need; ++i) b[i] = mem[addr + i];
        for (auto& ent : core.store_buffer)
            for (int i = 0; i < need; ++i) { int aa = addr + i; if (ent->addr <= aa && aa < ent->addr + ent->size) b[i] = ent->data[aa - ent->addr]; }
        return b;
    }

    void pref_issue(CoreState& core, int pline, int arrival) {
        if (pline < 0 || pline > 4095) return;
        if (l1[core.cid].count(pline)) return;
        for (auto& tx : txns) if (tx->line == pline && tx->stage != Stage::Done) return;
        for (auto& tx : txns) if (tx->kind == 4 && tx->core == core.cid && tx->stage != Stage::Done) return;
        create_txn(core.cid, 4, pline, nullptr, nullptr, arrival);
    }
    void pref_train(CoreState& core, int line, int arrival) {
        auto& streams = pref_streams[core.cid];
        for (auto& e : streams) {
            if (e[1] != 0 && e[0] + e[1] == line) {
                e[2] = std::min(3, e[2] + 1); e[0] = line;
                if (e[2] >= 2) pref_issue(core, line + e[1], arrival);
                return;
            }
        }
        for (auto& e : streams) {
            if (e[1] == 0) {
                int delta = line - e[0];
                if (delta != 0 && delta >= -4 && delta <= 4) { e[1] = delta; e[2] = 1; e[0] = line; return; }
            }
        }
        if ((int)streams.size() < 4) streams.push_back({line, 0, 0});
        else { int idx = pref_repl[core.cid] % 4; pref_repl[core.cid]++; streams[idx] = {line, 0, 0}; }
    }
    std::shared_ptr<Tx> create_txn(int cid, int kind, int line, std::shared_ptr<Dyn> dyn, std::shared_ptr<StoreEntry> entry, int arrival, bool is_sc=false, bool is_drain=false) {
        auto tx = std::make_shared<Tx>();
        tx->tid = txn_seq++; tx->core = cid; tx->kind = kind; tx->line = line; tx->dyn = dyn; tx->entry = entry;
        tx->arrival = arrival; tx->eligible = arrival; tx->is_sc = is_sc; tx->is_drain = is_drain;
        tx->bank = line & 3; tx->row = line >> 6;
        txns.push_back(tx); return tx;
    }
    void init_s(CoreState& core, Dyn& dyn) {
        dyn.s_tick = tick; dyn.s_done = true; dyn.s_exit = INF_INT;
        int o = dyn.st.op; dyn.mem_state = 0; dyn.txn.reset(); dyn.service_start = tick;
        if (o == 10 || o == 11) { divider.request(core.S); return; }
        if (!is_mem_op(o)) {
            dyn.s_exit = tick;
            if (is_complex_op(o)) dyn.result_ready = dyn.s_exit + 1;
            return;
        }
        if (o == 15) dyn.service_start = std::max(tick, core.backoff_start);
        dyn.local_end = dyn.service_start + 2;
        if (o == 13 || o == 14 || o == 15 || o == 17 || o == 18 || o == 20) {
            uint32_t addr; int need;
            if (o == 14 || o == 18) { addr = dyn.addr & 0xFFFEu; need = 2; }
            else { addr = dyn.addr & 0xFFFCu; need = 4; }
            dyn.addr = addr; dyn.need = need; dyn.line = int(addr >> 4);
        }
        if (o == 13 || o == 14) {
            int need = dyn.need; int addr = int(dyn.addr);
            std::shared_ptr<StoreEntry> fwd;
            for (int i = (int)core.store_buffer.size() - 1; i >= 0; --i) {
                auto& ent = core.store_buffer[i];
                if (ent->addr <= addr && addr + need <= ent->addr + ent->size) { fwd = ent; break; }
            }
            if (fwd) {
                uint32_t val = 0;
                for (int i = need - 1; i >= 0; --i) val = (val << 8) | fwd->data[addr - fwd->addr + i];
                dyn.result = val; dyn.dest_val_ready = false;
                if (core.drain_mode) dyn.mem_state = 1;
                else { dyn.s_exit = dyn.local_end; dyn.result_ready = dyn.s_exit + 1; dyn.mem_state = 3; }
                return;
            }
        }
    }
    void finish_dyn_txn(CoreState& core, Dyn& dyn, Tx& tx) {
        int o = dyn.st.op;
        if (o == 13 || o == 14 || o == 15) {
            std::array<uint8_t,4> b{};
            int off = int(dyn.addr) - (dyn.line << 4);
            if (tx.has_data) for (int i = 0; i < dyn.need; ++i) b[i] = tx.data[off + i];
            else b = overlay_data(core, int(dyn.addr), dyn.need);
            for (auto& ent : core.store_buffer)
                for (int i = 0; i < dyn.need; ++i) { int aa = int(dyn.addr) + i; if (ent->addr <= aa && aa < ent->addr + ent->size) b[i] = ent->data[aa - ent->addr]; }
            uint32_t val = 0; for (int i = dyn.need - 1; i >= 0; --i) val = (val << 8) | b[i];
            dyn.result = val; dyn.dest_val_ready = false; dyn.result_ready = tx.complete_tick + 1;
            if (o == 15) { core.reservation = dyn.line; dir_res[core.cid] = dyn.line; core.last_lr_line = dyn.line; core.last_lr_exit = tx.complete_tick; }
        } else if (o == 20) {
            if (core.reservation == dyn.line && dir_res[core.cid] == dyn.line) {
                for (int i = 0; i < 4; ++i) mem[dyn.addr + i] = uint8_t(dyn.store_data >> (8*i));
                if (l1[core.cid].count(dyn.line)) l1[core.cid][dyn.line] = 'M';
                dyn.result = 0; core.fail_count = 0; core.backoff_start = 0;
            } else {
                dyn.result = 1; core.fail_count = std::min(15, core.fail_count + 1);
                core.backoff_start = tx.complete_tick + (1 << std::min(core.fail_count, 5)) - 1;
            }
            dyn.dest_val_ready = false; dyn.result_ready = tx.complete_tick + 1;
            core.reservation = -1; dir_res[core.cid] = -1;
        }
    }
    void progress_s(CoreState& core, Dyn& dyn) {
        if (!is_mem_op(dyn.st.op)) return;
        if (dyn.mem_state == 3) return;
        int t = tick, o = dyn.st.op;
        if (t < dyn.service_start) return;
        if (dyn.mem_state == 1) {
            if (!core.drain_mode && t >= dyn.local_end) { dyn.s_exit = t; dyn.result_ready = t + 1; dyn.mem_state = 3; }
            return;
        }
        if (o == 17 || o == 18) {
            if (t >= dyn.local_end && (int)core.store_buffer.size() < 6) {
                auto ent = std::make_shared<StoreEntry>();
                ent->addr = int(dyn.addr); ent->line = dyn.line; ent->enqueue = t;
                if (o == 17) { ent->size = 4; for (int i = 0; i < 4; ++i) ent->data[i] = uint8_t(dyn.store_data >> (8*i)); }
                else { ent->size = 2; ent->data[0] = uint8_t(dyn.store_data); ent->data[1] = uint8_t(dyn.store_data >> 8); }
                core.store_buffer.push_back(ent);
                if ((int)core.store_buffer.size() >= 4) core.drain_mode = true;
                dyn.s_exit = t; dyn.mem_state = 3;
            }
            return;
        }
        if (o == 19) {
            if (t >= dyn.local_end && core.store_buffer.empty()) {
                if (dyn.fence_delay_until < 0) {
                    bool _fp = false; for (auto& tx2 : txns) if (tx2->kind == 4 && tx2->core == core.cid && tx2->stage != Stage::Done && tx2->from_drain) _fp = true;
                    dyn.fence_delay_until = t + (_fp ? 4 : 0);
                }
                if (t >= dyn.fence_delay_until) { dyn.s_exit = t; dyn.mem_state = 3; }
            }
            return;
        }
        if (dyn.txn) {
            if (dyn.txn->complete_tick <= t) { finish_dyn_txn(core, dyn, *dyn.txn); dyn.s_exit = dyn.txn->complete_tick; dyn.mem_state = 3; }
            return;
        }
        if (t < dyn.local_end) return;
        if (o == 15 || o == 20) { if (!core.store_buffer.empty()) return; }
        else {
            if (core.drain_mode) { dyn.waited_mode = true; return; }
            if ((o == 13 || o == 14)) {
                bool overlap = false;
                for (auto& ent : core.store_buffer) if (ent->addr < int(dyn.addr) + dyn.need && int(dyn.addr) < ent->addr + ent->size) overlap = true;
                if (overlap) return;
            }
            if (!dyn.waited_mode) {
                bool blocking = (bool)core.drain_txn || (core.drain_current && core.drain_current->miss_pending);
                if (blocking) {
                    if (!dyn.wait_entry) { dyn.wait_entry = core.drain_current; return; }
                    bool _in = false; for (auto& e : core.store_buffer) if (e == dyn.wait_entry) _in = true;
                    if (_in) return;
                }
            }
        }
        if (o == 13 || o == 14 || o == 15) {
            int state = l1_state(core.cid, dyn.line);
            if (state) { bool _pb = false; for (auto& tx2 : txns) if (tx2->kind == 4 && tx2->core == core.cid && tx2->complete_tick == t) _pb = true; if (_pb) return; }
            if (state) {
                auto b = overlay_data(core, int(dyn.addr), dyn.need);
                uint32_t val = 0; for (int i = dyn.need - 1; i >= 0; --i) val = (val << 8) | b[i];
                dyn.result = val; dyn.dest_val_ready = false;
                dyn.s_exit = t; dyn.result_ready = t + 1; dyn.mem_state = 3; l1_touch(core.cid, dyn.line); pref_unused[core.cid].erase(dyn.line);
                if (o == 15) { core.reservation = dyn.line; dir_res[core.cid] = dyn.line; core.last_lr_line = dyn.line; core.last_lr_exit = t; }
                return;
            } else {
                for (auto& tx2 : txns) {
                    if (tx2->kind == 4 && tx2->core == core.cid && tx2->line == dyn.line && tx2->stage != Stage::Done) {
                        dyn.txn = tx2; dyn.mem_state = 2; return;
                    }
                }
                dyn.txn = create_txn(core.cid, 0, dyn.line, core.S, nullptr, t + 1);
                dyn.mem_state = 2;
                if (o == 13 || o == 14) pref_train(core, dyn.line, t + 1);
                return;
            }
        }
        if (o == 20) {
            bool res_ok = (core.reservation == dyn.line);
            int state = l1_state(core.cid, dyn.line);
            if (res_ok && (state == 'E' || state == 'M')) {
                for (int i = 0; i < 4; ++i) mem[dyn.addr + i] = uint8_t(dyn.store_data >> (8*i));
                l1[core.cid][dyn.line] = 'M'; l1_touch(core.cid, dyn.line);
                auto it = l2.find(dyn.line);
                if (it != l2.end()) { it->second.owner = core.cid; it->second.sharers = {core.cid}; }
                dyn.result = 0; dyn.dest_val_ready = false; dyn.s_exit = t; dyn.result_ready = t + 1; dyn.mem_state = 3;
                core.reservation = -1; dir_res[core.cid] = -1; core.fail_count = 0; core.backoff_start = 0;
                return;
            }
            if (res_ok && state == 'S') {
                int arr = t + 1;
                if (core.last_lr_line == dyn.line) arr = std::max(arr, core.last_lr_exit + 6);
                dyn.txn = create_txn(core.cid, 3, dyn.line, core.S, nullptr, arr, true);
                dyn.mem_state = 2; return;
            }
            dyn.result = 1; dyn.dest_val_ready = false; dyn.s_exit = t; dyn.result_ready = t + 1; dyn.mem_state = 3;
            core.reservation = -1; dir_res[core.cid] = -1;
            core.fail_count = std::min(15, core.fail_count + 1);
            core.backoff_start = t + (1 << std::min(core.fail_count, 5)) - 1;
            return;
        }
    }
    void drain_tick_core(CoreState& core) {
        int t = tick;
        if (core.drain_current && core.has_drain_write && t >= core.drain_write_tick) {
            auto ent = core.drain_current; int line = ent->line;
            if (!l1[core.cid].count(line)) {
                l1_install(core.cid, line, 'M');
                auto& e2 = l2_install(line); e2.sharers = {core.cid}; e2.owner = core.cid;
            } else { l1[core.cid][line] = 'M'; l1_touch(core.cid, line); }
            for (int i = 0; i < ent->size; ++i) mem[ent->addr + i] = ent->data[i];
            core.store_buffer.erase(std::remove(core.store_buffer.begin(), core.store_buffer.end(), ent), core.store_buffer.end());
            if ((int)core.store_buffer.size() <= 1) core.drain_mode = false;
            core.drain_current.reset(); core.has_drain_write = false; core.drain_txn.reset(); core.drain_next_tick = t;
            if (core.S && core.S->wait_entry == ent) core.drain_next_tick = t + 2;
        }
        if (core.drain_current) return;
        if (core.store_buffer.empty()) return;
        auto ent = core.store_buffer[0];
        if (t < ent->enqueue + 1 || t < core.drain_next_tick) return;
        core.drain_current = ent; int line = ent->line; int state = l1_state(core.cid, line);
        if (state == 'E' || state == 'M') { core.drain_write_tick = t + 1; core.has_drain_write = true; ent->miss_pending = false; return; }
        ent->miss_pending = true;
        int kind = (state == 'S') ? 2 : 1;
        auto tx = create_txn(core.cid, kind, line, nullptr, ent, t, false, true);
        core.drain_txn = tx; ent->txn = tx;
        {
            bool pref_use = pref_unused[core.cid].count(line) > 0;
            if (!pref_use) for (auto& o : txns) if (o->kind == 4 && o->core == core.cid && o->line == line && o->stage != Stage::Done) pref_use = true;
            pref_unused[core.cid].erase(line);
            int _npseq = txn_seq;
            if (!pref_use) pref_train(core, line, t);
            for (auto& o : txns) if (o->tid >= _npseq) o->from_drain = true;
        }
    }
    int txn_front_outcome(Tx& tx) {
        int line = tx.line; auto it = l2.find(line); int coreid = tx.core;
        bool has = it != l2.end();
        if (tx.kind == 0 || tx.kind == 4) {
            if (!has) { tx.outcome = 2; return 1; }
            if (it->second.owner >= 0 && it->second.owner != coreid) {
                tx.outcome = 3; tx.owner = it->second.owner; tx.peers = {tx.owner};
                if (tx.waited_rfo) tx.fast_mid = true;
                return 1;
            }
            tx.outcome = 1; return 3;
        }
        if (tx.kind == 2 || tx.kind == 3) {
            tx.outcome = 4; tx.peers.clear();
            if (has) for (int c : it->second.sharers) if (c != coreid) tx.peers.push_back(c);
            std::sort(tx.peers.begin(), tx.peers.end());
            return 1;
        }
        if (tx.kind == 1) {
            if (!has) { tx.outcome = 2; return 1; }
            if (it->second.owner >= 0 && it->second.owner != coreid) { tx.outcome = 3; tx.owner = it->second.owner; tx.peers = {tx.owner}; return 1; }
            bool others = false; for (int c : it->second.sharers) if (c != coreid) others = true;
            if (others) { tx.outcome = 5; tx.peers.clear(); for (int c : it->second.sharers) if (c != coreid) tx.peers.push_back(c); std::sort(tx.peers.begin(), tx.peers.end()); return 3; }
            tx.outcome = 1; return 3;
        }
        return 1;
    }
    void txn_apply_mid_effect(Tx& tx) {
        if (tx.effect_done) return;
        tx.effect_done = true; int line = tx.line;
        if (tx.outcome == 1) { for (int i = 0; i < 16; ++i) tx.data[i] = mem[line*16 + i];
            tx.has_data = true; }
        else if (tx.outcome == 3) {
            for (int i = 0; i < 16; ++i) tx.data[i] = mem[line*16 + i];
            tx.has_data = true;
            if (tx.kind == 0 || tx.kind == 4) {
                int st = l1_state(tx.owner, line);
                if (st == 'E' || st == 'M') l1[tx.owner][line] = 'S';
                auto it = l2.find(line); if (it != l2.end()) { it->second.owner = -1; it->second.sharers.insert(tx.owner); }
            } else if (tx.kind == 1) {
                l1_remove(tx.owner, line);
                auto it = l2.find(line); if (it != l2.end()) it->second.owner = -1;
            }
        } else if (tx.outcome == 5) {
            for (int i = 0; i < 16; ++i) tx.data[i] = mem[line*16 + i];
            tx.has_data = true;
            for (int p : tx.peers) l1_remove(p, line);
            auto it = l2.find(line); if (it != l2.end()) { it->second.sharers = {tx.core}; it->second.owner = tx.core; }
        } else if (tx.outcome == 4) {
            for (int p : tx.peers) l1_remove(p, line);
            auto it = l2.find(line); if (it != l2.end()) { it->second.sharers = {tx.core}; it->second.owner = tx.core; }
        }
    }
    void txn_complete(Tx& tx) {
        int line = tx.line; CoreState& core = cores[tx.core];
        if (tx.kind == 0) {
            auto& ent = l2_install(line);
            bool has_waiter = false;
            for (auto& o : txns) if (o.get() != &tx && o->stage == Stage::Pending && o->line == line) has_waiter = true;
            if (tx.outcome == 2 && has_waiter) { ent.sharers = {tx.core}; ent.owner = -1; l1_install(tx.core, line, 'S'); }
            else if (tx.outcome == 2) { ent.sharers = {tx.core}; ent.owner = tx.core; l1_install(tx.core, line, 'E'); }
            else if (tx.outcome == 3) { ent.sharers.insert(tx.core); ent.owner = -1; l1_install(tx.core, line, 'S'); }
            else {
                ent.sharers.insert(tx.core);
                if (ent.sharers.size() == 1 && !has_waiter) { ent.owner = tx.core; l1_install(tx.core, line, 'E'); }
                else l1_install(tx.core, line, 'S');
            }
        } else if (tx.kind == 4) {
            auto& ent = l2_install(line);
            ent.sharers.insert(tx.core); pref_unused[tx.core].insert(line);
            if (tx.outcome == 3) ent.owner = -1;
            if (!l1[tx.core].count(line)) {
                auto& lst = l1_order[tx.core][line & 15];
                if ((int)lst.size() >= 4) l1_remove(tx.core, lst[0]);
                l1[tx.core][line] = 'S'; lst.insert(lst.begin(), line);
            } else l1[tx.core][line] = 'S';
        } else if (tx.kind == 1 || tx.kind == 2) {
            auto& ent = l2_install(line); ent.sharers = {tx.core}; ent.owner = tx.core;
            if (core.drain_current && core.drain_txn.get() == &tx) { core.drain_write_tick = tx.complete_tick + (tx.waited_pref ? 3 : 2); core.has_drain_write = true; }
        } else if (tx.kind == 3) {
            auto it = l2.find(line); if (it != l2.end()) { it->second.sharers = {tx.core}; it->second.owner = tx.core; }
        }
    }
    void memory_tick() {
        int t = tick;
        while (refresh_next <= t) {
            refresh_pending[refresh_bank] = refresh_next;
            refresh_bank = (refresh_bank + 1) & 3; refresh_next += 128;
        }
        for (auto& core : cores) drain_tick_core(core);
        for (auto& txp : txns) {
            Tx& tx = *txp;
            if (tx.stage_end >= 0 && tx.stage_end < t && tx.stage != Stage::Pending && tx.stage != Stage::BankCmd && tx.stage != Stage::BusWait && tx.stage != Stage::L2Fill && tx.stage != Stage::Done) {
                if (tx.stage == Stage::Front) {
                    if (tx.outcome == 1) { txn_apply_mid_effect(tx); tx.stage = Stage::Return; tx.eligible = t; tx.stage_end = t + 5; tx.complete_tick = tx.stage_end; }
                    else if (tx.outcome == 2) { tx.stage = Stage::MemPrep; tx.eligible = t; tx.stage_end = t + 2; }
                    else if (tx.outcome == 3 || tx.outcome == 4 || tx.outcome == 5) {
                        tx.stage = Stage::Mid; tx.eligible = t;
                        tx.stage_end = tx.front_start + (tx.fast_mid ? 3 : 7 + std::max(0, (int)tx.peers.size() - 1));
                    } else { tx.stage = Stage::Return; tx.eligible = t; tx.stage_end = t + 5; tx.complete_tick = tx.stage_end; }
                } else if (tx.stage == Stage::Mid) { txn_apply_mid_effect(tx); tx.stage = Stage::Return; tx.eligible = t; tx.stage_end = t + 5; tx.complete_tick = tx.stage_end; }
                else if (tx.stage == Stage::MemPrep) { tx.stage = Stage::BankCmd; tx.eligible = t; tx.stage_end = -1; tx.next_cmd = 0; }
                else if (tx.stage == Stage::Bus) { tx.stage = Stage::L2Fill; tx.eligible = t; tx.stage_end = -1; }
                else if (tx.stage == Stage::Return) { tx.stage = Stage::Done; tx.complete_tick = tx.stage_end; txn_complete(tx); }
            }
        }
        // refresh
        int refresh_started = -1;
        if (cmd_next <= t && !refresh_pending.empty()) {
            std::vector<int> banks;
            for (auto& kv : refresh_pending) banks.push_back(kv.first);
            std::sort(banks.begin(), banks.end(), [&](int a, int b){ return refresh_pending[a] < refresh_pending[b]; });
            for (int bank : banks) {
                bool active = false;
                for (auto& txp : txns) { Tx& tx = *txp; if (tx.bank == bank && ((tx.stage == Stage::BankCmd && tx.next_cmd == 2) || tx.stage == Stage::BusWait || (tx.stage == Stage::Bus && tx.stage_end > t) || (tx.stage == Stage::BankCmd && tx.next_cmd == 1 && !tx.is_drain))) active = true; }
                if (!active && t >= bank_ready[bank]) { refresh_started = bank; break; }
            }
            if (refresh_started >= 0) {
                int bank = refresh_started; refresh_pending.erase(bank); bool was_open = dram_open[bank] >= 0; dram_open[bank] = -1; bank_ready[bank] = t + (was_open ? 18 : 13);
            }
        }
        while (scrub_next <= t) { scrub_pending += 2; scrub_next += 64; }
        // L2 port
        struct Req { int key0, key1, core, tid; std::shared_ptr<Tx> tx; };
        std::vector<Req> reqs;
        std::vector<std::shared_ptr<Tx>> active_tx;
        for (auto& txp : txns) if (txp->allocated && txp->stage != Stage::Done) active_tx.push_back(txp);
        for (auto& txp : txns) if (txp->stage == Stage::Pending)
            for (auto& a : active_tx) {
                if (a->line == txp->line && a->kind == 1) txp->waited_rfo = true;
                if (a->line == txp->line && a->kind == 4) txp->waited_pref = true;
            }
        for (auto& txp : txns) {
            Tx& tx = *txp;
            if (tx.stage == Stage::Pending && tx.arrival <= t) {
                { int _np = 0; for (auto& a : active_tx) if (a->kind != 4) _np++; if (_np >= 4) continue; }
                bool conflict = false;
                for (auto& a : active_tx) {
                    bool rel = false;
                    if (a->stage == Stage::Return) {
                        if (a->outcome == 1) rel = (t >= a->front_start + 4);
                        else rel = (a->outcome == 3 || a->outcome == 4 || a->outcome == 5);
                    }
                    if ((a->line == tx.line && !rel) || a->victim_line == tx.line) conflict = true;
                }
                if (conflict) continue;
                reqs.push_back({tx.arrival, 1, tx.core, tx.tid, txp});
            } else if (tx.stage == Stage::L2Fill && tx.eligible <= t) reqs.push_back({tx.eligible, 0, tx.core, tx.tid, txp});
        }
        if (scrub_pending > 0 && l2_port_next <= t) {
            bool _fill = false; for (auto& txp2 : txns) if (txp2->stage == Stage::L2Fill && txp2->eligible <= t) _fill = true;
            if (!_fill) { scrub_pending -= 1; l2_port_next = t + 1; }
        }
        if (!reqs.empty() && l2_port_next <= t) {
            std::sort(reqs.begin(), reqs.end(), [](const Req& a, const Req& b){
                if (a.key0 != b.key0) return a.key0 < b.key0;
                if (a.key1 != b.key1) return a.key1 < b.key1;
                if (a.core != b.core) return a.core < b.core;
                return a.tid < b.tid; });
            auto txp = reqs[0].tx; Tx& tx = *txp;
            if (tx.stage == Stage::Pending) {
                tx.allocated = true; tx.front_start = t;
                if (tx.kind == 4) { for (auto& a : txns) if (a.get() != &tx && a->kind == 4 && a->core != tx.core && a->allocated && a->stage == Stage::BankCmd) tx.slow_pref = true; }
                int dur = txn_front_outcome(tx);
                if (tx.outcome == 2 && !l2.count(tx.line)) {
                    auto& lst = l2_order[tx.line & 63];
                    if ((int)lst.size() >= 4) tx.victim_line = lst[0];
                }
                tx.stage = Stage::Front; tx.stage_end = t + dur - 1; l2_port_next = t + dur;
                if (l2.count(tx.line)) l2_touch(tx.line);
            } else {
                for (int i = 0; i < 16; ++i) tx.data[i] = mem[tx.line*16 + i];
                tx.has_data = true;
                l2_install(tx.line);
                l2_port_next = t + 1; tx.stage = Stage::Return; tx.eligible = t + 1; tx.stage_end = t + 6 + (tx.slow_pref ? 1 : 0); tx.complete_tick = tx.stage_end;
            }
        }
        // bank commands
        if (cmd_next <= t) {
            struct Cand { int fs, core, tid; std::shared_ptr<Tx> tx; };
            std::vector<Cand> cand;
            for (auto& txp : txns) {
                Tx& tx = *txp;
                if (tx.stage == Stage::BankCmd && tx.eligible <= t) {
                    if (t < bank_ready[tx.bank]) continue;
                    if (refresh_pending.count(tx.bank) && tx.next_cmd == 0) continue;
                    cand.push_back({tx.front_start, tx.core, tx.tid, txp});
                }
            }
            if (!cand.empty()) {
                std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b){
                    if (a.fs != b.fs) return a.fs < b.fs;
                    if (a.core != b.core) return a.core < b.core;
                    return a.tid < b.tid; });
                auto txp = cand[0].tx; Tx& tx = *txp; int bank = tx.bank, row = tx.row;
                int cmd; //0 PRE 1 ACT 2 READ
                if (tx.next_cmd == 0) {
                    if (dram_open[bank] < 0) cmd = 1;
                    else if (dram_open[bank] == row) cmd = 2;
                    else cmd = 0;
                } else cmd = tx.next_cmd;
                cmd_next = t + 1;
                if (cmd == 0) { dram_open[bank] = -1; bank_ready[bank] = t + 5; tx.next_cmd = 1; tx.eligible = t + 5; }
                else if (cmd == 1) { dram_open[bank] = row; bank_ready[bank] = t + 5; tx.next_cmd = 2; tx.eligible = t + 5; }
                else { bank_ready[bank] = t + 4; tx.next_cmd = 0; tx.stage = Stage::BusWait; tx.eligible = t + 3; tx.stage_end = -1; }
            }
        }
        // bus
        if (bus_next <= t) {
            struct Cand { int el, fs, core, tid; std::shared_ptr<Tx> tx; };
            std::vector<Cand> cand;
            for (auto& txp : txns) { Tx& tx = *txp; if (tx.stage == Stage::BusWait && tx.eligible <= t) cand.push_back({tx.eligible, tx.front_start, tx.core, tx.tid, txp}); }
            if (!cand.empty()) {
                std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b){
                    if (a.el != b.el) return a.el < b.el;
                    if (a.fs != b.fs) return a.fs < b.fs;
                    if (a.core != b.core) return a.core < b.core;
                    return a.tid < b.tid; });
                auto txp = cand[0].tx; txp->stage = Stage::Bus; txp->stage_end = t + 3; bus_next = t + 4;
            }
        }
    }
    void cleanup_txns() {
        txns.erase(std::remove_if(txns.begin(), txns.end(), [](const std::shared_ptr<Tx>& tx){ return tx->stage == Stage::Done; }), txns.end());
    }
    bool step() {
        ++tick; int t = tick;
        for (auto& core : cores) fetch(core);
        for (auto& core : cores) {
            if (core.X && !core.X->x_done) execute_x(core, *core.X);
            if (core.S && !core.S->s_done) init_s(core, *core.S);
        }
        divider.tick_update(t);
        memory_tick();
        for (auto& core : cores) if (core.S && core.S->s_done) progress_s(core, *core.S);
        cleanup_txns();
        for (auto& core : cores) {
            bool flushing = false;
            auto xd0 = core.X;
            if (xd0 && xd0->is_control && xd0->x_tick == t) {
                if (core.flush_pending == xd0) {
                    core.pred.restore_and_actual(*xd0);
                    core.pred.train(*xd0);
                    core.F.reset(); core.D.reset();
                    core.fetch_pc = xd0->actual_next; flushing = true; core.flush_pending.reset();
                } else core.pred.train(*xd0);
            }
            if (core.W) {
                auto wd = core.W;
                int dest = wd->st.dest();
                if (dest >= 0 && dest != 0 && dest != 15) core.regs[dest] = wd->result;
                core.retired++;
                core.arch_next_pc = wd->is_control ? wd->actual_next : wd->pc + 1;
                if (core.retired % 128 == 0) {
                    int dt = t - core.last_ckpt_tick; core.last_ckpt_tick = t;
                    std::array<uint8_t,60> buf{};
                    int p = 0;
                    for (int r = 1; r <= 14; ++r) { uint32_t val = core.regs[r]; for (int i = 0; i < 4; ++i) buf[p++] = uint8_t(val >> (8*i)); }
                    uint32_t npc = uint32_t(core.arch_next_pc & 1023); for (int i = 0; i < 4; ++i) buf[p++] = uint8_t(npc >> (8*i));
                    core.ckpts.push_back(Ckpt{core.retired/128 - 1, dt, crc32_bytes(buf.data(), 60)});
                }
                if (core.retired >= target) { core.done = true; core.done_tick = t; }
                core.W.reset();
            }
            if (core.done) { core.F.reset(); core.D.reset(); core.X.reset(); core.S.reset(); core.W.reset(); continue; }
            if (core.S && t >= core.S->s_exit && !core.W) {
                core.S->dest_val_ready = true;
                core.W = core.S; core.S.reset();
            }
            if (core.X && core.X->x_done && t >= core.X->x_exit && !core.S) {
                core.S = core.X; core.X.reset();
            }
            if (!flushing) {
                if (core.D && !core.X) {
                    if (src_ready_tick(core, *core.D) <= t + 1) { core.X = core.D; core.D.reset(); }
                }
                if (core.F && !core.D) { core.D = core.F; core.F.reset(); }
            }
        }
        return cores[0].done && cores[1].done && cores[2].done;
    }
    bool all_done() const { return cores[0].done && cores[1].done && cores[2].done; }
    void run(int cap) {
        while (tick < cap) { if (step()) break; }
        if (all_done()) {
            int guard = 0;
            while ((cores[0].store_buffer.size() || cores[1].store_buffer.size() || cores[2].store_buffer.size()) && guard++ < 1000000) {
                ++tick; memory_tick();
            }
        }
    }
};
} // namespace

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    socket.register_b_transport(this, &DeviceVp::transport);
}
long long DeviceVp::run_and_fill() {
    std::array<int,3> lens{};
    // Determine loaded lengths: harness writes only supplied words, rest remain zero.
    // Length is not otherwise signalled; use 1024 and zero words decode as ADD r0,r0,r0,
    // which matches an unloaded instruction memory word.
    lens = {1024,1024,1024};
    Sim sim(int(target_n_ & 0xFFFFu), dmem_, imem_, lens);
    int cap = int(cap_);
    sim.run(cap);
    records_.clear();
    totals_ = {0,0,0};
    bool done = sim.all_done();
    for (int c = 0; c < 3; ++c) {
        for (auto& k : sim.cores[c].ckpts) {
            records_.push_back(Record{uint32_t(c), uint32_t(k.idx), uint32_t(k.dt), k.digest});
            totals_[c] += uint32_t(k.dt);
        }
    }
    std::sort(records_.begin(), records_.end(), [](const Record& a, const Record& b){
        if (a.core != b.core) return a.core < b.core;
        return a.idx < b.idx; });
    mem_crc_ = crc32_bytes(sim.mem.data(), sim.mem.size());
    if (done) {
        status_ = (1u << 16) | uint32_t(records_.size());
        long long mx = 0;
        for (int c = 0; c < 3; ++c) mx = std::max(mx, (long long)sim.cores[c].done_tick);
        return mx;
    } else {
        status_ = (2u << 16) | uint32_t(records_.size());
        return cap;
    }
}
void DeviceVp::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time& delay) {
    uint64_t addr = tx.get_address();
    unsigned char* ptr = tx.get_data_ptr();
    if (ptr == nullptr || tx.get_data_length() != 4 || tx.get_streaming_width() != 4 || (addr & 3u) != 0 ||
        tx.get_byte_enable_ptr() != nullptr) {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE); return;
    }
    bool is_write = tx.get_command() == tlm::TLM_WRITE_COMMAND;
    bool is_read = tx.get_command() == tlm::TLM_READ_COMMAND;
    if (!is_write && !is_read) { tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE); return; }
    auto rd32 = [&]() -> uint32_t { uint32_t v = 0; for (int i = 0; i < 4; ++i) v |= uint32_t(ptr[i]) << (8*i); return v; };
    auto wr32 = [&](uint32_t v){ for (int i = 0; i < 4; ++i) ptr[i] = (unsigned char)(v >> (8*i)); };
    uint32_t a = uint32_t(addr);
    if (a < 0x3000u) {
        if (!is_write) { tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE); return; }
        imem_[a / 0x1000u][(a % 0x1000u) / 4u] = rd32();
        tx.set_response_status(tlm::TLM_OK_RESPONSE); return;
    }
    if (a >= 0x10000u && a < 0x20000u) {
        if (!is_write) { tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE); return; }
        uint32_t v = rd32(); uint32_t off = a - 0x10000u;
        for (int i = 0; i < 4; ++i) dmem_[off + i] = uint8_t(v >> (8*i));
        tx.set_response_status(tlm::TLM_OK_RESPONSE); return;
    }
    if (a == 0x20000u) {
        if (!is_write) { tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE); return; }
        target_n_ = rd32() & 0xFFFFu; tx.set_response_status(tlm::TLM_OK_RESPONSE); return;
    }
    if (a == 0x20004u) {
        if (!is_write) { tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE); return; }
        uint32_t v = rd32();
        if (v & 1u) {
            long long ticks = run_and_fill();
            delay += sc_core::sc_time(double(ticks) * 10.0, sc_core::SC_NS);
        }
        tx.set_response_status(tlm::TLM_OK_RESPONSE); return;
    }
    if (a == 0x20008u) {
        if (!is_read) { tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE); return; }
        wr32(status_); tx.set_response_status(tlm::TLM_OK_RESPONSE); return;
    }
    if (a == 0x2000Cu) {
        if (is_write) cap_ = rd32(); else wr32(cap_);
        tx.set_response_status(tlm::TLM_OK_RESPONSE); return;
    }
    if (a >= 0x20010u && a <= 0x20018u) {
        if (!is_read) { tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE); return; }
        wr32(totals_[(a - 0x20010u) / 4u]); tx.set_response_status(tlm::TLM_OK_RESPONSE); return;
    }
    if (a == 0x2001Cu) {
        if (!is_read) { tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE); return; }
        wr32(mem_crc_); tx.set_response_status(tlm::TLM_OK_RESPONSE); return;
    }
    if (a >= 0x30000u && a < 0x30000u + 16u*96u) {
        if (!is_read) { tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE); return; }
        uint32_t idx = (a - 0x30000u) / 16u; uint32_t field = ((a - 0x30000u) % 16u) / 4u;
        uint32_t v = 0;
        if (idx < records_.size()) {
            const auto& r = records_[idx];
            v = field == 0 ? r.core : field == 1 ? r.idx : field == 2 ? r.dt : r.digest;
        }
        wr32(v); tx.set_response_status(tlm::TLM_OK_RESPONSE); return;
    }
    tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
}
