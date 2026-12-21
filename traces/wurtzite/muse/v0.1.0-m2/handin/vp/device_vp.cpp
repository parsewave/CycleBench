#include "device_vp.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <queue>
#include <vector>

namespace {
using u32 = uint32_t;
using i32 = int32_t;
using u64 = uint64_t;
using i64 = int64_t;
constexpr int kHorizon = 200000;
constexpr u32 encI(u32 imm, u32 rs1, u32 f3, u32 rd, u32 op) {
    return ((imm & 0xfffu) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op;
}
constexpr u32 encR(u32 f7, u32 rs2, u32 rs1, u32 f3, u32 rd, u32 op) {
    return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op;
}
constexpr u32 encS(u32 imm, u32 rs2, u32 rs1, u32 f3) {
    return (((imm >> 5) & 0x7fu) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) |
           ((imm & 31u) << 7) | 0x23u;
}
constexpr u32 encB(i32 imm, u32 rs2, u32 rs1, u32 f3) {
    u32 d = u32(imm);
    return (((d >> 12) & 1u) << 31) | (((d >> 5) & 63u) << 25) | (rs2 << 20) | (rs1 << 15) |
           (f3 << 12) | (((d >> 1) & 15u) << 8) | (((d >> 11) & 1u) << 7) | 0x63u;
}
constexpr u32 encJ(i32 imm, u32 rd) {
    u32 d = u32(imm);
    return (((d >> 20) & 1u) << 31) | (((d >> 1) & 1023u) << 21) | (((d >> 11) & 1u) << 20) |
           (((d >> 12) & 255u) << 12) | (rd << 7) | 0x6fu;
}
i32 sext(u32 v, int bits) {
    u32 m = 1u << (bits - 1);
    v &= (bits == 32 ? 0xffffffffu : ((1u << bits) - 1));
    return i32(v ^ m) - i32(m);
}
u32 crcFeed(u32 crc, u32 word) {
    for (int i = 0; i < 4; ++i) {
        crc ^= (word >> (8 * i)) & 255u;
        for (int j = 0; j < 8; ++j) crc = (crc >> 1) ^ (0xedb88320u & (0 - (crc & 1u)));
    }
    return crc;
}
int bitlen32(u32 v) { return v ? 32 - __builtin_clz(v) : 0; }

u32 expandCompact(u32 h, bool& legal) {
    legal = true;
    u32 quadrant = h & 3u;
    u32 f3 = (h >> 13) & 7u;
    if (quadrant == 1) {
        i32 imm6 = sext(((h >> 2) & 31u) | (((h >> 12) & 1u) << 5), 6);
        u32 rd = (h >> 7) & 31u;
        if (f3 == 0) { // c.addi / c.nop
            if (rd == 0 || imm6 == 0) return 0x13u;
            return encI(u32(imm6), rd, 0, rd, 0x13u);
        }
        if (f3 == 2) { // c.li
            if (rd == 0) return 0x13u;
            return encI(u32(imm6), 0, 0, rd, 0x13u);
        }
        if (f3 == 5) { // c.j
            u32 d = (((h >> 12) & 1u) << 11) | (((h >> 11) & 1u) << 4) | (((h >> 9) & 3u) << 8) |
                    (((h >> 8) & 1u) << 10) | (((h >> 7) & 1u) << 6) | (((h >> 6) & 1u) << 7) |
                    (((h >> 3) & 7u) << 1) | (((h >> 2) & 1u) << 5);
            return encJ(sext(d, 12), 0);
        }
        if (f3 == 6 || f3 == 7) { // c.beqz / c.bnez
            u32 d = (((h >> 12) & 1u) << 8) | (((h >> 10) & 3u) << 3) | (((h >> 5) & 3u) << 6) |
                    (((h >> 3) & 3u) << 1) | (((h >> 2) & 1u) << 5);
            return encB(sext(d, 9), 0, ((h >> 7) & 7u) + 8, f3 == 6 ? 0 : 1);
        }
    } else if (quadrant == 0) {
        u32 off = (((h >> 10) & 7u) << 3) | (((h >> 6) & 1u) << 2) | (((h >> 5) & 1u) << 6);
        u32 rs1 = ((h >> 7) & 7u) + 8;
        u32 r2 = ((h >> 2) & 7u) + 8;
        if (f3 == 2) return encI(off, rs1, 2, r2, 3u);
        if (f3 == 6) return encS(off, r2, rs1, 2);
    } else if (quadrant == 2) {
        u32 rd = (h >> 7) & 31u;
        u32 rs2 = (h >> 2) & 31u;
        if (f3 == 4 && rs2 != 0) {
            if (rd == 0) return 0x13u;
            if (((h >> 12) & 1u) == 0) return encR(0, rs2, 0, 0, rd, 0x33u); // c.mv
            return encR(0, rs2, rd, 0, rd, 0x33u); // c.add
        }
    }
    legal = false;
    return 0;
}

struct FetchItem {
    u32 pc = 0;
    u32 enc = 0;
    int len = 4;
    u32 predSucc = 0;
    bool legal = true;
    bool split = false;
};
struct PredictorEntry { bool valid = false; u32 tag = 0; u32 target = 0; bool taken = false; };

struct StoreEntry {
    u32 addr = 0;      // effective byte address
    u32 wordAddr = 0;  // aligned
    int path = 0;      // 0 invalid, 1 cached, 2 direct
    u32 p = 0;
    u32 mask = 0;
    u32 data = 0;
    int readyAt = 0;
};
struct LoadReq {
    bool valid = false;
    bool transferred = false;
    u32 addr = 0;
    u32 wordAddr = 0;
    int path = 0;
    u32 p = 0;
    int size = 4;
    bool sign = false;
    u32 fwdMask = 0;
    u32 fwdData = 0;
    int readyAt = 0;
    int source = 0; // 0 invalid,1 cache,2 direct
};
struct CorePort {
    std::deque<StoreEntry> fifo;
    LoadReq load;
    bool readInflight = false;
    bool writeRespFlag = false;
    int writeRespAt = -1;
};

enum class ExecKind { None, Timed, WaitLoad, WaitStoreSpace, WaitFence, TrapTimed, HaltTimed };
struct ExecState {
    bool busy = false;
    ExecKind kind = ExecKind::None;
    FetchItem item;
    int doneAt = 0;
    int startedAt = 0;
    // prepared results
    u32 result = 0;
    u32 succ = 0;
    int rd = 0;
    bool writesRd = false;
    bool isBranch = false;
    bool branchTaken = false;
    u32 branchTarget = 0;
    bool isLoad = false;
    bool isStore = false;
    bool isFenceI = false;
    bool isFence = false;
    u32 effAddr = 0;
    u32 crcOperand = 0;
    StoreEntry store;
    LoadReq loadSpec;
};

struct Core {
    std::array<u32,32> regs{};
    std::deque<FetchItem> fetchFifo;
    u32 fetchPC = 0;
    bool fetchBusy = false;
    int fetchDoneAt = 0;
    u32 fetchInstrPC = 0;
    bool fetchStale = false;
    bool splitActive = false;
    u32 splitLow = 0;
    u32 splitPC = 0;
    std::array<PredictorEntry,16> pred{};
    ExecState exec;
    CorePort port;
    bool halted = false;
    u32 retired = 0;
    u32 ckptIdx = 0;
    int prevCkptTime = 0;
    u32 crc = 0xffffffffu;
};

// ---------- Cache ----------
struct CacheLine { bool valid = false; bool dirty = false; u32 tag = 0; std::array<u32,4> data{}; };
struct CacheSlot {
    bool busy = false;
    int core = 0;
    bool isWrite = false;
    u32 p = 0;
    u32 mask = 0;
    u32 data = 0;
    int lookupAt = 0;
    int state = 0; //0 lookup pending,1 hit responding,2 wait refill,3 wait wb conflict
    int respondAt = 0;
    u32 line = 0;
};
struct Refill {
    bool active = false;
    int state = 0; //0 choose/evict,1 offer ctrl,2 filling,3 completing
    u32 line = 0;
    int set = 0;
    int way = 0;
    u32 tag = 0;
    std::array<u32,4> data{};
    int wordsGot = 0;
    int readyAt = 0;
    bool ctrlAccepted = false;
    int completeAt = 0;
};
struct WbBuffer {
    bool valid = false;
    u32 line = 0;
    std::array<u32,4> data{};
    int cursor = 0;
};
struct WbStage {
    bool active = false;
    u32 line = 0;
    std::array<u32,4> data{};
    std::array<u32,4> masks{};
    int count = 0;
};

// ---------- Controller / DRAM ----------
struct CtrlOffer {
    bool valid = false;
    int port = 0; //0 core0,1 core1,2 cache
    int kind = 0; //0 direct,1 refill,2 wb
    int core = 0;
    bool isWrite = false;
    u32 p = 0;
    int lenWords = 1;
    std::array<u32,4> data{};
    std::array<u32,4> masks{};
};
struct CtrlEntry {
    int id = 0;
    int port = 0;
    int kind = 0;
    int core = 0;
    bool isWrite = false;
    u32 p = 0;
    int lenWords = 1;
    std::array<u32,4> data{};
    std::array<u32,4> masks{};
    int enqAt = 0;
    int readyAt = 0;
    int beat = 0; // next beat to issue column
    bool startedCol = false;
    int completeAt = -1; // last read data / write commit time, for dependencies
    int freeAt = INT32_MAX;
};
struct PipeEvent {
    int time = 0;
    bool isWrite = false;
    int entryId = 0;
    int kind = 0;
    int core = 0;
    int beat = 0;
    u32 p = 0;
    u32 data = 0;
    u32 mask = 0;
};
struct Bank {
    bool open = false;
    u32 row = 0;
    int actReadyAt = 0;  // ACT may issue
    int colReadyAt = 0;  // column may issue after ACT
    int preReadyAt = 0;  // PRE may issue
    int lastActAt = -1000;
    int lastColAt = -1000;
    int lastPreAt = -1000;
    int refreshUntil = 0;
};

struct Sim {
    DeviceVP& dev;
    explicit Sim(DeviceVP& d) : dev(d) {}
    std::array<Core,2> cores;
    int now = 0;
    bool timeoutFlag = false;
    bool finished = false;
    // cache
    std::array<std::array<CacheLine,4>,8> cache{};
    std::array<std::array<int,3>,8> plru{};
    std::array<CacheSlot,2> cacheSlots{};
    Refill refill;
    WbBuffer wb;
    WbStage stage;
    int missTurn = 0; // core whose turn for refill arbitration
    int missRun = 0;
    // controller
    std::deque<CtrlEntry> queue;
    int nextEntryId = 1;
    int admitPtr = 0;
    std::array<Bank,4> banks{};
    std::vector<PipeEvent> pipe;
    int lastCmdAt = -1000;
    int lastColGlobalAt = -1000;
    int lastColBank = 0;
    int lastColGroupAt[2] = {-1000,-1000};
    int lastActGroupAt[2] = {-1000,-1000};
    int lastActAnyAt = -1000;
    std::deque<int> actHistory;
    int lastReadColAt = -1000;
    int lastWriteColAt = -1000;
    int lastWriteColBank = 0;
    int burstOwnerId = 0;
    bool writeDrain = false;
    // powerdown / refresh
    bool powerDown = false;
    int wakeReadyAt = 0;
    int channelIdle = 0;
    int refreshNextAt = 141;
    int refreshDebt = 0;
    int refreshCursor = 0;
    int refreshBusyUntil = 0;
    bool refreshDrain = false;
    bool refreshRoundActive = false;
    bool refForced = false;
    int refRoundsLeft = 0;
    std::array<bool,4> refPending{};
    std::array<bool,4> refIncluded{};
    int refLastUntil = 0;
    int refIncludedUntil = 0;
    bool waking = false;
    // parameters
    static constexpr int tRCD = 6;
    static constexpr int tRP = 6;
    static constexpr int tCL = 6;       // RD command to direct retire / cache word
    static constexpr int tCWL = 6;      // WR command to commit
    static constexpr int tCCDsame = 4;
    static constexpr int tCCDdiff = 2;
    static constexpr int tRRDsame = 5;
    static constexpr int tRRDdiff = 1;
    static constexpr int tFAW = 20;
    static constexpr int tRAS = 14;
    static constexpr int tRTP = 6;
    static constexpr int tWR = 5;
    static constexpr int tWTRsame = 10;
    static constexpr int tWTRdiff = 6;
    static constexpr int tRTW = 6;
    static constexpr int tRC = 20;
    static constexpr int autoPreIdle = 13;
    static constexpr int pdIdleThreshold = 9;
    static constexpr int refreshPeriod = 124;
    static constexpr int refreshDur = 16;

    static int bankOf(u32 p) { return int((p >> 6) & 3u); }
    static int groupOfBank(int b) { return b >> 1; }
    static u32 rowOf(u32 p) { return (p >> 8) & 511u; }

    u32 imemWord(int c, u32 pc) const { return dev.imem[c][(pc >> 2) & 4095u]; }

    // ----- core fetch -----
    u32 predictSucc(Core& co, u32 pc, int len) {
        auto& e = co.pred[(pc >> 1) & 15u];
        if (e.valid && e.tag == pc && e.taken) return e.target;
        return pc + u32(len);
    }
    void fetchComplete(int ci) {
        Core& co = cores[ci];
        co.fetchBusy = false;
        if (co.fetchStale) { co.fetchStale = false; return; }
        u32 word = imemWord(ci, co.fetchInstrPC);
        if (!co.splitActive) {
            u32 pc = co.fetchInstrPC;
            u32 half = (pc & 2u) ? (word >> 16) : (word & 65535u);
            if ((half & 3u) != 3u) {
                bool legal = true;
                u32 enc = expandCompact(half, legal);
                FetchItem it{pc, enc, 2, 0, legal, false};
                it.predSucc = predictSucc(co, pc, 2);
                co.fetchFifo.push_back(it);
                co.fetchPC = it.predSucc;
            } else if ((pc & 2u) == 0) {
                FetchItem it{pc, word, 4, 0, true, false};
                it.predSucc = predictSucc(co, pc, 4);
                co.fetchFifo.push_back(it);
                co.fetchPC = it.predSucc;
            } else {
                co.splitActive = true;
                co.splitLow = half;
                co.splitPC = pc;
                co.fetchPC = pc + 2;
            }
        } else {
            u32 enc = co.splitLow | ((word & 65535u) << 16);
            FetchItem it{co.splitPC, enc, 4, 0, true, true};
            it.predSucc = predictSucc(co, co.splitPC, 4);
            co.fetchFifo.push_back(it);
            co.fetchPC = it.predSucc;
            co.splitActive = false;
        }
    }
    void flushFetch(Core& co, u32 target) {
        co.fetchFifo.clear();
        co.splitActive = false;
        co.fetchPC = target;
        if (co.fetchBusy) co.fetchStale = true;
    }
    void tryStartFetch(int ci) {
        Core& co = cores[ci];
        if (co.halted || co.fetchBusy) return;
        if (!co.splitActive && int(co.fetchFifo.size()) >= 4) return;
        co.fetchBusy = true;
        co.fetchStale = false;
        co.fetchDoneAt = now + 2;
        co.fetchInstrPC = co.fetchPC;
    }

    // ----- decode / execute preparation -----
    static int loadSizeFor(u32 f3, bool& sign) {
        sign = (f3 == 0 || f3 == 1);
        if (f3 == 0 || f3 == 4) return 1;
        if (f3 == 1 || f3 == 5) return 2;
        return 4;
    }
    static int pathOf(u32 addr, u32& p) {
        u32 hi = addr >> 28;
        if (hi == 1) { p = (addr >> 2) & 65535u; return 1; }
        if (hi == 2) { p = 65536u | ((addr >> 2) & 65535u); return 2; }
        p = 0; return 0;
    }
    static u32 extractLoad(u32 word, u32 addr, int size, bool sign) {
        int sh = int(addr & 3u) * 8;
        if (size == 1) { u32 v = (word >> sh) & 255u; return sign ? u32(sext(v, 8)) : v; }
        if (size == 2) { u32 v = (word >> sh) & 65535u; return sign ? u32(sext(v, 16)) : v; }
        return word;
    }
    void startExec(int ci) {
        Core& co = cores[ci];
        FetchItem it = co.fetchFifo.front(); co.fetchFifo.pop_front();
        ExecState& ex = co.exec;
        ex = ExecState{};
        ex.busy = true;
        ex.item = it;
        ex.startedAt = now;
        ex.succ = it.pc + u32(it.len);
        u32 enc = it.enc;
        auto trapIt = [&]() { ex.kind = ExecKind::TrapTimed; ex.doneAt = now + 2; };
        if (!it.legal) { trapIt(); return; }
        u32 op = enc & 127u;
        u32 rd = (enc >> 7) & 31u;
        u32 f3 = (enc >> 12) & 7u;
        u32 rs1 = (enc >> 15) & 31u;
        u32 rs2 = (enc >> 20) & 31u;
        u32 f7 = (enc >> 25) & 127u;
        u32 a = co.regs[rs1];
        u32 b = co.regs[rs2];
        i32 immI = sext(enc >> 20, 12);
        ex.rd = int(rd);
        auto timed = [&](int dur) { ex.kind = ExecKind::Timed; ex.doneAt = now + dur; };
        if (op == 0x37) { ex.result = enc & 0xfffff000u; ex.writesRd = true; timed(2); }
        else if (op == 0x17) { ex.result = it.pc + (enc & 0xfffff000u); ex.writesRd = true; timed(2); }
        else if (op == 0x6f) {
            i32 imm = sext((((enc >> 31) & 1u) << 20) | (((enc >> 12) & 255u) << 12) |
                           (((enc >> 20) & 1u) << 11) | (((enc >> 21) & 1023u) << 1), 21);
            ex.result = it.pc + u32(it.len); ex.writesRd = true; ex.succ = it.pc + u32(imm); timed(2);
        } else if (op == 0x67 && f3 == 0) {
            ex.result = it.pc + u32(it.len); ex.writesRd = true; ex.succ = (a + u32(immI)) & ~1u; timed(2);
        } else if (op == 0x63) {
            if (!(f3 == 0 || f3 == 1 || f3 == 4 || f3 == 5 || f3 == 6 || f3 == 7)) { trapIt(); return; }
            i32 imm = sext((((enc >> 31) & 1u) << 12) | (((enc >> 7) & 1u) << 11) |
                           (((enc >> 25) & 63u) << 5) | (((enc >> 8) & 15u) << 1), 13);
            bool taken = false;
            if (f3 == 0) taken = a == b;
            else if (f3 == 1) taken = a != b;
            else if (f3 == 4) taken = i32(a) < i32(b);
            else if (f3 == 5) taken = i32(a) >= i32(b);
            else if (f3 == 6) taken = a < b;
            else taken = a >= b;
            ex.isBranch = true; ex.branchTaken = taken; ex.branchTarget = it.pc + u32(imm);
            ex.succ = taken ? ex.branchTarget : it.pc + u32(it.len);
            timed(2);
        } else if (op == 0x03) {
            if (!(f3 == 0 || f3 == 1 || f3 == 2 || f3 == 4 || f3 == 5)) { trapIt(); return; }
            bool sign = false; int size = loadSizeFor(f3, sign);
            u32 addr = a + u32(immI);
            ex.isLoad = true; ex.effAddr = addr; ex.writesRd = true;
            if ((size == 2 && (addr & 1u)) || (size == 4 && (addr & 3u))) { trapIt(); return; }
            // forwarding snapshot
            u32 wordAddr = addr & ~3u;
            u32 fmask = 0, fdata = 0;
            for (auto& se : co.port.fifo) if (se.wordAddr == wordAddr) {
                for (int i = 0; i < 4; ++i) if (se.mask & (1u << i)) {
                    fmask |= 1u << i;
                    fdata = (fdata & ~(255u << (8*i))) | (se.data & (255u << (8*i)));
                }
            }
            if (fmask == 15u) {
                ex.result = extractLoad(fdata, addr, size, sign);
                ex.crcOperand = ex.result;
                timed(2);
            } else {
                LoadReq lr;
                lr.valid = true; lr.addr = addr; lr.wordAddr = wordAddr; lr.size = size; lr.sign = sign;
                lr.fwdMask = fmask; lr.fwdData = fdata; lr.readyAt = now + 1;
                lr.path = pathOf(addr, lr.p);
                co.port.load = lr;
                ex.loadSpec = lr;
                ex.kind = ExecKind::WaitLoad;
                ex.doneAt = INT32_MAX;
            }
        } else if (op == 0x23) {
            if (!(f3 == 0 || f3 == 1 || f3 == 2)) { trapIt(); return; }
            i32 imm = sext(((enc >> 25) << 5) | ((enc >> 7) & 31u), 12);
            u32 addr = a + u32(imm);
            int size = f3 == 0 ? 1 : (f3 == 1 ? 2 : 4);
            ex.isStore = true; ex.effAddr = addr;
            if ((size == 2 && (addr & 1u)) || (size == 4 && (addr & 3u))) { trapIt(); return; }
            StoreEntry se;
            se.addr = addr; se.wordAddr = addr & ~3u;
            se.path = pathOf(addr, se.p);
            int sh = int(addr & 3u);
            se.mask = (size == 4 ? 15u : size == 2 ? (3u << sh) : (1u << sh));
            se.data = (b << (8 * sh));
            ex.crcOperand = size == 1 ? (b & 255u) : size == 2 ? (b & 65535u) : b;
            ex.store = se;
            timed(2);
        } else if (op == 0x13) {
            ex.writesRd = true;
            u32 shamt = (enc >> 20) & 31u;
            if (f3 == 0) ex.result = a + u32(immI);
            else if (f3 == 2) ex.result = i32(a) < immI ? 1 : 0;
            else if (f3 == 3) ex.result = a < u32(immI) ? 1 : 0;
            else if (f3 == 4) ex.result = a ^ u32(immI);
            else if (f3 == 6) ex.result = a | u32(immI);
            else if (f3 == 7) ex.result = a & u32(immI);
            else if (f3 == 1) { if (f7 != 0) { trapIt(); return; } ex.result = a << shamt; }
            else if (f3 == 5) {
                if (f7 == 0) ex.result = a >> shamt;
                else if (f7 == 32) ex.result = u32(i32(a) >> shamt);
                else { trapIt(); return; }
            } else { trapIt(); return; }
            timed(2);
        } else if (op == 0x33) {
            ex.writesRd = true;
            int dur = 2;
            if (f7 == 1) {
                // M extension
                i64 sa = i32(a), sb = i32(b);
                if (f3 <= 3) {
                    u32 mag = 0;
                    if (f3 == 1) mag = b == 0x80000000u ? 0x80000000u : u32(sb < 0 ? -sb : sb); // mulh signed rs2
                    else mag = b; // mul, mulhsu, mulhu unsigned rs2 magnitude
                    dur = 2 + std::max(1, bitlen32(mag));
                    u64 prod = 0;
                    if (f3 == 0) { ex.result = a * b; }
                    else if (f3 == 1) { prod = u64(i64(sa) * i64(sb)); ex.result = u32(prod >> 32); }
                    else if (f3 == 2) { prod = u64(i64(sa) * i64(u64(b))); ex.result = u32(prod >> 32); }
                    else { prod = u64(a) * u64(b); ex.result = u32(prod >> 32); }
                } else {
                    dur = 34;
                    if (f3 == 4) ex.result = b == 0 ? 0xffffffffu : (a == 0x80000000u && b == 0xffffffffu) ? a : u32(sa / sb);
                    else if (f3 == 5) ex.result = b == 0 ? 0xffffffffu : a / b;
                    else if (f3 == 6) ex.result = b == 0 ? a : (a == 0x80000000u && b == 0xffffffffu) ? 0 : u32(sa % sb);
                    else if (f3 == 7) ex.result = b == 0 ? a : a % b;
                    else { trapIt(); return; }
                }
            } else if (f7 == 0 || f7 == 32) {
                u32 sh = b & 31u;
                if (f3 == 0) ex.result = f7 == 32 ? a - b : a + b;
                else if (f3 == 1 && f7 == 0) ex.result = a << sh;
                else if (f3 == 2 && f7 == 0) ex.result = i32(a) < i32(b) ? 1 : 0;
                else if (f3 == 3 && f7 == 0) ex.result = a < b ? 1 : 0;
                else if (f3 == 4 && f7 == 0) ex.result = a ^ b;
                else if (f3 == 5) ex.result = f7 == 32 ? u32(i32(a) >> sh) : a >> sh;
                else if (f3 == 6 && f7 == 0) ex.result = a | b;
                else if (f3 == 7 && f7 == 0) ex.result = a & b;
                else { trapIt(); return; }
            } else { trapIt(); return; }
            timed(dur);
        } else if (op == 0x0f) {
            if (f3 == 1) { ex.isFenceI = true; timed(2); }
            else if (f3 == 0) { ex.isFence = true; timed(2); } else { trapIt(); return; }
        } else if (op == 0x73 && enc == 0x00100073u) {
            ex.kind = ExecKind::HaltTimed; ex.doneAt = now + 2;
        } else { trapIt(); return; }
    }
    void retireExec(int ci) {
        Core& co = cores[ci];
        ExecState& ex = co.exec;
        if (ex.kind == ExecKind::HaltTimed) {
            co.halted = true; ex.busy = false; ex.kind = ExecKind::None;
            flushFetch(co, ex.succ);
            return;
        }
        if (ex.kind == ExecKind::TrapTimed) {
            ex.busy = false; ex.kind = ExecKind::None;
            flushFetch(co, 0);
            return;
        }
        if (co.retired >= 8192) { timeoutFlag = true; finished = true; ex.busy = false; return; }
        if (ex.writesRd && ex.rd != 0) co.regs[ex.rd] = ex.result;
        if (ex.isStore) {
            StoreEntry se = ex.store; se.readyAt = now + 1; co.port.fifo.push_back(se);
        }
        if (ex.isLoad && co.port.load.valid && co.port.readInflight) {
            co.port.load = LoadReq{}; co.port.readInflight = false;
        }
        // CRC
        co.crc = crcFeed(co.crc, ex.item.pc);
        co.crc = crcFeed(co.crc, ex.succ);
        co.crc = crcFeed(co.crc, ex.item.enc);
        if (ex.isLoad || ex.isStore) {
            co.crc = crcFeed(co.crc, ex.effAddr);
            co.crc = crcFeed(co.crc, ex.crcOperand);
        }
        co.retired++;
        if (co.retired % 256 == 0) {
            int ts = now + 1;
            DeviceVP::Record r;
            r.id = u32(ci) | (co.ckptIdx << 1);
            r.delta = u32(ts - co.prevCkptTime);
            r.crc = co.crc ^ 0xffffffffu;
            dev.records.push_back(r);
            co.ckptIdx++;
            co.prevCkptTime = ts;
        }
        if (ex.isBranch) {
            auto& e = co.pred[(ex.item.pc >> 1) & 15u];
            e.valid = true; e.tag = ex.item.pc; e.target = ex.branchTarget; e.taken = ex.branchTaken;
        }
        bool flush = ex.isFenceI || (ex.item.predSucc != ex.succ);
        ex.busy = false; ex.kind = ExecKind::None;
        if (flush) flushFetch(co, ex.succ);
    }
    void execTick(int ci) {
        Core& co = cores[ci];
        ExecState& ex = co.exec;
        if (ex.busy) {
            if (ex.kind == ExecKind::WaitStoreSpace) {
                if (int(co.port.fifo.size()) < 4) retireExec(ci);
            } else if (ex.kind == ExecKind::WaitFence) {
                if (co.port.fifo.empty()) retireExec(ci);
            } else if ((ex.kind == ExecKind::Timed || ex.kind == ExecKind::TrapTimed || ex.kind == ExecKind::HaltTimed ||
                 ex.kind == ExecKind::WaitLoad) && now >= ex.doneAt) {
                if (ex.kind == ExecKind::Timed && ex.isStore && int(co.port.fifo.size()) >= 4) ex.kind = ExecKind::WaitStoreSpace;
                else if (ex.kind == ExecKind::Timed && ex.isFence && !co.port.fifo.empty()) ex.kind = ExecKind::WaitFence;
                else retireExec(ci);
            }
        }
        if (!co.exec.busy && !co.halted && !co.fetchFifo.empty()) startExec(ci);
    }

    // ----- PLRU -----
    int plruVictim(int set) {
        auto& b = plru[set];
        if (b[0] == 0) return b[1] == 0 ? 0 : 1;
        return b[2] == 0 ? 2 : 3;
    }
    void plruAccess(int set, int way) {
        auto& b = plru[set];
        if (way < 2) { b[0] = 1; b[1] = way == 0 ? 1 : 0; }
        else { b[0] = 0; b[2] = way == 2 ? 1 : 0; }
    }
    int cacheFind(int set, u32 tag) {
        for (int w = 0; w < 4; ++w) if (cache[set][w].valid && cache[set][w].tag == tag) return w;
        return -1;
    }
    void completeCacheSlotHit(CacheSlot& s, int at) {
        s.state = 1; s.respondAt = at;
    }
    void cacheLookup(CacheSlot& s) {
        u32 line = s.p >> 2;
        s.line = line;
        int set = int((s.p >> 2) & 7u);
        u32 tag = s.p >> 5;
        // conflict with writeback buffered / staged line
        if ((wb.valid && wb.line == line) || (stage.active && stage.line == line && stage.count > 0)) {
            s.state = 3; return;
        }
        int w = cacheFind(set, tag);
        if (w >= 0) {
            plruAccess(set, w);
            if (s.isWrite) {
                auto& ln = cache[set][w];
                for (int i = 0; i < 4; ++i) if (s.mask & (1u << i))
                    ln.data[s.p & 3u] = (ln.data[s.p & 3u] & ~(255u << (8*i))) | (s.data & (255u << (8*i)));
                ln.dirty = true;
                cores[s.core].port.writeRespFlag = true;
                cores[s.core].port.writeRespAt = now;
                s.busy = false;
            } else {
                // deliver data via slot completion handling
                s.data = cache[set][w].data[s.p & 3u];
                completeCacheSlotHit(s, now + 1);
            }
        } else {
            s.state = 2;
        }
    }
    void cacheTick() {
        // slot responses
        for (int i = 0; i < 2; ++i) {
            CacheSlot& s = cacheSlots[i];
            if (!s.busy) continue;
            if (s.state == 1 && now >= s.respondAt) {
                Core& co = cores[s.core];
                if (s.isWrite) {
                    co.port.writeRespFlag = true; co.port.writeRespAt = now;
                } else {
                    if (co.exec.busy && co.exec.kind == ExecKind::WaitLoad) {
                        u32 word = s.data;
                        auto& lr = co.port.load;
                        for (int b = 0; b < 4; ++b) if (lr.fwdMask & (1u << b))
                            word = (word & ~(255u << (8*b))) | (lr.fwdData & (255u << (8*b)));
                        co.exec.result = extractLoad(word, lr.addr, lr.size, lr.sign);
                        co.exec.crcOperand = co.exec.result;
                        co.exec.doneAt = now;
                    }
                }
                s.busy = false;
            }
        }
        // lookups
        for (int i = 0; i < 2; ++i) {
            CacheSlot& s = cacheSlots[i];
            if (s.busy && s.state == 0 && now >= s.lookupAt) cacheLookup(s);
            else if (s.busy && s.state == 3) {
                if (!((wb.valid && wb.line == s.line) || (stage.active && stage.line == s.line && stage.count > 0))) {
                    s.state = 0; s.lookupAt = now;
                }
            }
        }
        // refill completion
        bool refillDoneThisTick = false;
        if (refill.active && refill.state == 3 && now >= refill.completeAt) {
            refillDoneThisTick = true;
            auto& ln = cache[refill.set][refill.way];
            ln.valid = true; ln.dirty = false; ln.tag = refill.tag; ln.data = refill.data;
            plruAccess(refill.set, refill.way);
            for (int i = 0; i < 2; ++i) {
                CacheSlot& s = cacheSlots[i];
                if (s.busy && s.state == 2 && s.line == refill.line) {
                    if (s.isWrite) {
                        for (int b = 0; b < 4; ++b) if (s.mask & (1u << b))
                            ln.data[s.p & 3u] = (ln.data[s.p & 3u] & ~(255u << (8*b))) | (s.data & (255u << (8*b)));
                        ln.dirty = true;
                        completeCacheSlotHit(s, now + 1);
                    } else {
                        s.data = ln.data[s.p & 3u];
                        completeCacheSlotHit(s, now + 1);
                    }
                }
            }
            refill.active = false;
        }
        // refill start
        if (!refill.active) {
            int chosen = -1;
            for (int k = 0; k < 2; ++k) {
                int i = (missTurn + k) & 1;
                CacheSlot& s = cacheSlots[i];
                if (s.busy && s.state == 2) { chosen = i; break; }
            }
            if (chosen >= 0) {
                CacheSlot& s = cacheSlots[chosen];
                int set = int((s.p >> 2) & 7u);
                int way = plruVictim(set);
                auto& victim = cache[set][way];
                bool needWb = victim.valid && victim.dirty;
                if (!needWb || !wb.valid) {
                    refill.active = true;
                    refill.state = 1;
                    refill.line = s.line;
                    refill.set = set; refill.way = way; refill.tag = s.p >> 5;
                    refill.data = {}; refill.wordsGot = 0; refill.ctrlAccepted = false;
                    refill.readyAt = refillDoneThisTick ? now : now + 1;
                    if (needWb) {
                        wb.valid = true; wb.line = (victim.tag << 3) | u32(set); wb.data = victim.data; wb.cursor = 0;
                    }
                    victim.valid = false; victim.dirty = false;
                    // weighted arbiter: alternate turn after a grant (placeholder)
                    missTurn = chosen ^ 1;
                }
            }
        }
        // wb buffer to stage, one word per cycle
        if (wb.valid && !(stage.active && stage.count == 4)) {
            if (!stage.active) { stage.active = true; stage.line = wb.line; stage.count = 0; stage.data = {}; stage.masks = {}; }
            if (stage.line == wb.line && stage.count < 4) {
                stage.data[stage.count] = wb.data[wb.cursor];
                stage.masks[stage.count] = 15u;
                stage.count++; wb.cursor++;
                if (wb.cursor >= 4) wb.valid = false;
            }
        }
    }
    bool cacheAccept(int core, bool isWrite, u32 p, u32 mask, u32 data) {
        CacheSlot& s = cacheSlots[core];
        if (s.busy) return false;
        s.busy = true; s.core = core; s.isWrite = isWrite; s.p = p; s.mask = mask; s.data = data;
        s.state = 0; s.lookupAt = now + 1; s.line = p >> 2;
        return true;
    }

    // ----- controller offers / admission -----
    // Port offers are gathered in portTick; admission is inside controllerTick after scheduler.
    struct PendingOffer { CtrlOffer offer; };
    std::array<CtrlOffer,3> offers{};
    void gatherOffers() {
        for (auto& o : offers) o.valid = false;
        // cache port 2: choose wb stage if full, else refill
        if (stage.active && stage.count == 4) {
            auto& o = offers[2]; o.valid = true; o.port = 2; o.kind = 2; o.isWrite = true;
            o.p = stage.line << 2; o.lenWords = 4; o.data = stage.data; o.masks = stage.masks;
        } else if (refill.active && refill.state == 1 && now >= refill.readyAt && !refill.ctrlAccepted) {
            auto& o = offers[2]; o.valid = true; o.port = 2; o.kind = 1; o.isWrite = false;
            o.p = refill.line << 2; o.lenWords = 4; o.masks = {0,0,0,0};
        }
        // direct core offers are filled by portTick before controllerTick via directOffer flags
    }
    // direct offers set by core ports
    std::array<CtrlOffer,2> directOffers{};
    std::array<bool,2> directAccepted{};

    bool dependenciesClear(const CtrlEntry& e) {
        for (auto& o : queue) {
            if (o.id >= e.id) break;
            if (e.isWrite && o.isWrite && o.beat < o.lenWords && bankOf(o.p) == bankOf(e.p)) return false;
            if ((o.p >> 2) == (e.p >> 2) && (o.isWrite || e.isWrite)) {
                if (o.isWrite && !e.isWrite) {
                    if (o.completeAt < 0 || now < o.completeAt) return false;
                } else if (o.beat < o.lenWords) return false;
            }
        }
        return true;
    }
    enum class Cmd { None, Act, Pre, Col, Ref };
    struct Cand { int idx = -1; Cmd cmd = Cmd::None; int bank = 0; };
    Cand entryCmd(const CtrlEntry& e) {
        u32 p = e.p + u32(e.beat);
        int b = bankOf(p); u32 row = rowOf(p);
        Bank& bk = banks[b];
        if (!bk.open) return {-1, Cmd::Act, b};
        if (bk.row != row) return {-1, Cmd::Pre, b};
        return {-1, Cmd::Col, b};
    }
    bool cmdEligible(const CtrlEntry& e, Cmd c, int b) {
        Bank& bk = banks[b];
        if ((c == Cmd::Act || c == Cmd::Pre) && burstOwnerId != 0 && burstOwnerId != e.id) {
            for (auto& o : queue) if (o.id == burstOwnerId) {
                if (bankOf(o.p + u32(o.beat)) == b) return false;
                break;
            }
        }
        if (now < wakeReadyAt || now < refreshBusyUntil) return false;
        if (now < bk.refreshUntil) return false;
        if (c == Cmd::Act) {
            if (refreshRoundActive && refForced) return false;
            if (refreshRoundActive && refPending[b]) return false;
            if (now < bk.actReadyAt) return false;
            if (now < bk.lastActAt + tRC) return false;
            int grp = groupOfBank(b);
            if (now < lastActGroupAt[grp] + tRRDsame && lastActGroupAt[grp] != -1000) return false;
            if (now < lastActAnyAt + tRRDdiff) return false;
            // tFAW: no more than 4 acts in window
            if (int(actHistory.size()) >= 4 && now < actHistory.front() + tFAW) return false;
            return true;
        }
        if (c == Cmd::Pre) return now >= bk.preReadyAt;
        if (c == Cmd::Col) {
            if (refreshRoundActive && refForced) return false;
            if (now < bk.colReadyAt) return false;
            if (now < lastColGlobalAt + (groupOfBank(b) == groupOfBank(lastColBank) ? tCCDsame : tCCDdiff)) return false;
            if (!e.isWrite && lastWriteColAt > lastReadColAt && now < lastWriteColAt + (groupOfBank(b) == groupOfBank(lastWriteColBank) ? tWTRsame : tWTRdiff)) return false;
            if (e.isWrite && lastReadColAt > lastWriteColAt && now < lastReadColAt + tRTW) return false;
            if (burstOwnerId != 0 && burstOwnerId != e.id) return false;
            return true;
        }
        return false;
    }
    void issueCmd(int qidx, Cmd c, int b) {
        CtrlEntry& e = queue[qidx];
        Bank& bk = banks[b];
        lastCmdAt = now;
        if (c == Cmd::Act) {
            u32 p = e.p + u32(e.beat);
            bk.open = true; bk.row = rowOf(p); bk.lastActAt = now;
            bk.colReadyAt = now + tRCD;
            bk.preReadyAt = now + tRAS;
            bk.lastColAt = now; // for auto-pre idle reference until a column occurs
            lastActAnyAt = now; lastActGroupAt[groupOfBank(b)] = now;
            actHistory.push_back(now);
            while (!actHistory.empty() && actHistory.front() <= now - tFAW) actHistory.pop_front();
        } else if (c == Cmd::Pre) {
            bk.open = false; bk.lastPreAt = now; bk.actReadyAt = std::max(bk.actReadyAt, now + tRP);
        } else if (c == Cmd::Col) {
            u32 p = e.p + u32(e.beat);
            bk.lastColAt = now;
            lastColGlobalAt = now; lastColBank = b; lastColGroupAt[groupOfBank(b)] = now;
            if (e.isWrite) {
                lastWriteColAt = now; lastWriteColBank = b;
                bk.preReadyAt = std::max(bk.preReadyAt, now + tCWL + tWR);
                PipeEvent ev; ev.time = now + tCWL; ev.isWrite = true; ev.entryId = e.id; ev.kind = e.kind; ev.core = e.core;
                ev.beat = e.beat; ev.p = p; ev.data = e.data[e.beat]; ev.mask = e.masks[e.beat];
                pipe.push_back(ev);
                if (e.beat == e.lenWords - 1) e.completeAt = now + tCWL;
            } else {
                lastReadColAt = now;
                bk.preReadyAt = std::max(bk.preReadyAt, now + tRTP);
                PipeEvent ev; ev.time = now + tCL; ev.isWrite = false; ev.entryId = e.id; ev.kind = e.kind; ev.core = e.core;
                ev.beat = e.beat; ev.p = p;
                pipe.push_back(ev);
                if (e.beat == e.lenWords - 1) e.completeAt = now + tCL;
            }
            if (e.lenWords > 1) burstOwnerId = e.id;
            e.beat++;
            e.startedCol = true;
            if (e.beat >= e.lenWords) e.freeAt = now + 4;
            if (e.beat >= e.lenWords && burstOwnerId == e.id) burstOwnerId = 0;
        }
    }
    void schedulerTick() {
        if (!refreshRoundActive && now >= refreshNextAt) {
            if (refreshDebt < 7) refreshDebt++;
            refreshNextAt = now + refreshPeriod;
        }
        if (powerDown) return;
        if (now < wakeReadyAt) return;
        if (now < refreshBusyUntil) return;
        // Start a refresh round when no transaction columns are pending.
        if (!refreshRoundActive && refreshDebt > 0 && !waking) {
            bool anyClosed = false;
            bool queueActive = false;
            for (auto& e : queue) if (e.beat < e.lenWords) queueActive = true;
            for (int b = 0; b < 4; ++b) if (!banks[b].open) anyClosed = true;
            if (((!queueActive && anyClosed) || (anyClosed && refreshDebt >= 3)) || refreshDebt >= 4) {
                refreshRoundActive = true;
                refForced = refreshDebt >= 4;
                refPending = {true,true,true,true};
                for (int b = 0; b < 4; ++b) refIncluded[b] = refForced ? true : !banks[b].open;
                refLastUntil = now;
                refIncludedUntil = now;
                refRoundsLeft = refForced ? refreshDebt + 1 : 1;
                refreshDebt = refForced ? 0 : refreshDebt - 1;
            }
        }
        if (refreshRoundActive) {
            bool includedPending = false;
            for (int b = 0; b < 4; ++b) if (refIncluded[b] && refPending[b]) includedPending = true;
            if (!includedPending && now > refIncludedUntil) {
                if (refForced && refRoundsLeft > 1) {
                    refRoundsLeft--;
                    refPending = {true,true,true,true};
                    refIncluded = {true,true,true,true};
                    refLastUntil = now;
                    refIncludedUntil = now;
                } else {
                    refreshRoundActive = false; refForced = false; refRoundsLeft = 0;
                    refPending = {false,false,false,false};
                }
            }
            if (refreshRoundActive) {
                for (int k = 0; k < 4; ++k) {
                    int b = (refreshCursor + k) & 3;
                    Bank& bk = banks[b];
                    if (refForced && refPending[b] && bk.open && now >= bk.preReadyAt) {
                        bk.open = false; bk.lastPreAt = now; bk.actReadyAt = std::max(bk.actReadyAt, now + tRP);
                        lastCmdAt = now;
                        return;
                    }
                    if (refPending[b] && !bk.open && now >= bk.actReadyAt && now >= bk.refreshUntil) {
                        refPending[b] = false;
                        bk.refreshUntil = now + refreshDur;
                        bk.actReadyAt = std::max(bk.actReadyAt, now + refreshDur);
                        refLastUntil = std::max(refLastUntil, now + refreshDur);
                        if (refIncluded[b]) refIncludedUntil = std::max(refIncludedUntil, now + refreshDur);
                        refreshCursor = (b + 1) & 3;
                        lastCmdAt = now;
                        return;
                    }
                }
            }
        }
        // age / write drain state
        int writes = 0, reads = 0;
        for (auto& e : queue) if (e.beat < e.lenWords) (e.isWrite ? writes : reads)++;
        if (!writeDrain && writes >= 6) writeDrain = true;
        if (writeDrain && writes == 0) writeDrain = false;
        // build candidate order
        std::vector<int> order;
        for (int i = 0; i < int(queue.size()); ++i) if (queue[i].beat < queue[i].lenWords && now >= queue[i].readyAt) order.push_back(i);
        // sort: starving oldest first, then mode dir, row-hit col, age
        std::sort(order.begin(), order.end(), [&](int ia, int ib) {
            const auto& A = queue[ia]; const auto& B = queue[ib];
            int ageA = now - A.enqAt, ageB = now - B.enqAt;
            bool starveA = ageA >= 24, starveB = ageB >= 24;
            if (starveA != starveB) return starveA > starveB;
            if (starveA && starveB) return A.enqAt < B.enqAt;
            bool dirA = writeDrain ? A.isWrite : !A.isWrite;
            bool dirB = writeDrain ? B.isWrite : !B.isWrite;
            if (dirA != dirB) return dirA > dirB;
            Cmd ca = entryCmd(A).cmd, cb = entryCmd(B).cmd;
            int rankA = ca == Cmd::Col ? 0 : 1, rankB = cb == Cmd::Col ? 0 : 1;
            if (rankA != rankB) return rankA < rankB;
            return A.enqAt < B.enqAt;
        });
        for (int idx : order) {
            CtrlEntry& e = queue[idx];
            if (!dependenciesClear(e)) continue;
            Cand cd = entryCmd(e);
            // burst owner: non-owner column blocked in eligibility; act/pre allowed
            if (cmdEligible(e, cd.cmd, cd.bank)) { issueCmd(idx, cd.cmd, cd.bank); return; }
        }
        // auto-precharge
        for (int b = 0; b < 4; ++b) {
            Bank& bk = banks[b];
            if (!bk.open) continue;
            bool pending = false;
            for (auto& e : queue) if (e.beat < e.lenWords && bankOf(e.p + u32(e.beat)) == b) pending = true;
            if (stage.active && stage.count == 4 && bankOf(stage.line << 2) == b) pending = true;
            if (refill.active && refill.state == 1 && now >= refill.readyAt && !refill.ctrlAccepted && bankOf(refill.line << 2) == b) pending = true;
            if (pending) continue;
            if (now >= bk.lastColAt + autoPreIdle && now >= bk.preReadyAt) {
                bk.open = false; bk.lastPreAt = now; bk.actReadyAt = std::max(bk.actReadyAt, now + tRP); lastCmdAt = now;
                return;
            }
        }

    }
    void pipeTick() {
        for (size_t i = 0; i < pipe.size();) {
            PipeEvent ev = pipe[i];
            if (ev.time > now) { ++i; continue; }
            pipe.erase(pipe.begin() + int(i));
            if (ev.isWrite) {
                u32& mem = dev.dmem[ev.p & 131071u];
                for (int b = 0; b < 4; ++b) if (ev.mask & (1u << b))
                    mem = (mem & ~(255u << (8*b))) | (ev.data & (255u << (8*b)));
            } else {
                u32 data = dev.dmem[ev.p & 131071u];
                if (ev.kind == 0) {
                    Core& co = cores[ev.core];
                    if (co.exec.busy && co.exec.kind == ExecKind::WaitLoad) {
                        u32 word = data; auto& lr = co.port.load;
                        for (int b = 0; b < 4; ++b) if (lr.fwdMask & (1u << b))
                            word = (word & ~(255u << (8*b))) | (lr.fwdData & (255u << (8*b)));
                        co.exec.result = extractLoad(word, lr.addr, lr.size, lr.sign);
                        co.exec.crcOperand = co.exec.result;
                        co.exec.doneAt = now;
                    }
                } else if (ev.kind == 1) {
                    if (refill.active && refill.state == 2) {
                        refill.data[ev.beat] = data;
                        refill.wordsGot++;
                        if (ev.beat == 3 || refill.wordsGot >= 4) { refill.state = 3; refill.completeAt = now + 1; }
                    }
                }
            }
        }
        // erase completed queue entries whose beats issued and pipeline time passed
        for (size_t i = 0; i < queue.size();) {
            auto& e = queue[i];
            if (e.beat >= e.lenWords && e.completeAt >= 0 && now >= e.completeAt) {
                queue.erase(queue.begin() + int(i));
            } else ++i;
        }
    }
    void maintenanceTick() {

        // channel idle / powerdown entry
        bool allIdle = true;
        for (auto& bk : banks) if (bk.open || now < bk.actReadyAt || now < bk.refreshUntil) allIdle = false;
        bool anyOffer = false;
        for (auto& o : offers) if (o.valid) anyOffer = true;
        for (auto& o : directOffers) if (o.valid) anyOffer = true;
        if (!powerDown) {
            if (allIdle && queue.empty() && !anyOffer && pipe.empty()) {
                if (++channelIdle > pdIdleThreshold) powerDown = true;
            } else channelIdle = 0;
        }
        if (powerDown && !queue.empty()) {
            powerDown = false;
            waking = true;
            wakeReadyAt = now + 7;
            while (refreshNextAt <= wakeReadyAt) {
                if (refreshDebt < 7) refreshDebt++;
                refreshNextAt += refreshPeriod;
            }
            if (refreshDebt > 0) {
                refreshDrain = true;
                refreshBusyUntil = wakeReadyAt + refreshDur * refreshDebt;
                for (int b = 0; b < 4; ++b) {
                    int pos = (b - refreshCursor + 4) & 3;
                    int until = wakeReadyAt + (refreshDebt - 1) * refreshDur + pos + refreshDur;
                    banks[b].refreshUntil = std::max(banks[b].refreshUntil, until);
                    banks[b].actReadyAt = std::max(banks[b].actReadyAt, until);
                }
                refreshDebt = 0;
            }
            channelIdle = 0;
        }
        if (waking && now >= wakeReadyAt) waking = false;
        if (refreshDrain && now >= refreshBusyUntil) refreshDrain = false;
    }
    void admissionTick() {
        // gather current offers into a combined list indexed by port
        CtrlOffer all[3]{};
        all[2] = offers[2];
        for (int c = 0; c < 2; ++c) { all[c] = directOffers[c]; directAccepted[c] = false; }
        int activeEntries = 0;
        for (auto& e : queue) if (e.beat < e.lenWords || now < e.freeAt) activeEntries++;
        int freeSlots = 8 - activeEntries;
        int lastAdmitted = -1;
        for (int k = 0; k < 3 && freeSlots > 0; ++k) {
            int port = (admitPtr + k) % 3;
            auto& o = all[port];
            if (!o.valid) continue;
            CtrlEntry e;
            e.id = nextEntryId++; e.port = port; e.kind = o.kind; e.core = o.core; e.isWrite = o.isWrite;
            e.p = o.p; e.lenWords = o.lenWords; e.data = o.data; e.masks = o.masks;
            e.enqAt = now; e.readyAt = now + 1;
            queue.push_back(e);
            freeSlots--; lastAdmitted = port;
            if (port == 2) {
                if (o.kind == 2) { stage.active = false; stage.count = 0; }
                else if (o.kind == 1) { refill.ctrlAccepted = true; refill.state = 2; }
                offers[2].valid = false;
            } else {
                directAccepted[port] = true;
                directOffers[port].valid = false;
            }
        }
        if (lastAdmitted >= 0) admitPtr = (lastAdmitted + 1) % 3;
    }

    // ----- core data ports -----
    void portTick() {
        gatherOffers();
        // First decide each core's offer (load priority over store)
        for (int ci = 0; ci < 2; ++ci) {
            Core& co = cores[ci];
            directOffers[ci].valid = false;
            if (co.port.load.valid && !co.port.load.transferred && now >= co.port.load.readyAt) {
                LoadReq& lr = co.port.load;
                if (lr.path == 0) {
                    lr.transferred = true; lr.source = 0; co.port.readInflight = true;
                    // response two cycles after offer cycle
                    if (co.exec.busy && co.exec.kind == ExecKind::WaitLoad) {
                        u32 word = 0;
                        for (int b = 0; b < 4; ++b) if (lr.fwdMask & (1u << b))
                            word = (word & ~(255u << (8*b))) | (lr.fwdData & (255u << (8*b)));
                        co.exec.result = extractLoad(word, lr.addr, lr.size, lr.sign);
                        co.exec.crcOperand = co.exec.result;
                        co.exec.doneAt = now + 2;
                    }
                } else if (lr.path == 1) {
                    if (cacheAccept(ci, false, lr.p, 0, 0)) { lr.transferred = true; lr.source = 1; co.port.readInflight = true; }
                } else {
                    auto& o = directOffers[ci];
                    o.valid = true; o.port = ci; o.kind = 0; o.core = ci; o.isWrite = false; o.p = lr.p; o.lenWords = 1;
                }
            } else if (!co.port.fifo.empty()) {
                StoreEntry& se = co.port.fifo.front();
                if (now >= se.readyAt) {
                    if (se.path == 0) {
                        co.port.fifo.pop_front();
                    } else if (se.path == 1) {
                        if (cacheAccept(ci, true, se.p, se.mask, se.data)) co.port.fifo.pop_front();
                    } else {
                        auto& o = directOffers[ci];
                        o.valid = true; o.port = ci; o.kind = 0; o.core = ci; o.isWrite = true; o.p = se.p; o.lenWords = 1;
                        o.data = {se.data,0,0,0}; o.masks = {se.mask,0,0,0};
                    }
                }
            }
        }
    }
    void portAcceptResolve() {
        for (int ci = 0; ci < 2; ++ci) if (directAccepted[ci]) {
            Core& co = cores[ci];
            // Determine whether the accepted direct offer was load or store by load state
            if (co.port.load.valid && !co.port.load.transferred && co.port.load.path == 2 && now >= co.port.load.readyAt) {
                co.port.load.transferred = true; co.port.load.source = 2; co.port.readInflight = true;
            } else if (!co.port.fifo.empty()) {
                co.port.fifo.pop_front();
            }
        }
    }

    bool allDrained() {
        for (auto& co : cores) {
            if (!co.halted) return false;
            if (!co.port.fifo.empty() || co.port.load.valid || co.port.readInflight) return false;
        }
        for (auto& s : cacheSlots) if (s.busy) return false;
        if (refill.active || wb.valid || (stage.active && stage.count > 0)) return false;
        if (!queue.empty() || !pipe.empty()) return false;
        return true;
    }

    void run() {
        for (now = 0; now < kHorizon; ++now) {
            // data pipeline events first (responses available this cycle)
            pipeTick();
            cacheTick();
            // fetch completions
            for (int ci = 0; ci < 2; ++ci) {
                Core& co = cores[ci];
                if (co.fetchBusy && now >= co.fetchDoneAt) fetchComplete(ci);
            }
            // execute retire/start, core0 before core1
            for (int ci = 0; ci < 2; ++ci) execTick(ci);
            if (finished) break;
            // fetch starts
            for (int ci = 0; ci < 2; ++ci) tryStartFetch(ci);
            // controller scheduler uses queue admitted before this cycle
            schedulerTick();
            // core ports create offers, cache gathers port2 offer
            portTick();
            // admissions into controller queue
            admissionTick();
            portAcceptResolve();
            for (int ci = 0; ci < 2; ++ci) execTick(ci);
            for (int ci = 0; ci < 2; ++ci) tryStartFetch(ci);
            maintenanceTick();
            if (allDrained()) { finished = true; break; }
        }
        if (!finished || timeoutFlag) {
            // if loop exhausted horizon
            if (now >= kHorizon) timeoutFlag = true;
        }
        dev.timeout = timeoutFlag;
        dev.done = true;
    }
};
} // namespace

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_module(name) {
    target.register_b_transport(this, &DeviceVP::transport);
}

void DeviceVP::reset_state() {
    for (auto& m : imem) m.fill(0);
    dmem.fill(0);
    records.clear();
    done = false;
    timeout = false;
}

void DeviceVP::run_sim() {
    records.clear();
    done = false;
    timeout = false;
    Sim sim(*this);
    sim.run();
}

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    uint64_t addr = tx.get_address();
    unsigned char* ptr = tx.get_data_ptr();
    uint32_t value = 0;
    if (ptr && tx.get_data_length() >= 4) std::memcpy(&value, ptr, 4);
    bool isWrite = tx.get_command() == tlm::TLM_WRITE_COMMAND;
    uint32_t out = 0;
    constexpr uint32_t ctrl = 0x40000000u;
    if (addr < 0x4000u) {
        if (isWrite) imem[0][(addr >> 2) & 4095u] = value; else out = imem[0][(addr >> 2) & 4095u];
    } else if (addr < 0x8000u) {
        if (isWrite) imem[1][(addr >> 2) & 4095u] = value; else out = imem[1][(addr >> 2) & 4095u];
    } else if ((addr & 0xfffc0000u) == 0x10000000u || (addr & 0xfffc0000u) == 0x20000000u) {
        uint32_t p = ((addr >> 28) == 2 ? 65536u : 0u) | ((uint32_t(addr) >> 2) & 65535u);
        if (isWrite) dmem[p] = value; else out = dmem[p];
    } else if (addr == ctrl) {
        if (isWrite) {
            if (value & 2u) reset_state();
            if (value & 1u) run_sim();
        }
    } else if (addr == ctrl + 4) {
        out = 200000;
    } else if (addr == ctrl + 8) {
        out = (done ? 1u : 0u) | (timeout ? 2u : 0u) | (uint32_t(records.size()) << 8);
    } else if (addr >= ctrl + 0x100 && addr < ctrl + 0x100 + 16u * 64u) {
        uint32_t off = uint32_t(addr - (ctrl + 0x100));
        uint32_t idx = off / 16;
        uint32_t word = (off % 16) / 4;
        if (idx < records.size()) {
            if (word == 0) out = records[idx].id;
            else if (word == 1) out = records[idx].delta;
            else if (word == 2) out = records[idx].crc;
            else out = 0;
        }
    }
    if (!isWrite && ptr && tx.get_data_length() >= 4) std::memcpy(ptr, &out, 4);
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
}
