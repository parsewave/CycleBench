#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace devsim {

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i8  = int8_t;
using i32 = int32_t;

static constexpr u32 NUM_CORES = 3;
static constexpr u32 MEM_BYTES = 65536;
static constexpr u32 LINE_BYTES = 16;
static constexpr u32 NUM_LINES = MEM_BYTES / LINE_BYTES; // 4096
static constexpr u32 IMEM_WORDS = 1024;
static constexpr u32 DEFAULT_CAP = 300000;

using LineData = std::array<u8, LINE_BYTES>;

enum Opcode : u8 {
    OP_ADD = 0, OP_SUB = 1, OP_AND = 2, OP_OR = 3, OP_XOR = 4, OP_SLT = 5,
    OP_SHADD = 6, OP_ROTXOR = 7, OP_MUL16 = 8, OP_SRLV = 9, OP_DIVU = 10, OP_REMU = 11,
    OP_ADDI = 12, OP_LDW = 13, OP_LDH = 14, OP_LRW = 15, OP_LUI = 16,
    OP_STW = 17, OP_STH = 18, OP_FENCE = 19, OP_SCW = 20,
    OP_BEQ = 21, OP_BNE = 22, OP_BLTU = 23, OP_JMP = 24, OP_CALL = 25, OP_RET = 26
};

struct DecodedInst {
    u32 raw = 0;
    u8 op = 0;
    u8 rd = 0;
    u8 ra = 0;
    u8 rb = 0;
    i32 imm = 0;      // sign-extended 12-bit or unsigned 16-bit for LUI
    u16 target = 0;   // 10-bit control target
};

struct Checkpoint {
    u32 core = 0;
    u32 idx = 0;
    u32 dt = 0;
    u32 digest = 0;
};

struct RunResult {
    bool ok = false;
    bool timeout = false;
    bool error = false;
    u32 elapsed_ticks = 0;
    std::array<u32, NUM_CORES> totals{};
    u32 mem_crc = 0;
    std::vector<Checkpoint> ckpts;
};

// NoC message types & virtual channels
enum VC : u8 { VC_REQ = 0, VC_FWD = 1, VC_RESP = 2 };

enum MsgType : u8 {
    MSG_NONE = 0,
    // VC_REQ (Core -> Dir)
    MSG_GETS,       // demand read (or LRW miss)
    MSG_GETX,       // RFO (store miss or SCW miss)
    MSG_UPGRADE,    // S -> M upgrade (store or SCW)
    MSG_PREFETCH,   // nonbinding shared read
    MSG_PUTM,       // dirty L1 eviction writeback
    MSG_PUTCLEAN,   // clean L1 eviction notification (optional)
    MSG_REG_RES,    // async LRW reservation registration on hit
    MSG_CLEAR_RES,  // SCW success reservation release on hit
    // VC_FWD (Dir -> Core)
    MSG_FWD_GETS,   // downgrade E/M -> S and return data
    MSG_FWD_GETX,   // invalidate E/M -> I and return data
    MSG_INV,        // invalidate S/E/M -> I (for upgrade or inclusive eviction)
    // VC_RESP (Dir <-> Core)
    MSG_DATA_S,     // Dir -> Core: line in Shared state
    MSG_DATA_E,     // Dir -> Core: line in Exclusive state
    MSG_DATA_M,     // Dir -> Core: line in Modified state (or upgrade grant)
    MSG_SC_FAIL,    // Dir -> Core: SCW failed at directory
    MSG_WB_ACK,     // Dir -> Core: PutM writeback ack
    MSG_INV_ACK,    // Core -> Dir: Invalidation ack (with optional dirty data)
    MSG_FWD_RESP,   // Core -> Dir: Response to FwdGetS / FwdGetX (clean or dirty data)
};

struct NocMsg {
    MsgType type = MSG_NONE;
    u8 src = 0;       // 0..2 = cores, 3 = dir
    u8 dst = 0;       // 0..2 = cores, 3 = dir
    u8 vc = 0;        // 0..2
    u16 line = 0;     // 12-bit line address (addr >> 4)
    u8 dir_mshr = 0;  // directory miss record id if relevant
    bool is_lrw = false;
    bool is_scw = false;
    bool is_prefetch = false;
    bool dirty_data = false;
    bool urgent = false;
    LineData data{};
};

// Tunable microarchitectural parameters (for fast iterative calibration against oracle probes)
struct SimConfig {
    // Pipeline / LSU
    u32 l1_hit_extra = 2;
    // NoC
    u32 noc_hop_latency = 1; // ticks in fabric queue before delivery to dest FIFO
    // Store buffer
    u32 sb_high_wm = 4;
    u32 sb_low_wm = 1;
    // Prefetcher
    u32 pf_cooldown_ticks = 24;
    u32 pf_deg2_thresh = 11;
    u32 pf_cool_thresh = 4;
    // LL/SC
    u32 dir_starve_thresh = 3;
    u32 dir_lease_ticks = 24;
    u32 local_backoff_cap = 32;
    // L2 / Dir / Scrub
    u32 dir_hit_delay = 5;     // internal L2 tag+data ticks before sending Resp (total L2 hit = +11)
    u32 dir_miss_delay = 3;    // ticks from Dir accept to MC req skid (total M->DRAM = 8)
    u32 dir_fill_delay = 2;    // internal L2 fill ticks after MC resp skid
    u32 dir_age_promo = 8;     // 5-bit age threshold for promotion
    u32 scrub_period = 64;     // 7-bit timer period
    u32 scrub_duration = 2;    // ticks L2/Dir occupied by scrub
    u32 scrub_urgent_cnt = 2;  // 3-bit pending urgent threshold
    // WBB
    u32 wbb_high_wm = 3;
    u32 wbb_low_wm = 1;
    // MC & DRAM
    u32 t_rcd = 5;
    u32 t_rp = 5;
    u32 t_ccd = 4;
    u32 t_rtp = 4;      // read-to-precharge bank hold time
    u32 t_cl = 5;
    u32 t_wr = 6;       // write ack completion latency
    u32 t_wr_pre = 5;   // write-to-precharge bank hold time
    u32 t_wtr = 5;
    u32 t_rtw = 2;
    u32 t_rfc = 14;
    u32 t_faw = 20;
    u32 t_rrd = 1;
    u32 refresh_period = 128;
    u32 refresh_urgent_debt = 4;
};

class Simulator {
public:
    SimConfig cfg;

    std::array<std::array<u32, IMEM_WORDS>, NUM_CORES> imem{};
    std::array<u32, NUM_CORES> imem_len{};
    std::array<u8, MEM_BYTES> init_mem{};

    u32 ops_target = 128;
    u32 run_cap = DEFAULT_CAP;

    Simulator();
    void reset_images();
    RunResult run();

    static u32 crc32(const u8* data, size_t len);
    static u32 reg_digest(const std::array<u32, 16>& regs, u32 next_pc);
};

} // namespace devsim
