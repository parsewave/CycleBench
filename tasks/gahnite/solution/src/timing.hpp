#pragma once

// All deadlines are on one clock, with START at edge zero. A latency
// includes the service edge. A gap is the distance between two grants.
namespace texture {
struct Timing {
    int MUL_LAT = 3;           // EX through the multiplier's WB request
    int LOD_LAT = 2;           // non-pipelined gradient calculation
    int QALU_LAT = 2;          // one lane from add issue to lane write
    int QMUL_LAT = 3;          // shared quad multiply and multiply-add
    int CHAIN_FWD_LAT = 1;     // lane write to first possible forwarding
    int QREDUCE_LAT = 2;       // last lane to scalar WB request
    int OSQ_ISSUE_GAP = 2;     // spacing of texture FIFO pushes

    int TAP_EXPAND_LAT = 2;    // stages producing pass coordinates
    int EDGE_SPLIT_PEN = 1;    // extra split work for two blocks
    int CORNER_SPLIT_PEN = 2;  // extra split work for four blocks
    int MACRO_SPLIT_PEN = 2;   // additional work across tile boundaries
    int RECIRC_TURN_LAT = 2;   // last block to loop enqueue eligibility
    int RECIRC_BURST_CAP = 3;  // consecutive normal loop grants
    int RECIRC_HIGH_WM = 4;    // loop occupancy overriding that cap
    int ZERO_META_LAT = 1;     // mask lookup on all demands
    int ZERO_SKIP_LAT = 2;     // zero block bypass after lookup
    int TLB_HIT_LAT = 1;       // virtual block probe pipeline
    int PWC_HIT_LAT = 2;       // directory lookup or leaf preparation
    int PWC_MISS_PEN = 2;      // extra directory read setup
    int FILTER_BLEND_LAT = 3;  // final pixel pipeline
    int ANISO_ACCUM_LAT = 2;   // per extra tap per output pixel

    int L1_HIT_LAT = 2;        // resident line service
    int L1_FILL_LAT = 2;       // install through first waiter
    int MIP_PIN_LVL = 2;       // first coarse mip at ingress, L1 and insertion
    int SRRIP_FINE_INS = 2;    // fine demand or coarse speculative insertion age
    int SRRIP_COARSE_INS = 1;  // coarse demand insertion age
    int SRRIP_HIT_DEC = 1;     // 1 decrements age, 2 resets it
    int MSHR_ALLOC_LAT = 2;    // L1 port occupancy on new miss
    int MSHR_MERGE_LAT = 1;    // port occupancy on waiter append
    int MSHR_RET_STAGGER = 1;  // spacing of subsequent waiter replies
    int PF_CONF_THRESH = 2;    // matching stride confidence after training
    int PF_DEGREE = 2;         // spatial alone or also parent mip
    int PF_PROBE_GAP = 3;      // minimum spacing of speculative lookups

    int MEM_BANK_LAT = 8;      // dequeue to split bus eligibility
    int MEM_BANK_BUSY = 5;     // recovery clocks after final beat
    int MEM_SPLIT_GAP = 2;     // idle clocks on switching bank or class
    int WALK_BURST_CAP = 2;    // walk grants in front of waiting demand
};
} // namespace texture
