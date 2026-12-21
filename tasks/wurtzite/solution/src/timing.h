#pragma once

namespace vp {
// Clock distances, including the issuing clock and excluding the next
// eligible clock. Thresholds instead count objects, events or idle clocks.
struct Timing {
    int MulMin, DivSteps;           // minimum shift count and quotient width
    int Share0, Share1;             // consecutive contested miss grants
    int tRCD, tRP, tRAS, tRTP;      // ACT to column, PRE to ACT, ACT/RD to PRE
    int tCL, tCWL, tWR;             // read delivery, write commit and recovery
    int tCCD_S, tCCD_L;             // column spacing, across and within groups
    int tRRD_S, tRRD_L, tFAW;       // ACT spacing and window for four ACTs
    int tRTW, tWTR_S, tWTR_L;       // RD to WR, write commit to RD
    int WrHiWater, WrLoWater;       // enter / leave write drain
    int AgeStarve;                  // complete clocks spent waiting
    int OpenPageIdle, PdIdleThresh, tXP; // close idle row, sleep, wake
    int tREFI, tRFCsb, tRFCab;      // debt period and refresh occupancies
    int RefSoft, RefPanic, RefResume; // close hint, drain entry and exit
    int AggThresh, SideThresh;      // nomination interval, neighbor support
    int RaaImt, RaaMmt;             // opportunistic and forced mitigation
    int RaaDecRef, RaaDecRefPb, RaaDecRfm; // activation relief per command
    int tRFMsb, tRFM_ext;           // mitigation time and paired extension
};
}
