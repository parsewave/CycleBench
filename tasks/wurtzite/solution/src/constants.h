#pragma once
#include "timing.h"

namespace vp {
inline constexpr Timing production{
    1, 32,          // MulMin, DivSteps
    2, 1,           // Share0, Share1
    6, 6, 14, 4,    // tRCD, tRP, tRAS, tRTP
    5, 3, 8,        // tCL, tCWL, tWR
    2, 4,           // tCCD_S, tCCD_L
    3, 5, 28,       // tRRD_S, tRRD_L, tFAW
    6, 4, 7,        // tRTW, tWTR_S, tWTR_L
    5, 1,           // WrHiWater, WrLoWater
    28,             // AgeStarve
    12, 10, 6,      // OpenPageIdle, PdIdleThresh, tXP
    140, 16, 28,    // tREFI, tRFCsb, tRFCab
    2, 4, 1,        // RefSoft, RefPanic, RefResume
    8, 4,           // AggThresh, SideThresh
    20, 32,         // RaaImt, RaaMmt
    4, 2, 12,       // RaaDecRef, RaaDecRefPb, RaaDecRfm
    14, 8           // tRFMsb, tRFM_ext
};
}
