#pragma once
namespace vp::timing {
// Two-bit direction counters and chooser start weak, vote on their high bit.
inline constexpr int LocalStart = 1;
inline constexpr int GlobalStart = 1;
inline constexpr int ChoiceStart = 2;

// Divider latch and arbitration precede either service path. Normal service
// adds one cycle per significant pair of quotient bits.
inline constexpr int FastCycles = 2;
inline constexpr int SetupCycles = 2;

// Local stores, re-reference predictions and stride lookahead.
inline constexpr int StoreHi = 4;
inline constexpr int StoreLo = 1;
inline constexpr int HitAge = 0;
inline constexpr int DemandAge = 2;
inline constexpr int PrefetchAge = 3;
inline constexpr int StreamAge = 2;
inline constexpr int MaxStride = 4;
inline constexpr int Confidence = 2;
inline constexpr int UsefulHi = 11;
inline constexpr int UsefulLo = 4;
inline constexpr int Cooldown = 24;

// Failure count at which the delay starts, then doubling with saturation.
inline constexpr int RetryAt = 2;
inline constexpr int BaseWait = 4;
inline constexpr int MaxWait = 32;

// Home service, including dispatch and reply generation.
inline constexpr int HitCycles = 3;
inline constexpr int BufferCycles = 2;
inline constexpr int DrainHi = 3;
inline constexpr int DrainLo = 1;
inline constexpr int PrefetchFree = 2;
inline constexpr int StarveAt = 3;
inline constexpr int LeaseCycles = 22;
inline constexpr int PromoteAt = 16;
inline constexpr int BreakGain = 4;
inline constexpr int BypassGain = 1;
inline constexpr int SmallCost = 2;
inline constexpr int ReadCost = 3;
inline constexpr int MissCost = 4;

// Set dueling between static and bimodal insertion. The selector resets
// at its decision boundary, the midpoint of the ten-bit counter.
inline constexpr int SelectAt = 512;
inline constexpr int BipPeriod = 16;
inline constexpr int StaticAge = 2;
inline constexpr int RareAge = 3;
inline constexpr int ReuseAge = 0;
inline constexpr int LeaderStride = 8;
inline constexpr int RareOffset = 4;

// Periodic patrol, single-port occupation and backlog escalation.
inline constexpr int ScrubPeriod = 64;
inline constexpr int ScrubCost = 3;
inline constexpr int ScrubUrgent = 2;

// Open-row banks and the common data bus. Command spacings include
// the command edge. Reversals add a gap after column service.
inline constexpr int BatchCap = 2;
inline constexpr int Activate = 5;
inline constexpr int Precharge = 5;
inline constexpr int ReadCycles = 4;
inline constexpr int WriteCycles = 5;
inline constexpr int ReadToWrite = 3;
inline constexpr int WriteToRead = 4;
inline constexpr int ActWindow = 22;
inline constexpr int RefreshPeriod = 128;
inline constexpr int RefreshUrgent = 2;
inline constexpr int RefreshCycles = 14;
} // namespace vp::timing
