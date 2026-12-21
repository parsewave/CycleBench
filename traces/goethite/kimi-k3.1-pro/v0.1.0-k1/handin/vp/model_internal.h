#pragma once
#include <array>
#include <cstdint>
#include <vector>

struct TileDesc {
    uint32_t eng=0, act=0, wt=0, idx=0, out=0;
    uint32_t h=0, w=0, k=0, group=0, act_stride=0, out_stride=0;
    bool comp=false, gather=false, reuse=false, bypass=false, direct=false;
    uint32_t post=0;
};
struct DmaDesc { uint32_t src=0,dst=0,lines=0,rows=0,src_stride=0,dst_stride=0; };
struct TapTiming { uint32_t act_line=0,wt_line=0; uint8_t active=0; bool wt_zero=false; };
struct Retire { uint64_t time=0; uint32_t crc=0,taps=0,desc=0,item=0; };
struct Checkpoint { uint32_t eng=0,idx=0,delta=0,crc=0; uint64_t absolute=0; };
struct TimingResult {
    uint64_t total=1;
    std::array<std::vector<Retire>,3> records;
    std::array<uint32_t,3> final_crc{};
};
TimingResult schedule_device(const std::vector<TileDesc>& tiles,
                             const std::vector<DmaDesc>& dmas,
                             const std::vector<std::vector<TapTiming>>& traces,
                             const std::array<std::vector<uint32_t>,3>& values,
                             const std::array<std::vector<uint32_t>,3>& taps,
                             const std::array<std::vector<uint32_t>,3>& desc_ids);
