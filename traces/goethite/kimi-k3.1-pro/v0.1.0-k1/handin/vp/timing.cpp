#include "model_internal.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>

namespace {
struct Crc {
    uint32_t table[256]{},state=0xffffffffu;
    Crc() { for (uint32_t i=0;i<256;++i) { uint32_t c=i; for (int j=0;j<8;++j) c=(c>>1)^((c&1)?0xedb88320u:0); table[i]=c; } }
    void word(uint32_t v) { for (unsigned b=0;b<4;++b) state=(state>>8)^table[(state^(v>>(8*b)))&255u]; }
    uint32_t value() const { return state^0xffffffffu; }
};
struct Entry { uint32_t line,first,last; bool issued=false; uint64_t ready=0; };
struct Pending { uint32_t bank,pixel; };
std::vector<Entry> runs(const std::vector<TapTiming>& taps,bool weight) {
    std::vector<Entry> out;
    for (size_t i=0;i<taps.size();++i) {
        uint32_t line=weight?taps[i].wt_line:taps[i].act_line;
        if (line==0xffffffffu) continue;
        if (out.empty() || out.back().line!=line) out.push_back({line,uint32_t(i),uint32_t(i),false,0});
        else out.back().last=i;
    }
    return out;
}
std::vector<uint64_t> local_direct(const TileDesc& d,const std::vector<TapTiming>& taps,uint64_t base,bool first,bool& urgency) {
    std::array<std::vector<Entry>,2> streams{runs(taps,false),runs(taps,true)};
    const uint32_t caps[2]={4,2};
    std::vector<uint64_t> times(d.h*d.w,base+1);
    uint64_t cycle=0; size_t cur=0; int left=0,rr=0; Pending pending{0,0}; bool have=false;
    while (cur<taps.size() || have) {
        uint32_t banks=0;
        if (have && urgency) { times[pending.pixel]=base+cycle+2+(first?int(d.reuse):(d.reuse?0:1));banks|=1u<<pending.bank;have=false; }
        int choices[2]={0,1},nc=0;
        for (int s=0;s<2;++s) {
            size_t nxt=0; while (nxt<streams[s].size() && streams[s][nxt].issued) ++nxt;
            if (nxt==streams[s].size()) continue;
            unsigned live=0; for (size_t i=0;i<nxt;++i) if (streams[s][i].last>=cur) ++live;
            if (live<caps[s]) choices[nc++]=s;
        }
        if (nc==2 && rr) std::swap(choices[0],choices[1]);
        for (int ci=0;ci<nc;++ci) {
            int s=choices[ci]; auto& es=streams[s]; size_t nxt=0;while (es[nxt].issued) ++nxt;
            uint32_t bank=es[nxt].line&1u;
            if (!(banks&(1u<<bank))) { es[nxt].issued=true;es[nxt].ready=cycle+4;banks|=1u<<bank;rr=1-s;break; }
        }
        if (have && !urgency && !(banks&(1u<<pending.bank))) {
            times[pending.pixel]=base+cycle+2+(first?int(d.reuse):(d.reuse?0:1));
            banks|=1u<<pending.bank;have=false;
        }
        if (cur<taps.size()) {
            size_t count=d.k>1 && cur+1<taps.size() && (cur%d.k)+1<d.k?2:1;
            bool ready=true;
            for (int s=0;s<2;++s) for (size_t j=cur;j<cur+count;++j) {
                uint32_t line=s?taps[j].wt_line:taps[j].act_line;
                if (line==0xffffffffu) continue;
                bool found=false;
                for (const auto& e:streams[s]) if (e.first<=j && j<=e.last && e.line==line) {
                    found=true;if (!e.issued || e.ready>cycle) ready=false;break;
                }
                if (!found) ready=false;
            }
            if (!left && ready && !have) {
                unsigned active=0,beats=0;
                for (size_t j=cur;j<cur+count;++j) { active+=taps[j].active;beats+=(taps[j].active+1)/2; }
                unsigned scan=(d.k==1 || !active)?1:2;
                urgency=beats>=2;
                left=std::max(scan,beats);
            }
            if (left && ready) {
                --left;
                if (!left) {
                    uint32_t pixel=cur/d.k;cur+=count;
                    if (cur>=taps.size() || cur/d.k!=pixel) { pending={(d.out/32+pixel*d.out_stride/8)&1u,pixel};have=true; }
                }
            }
        }
        if (++cycle>1000000) break;
    }
    return times;
}
unsigned pair_cost(const TileDesc& d,const std::vector<TapTiming>& taps,size_t pos) {
    unsigned active=0,beats=0,count=d.k>1 && pos+1<taps.size() && (pos%d.k)+1<d.k?2:1;
    for (size_t j=pos;j<pos+count;++j) { active+=taps[j].active;beats+=(taps[j].active+1)/2; }
    return std::max(d.k==1 || !active?1u:2u,beats);
}
uint64_t external_rate(const TileDesc& d,bool first,bool dual,bool sparse,bool allzero) {
    uint64_t rate=256;
    if (!d.gather) {
        if (d.k==1) rate=first?(d.post==0?389:d.post==1?384:388):(d.post==0?360:d.post==1?364:368);
        else if (d.k==2) rate=first?(d.post==0?324:d.post==1?329:330):264;
        else rate=first?302+d.post:256;
        if (!d.reuse) {
            if (first) {
                static const unsigned add[3][4]={{183,178,163,139},{190,175,164,140},{192,176,160,145}};
                unsigned ki=d.k==1?0:d.k==2?1:d.k==4?2:3;
                rate+=add[d.post][ki]+(d.h*d.w*d.k>128?7:0);
            } else if (d.k==1) rate+=d.post==0?216:d.post==1?212:208;
            else rate+=d.k==2?170:d.k==4?155:135;
        }
        if (d.comp) rate+=first?4:0;
    } else {
        rate=d.k==1?(first?797:650):std::max(300u,700-35*d.k);
        if (!d.reuse) rate+=d.k==1?220:120;
        if (d.comp) rate+=d.reuse?0:25;
        if (first && dual) rate+=900;
    }
    if (sparse && d.reuse) {
        if (first) {
            if (d.k==1) {
                if (d.post==0) rate+=allzero?-38:-35;
                else if (d.post==1) rate+=allzero?-26:-18;
                else if (allzero) rate+=25;
            } else if (d.post==0) {
                static const int nz[4]={0,-7,-10,-47},az[4]={0,-25,-20,-55};
                unsigned ki=d.k==2?1:d.k==4?2:3;rate+=allzero?az[ki]:nz[ki];
            }
        } else if (d.k==1) {
            if (d.post==1) rate-=4;
            else if (d.post==2) rate+=allzero?48:6;
        }
    }
    if (d.act<0x10000) rate=rate*4/5;
    if (d.bypass) rate=rate*9/10;
    if (dual) rate+=d.gather?480:180;
    return rate;
}
}

TimingResult schedule_device(const std::vector<TileDesc>& tiles,const std::vector<DmaDesc>& dmas,
                             const std::vector<std::vector<TapTiming>>& traces,
                             const std::array<std::vector<uint32_t>,3>& values,
                             const std::array<std::vector<uint32_t>,3>& taps,
                             const std::array<std::vector<uint32_t>,3>& desc_ids) {
    (void)taps;(void)desc_ids;
    TimingResult result; Crc crc[3]; bool dual=!tiles.empty() && std::any_of(tiles.begin(),tiles.end(),[](const TileDesc& d){return d.eng==1;}) && std::any_of(tiles.begin(),tiles.end(),[](const TileDesc& d){return d.eng==0;});
    std::array<uint64_t,3> clock{};
    std::array<bool,2> urgency{};
    std::array<size_t,3> pos{};
    std::array<int64_t,3> drain{1,1,1};
    for (size_t di=0;di<tiles.size();++di) {
        const TileDesc& d=tiles[di];unsigned e=d.eng;uint64_t start=clock[e];bool sparse=false,allzero=true;
        bool local=d.direct && !d.comp && !d.gather && d.act<0x2000 && d.wt<0x2000;
        std::vector<uint64_t> times;
        if (local) times=local_direct(d,traces[di],start,start==0,urgency[e]);
        else if (d.direct) {
            uint64_t c=start+(d.gather?25:7)+(d.comp?2:0);times.reserve(d.h*d.w);
            for (size_t p=0;p<d.h*d.w;++p) { for (size_t t=0;t<d.k;++t) c+=pair_cost(d,traces[di],p*d.k+t);times.push_back(c); }
        } else {
            for (size_t p=0;p<d.h*d.w;++p) {
                unsigned ideal=0;for (size_t t=0;t<d.k;) { ideal+=pair_cost(d,traces[di],p*d.k+t);t+=(d.k>1&&t+1<d.k)?2:1; }
                if (ideal<2*d.k) sparse=true;
                for (size_t t=0;t<d.k;++t) if (traces[di][p*d.k+t].active) allzero=false;
            }
            times.reserve(d.h*d.w);uint64_t numerator=0,block=0,rate=external_rate(d,true,dual,sparse,allzero);
            for (size_t p=0;p<d.h*d.w;++p) {
                unsigned ideal=0;for (size_t t=0;t<d.k;) { ideal+=pair_cost(d,traces[di],p*d.k+t); t+=(d.k>1 && t+1<d.k)?2:1; }
                int adjustment=d.gather?64*(int(ideal)-int(2*d.k)):16*(int(ideal)-int(2*d.k));
                numerator+=rate*d.k+adjustment;
                while ((block+1)*128<=d.k*(p+1)) { ++block;rate=external_rate(d,false,dual,sparse,allzero); }
                if (!d.gather && !d.reuse && d.k==1 && p+1==d.h*d.w && d.h*d.w>128) numerator-=7*128;
                uint64_t c=start+numerator/128;
                if ((p&3)==3 || p+1==d.h*d.w) for (size_t q=p&~3ull;q<=p;++q) times.push_back(c);
            }
        }
        for (size_t p=0;p<d.h*d.w && pos[e]<values[e].size();++p,++pos[e]) {
            crc[e].word(values[e][pos[e]]);
            result.records[e].push_back({times[p],crc[e].value(),d.k,uint32_t(di),uint32_t(pos[e])});
        }
        clock[e]=times.empty()?start:times.back();
        if (d.direct) drain[e]=1;
        else if (!d.gather && d.reuse && sparse) {
            if (d.k==1) {
                static const int nz[3]={24,15,10},az[3]={26,21,18};drain[e]=allzero?az[d.post]:nz[d.post];
            } else if (d.post==0) {
                static const int nz[4]={0,13,8,8},az[4]={0,20,11,17};unsigned ki=d.k==2?1:d.k==4?2:3;drain[e]=allzero?az[ki]:nz[ki];
            } else drain[e]=8;
        }
        else if (d.act<0x10000) drain[e]=10;
        else if (!d.reuse && d.k==1) drain[e]=12;
        else if (d.reuse && d.k==1) drain[e]=17;
        else if (d.reuse && d.k>=8) drain[e]=19;
        else drain[e]=8;
    }
    uint64_t dma_block_start=0;unsigned dma_block=0;
    for (size_t di=0;di<dmas.size();++di) {
        const DmaDesc& d=dmas[di];bool local=d.dst<0x10000;unsigned lines=d.lines*d.rows;
        for (unsigned l=0;l<lines;++l) {
            bool first=dma_block==0;uint64_t rate;
            static const uint64_t local_first[17]={0,290,104,96,85,100,90,92,85,91,91,91,85,90,90,90,85};
            static const uint64_t external_first[17]={0,417,284,245,183,251,202,214,183,202,209,213,183,205,212,216,183};
            if (first) rate=local?local_first[d.lines]:external_first[d.lines];
            else if (d.lines>=3) rate=local?80:220;
            else if (d.lines==2) rate=local?96:312;
            else rate=local?290:417;
            if (first && d.lines>=2 && ((d.src>>5)&3)) rate+=4;
            if (first && d.lines==4 && d.src_stride!=4 && (d.src_stride<4 || d.dst_stride==4 || d.src_stride>d.dst_stride)) rate+=3;
            if (dual) rate+=first?12:55;
            unsigned within=dma_block?l%16:l;
            if (!first && within==0) dma_block_start=clock[2];
            clock[2]=dma_block_start+((within+1)*rate)/16;
            for (unsigned q=0;q<8 && pos[2]<values[2].size();++q,++pos[2]) {
                crc[2].word(values[2][pos[2]]);result.records[2].push_back({clock[2],crc[2].value(),1,uint32_t(di),uint32_t(pos[2])});
            }
            if (within==15) { ++dma_block;dma_block_start=clock[2]; }
        }
    }
    if (dmas.empty()) drain[2]=1;
    else if (dmas.back().dst<0x10000) {
        static const int64_t tails[17]={0,1,1,-2,1,0,2,0,1,2,0,-1,0,4,2,1,1};
        drain[2]=tails[dmas.back().lines];
    }
    else {
        static const uint64_t tails[17]={0,17,21,6,29,10,36,10,29,34,18,4,29,32,16,2,29};
        drain[2]=tails[dmas.back().lines];
    }
    for (unsigned e=0;e<3;++e) {
        result.final_crc[e]=values[e].empty()?0:crc[e].value();
        if (pos[e]) result.total=std::max(result.total,uint64_t(int64_t(clock[e])+drain[e]));
    }
    return result;
}
