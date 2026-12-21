#pragma once
#include <cstdint>
#include <array>
#include <algorithm>
#include <cstdlib>

namespace texture {
using Word = uint32_t;
using Quad = uint64_t;
constexpr int limit = 262144;
constexpr int inf = limit*4;

struct Config {
    Word surf[4]{}, mask[32]{};
    unsigned short page[8192];
    Config() {
        for (int i=0; i<8192; ++i) page[i] = i ^ ((i>>4)&15);
    }
    bool zero(int tile) const {
        return (mask[(tile>>11)*8+((tile>>5)&7)] >> (tile&31))&1;
    }
    int phys(int tile) const { return (surf[tile>>11]&1) ? page[tile] : tile; }
};
struct Image {
    Config config;
    Word code[2][1024]{};
};
struct Output {
    Word status = 0, ops[2]{}, hash[2]{0x811c9dc5,0x811c9dc5};
    Word count = 0, words[3072]{};
};
Output run(const Image& image);

struct Gradient {
    int taps=1, du=0, dv=0, lod=0, lf=0;
    Word calculate(Word a, Word b) {
        int x=int16_t(a), y=int16_t(a>>16), u=int16_t(b), v=int16_t(b>>16);
        auto len=[](int i,int j) {
            i=std::abs(i); j=std::abs(j);
            return std::max(i,j)+std::min(i,j)/2;
        };
        int lx=len(x,y), ly=len(u,v);
        int minor=std::max(16,std::min(lx,ly));
        lod=0;
        while (lod<7 && minor>=(32<<lod)) ++lod;
        lf=(minor>>lod)&15;
        taps=std::clamp((std::max(lx,ly)+minor-1)/minor,1,8);
        if (ly>lx) { x=u; y=v; }
        du=(x>0)-(x<0); dv=(y>0)-(y<0);
        return Word(taps<<11 | (du&3)<<9 | (dv&3)<<7 | lod<<4 | lf)<<17;
    }
};

struct Block {
    int x,y,tile,addr;
    bool zero;
};
struct Pass {
    int mip=0, count=0, x=0, y=0;
    Block blocks[4]{};
    int needs[4]{};
};
struct Sample {
    bool quad;
    int surface, mode, taps;
    Pass pass[8]{};
    Quad result=0;
    Sample() = default;
    Sample(const Config&, const Gradient&, Word, Word);
};
}
