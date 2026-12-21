#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>

namespace texture {
using U = std::uint32_t;
using Wide = std::uint64_t;
struct Gradient {
    int du = 0, dv = 0, lod = 0, frac = 0, taps = 1;
    U calculate(U x, U y) {
        int u[2] = {int16_t(x),int16_t(y)}, v[2] = {int16_t(x>>16),int16_t(y>>16)};
        auto length = [&](int i) {
            int a = std::abs(u[i]), b = std::abs(v[i]);
            return std::max(a,b) + (std::min(a,b)>>1);
        };
        int i = length(1) > length(0);
        int minor = std::max(16,length(1-i));
        lod = 0;
        while (lod < 7 && (minor >> (lod+4)) >= 2) ++lod;
        frac = (minor >> lod) & 15;
        taps = std::clamp((length(i)+minor-1)/minor,1,8);
        du = (u[i]>0) - (u[i]<0);
        dv = (v[i]>0) - (v[i]<0);
        return (U(taps)<<28) | (U(du&3)<<26) | (U(dv&3)<<24) | (U(lod)<<21) | (U(frac)<<17);
    }
};
struct Block {
    int tile, x, y, a;
    bool zero;
};
struct Pass {
    int mip = 0, n = 0, x = 0, y = 0;
    Block blocks[4]{};
};
struct Sample {
    bool quad = false, virt = false;
    int surface = 0, mode = 0, passes = 0;
    Pass pass[8]{};
    Wide value = 0;
    void evaluate(const U *cfg, U ins, U uv, const Gradient& g) {
        quad = ins>>26 == 21;
        surface = (ins>>16)&3;
        mode = (ins>>11)&3;
        int mip = std::min(7,g.lod+int((ins>>13)&7));
        virt = cfg[surface]&1;
        bool clamp = cfg[surface]&2;
        passes = mode==3 ? g.taps : 1 + (mode==2 && mip<7 && g.frac!=0);
        U sum[4]{};
        for (int j=0; j<passes; ++j) {
            auto& p = pass[j];
            int h = p.mip = mip + (mode==2 ? j : 0);
            int u = (uv&4095)>>h, v = ((uv>>16)&4095)>>h;
            int fu = u&15, fv = v&15;
            int ox = (u>>4) + (mode==3 ? g.du*j : 0);
            int oy = (v>>4) + (mode==3 ? g.dv*j : 0);
            p.x = ox; p.y = oy;
            int size = 256>>h;
            auto bound = [&](int a) {return clamp ? std::clamp(a,0,size-1) : a&(size-1);};
            auto get = [&](int x, int y) -> U {
                x = bound(x); y = bound(y);
                int tx = x>>4, ty = y>>4;
                int tile = (surface<<11)|(h<<8)|(ty<<4)|tx;
                bool zero = (cfg[16+8*surface+(ty>>1)] >> (16*(ty&1)+tx))&1;
                int physical = virt ? int(cfg[8192+tile]) : tile;
                int a = (physical<<4)|(y&12)|((x>>2)&3);
                int i = 0;
                while (i<p.n && (p.blocks[i].x!=(x>>2) || p.blocks[i].y!=(y>>2))) ++i;
                if (i==p.n) p.blocks[p.n++] = {tile,x>>2,y>>2,a,zero};
                if (zero) return 0;
                U word = U(4*a+(y&3))*0x04010201u+0x13572468u;
                return (word>>(8*(x&3)))&255;
            };
            for (int k=0; k<(quad ? 4 : 1); ++k) {
                int x = ox+(k&1), y = oy+(k>>1);
                U b = get(x,y);
                if (mode==0) b <<= 8;
                else {
                    b *= (16-fu)*(16-fv);
                    b += fu*(16-fv)*get(x+1,y);
                    b += (16-fu)*fv*get(x,y+1);
                    b += fu*fv*get(x+1,y+1);
                }
                if (mode==2 && j) sum[k] = ((16-g.frac)*sum[k]+g.frac*b)>>4;
                else sum[k] += b;
            }
        }
        if (quad) {
            constexpr int inv[] = {0,256,128,85,64,51,42,36,32};
            for (int k=0;k<4;++k)
                value |= Wide((sum[k]*inv[passes]>>8)&65535)<<(16*k);
        } else value = (U(passes)<<28) | (U(mip)<<25) | sum[0];
    }
};
}
