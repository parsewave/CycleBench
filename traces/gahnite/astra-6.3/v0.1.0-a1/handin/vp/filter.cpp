#include "machine.h"

namespace texture {
Sample::Sample(const Config& cfg, const Gradient& g, Word inst, Word uv)
    : quad((inst>>26)==21), surface((inst>>16)&3), mode((inst>>11)&3) {
    // The backing store is immutable. Evaluate texels and record the
    // demand footprint together, so both paths use identical addressing.
    const int base=std::min(7,g.lod+int((inst>>13)&7));
    taps=mode==3 ? g.taps : (mode==2 && g.lf && base!=7 ? 2 : 1);
    int val[4]{};
    for (int j=0; j<taps; ++j) {
        Pass& p=pass[j];
        int h=p.mip=base+(mode==2 ? j : 0);
        int dim=256>>h;
        int u=(uv&4095)>>h, v=((uv>>16)&4095)>>h;
        p.x=(u>>4)+(mode==3 ? g.du*j : 0);
        p.y=(v>>4)+(mode==3 ? g.dv*j : 0);
        auto bound=[&](int c) {
            return (cfg.surf[surface]&2) ? std::clamp(c,0,dim-1) : c&(dim-1);
        };
        // The union of the lane footprints is at most 3 by 3 texels.
        int side=1+int(quad)+int(mode!=0);
        int t[3][3]{};
        for (int iy=0; iy<side; ++iy) {
            int y=bound(p.y+iy);
            for (int ix=0; ix<side; ++ix) {
                int x=bound(p.x+ix);
                int tile=(surface<<11)|(h<<8)|((y>>4)<<4)|(x>>4);
                int a=(cfg.phys(tile)<<4)|(y&12)|((x>>2)&3);
                bool zero=cfg.zero(tile);
                int k=0;
                for (; k<p.count; ++k)
                    if (p.blocks[k].x==x/4 && p.blocks[k].y==y/4) break;
                if (k==p.count) p.blocks[p.count++]={x/4,y/4,tile,a,zero};
                for (int lane=0; lane<(quad ? 4 : 1); ++lane) {
                    int dx=ix-(lane&1), dy=iy-(lane>>1);
                    if (dx>=0 && dy>=0 && dx<=(mode!=0) && dy<=(mode!=0))
                        p.needs[lane]|=1<<k;
                }
                Word w=Word((a<<2)|(y&3))*0x04010201u+0x13572468u;
                t[iy][ix]=zero ? 0 : (w>>(8*(x&3)))&255;
            }
        }
        for (int k=0; k<(quad ? 4 : 1); ++k) {
            int x=k&1, y=k/2, fu=u&15, fv=v&15;
            int pixel=t[y][x]<<8;
            if (mode) {
                pixel=(16-fv)*((16-fu)*t[y][x]+fu*t[y][x+1])+
                       fv*((16-fu)*t[y+1][x]+fu*t[y+1][x+1]);
            }
            if (mode==2 && j) val[k]=((16-g.lf)*val[k]+g.lf*pixel)>>4;
            else val[k]+=pixel;
        }
    }
    if (quad) {
        static constexpr int recip[]={0,256,128,85,64,51,42,36,32};
        for (int k=0; k<4; ++k) {
            int pixel=mode==3 ? (val[k]*recip[taps])>>8 : val[k];
            result |= Quad(pixel&65535)<<(16*k);
        }
    } else result=Word(taps)<<28 | Word(base)<<25 | Word(val[0]);
}
}
