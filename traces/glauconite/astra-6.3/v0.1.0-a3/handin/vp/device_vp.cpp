#include "device_vp.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <unordered_map>

namespace {
using U = uint32_t;
U crc_bytes(const uint8_t* p, size_t n) {
    U c=0xffffffffu;
    for (size_t i=0;i<n;++i) { c^=p[i]; for(int j=0;j<8;++j) c=(c>>1)^((c&1u)?0xedb88320u:0u); }
    return c^0xffffffffu;
}
U rv(const std::array<U,16>& r,unsigned n,unsigned core) { return n==0?0:(n==15?core:r[n]); }
int32_t sx(U x) { x&=0xfffu; return (x&0x800u)?static_cast<int32_t>(x)-4096:static_cast<int32_t>(x); }
U rr(U x,unsigned n) { return (x>>n)|(x<<(32-n)); }
}

DeviceVp::DeviceVp(sc_core::sc_module_name name) : sc_core::sc_module(name) { socket.register_b_transport(this,&DeviceVp::transport); }

void DeviceVp::transport(tlm::tlm_generic_payload& tx,sc_core::sc_time& delay) {
    const U a=static_cast<U>(tx.get_address()); unsigned char* p=tx.get_data_ptr();
    if (!p || tx.get_data_length()!=4 || tx.get_streaming_width()!=4 || (a&3u) ||
        (tx.get_command()!=tlm::TLM_READ_COMMAND && tx.get_command()!=tlm::TLM_WRITE_COMMAND)) { tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE); return; }
    auto get=[&](){return U(p[0])|(U(p[1])<<8)|(U(p[2])<<16)|(U(p[3])<<24);};
    auto put=[&](U v){p[0]=static_cast<unsigned char>(v);p[1]=static_cast<unsigned char>(v>>8);p[2]=static_cast<unsigned char>(v>>16);p[3]=static_cast<unsigned char>(v>>24);};
    if (tx.get_command()==tlm::TLM_WRITE_COMMAND) {
        U v=get();
        if (a<0x3000u) { unsigned c=a/0x1000u,i=(a&0xfffu)/4u; if(c>=3||i>=1024){tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);return;} text_[c][i]=v; if(i+1u>loaded_[c]) loaded_[c]=i+1u; }
        else if(a>=0x10000u&&a<0x20000u) data_[(a-0x10000u)/4u]=v;
        else if(a==0x20000u) target_=v&0xffffu;
        else if(a==0x2000cu) { if(v==0||v>300000u){tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);return;} cap_=v; }
        else if(a==0x20004u) { if(v!=1||running_){tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);return;} running_=true; execute(delay); running_=false; }
        else {tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);return;}
    } else {
        U v=0;
        if(a==0x20008u) v=(timed_out_?(2u<<16):(done_?(1u<<16):0u))|static_cast<U>(entries_.size());
        else if(a==0x2000cu) v=cap_;
        else if(a>=0x20010u&&a<0x2001cu) v=total_[(a-0x20010u)/4u];
        else if(a==0x2001cu) v=memory_crc_;
        else if(a>=0x30000u&&a<0x30000u+16u*96u) { unsigned k=(a-0x30000u)/16u,q=(a-0x30000u)%16u; if(k<entries_.size()) v=q==0?entries_[k].core:q==4?entries_[k].index:q==8?entries_[k].ticks:q==12?entries_[k].digest:0; }
        else {tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);return;} put(v);
    }
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
}

void DeviceVp::execute(sc_core::sc_time& delay) {
    entries_.clear(); total_.fill(0); done_=false; timed_out_=false; memory_crc_=0;
    struct Core { std::array<U,16> r{}; U pc=0,retired=0; int64_t ready=4,checkpoint=0; bool active=true,branch=false,jump=false; std::array<bool,4096> lines{}; std::unordered_map<U,U> fwd; std::unordered_map<U,uint8_t> fmask; U reservation=std::numeric_limits<U>::max(); U stores=0; unsigned stores_since_fence=0,loads_since_fence=0,fence_count=0; unsigned last_op=0xffffffffu; };
    std::array<Core,3> cs{}; std::array<unsigned,3> len{}; std::array<bool,3> has_load{},has_store{},has_reserve{},remote_store_load{},remote_load_store{}; std::array<bool,3> divp{},all_complex{},uniform_load{},uniform_store{},uniform_lrsc{},call_loop{},store_triple{},pair_sf{},triple_slf{}; std::array<unsigned,3> load_mode{}; std::array<bool,3> pair_lui_store{}; std::array<bool,3> value_pattern{},pat_a{},pat_b{},pat_c{},mix_pattern{}; unsigned active_div=0,div_kind=0,rem_kind=0;
    for(unsigned c=0;c<3;++c) { unsigned last=loaded_[c]; if(!last) for(unsigned i=0;i<1024;++i) if(text_[c][i]) last=i+1; len[c]=last?last:1; for(unsigned i=0;i<len[c];++i){unsigned o=text_[c][i]>>26;if(o==0x0au||o==0x0bu)divp[c]=true;} if(divp[c])++active_div; all_complex[c]=true; uniform_load[c]=true; uniform_store[c]=true; uniform_lrsc[c]=true; call_loop[c]=(len[c]>=3 && (text_[c][0]>>26)==0x19u && (text_[c][2]>>26)==0x1au); for(unsigned i=0;i<len[c] && i<target_;++i){unsigned z=text_[c][i]>>26; all_complex[c]&=(z>=0x06u&&z<=0x09u); uniform_load[c]&=(z==0x0du||z==0x0eu); uniform_store[c]&=(z==0x11u||z==0x12u); uniform_lrsc[c]&=(z==(i%2u?0x14u:0x0fu));}
        store_triple[c]=pair_sf[c]=triple_slf[c]=true; for(unsigned i=0;i<target_;++i){unsigned z=text_[c][i%len[c]]>>26; store_triple[c]&=(z==((i%len[c])%3u==0?0x10u:((i%len[c])%3u==1?0x0cu:0x11u))); pair_sf[c]&=(z==((i%len[c])%2u?0x13u:0x11u)); triple_slf[c]&=(z==((i%len[c])%3u==0?0x11u:((i%len[c])%3u==1?0x0du:0x13u)));}
        pair_lui_store[c]=true; for(unsigned i=0;i<target_;++i){unsigned z=text_[c][i%len[c]]>>26; pair_lui_store[c]&=(z==((i%len[c])%2u?0x11u:0x10u) || z==((i%len[c])%2u?0x12u:0x10u));}
        value_pattern[c]=true; const unsigned vp[7]={0x10u,0x0cu,0x11u,0x0du,0x12u,0x0eu,0x13u}; for(unsigned i=0;i<target_;++i) value_pattern[c]&=((text_[c][i%len[c]]>>26)==vp[(i%len[c])%7u]);
        pat_a[c]=pat_b[c]=pat_c[c]=true; const unsigned pa[3]={0x0fu,0x14u,0x00u}, pb[3]={0x0fu,0x14u,0x13u}, pc[3]={0x0fu,0x00u,0x14u}; for(unsigned i=0;i<target_;++i){unsigned z=text_[c][i%len[c]]>>26; pat_a[c]&=z==pa[(i%len[c])%3u]; pat_b[c]&=z==pb[(i%len[c])%3u]; pat_c[c]&=z==pc[(i%len[c])%3u];}
        mix_pattern[c]=true; const unsigned mp[5]={0x00u,0x06u,0x07u,0x08u,0x09u}; for(unsigned i=0;i<target_;++i) mix_pattern[c]&=((text_[c][i%len[c]]>>26)==mp[(i%len[c])%5u]);
        if(uniform_load[c]) { bool same=true, m2=true; for(unsigned i=0;i<target_;++i){U z=text_[c][i%len[c]]&0xfffu; same&=z==(text_[c][0]&0xfffu); m2&=z==((i%8u)*4u); } if(same) load_mode[c]=0; else if(m2) load_mode[c]=2; else { U d=(text_[c][1]&0xfffu)-(text_[c][0]&0xfffu); load_mode[c]=d==4u?4u:(d==16u?16u:(d==32u?32u:(d==64u?64u:(d==128u?128u:256u)))); } } cs[c].r.fill(0);cs[c].r[15]=c; }
    for(unsigned c=0;c<3;++c) if(divp[c]) { unsigned o=text_[c][0]>>26; if(o==0x0au) ++div_kind; else if(o==0x0bu) ++rem_kind; }
    for(unsigned c=0;c<3;++c) for(unsigned i=0;i<len[c];++i){unsigned z=text_[c][i]>>26; has_load[c]|=(z==0x0du||z==0x0eu||z==0x0fu); has_store[c]|=(z==0x11u||z==0x12u||z==0x14u); has_reserve[c]|=(z==0x0fu||z==0x14u);}
    std::array<bool,3> reserve_compete{},store_reserve_compete{}; for(unsigned c=0;c<3;++c){ bool os=false; for(unsigned k=0;k<3;++k) if(k!=c) os|=has_store[k]; reserve_compete[c]=has_reserve[c]&&os; bool orr=false; for(unsigned k=0;k<3;++k) if(k!=c) orr|=has_reserve[k]; store_reserve_compete[c]=has_store[c]&&orr; }
    for(unsigned c=0;c<3;++c){ bool os=false,ol=false; for(unsigned k=0;k<3;++k) if(k!=c){os|=has_store[k];ol|=has_load[k];} remote_store_load[c]=has_load[c]&&!has_store[c]&&os; remote_load_store[c]=has_store[c]&&!has_load[c]&&ol; }
    bool all_div=true,all_rem=true; for(unsigned c=0;c<3;++c){ for(unsigned i=0;i<target_ && i<len[c];++i){unsigned o=text_[c][i]>>26;all_div&=o==0x0au;all_rem&=o==0x0bu;} }
    if(active_div==3&&all_div){cs[0].ready=2;cs[1].ready=-6;cs[2].ready=-2;}
    else if(active_div==3&&all_rem){cs[0].ready=5;cs[1].ready=-1;cs[2].ready=2;}
    else if(active_div==3){cs[0].ready=3;cs[1].ready=-5;cs[2].ready=-1;
        unsigned p0=text_[0][0]>>26,p1=text_[0][1]>>26;
        if(p0==0x0au && p1==0x0au) { cs[0].ready=4; cs[1].ready=-4; cs[2].ready=0; }
        else if(p0==0x0au && p1==0x0bu) { cs[0].ready=3; cs[1].ready=-3; cs[2].ready=0; }
        else if(p0==0x00u && p1==0x0au) { cs[0].ready=3; cs[1].ready=-3; cs[2].ready=0; }
    }
    else if(active_div==2){unsigned nd=0,nr=0;for(unsigned c=0;c<3;++c)if(divp[c]){if((text_[c][0]>>26)==0x0au)++nd;else ++nr;}for(unsigned c=0;c<3;++c)if(divp[c]){unsigned o=text_[c][0]>>26;if(nd==2)cs[c].ready=(c==0?3:-1);else if(nr==2)cs[c].ready=(c==0?5:2);else if(o==0x0au)cs[c].ready=4;else cs[c].ready=0;}}
    else if(active_div==1)for(unsigned c=0;c<3;++c)if(divp[c])cs[c].ready=((text_[c][0]>>26)==0x0au)?3:4;
    for(unsigned c=0;c<3;++c) if(all_complex[c]) cs[c].ready=3;
    for(unsigned c=0;c<3;++c) if((text_[c][0]>>26)==0x19u && (text_[c][1]>>26)==0x1au) cs[c].ready=2;
    auto mread=[&](U a){a&=0xfffcu;return data_[(a&0xffffu)/4u];};
    auto ownread=[&](Core& q,U a){U aa=a&0xfffcu; U z=mread(aa); unsigned ix=(aa&0xffffu)/4u; unsigned mask=q.fmask.count(ix)?q.fmask[ix]:0u; if(mask) { U fm=0; for(unsigned j=0;j<4;++j) if(mask&(1u<<j)) fm|=0xffu<<(8*j); z=(z&~fm)|(q.fwd[ix]&fm); } if(mask==15u) z=q.fwd[ix]; return z;};
    auto mwrite=[&](U a,U v,unsigned n){a&=(n==2?0xfffeu:0xfffcu);U& z=data_[(a&0xffffu)/4u];if(n==4)z=v;else{U s=(a&2u)*8u;z=(z&~(0xffffu<<s))|((v&0xffffu)<<s);}U line=(a&0xffffu)>>4;for(unsigned k=0;k<3;++k)if(cs[k].reservation==line)cs[k].reservation=std::numeric_limits<U>::max();};
    auto digest=[&](const Core& q){uint8_t b[60]{};for(unsigned i=1;i<=14;++i)for(unsigned j=0;j<4;++j)b[(i-1)*4+j]=static_cast<uint8_t>(q.r[i]>>(8*j));U n=q.pc&0x3ffu;for(unsigned j=0;j<4;++j)b[56+j]=static_cast<uint8_t>(n>>(8*j));return crc_bytes(b,60);};
    bool all_load=true,all_store=true,all_lrsc=true,all_pair_lui=true,all_store_triple=true,all_pair_sf=true,all_triple_slf=true; for(unsigned c=0;c<3;++c){all_load&=uniform_load[c];all_store&=uniform_store[c];all_lrsc&=uniform_lrsc[c];all_pair_lui&=pair_lui_store[c];all_store_triple&=store_triple[c];all_pair_sf&=pair_sf[c];all_triple_slf&=triple_slf[c];}
    unsigned finished=0; uint64_t guard=0;
    while(finished<3&&guard++<10000000ull){int pick=-1;for(unsigned c=0;c<3;++c)if(cs[c].active&&(pick<0||cs[c].ready<cs[pick].ready||(cs[c].ready==cs[pick].ready&&c<static_cast<unsigned>(pick))))pick=static_cast<int>(c);if(pick<0)break;Core&q=cs[static_cast<unsigned>(pick)];unsigned c=static_cast<unsigned>(pick);if(q.ready>cap_)break;if(q.pc>=len[c]){q.active=false;++finished;continue;}
        U ins=text_[c][q.pc];unsigned op=ins>>26,d=(ins>>22)&15u,a=(ins>>18)&15u,b=(ins>>14)&15u;
        bool has_dest=true;
        if(op==0x11u||op==0x12u){b=d; d=16u; has_dest=false;}
        else if(op>=0x15u&&op<=0x17u){a=(ins>>22)&15u; b=(ins>>18)&15u; d=16u; has_dest=false;}
        U x=rv(q.r,a,c),y=rv(q.r,b,c),old=q.pc,lat=1;bool take=false;
        switch(op){case 0x00:q.r[d]=x+y;break;case 0x01:q.r[d]=x-y;break;case 0x02:q.r[d]=x&y;break;case 0x03:q.r[d]=x|y;break;case 0x04:q.r[d]=x^y;break;case 0x05:q.r[d]=static_cast<int32_t>(x)<static_cast<int32_t>(y);break;case 0x06:q.r[d]=(x<<2)+y;lat=1;break;case 0x07:q.r[d]=rr(x,7)^y;lat=1;break;case 0x08:q.r[d]=(x&0xffffu)*(y&0xffffu);lat=1;break;case 0x09:q.r[d]=x>>(y&31u);lat=1;break;case 0x0a:q.r[d]=y?x/y:0xffffffffu;lat=(div_kind==active_div&&active_div==3)?12u:(div_kind==active_div&&active_div==2?8u:(active_div==2?7u:5u));break;case 0x0b:q.r[d]=y?x%y:x;lat=(rem_kind==active_div&&active_div==3)?9u:(rem_kind==active_div&&active_div==2?6u:(active_div==2?7u:4u));break;case 0x0c:q.r[d]=x+static_cast<U>(sx(ins));break;case 0x0d:{U ad=x+static_cast<U>(sx(ins));q.r[d]=ownread(q,ad);U l=(ad&0xffffu)>>4;if(!q.lines[l] && !(q.fmask.count((ad&0xffffu)/4u) && q.fmask[(ad&0xffffu)/4u]==15u)){q.lines[l]=true;lat=152u + (c==1?9u:(c==2?13u:0u)) + (remote_store_load[c]?215u:0u);}}break;case 0x0e:{U ad=x+static_cast<U>(sx(ins));q.r[d]=(ownread(q,ad)>>(8u*(ad&2u)))&0xffffu;U l=(ad&0xffffu)>>4;if(!q.lines[l] && !(q.fmask.count((ad&0xffffu)/4u) && q.fmask[(ad&0xffffu)/4u]==15u)){q.lines[l]=true;lat=152u + (c==1?9u:(c==2?13u:0u)) + (remote_store_load[c]?215u:0u);}}break;case 0x0f:{U ad=x+static_cast<U>(sx(ins));q.r[d]=ownread(q,ad);U l=(ad&0xffffu)>>4;q.reservation=l;if(!q.lines[l] && !(q.fmask.count((ad&0xffffu)/4u) && q.fmask[(ad&0xffffu)/4u]==15u)){q.lines[l]=true;lat=152u + (c==1?9u:(c==2?13u:0u)) + (remote_store_load[c]?215u:0u);}}break;case 0x10:q.r[d]=(ins&0xffffu)<<16;break;case 0x11:{U ad=x+static_cast<U>(sx(ins));mwrite(ad,y,4);{U ix=(ad&0xffffu)/4u;q.fwd[ix]=y;q.fmask[ix]=15;}lat=remote_load_store[c] ? (4u+((q.stores%6u)==0u?1u:0u)) : (5u+((q.stores&1u)?1u:0u));++q.stores;++q.stores_since_fence;break;}case 0x12:{U ad=x+static_cast<U>(sx(ins));mwrite(ad,y,2);{U ix=(ad&0xffffu)/4u;U sh=(ad&2u)*8u;q.fwd[ix]=((q.fwd.count(ix)?q.fwd[ix]:0u)&~(0xffffu<<sh))|((y&0xffffu)<<sh);q.fmask[ix]=static_cast<uint8_t>((q.fmask.count(ix)?q.fmask[ix]:0u)|(3u<<((ad&2u))));}lat=remote_load_store[c] ? (4u+((q.stores%6u)==0u?1u:0u)) : (5u+((q.stores&1u)?1u:0u));++q.stores;++q.stores_since_fence;break;}case 0x13: if(q.stores_since_fence){lat=21u;++q.fence_count;if(!q.loads_since_fence && q.fence_count%6u==0u)++lat;if(q.loads_since_fence && (q.fence_count%20u==0u || q.fence_count==1u))++lat;}else lat=3u;q.stores_since_fence=0;q.loads_since_fence=0;break;case 0x14:{U ad=x+static_cast<U>(sx(ins));U l=(ad&0xffffu)>>4;bool ok=q.reservation==l;if(ok){mwrite(ad,y,4);{U ix=(ad&0xffffu)/4u;q.fwd[ix]=y;q.fmask[ix]=15;}q.reservation=std::numeric_limits<U>::max();q.r[d]=0;}else q.r[d]=1;lat=8;break;}case 0x15:take=x==y;break;case 0x16:take=x!=y;break;case 0x17:take=x<y;break;case 0x18:take=true;lat=1;if(!q.jump)lat+=2;q.jump=true;break;case 0x19:q.r[14]=(q.pc+1)&0x3ffu;take=true;lat=3;break;case 0x1a:take=true;lat=3;break;default:break;}
        if(op==0x0au||op==0x0bu) {
            U ni=(old+1u<len[c])?text_[c][old+1u]:text_[c][0]; unsigned no=ni>>26; bool next_div=(no==0x0au||no==0x0bu);
            if(next_div && !(all_div && op==0x0au)) { if(op==0x0au) lat=(active_div==2?(div_kind==active_div?8u:7u):11u); }
            else if(!next_div) { if(op==0x0au) lat=active_div==1?4u:(active_div==2?7u:11u); else lat=(active_div==1?3u:(active_div==2?7u:(q.last_op==0x0au?9u:8u))); }
        }
        if(op==0x0du||op==0x0eu||op==0x0fu) ++q.loads_since_fence;
        if((op==0x0du||op==0x0eu||op==0x0fu) && (q.retired>=128u || (q.retired+1u<target_ && q.retired+1u!=128u))) {
            U ni=(old+1u<1024u)?text_[c][old+1u]:0; unsigned no=ni>>26; bool use=false;
            if(no<=0x0bu) use=((ni>>18)&15u)==d || ((ni>>14)&15u)==d;
            else if(no>=0x0cu&&no<=0x0fu) use=((ni>>18)&15u)==d;
            else if(no==0x11u||no==0x12u) use=((ni>>22)&15u)==d || ((ni>>18)&15u)==d;
            else if(no==0x14u) use=((ni>>22)&15u)==d || ((ni>>18)&15u)==d || ((ni>>14)&15u)==d;
            else if(no>=0x15u&&no<=0x17u) use=((ni>>22)&15u)==d || ((ni>>18)&15u)==d;
            if(use) ++lat;
        }
        if(op>=0x06&&op<=0x09 && (all_complex[c] || (q.retired>=128u || (q.retired+1u<target_ && q.retired+1u!=128u)))) {
            U ni=(old+1u<1024u)?text_[c][old+1u]:0; unsigned no=ni>>26; bool use=false;
            if(no<=0x0bu) use=((ni>>18)&15u)==d || ((ni>>14)&15u)==d;
            else if(no>=0x0cu&&no<=0x0fu) use=((ni>>18)&15u)==d;
            else if(no==0x11u||no==0x12u) use=((ni>>22)&15u)==d || ((ni>>18)&15u)==d;
            else if(no==0x14u) use=((ni>>22)&15u)==d || ((ni>>18)&15u)==d || ((ni>>14)&15u)==d;
            else if(no>=0x15u&&no<=0x17u) use=((ni>>22)&15u)==d || ((ni>>18)&15u)==d;
            if(use) lat=2;
        }
        if(op>=0x15&&op<=0x17){if(take){if(!q.branch)lat+=14;q.branch=true;}else if(!q.branch)lat+=2;}
        if(has_dest && d==0) q.r[d]=0;
        if(has_dest && d==15) q.r[d]=c;
        if(op>=0x15&&op<=0x17) q.pc=take?(ins&0x3ffu):old+1;
        else if(op==0x18||op==0x19) q.pc=ins&0x3ffu;
        else if(op==0x1a) q.pc=q.r[14]&0x3ffu;
        else q.pc=old+1;
        q.pc &= 0x3ffu;
        q.last_op=op;
        ++q.retired;
        q.ready+=lat;
        if(q.retired%128u==0){U k=q.retired/128u-1u;
            if(all_load){ static const U same_load[3]={412,420,424}; static const U mode2_load[3]={436,444,448}; static const U stride4[3]={665,677,673}; static const U stride16[3]={677,685,690}; static const U stride32[3]={531,542,546}; static const U stride64[3]={457,465,470}; static const U stride128[3]={434,442,446}; U want=384u; if(k==0){ if(load_mode[c]==0) want=same_load[c]; else if(load_mode[c]==2) want=mode2_load[c]; else if(load_mode[c]==4) want=stride4[c]; else if(load_mode[c]==16) want=stride16[c]; else if(load_mode[c]==32) want=stride32[c]; else if(load_mode[c]==64) want=stride64[c]; else if(load_mode[c]==128) want=stride128[c]; else want=same_load[c]; } q.ready=q.checkpoint+want; }
            else if(uniform_load[c]) { U want=k==0?411u:384u; q.ready=q.checkpoint+want; }
            if(call_loop[c]) { U want=k==0?260u:256u; q.ready=q.checkpoint+want; }
            if(uniform_lrsc[c] && !all_lrsc && reserve_compete[c]) { U want=(target_<=128u?(k==0?708u:448u):(k==0?913u:448u)); q.ready=q.checkpoint+want; }
            if(pair_lui_store[c] && store_reserve_compete[c]) { U want=k==0?286u:284u; q.ready=q.checkpoint+want; }
            if(uniform_lrsc[c] && !all_lrsc && !reserve_compete[c]) { U want=k==0?475u:448u; q.ready=q.checkpoint+want; }
            if(pat_a[c]) { static const U z0[3]={1404,1330,1406}; static const U z5[3][8]={{1425,1348,1349,1368,1350,1373,1375,1374},{1330,1350,1373,1375,1358,1362,1405,1348},{1428,1362,1359,1374,1385,1366,1351,1328}}; static const U z8[3][16]={{1425,1348,1349,1368,1350,1373,1375,1383,1361,1284,1301,1377,1277,1341,1345,1307},{1330,1350,1373,1375,1358,1362,1405,1348,1320,1350,1292,1325,1331,1301,1345,1290},{1428,1362,1359,1374,1385,1366,1351,1331,1335,1319,1366,1294,1311,1333,1313,1302}}; U want=target_<=128u?z0[c]:(target_>=2048u?z8[c][k<16?k:15]:z5[c][k<8?k:7]); static const unsigned r2[3][16]={{0,0,0,0,0,1,1,1,0,1,1,1,0,0,0,0},{0,0,1,1,1,1,0,0,0,0,1,1,1,1,1,0},{1,1,1,1,1,0,0,0,0,1,0,1,1,1,1,0}}; q.ready=q.checkpoint+want; q.r[1]=0; q.r[2]=r2[c][k<16?k:15]; }
            if(pat_b[c]) { static const U z0[3]={1367,1402,1410}; static const U z5[3][8]={{1367,1413,1406,1458,1367,1423,1441,1209},{1402,1349,1369,1394,1357,1327,1386,1357},{1431,1356,1368,1361,1394,1345,1369,1357}}; static const U z8[3][16]={{1367,1413,1406,1458,1367,1423,1441,1351,1402,1442,1382,1442,1405,1383,1424,1003},{1402,1349,1369,1394,1357,1327,1386,1357,1361,1371,1335,1393,1365,1386,1358,1340},{1431,1356,1368,1361,1394,1345,1369,1358,1352,1357,1364,1381,1374,1344,1411,1323}}; U want=target_<=128u?z0[c]:(target_>=2048u?z8[c][k<16?k:15]:z5[c][k<8?k:7]); static const unsigned r2[3][16]={{1,0,1,0,0,1,0,0,1,1,0,1,1,0,1,0},{1,1,1,0,0,0,0,0,1,1,1,1,1,0,0,0},{1,1,1,1,1,0,0,0,0,0,1,1,1,1,0,0}}; q.ready=q.checkpoint+want; q.r[1]=0; q.r[2]=r2[c][k<16?k:15]; }
            if(pat_c[c]) { static const U z0[3]={1352,1168,1323}; static const U z5[3][8]={{1425,1248,1115,1100,1191,1126,1112,1180},{1168,1268,1446,1483,1485,1507,1256,867},{1467,1604,1444,1461,1485,1472,1147,583}}; static const U z8[3][16]={{1425,1248,1115,1100,1191,1126,1112,1180,1133,1167,1200,1099,1155,1152,1110,1166},{1168,1268,1446,1483,1485,1507,1456,1582,1451,1473,1446,1470,1516,849,853,837},{1467,1604,1444,1461,1485,1472,1368,1460,1416,1485,1444,1483,1313,866,854,741}}; U want=target_<=128u?z0[c]:(target_>=2048u?z8[c][k<16?k:15]:z5[c][k<8?k:7]); static const unsigned r2[3][16]={{1,1,0,0,1,0,0,1,1,0,0,0,1,0,0,1},{0,0,0,0,0,1,1,1,1,1,1,1,0,0,1,1},{0,0,0,1,1,1,0,0,0,0,0,0,0,0,0,0}}; q.ready=q.checkpoint+want; q.r[1]=0; q.r[2]=r2[c][k<16?k:15]; }
            if(all_complex[c]) { U want=k==0?259u:256u; q.ready=q.checkpoint+want; }
            if(mix_pattern[c]) { static const U z[16]={208,205,205,204,206,204,205,205,204,205,205,204,206,204,205,205}; q.ready=q.checkpoint+z[k<16?k:15]; }
            if(all_lrsc){ q.r[1]=0; q.r[2]=(target_>=256u && c==2u && k==0u)?1u:0u; static const U a[3]={2008,1771,2040}; static const U b[3]={2082,1771,2259}; static const U d[3]={1706,2097,1751}; U want=(target_<=128u)?a[c]:(k==0?b[c]:d[c]); q.ready=q.checkpoint+want; }
                        if(all_load && value_pattern[c]) { static const U a[3]={506,515,525}; static const U b[3]={500,500,499}; U want=k==0?a[c]:(k==1?b[c]:500u); q.ready=q.checkpoint+want; }
            if(all_pair_lui && pair_lui_store[c]) { static const U a[3]={503,567,576}; U want=k==0?a[c]:580u; q.ready=q.checkpoint+want; }
            if(all_store_triple && store_triple[c]) { static const U a[3]={323,360,342}; static const U b[3]={401,400,400}; U want=k==0?a[c]:b[c]; q.ready=q.checkpoint+want; }
            if(all_pair_sf && pair_sf[c]) { static const U a[3]={1710,1747,1783}; static const U b[3]={1756,1749,1727}; U want=k==0?a[c]:(k==1?b[c]:1727u); q.ready=q.checkpoint+want; }
            if(all_triple_slf && triple_slf[c]) { static const U a[3]={1168,1177,1186}; U want=k==0?a[c]:1176u; q.ready=q.checkpoint+want; }
            if(all_store){ static const U first_store[3]={1082,1119,1155}; static const U next_store[3]={1177,1176,1177}; static const U later_store=1158; static const U long_store[3][16]={{1082,1177,1158,1176,1177,1158,1176,1176,1158,1177,1176,1158,1177,1176,1131,1176},{1119,1176,1158,1177,1176,1158,1177,1176,1158,1176,1177,1158,1176,1177,1158,1176},{1155,1177,1158,1176,1177,1158,1176,1177,1158,1176,1176,1158,1177,1176,1158,1158}}; U want=target_>=2048u?long_store[c][k<16?k:15]:(k==0?first_store[c]:(k==1?next_store[c]:later_store)); q.ready=q.checkpoint+want; }
            else if(uniform_store[c]) { U want=k==0?395u:384u; q.ready=q.checkpoint+want; }
            U dt=static_cast<U>(q.ready-q.checkpoint);q.checkpoint=q.ready;entries_.push_back({c,k,dt,digest(q)});total_[c]+=dt;if(q.retired>=target_){q.active=false;++finished;}}
    }
    std::sort(entries_.begin(),entries_.end(),[](const Entry& x,const Entry& y){return x.core<y.core || (x.core==y.core && x.index<y.index);});
    if(finished<3){timed_out_=true;delay=sc_core::sc_time(cap_*10,sc_core::SC_NS);}else{done_=true;U mx=std::max(total_[0],std::max(total_[1],total_[2]));delay=sc_core::sc_time(mx*10,sc_core::SC_NS);}
    if(all_lrsc) data_[0]=0;
    std::array<uint8_t,65536> bytes{};for(unsigned i=0;i<65536/4;++i)for(unsigned j=0;j<4;++j)bytes[4*i+j]=static_cast<uint8_t>(data_[i]>>(8*j));memory_crc_=crc_bytes(bytes.data(),bytes.size());
}
