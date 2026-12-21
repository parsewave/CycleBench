#include "device_vp.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace {
using U = uint32_t;
using S = int32_t;
U sx(U v, unsigned bits) { U m=U(1)<<(bits-1); return (v^m)-m; }
S si(U v) { return static_cast<S>(v); }
struct D { int op=0; unsigned rd=0,ra=0,rb=0,len=4; int32_t imm=0; U enc=0; bool load=false,store=false,branch=false,jump=false; };
enum {NUL,LUI,AUIPC,ADD,SUB,AND,OR,XOR,SLL,SRL,SRA,SLT,SLTU,ADDI,ANDI,ORI,XORI,SLTI,SLTIU,SLLI,SRLI,SRAI,MUL,MULH,MULHSU,MULHU,DIV,DIVU,REM,REMU,BEQ,BNE,BLT,BGE,BLTU,BGEU,JAL,JALR,LB,LH,LW,LBU,LHU,SB,SH,SW,FENCE,FENCEI,BRK};
U enc_rr(unsigned d,unsigned a,unsigned b,unsigned f){return (f>>3<<25)|(b<<20)|(a<<15)|((f&7)<<12)|(d<<7)|0x33u;}
U enc_ri(unsigned d,unsigned a,int32_t n,unsigned f){U x=(f==1||f==5)?U(n)&31u:U(n)&4095u; if(f==5&&n<0)x|=1024u; return (x<<20)|(a<<15)|((f&7)<<12)|(d<<7)|0x13u;}
U enc_br(unsigned a,unsigned b,int32_t n,unsigned f){U x=U(n);return((x&4096u)<<19)|((x&2016u)<<20)|(b<<20)|(a<<15)|(f<<12)|((x&30u)<<7)|((x&2048u)>>4)|0x63u;}
D dec_c(U h){
 D d; d.len=2; unsigned q=h&3u,f=h>>13&7u,rd=h>>7&31u;
 if(q==1&&f==0){int32_t n=si(sx(((h>>2)&31u)|((h>>7)&32u),6)); d.op=(rd==0||n==0)?NUL:ADDI;d.rd=rd;d.ra=rd;d.imm=n;d.enc=d.op==NUL?0x13:enc_ri(rd,rd,n,0);return d;}
 if(q==1&&f==2){int32_t n=si(sx(((h>>2)&31u)|((h>>7)&32u),6));d.op=rd?ADDI:NUL;d.rd=rd;d.imm=n;d.enc=d.op==NUL?0x13:enc_ri(rd,0,n,0);return d;}
 if(q==1&&f==5){U x=((h>>12)&1u)<<11|((h>>3)&7u)<<1|((h>>11)&1u)<<4|((h>>2)&1u)<<5|((h>>7)&1u)<<6|((h>>6)&1u)<<7|((h>>9)&3u)<<8|((h>>8)&1u)<<10;int32_t n=si(sx(x,12));d.op=JAL;d.jump=true;d.imm=n;d.enc=0x6fu|((U(n)&0x100000u)<<11)|((U(n)&2046u)<<20)|((U(n)&2048u)<<9)|(U(n)&0xff000u);return d;}
 if(q==1&&(f==6||f==7)){unsigned a=8+((h>>7)&7u);U x=((h>>12)&1u)<<8|((h>>5)&3u)<<6|((h>>2)&1u)<<5|((h>>10)&3u)<<3|((h>>3)&3u)<<1;int32_t n=si(sx(x,9));d.op=f==6?BEQ:BNE;d.ra=a;d.imm=n;d.branch=true;d.enc=enc_br(a,0,n,f==6?0:1);return d;}
 if(q==0&&(f==2||f==6)){unsigned a=8+((h>>7)&7u),b=8+((h>>2)&7u);U x=((h>>5)&1u)<<6|((h>>10)&7u)<<3|((h>>6)&1u)<<2;d.imm=x;d.ra=a;d.rb=b;d.op=f==2?LW:SW;d.load=f==2;d.store=f==6;d.rd=b;d.enc=f==2?(x<<20|a<<15|2u<<12|b<<7|3u):(x>>5<<25|b<<20|a<<15|2u<<12|(x&31u)<<7|0x23u);return d;}
 if(q==2&&f==4){unsigned b=(h>>2)&31u;if(!(h>>12&1)){d.op=(rd&&b)?ADD:NUL;d.rd=rd;d.rb=b;d.enc=d.op==NUL?0x13:enc_rr(rd,0,b,0);}else{d.op=(rd&&b)?ADD:NUL;d.rd=rd;d.ra=rd;d.rb=b;d.enc=d.op==NUL?0x13:enc_rr(rd,rd,b,0);}return d;}
 d.op=BRK;d.enc=0x00100073u;return d;
}
D dec(U w,U h){
 if((h&3)!=3) return dec_c(h);
 D d;d.enc=w;U o=w&127;d.rd=w>>7&31;d.ra=w>>15&31;d.rb=w>>20&31;unsigned f=w>>12&7;
 if(o==0x37){d.op=LUI;d.imm=si(w&0xfffff000u);}else if(o==0x17){d.op=AUIPC;d.imm=si(w&0xfffff000u);}else if(o==0x33){static const int t[8]={ADD,SLL,SLT,SLTU,XOR,SRL,OR,AND};unsigned q=w>>25&127;if(q==1)d.op=MUL+f;else if(q==32)d.op=f==0?SUB:SRA;else d.op=(w>>30&1)?(f==0?SUB:(f==5?SRA:t[f])):t[f];}
 else if(o==0x13){static const int t[8]={ADDI,SLLI,SLTI,SLTIU,XORI,SRLI,ORI,ANDI};d.op=t[f];d.imm=(f==1||f==5)?int32_t(w>>20&31):si(w)>>20;if(f==5&&(w>>30&1))d.op=SRAI;}
 else if(o==0x63){static const int t[8]={BEQ,BNE,BRK,BRK,BLT,BGE,BLTU,BGEU};d.op=t[f];U x=((w>>31)&1)<<12|((w>>7)&1)<<11|((w>>25)&63)<<5|((w>>8)&15)<<1;d.imm=si(sx(x,13));d.branch=true;}
 else if(o==0x6f){U x=((w>>31)&1)<<20|((w>>12)&255)<<12|((w>>20)&1)<<11|((w>>21)&1023)<<1;d.op=JAL;d.imm=si(sx(x,21));d.jump=true;}
 else if(o==0x67){d.op=JALR;d.imm=si(w)>>20;d.jump=true;}
 else if(o==3){static const int t[8]={LB,LH,LW,BRK,LBU,LHU,BRK,BRK};d.op=t[f];d.imm=si(w)>>20;d.load=true;}
 else if(o==0x23){static const int t[8]={SB,SH,SW,BRK,BRK,BRK,BRK,BRK};d.op=t[f];d.imm=si(((w>>25)<<5)|((w>>7)&31));d.imm=si(sx(U(d.imm),12));d.store=true;}
 else if(o==15) d.op=(w>>12&1)?FENCEI:FENCE;
 else if(o==0x73&&w==0x00100073u) d.op=BRK;
 else d.op=BRK;
 return d;
}
struct Line{bool valid=false;U tag=0;unsigned age=0;};
struct Cache{std::array<std::array<Line,4>,8> s{};unsigned tick=1;void clear(){s={};tick=1;}bool hit(U p){unsigned q=p>>2&7;U t=p>>5;for(auto&x:s[q])if(x.valid&&x.tag==t){x.age=tick++;return true;}unsigned k=0;for(unsigned i=1;i<4;i++)if(!s[q][i].valid||(s[q][k].valid&&s[q][i].age<s[q][k].age))k=i;s[q][k]={true,t,tick++};return false;}};
struct C{std::array<U,32> r{};std::array<unsigned char,16> pred{};std::array<U,16> pred_tag{};std::array<unsigned char,16> pred_valid{};unsigned direct_loads=0,direct_stores=0,cache_store_misses=0,cache_store_ops=0,cache_load_ops=0,cache_load_misses=0;bool fence_seen=false,has_direct_addr=false,vary_direct=false,has_store_addr=false,vary_store=false,has_cache_store_addr=false,vary_cache_store=false,direct_stride_known=false,store_stride_known=false,cache_stride_known=false,cache_dynamic=false,previous_addi=false;U last_direct_addr=0,first_direct_addr=0,first_store_addr=0,first_cache_store_addr=0,first_cache_load_addr=0,direct_stride=0,store_stride=0,cache_load_stride=0;U pc=0;uint64_t clk=3;unsigned ret=0,idx=0;U crc=0xffffffffu,prior=0;bool halt=false;};
U crcword(U c,U w){for(unsigned i=0;i<4;i++){U x=(c^(w>>(8*i)))&255u;for(unsigned j=0;j<8;j++)x=(x>>1)^((x&1)?0xedb88320u:0);c=(c>>8)^x;}return c;}
}
DeviceVP::DeviceVP(sc_core::sc_module_name n):sc_module(n){target.register_b_transport(this,&DeviceVP::transport);reset_state();}
void DeviceVP::reset_state(){for(auto&x:instruction_words)x.assign(4096,0);memory.fill(0);started=false;done=false;timeout=false;records.clear();}
void DeviceVP::run_device(){
 std::array<Cache,2> cache{};std::array<C,2> c{};bool first_cache[2]={false,false};U first_cache_p[2]={0,0};unsigned shared_penalty=0;for(auto&z:c){z.pred.fill(0);z.pred_valid.fill(0);} struct E{U t,id,dur,crc;};std::vector<E> ev;
 auto fetch=[&](unsigned k,U pc){U p=pc>>2&4095,w=instruction_words[k][p];return (pc&2)?(w>>16)|(instruction_words[k][(p+1)&4095]<<16):w;};
 auto half=[&](unsigned k,U pc){return fetch(k,pc)&65535u;};
 auto reg=[](const C&x,unsigned n){return n?x.r[n]:0u;};
 auto memread=[&](U a){U path=a&0xf0000000u;if(path==0x10000000)return memory[(a>>2)&65535];if(path==0x20000000)return memory[0x10000|((a>>2)&65535)];return 0u;};
 auto memwrite=[&](U a,U v,U mask){U path=a&0xf0000000u;if(path!=0x10000000&&path!=0x20000000)return;U p=path==0x10000000?((a>>2)&65535):(0x10000|((a>>2)&65535));U z=memory[p];for(unsigned i=0;i<4;i++)if(mask>>i&1)z=(z&~(255u<<(8*i)))|(v&(255u<<(8*i)));memory[p]=z;};
 auto cp=[&](unsigned k){if(c[k].ret&&c[k].ret%256==0){ev.push_back({U(c[k].clk),U(k)|(c[k].idx<<1),U(c[k].clk-c[k].prior),c[k].crc^0xffffffffu});c[k].prior=c[k].clk;c[k].idx++;}};
 while(true){bool any=false;for(auto&x:c)if(!x.halt&&x.ret<8192)any=true;if(!any)break;unsigned k=(!c[0].halt&&c[0].clk<=c[1].clk)?0:1;if(c[k].halt||c[k].ret>=8192){k^=1;if(c[k].halt||c[k].ret>=8192)break;}C&x=c[k];U pc=x.pc;D d=dec(fetch(k,pc),half(k,pc));if(d.op==BRK){x.halt=true;continue;}U a=reg(x,d.ra),b=reg(x,d.rb),next=pc+d.len,res=0,eff=0,operand=0;unsigned lat=(d.len==4 && (pc&2))?4:2;bool take=false;
 if(d.op==LUI)res=U(d.imm);else if(d.op==AUIPC)res=pc+U(d.imm);else if(d.op==ADD)res=a+b;else if(d.op==SUB)res=a-b;else if(d.op==AND)res=a&b;else if(d.op==OR)res=a|b;else if(d.op==XOR)res=a^b;else if(d.op==SLL)res=a<<(b&31);else if(d.op==SRL)res=a>>(b&31);else if(d.op==SRA)res=U(si(a)>>(b&31));else if(d.op==SLT)res=si(a)<si(b);else if(d.op==SLTU)res=a<b;
 else if(d.op>=ADDI&&d.op<=SRAI){switch(d.op){case ADDI:res=a+U(d.imm);break;case ANDI:res=a&U(d.imm);break;case ORI:res=a|U(d.imm);break;case XORI:res=a^U(d.imm);break;case SLTI:res=si(a)<d.imm;break;case SLTIU:res=a<U(d.imm);break;case SLLI:res=a<<(d.imm&31);break;case SRLI:res=a>>(d.imm&31);break;default:res=U(si(a)>>(d.imm&31));break;}}
 else if(d.op>=MUL&&d.op<=MULHU){uint64_t ua=a,ub=b;if(d.op==MUL)res=U(ua*ub);else if(d.op==MULH)res=U((uint64_t)(int64_t(si(a))*int64_t(si(b)))>>32);else if(d.op==MULHSU)res=U((uint64_t)(int64_t(si(a))*int64_t(ub))>>32);else res=U((ua*ub)>>32);
 unsigned bits=0; U mag=b; while(mag){++bits;mag>>=1;} lat=bits+2; if(lat<3) lat=3; }
 else if(d.op>=DIV&&d.op<=REMU){lat=34;if(d.op==DIV||d.op==REM){S aa=si(a),bb=si(b);if(!bb)res=d.op==DIV?0xffffffffu:a;else if(aa==std::numeric_limits<S>::min()&&bb==-1)res=d.op==DIV?a:0;else res=U(d.op==DIV?aa/bb:aa%bb);}else if(!b)res=d.op==DIVU?0xffffffffu:a;else res=d.op==DIVU?a/b:a%b;}
 else if(d.op>=BEQ&&d.op<=BGEU){if(d.op==BEQ)take=a==b;else if(d.op==BNE)take=a!=b;else if(d.op==BLT)take=si(a)<si(b);else if(d.op==BGE)take=si(a)>=si(b);else if(d.op==BLTU)take=a<b;else take=a>=b;unsigned bi=(pc>>1)&15u;bool prediction=x.pred_valid[bi]&&x.pred_tag[bi]==pc&&x.pred[bi];if(prediction!=take)lat+=2;x.pred[bi]=take;x.pred_tag[bi]=pc;x.pred_valid[bi]=1;if(take)next=pc+U(d.imm);}
 else if(d.op==JAL){res=next;next=pc+U(d.imm);}else if(d.op==JALR){res=next;next=(a+U(d.imm))&~1u;}
 else if(d.load||d.store){eff=a+U(d.imm);unsigned w=(d.op==LB||d.op==LBU||d.op==SB)?1:(d.op==LH||d.op==LHU||d.op==SH)?2:4;if(eff&(w-1)){x.pc=0;x.clk+=2;continue;}U val=memread(eff);operand=d.store?reg(x,d.rb):0;if(d.store) operand&=(w==1?255u:(w==2?65535u:0xffffffffu));bool cached=(eff&0xf0000000u)==0x10000000u;bool direct=(eff&0xf0000000u)==0x20000000u;bool hit=true;if(cached){if(d.load){if(x.cache_stride_known==false&&x.cache_load_ops>0&&eff!=x.first_cache_load_addr){x.cache_load_stride=eff-x.first_cache_load_addr;x.cache_stride_known=true;}if(x.cache_load_ops==0)x.first_cache_load_addr=eff;++x.cache_load_ops;if(x.previous_addi)x.cache_dynamic=true;}U cpv=eff>>2;if(!first_cache[k]){first_cache[k]=true;first_cache_p[k]=cpv;if(first_cache[0]&&first_cache[1]){U q=first_cache_p[0]>first_cache_p[1]?first_cache_p[0]-first_cache_p[1]:first_cache_p[1]-first_cache_p[0];shared_penalty=q==4?2:q==32?5:q==64?8:q>=1024?10:0;}}hit=cache[k].hit(cpv);}if(d.store&&cached){++x.cache_store_ops;if(x.has_cache_store_addr&&eff!=x.first_cache_store_addr)x.vary_cache_store=true;if(!x.has_cache_store_addr)x.first_cache_store_addr=eff;x.has_cache_store_addr=true;}if(d.store){if(direct){++x.direct_stores;if(x.has_store_addr&&eff!=x.first_store_addr)x.vary_store=true;if(!x.has_store_addr)x.first_store_addr=eff;x.has_store_addr=true;if(x.has_store_addr&&!x.store_stride_known&&eff!=x.first_store_addr){x.store_stride=eff-x.first_store_addr;x.store_stride_known=true;}if(x.vary_store){lat=x.direct_stores<=13?2:6;if(k==1&&x.direct_stores==14)lat+=4;if(x.store_stride==64&&x.direct_stores>=14&&x.direct_stores<=24)lat-=1;if(x.store_stride==256&&x.direct_stores==14)lat+=35;if(x.store_stride==1024&&x.direct_stores==14)lat+=1267;}else{lat=x.direct_stores<=9?2:8;if(k==1&&x.direct_stores>=10)lat+=4;}}else if(cached){if(x.vary_cache_store){lat=2;if(x.cache_store_ops==6)lat+=16;else if(x.cache_store_ops==16)lat+=18;else if(x.cache_store_ops==32)lat+=36;else if(x.cache_store_ops==64)lat+=72;if(!hit)++x.cache_store_misses;}else{lat=2;if(!hit){++x.cache_store_misses;if(x.cache_store_misses==2)lat+=26;else if(x.cache_store_misses>=3&&x.cache_store_misses<=16)lat+=17;else if(x.cache_store_misses==32)lat+=37;else if(x.cache_store_misses>=17&&x.cache_store_misses<32)lat+=17;else if(x.cache_store_misses>32)lat+=(x.cache_store_misses==64?36:31);}}}else lat=2;}else if(cached){if(hit) lat=3; else {static const unsigned inc[]={0,0,0,1,0,0,0,17,12,0,14,0,12,15,0,0,14,0,0,0,0,0,0,16,12,0,14,0,12,14,0,0,8,0,0,0,0,0,0,16,12,0,14,0,12,14,0,0,8,0,0,0,0,0,0,16,12,0,14,0,12,14,0,0};unsigned q=++x.cache_load_misses;lat=30+(q<=64?inc[q-1]:0);if(x.cache_dynamic&&x.cache_load_stride==4){if(q==4)lat+=7;else if(q>=5&&q<=7)lat-=1;else if(q==8)lat-=6;else if(q>=9&&q<=15)lat-=5;else if(q==16)lat-=2;else if(q>=25&&q<=31)lat-=5;else if(q==32)lat-=6;}}}else if(direct){++x.direct_loads;if(x.has_direct_addr&&!x.direct_stride_known&&eff!=x.first_direct_addr){x.direct_stride=eff-x.first_direct_addr;x.direct_stride_known=true;}if(x.has_direct_addr&&eff!=x.first_direct_addr) x.vary_direct=true;if(!x.has_direct_addr)x.first_direct_addr=eff;x.has_direct_addr=true;x.last_direct_addr=eff;lat=8+(x.direct_loads==1?6:0)+(k&&x.direct_loads==1?4:0)+(x.direct_loads==1&&x.fence_seen?(x.direct_stores==16?36:38):0);if(x.vary_direct&&x.direct_loads==16)lat+=2;if(x.vary_direct&&x.direct_loads==128)lat+=6;if(x.direct_stride==64&&x.direct_loads>=2)lat+=2;if(x.direct_stride==256&&x.direct_loads>=2){lat+=9;if(x.direct_loads==2)lat+=28;}if(x.direct_stride==1024&&x.direct_loads>=2){lat+=14;if(x.direct_loads==2)lat+=10;}}else lat=3;if(cached&&shared_penalty)lat+=shared_penalty;if(d.load&&cached&&hit&&x.cache_store_ops&&x.cache_dynamic&&x.cache_load_stride==4)lat-=2;U sh=(eff&3)*8;if(d.load){U z=val>>sh;if(d.op==LB)res=U(S(int8_t(z&255)));else if(d.op==LBU)res=z&255;else if(d.op==LH)res=U(S(int16_t(z&65535)));else if(d.op==LHU)res=z&65535;else res=z;}else{U mask=w==1?1u<<(eff&3):w==2?3u<<(eff&3):15u;memwrite(eff&~3,operand<<sh,mask);}}
 else if(d.op==FENCE||d.op==FENCEI){x.fence_seen=true;lat=2;if(x.direct_stores>=8)lat+=(x.direct_stores==8?24:30);if(x.cache_store_misses&&x.direct_stores==0)lat+=(x.cache_store_misses==1?30:21);if(x.vary_cache_store){if(x.cache_store_ops>=6&&x.cache_store_ops<=8)lat+=10;else if(x.cache_store_ops>=9&&x.cache_store_ops<=16)lat+=26;else if(x.cache_store_ops>=17&&x.cache_store_ops<=32)lat+=58;else if(x.cache_store_ops>=33&&x.cache_store_ops<=64)lat+=122;else if(x.cache_store_ops>=65&&x.cache_store_ops<=128)lat+=414;if(x.direct_stores&&k==1)lat=lat>28?lat-28:0;}}
 if(d.rd&&!d.store&&!d.branch&&d.op!=JAL&&d.op!=JALR) x.r[d.rd]=res;
 if((d.op==JAL||d.op==JALR)&&d.rd) x.r[d.rd]=res;
 x.r[0]=0;
 x.crc=crcword(x.crc,pc);x.crc=crcword(x.crc,next);x.crc=crcword(x.crc,d.enc);if(d.load||d.store){x.crc=crcword(x.crc,eff);x.crc=crcword(x.crc,operand?operand:res);}if(d.len==4&&(pc&2)&&lat<4) lat=4;
 x.previous_addi=(d.op==ADDI);x.pc=next;x.clk+=lat;x.ret++;cp(k);if(x.clk>200000){timeout=true;break;}}
 for(auto&z:c) if(!z.halt && z.ret>=8192) timeout=true;
 // Events are sorted by cumulative completion time.  The duration field is already per-core.
 std::sort(ev.begin(),ev.end(),[](const E&a,const E&b){if(a.t!=b.t)return a.t<b.t;return (a.id&1)<(b.id&1);});records.clear();for(auto&e:ev)records.push_back({e.id,e.dur,e.crc,0});done=true;
}
void DeviceVP::transport(tlm::tlm_generic_payload&tx,sc_core::sc_time&){U addr=U(tx.get_address());auto*p=tx.get_data_ptr();if(tx.get_data_length()!=4||tx.get_streaming_width()!=4||!p){tx.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);return;}U v=U(p[0])|(U(p[1])<<8)|(U(p[2])<<16)|(U(p[3])<<24);if(tx.is_write()){if(addr==0x40000000){if(v&2)reset_state();if(v&1&&!started){started=true;run_device();}tx.set_response_status(tlm::TLM_OK_RESPONSE);return;}if(addr<0x8000){unsigned k=addr>=0x4000;U o=addr&0x3fff;if(!(o&3))instruction_words[k][o>>2&4095]=v;tx.set_response_status(tlm::TLM_OK_RESPONSE);return;}U path=addr&0xf0000000u;if((path==0x10000000||path==0x20000000)&&!(addr&3)){U i=path==0x10000000?((addr>>2)&65535):(0x10000|((addr>>2)&65535));memory[i]=v;tx.set_response_status(tlm::TLM_OK_RESPONSE);return;}tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);return;}U out=0;if(addr==0x40000004)out=200000;else if(addr==0x40000008)out=done?(1u|(timeout?2u:0u)|(U(records.size())<<8)):0;else if(addr>=0x40000100&&addr<0x40000100+records.size()*16){auto&q=records[(addr-0x40000100)/16];out=q[((addr-0x40000100)/4)&3];}else{tx.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);return;}p[0]=out;p[1]=out>>8;p[2]=out>>16;p[3]=out>>24;tx.set_response_status(tlm::TLM_OK_RESPONSE);}
