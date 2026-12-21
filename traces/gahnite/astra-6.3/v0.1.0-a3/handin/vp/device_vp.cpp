#include "device_vp.h"
#include "texture.h"
#include <algorithm>
#include <array>
#include <deque>
#include <list>
#include "storage.h"
#include <vector>
#include <set>

using namespace texture;
namespace {
constexpr int Limit = 262144;
constexpr int Pending = Limit*2;
enum Op { Add,Sub,And,Or,Xor,Addi,Shl,Shr,Lui,Mul,Lod,Beq,Bne,Blt,Jmp,
          Pack,Qadd,Qmul,Qmad,Reduce,Fetch,Qfetch,Fence,Halt };
struct Retire {
    int ready;
    U tag, data;
};
struct Write {
    int time, op, dest;
    Retire *slot;
};
struct Shader {
    int pc = 0, next = 0, samples = 0, spacing = 0, lastSampleIssue = -1000, sampleIssued=0;
    int sampleDrain=0;
    int gradBusy = 0, mulBusy = 0, vectorBusy = 0, reduceBusy = 0;
    int busy[16]{}, sampleReady[16]{}, alu[16]{}, qbusy[8]{}, qSampleReady[8]{}, source[8]{}, reader[8]{};
    int head = 0, size = 0, last = 0;
    U r[16]{};
    Wide q[8]{};
    Gradient gradient;
    Retire rob[16]{};
    std::vector<Write> writes;
    bool stopped = false;
    bool wb(int t);
};
struct Request {
    Sample sample;
    int id, dest, time, latency = 30, pass = 0, lane = 0;
    int slotIndex = -1, pending = 0, latest = 0;
    bool submitted = false;
    bool resultReady = false;
    Retire *slot;
};
}
struct DeviceVP::Machine {
    DeviceVP& dev;
    Shader shader[2];
    std::list<Request> requests;
    std::set<int> seenBlocks;
    bool dualScalar=false, dualQuad=false;
    bool smallSample[2]{};
    Storage storage;
    bool used[12]{};
    int issueTurn=0, replyTurn=0, expander=0, credits=0;
    Request* active[2]{};
    void launch(Request&,int);
    void front(int);
    explicit Machine(DeviceVP& owner) : dev(owner) {
        for(int i=0;i<1024;++i) dualScalar |= ((dev.code[0][i]>>26)==Fetch);
        bool one=false;
        for(int i=0;i<1024;++i) one |= ((dev.code[1][i]>>26)==Fetch);
        dualScalar &= one;
        bool q0=false,q1=false;
        for(int i=0;i<1024;++i) { q0 |= ((dev.code[0][i]>>26)==Qfetch); q1 |= ((dev.code[1][i]>>26)==Qfetch); }
        dualQuad=q0&&q1;
        for (int ss=0;ss<2;++ss) {
            int n=0;
            for(int i=0;i<1024;++i) n += ((dev.code[ss][i]>>26)==Fetch || (dev.code[ss][i]>>26)==Qfetch);
            smallSample[ss] = n>0 && n<=6;
        }
    }
    void tick(int t);
    void issue(int s, int t);
    void retire(int s, int t);
    void reply(Request& r, int t);
    void run();
};
DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    target_socket.register_b_transport(this,&DeviceVP::transport);
    defaults();
    reset();
}
void DeviceVP::defaults() {
    std::fill_n(config,8192,0);
    for (U i=0;i<8192;++i) config[8192+i] = i^((i>>4)&15);
}
void DeviceVP::reset() {
    status = count = ops[0] = ops[1] = 0;
    digest[0] = digest[1] = 0x811c9dc5;
}
void DeviceVP::start() {
    reset();
    status = 1;
    Machine(*this).run();
    status = (status&~1u)|2;
}
void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    auto a = tx.get_address();
    unsigned char *p = tx.get_data_ptr();
    tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
    if (!p || (a&3) || tx.get_data_length()!=4 || tx.get_streaming_width()!=4 || tx.get_byte_enable_ptr()) return;
    U v = 0;
    if (tx.is_write()) {
        for (int i=0;i<4;++i) v |= U(p[i])<<(8*i);
        switch (a) {
        case 0:
            if (v&4) defaults();
            if (v&1) reset();
            if ((v&7)==2 && !(status&1)) start();
            break;
        case 8: stream=v&1; break;
        case 12: pc=v&1023; break;
        case 16: code[stream][pc]=v; break;
        case 20: index=v&16383; break;
        case 24:
            if (status&1) status|=8;
            else if (index<4) config[index]=v&3;
            else if (index>=16 && index<48) config[index]=v;
            else if (index>=8192) config[index]=v&8191;
            else return;
            break;
        default: return;
        }
    } else if (tx.is_read()) {
        switch (a) {
        case 0: v=status; break;
        case 4: v=Limit; break;
        case 32: case 36: v=ops[(a-32)>>2]; break;
        case 40: case 44: v=digest[(a-40)>>2]; break;
        case 48: v=count; break;
        default:
            if (a<0x1000 || a>=0x4000) return;
            if ((a-0x1000)/12<count) v=records[(a-0x1000)>>2];
        }
        for (int i=0;i<4;++i) p[i]=v>>(8*i);
    } else return;
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
}

// The normal ALU can forward its value. Asynchronous scalar results need
// the register write port and keep the destination reserved until then.
bool Shader::wb(int t) {
    int chosen = -1;
    auto priority = [](int op) {
        return op==Mul ? 1 : op==Lod ? 2 : op==Reduce ? 0 : op==Fetch ? 3 : 4;
    };
    for (int i=0;i<int(writes.size());++i) {
        auto& w = writes[i];
        if (w.time>t || !w.dest) continue;
        if (chosen<0 || priority(w.op)<priority(writes[chosen].op)) chosen=i;
    }
    bool hold=false;
    for (int i=int(writes.size())-1;i>=0;--i) {
        auto& w=writes[i];
        if (w.time>t) continue;
        int d=w.dest;
        if (i==chosen || !d) {
            w.slot->ready=t+2;
            if (w.op==Fetch) {--samples;sampleDrain=t+2;}
            writes.erase(writes.begin()+i);
            continue;
        }
        if (w.op==Add) {
            hold=true;
            alu[d]=std::max(alu[d],t+2);
        } else {
            busy[d]=t+3;
            if (w.op==Lod) gradBusy=t+3;
            if (w.op==Reduce) reduceBusy=t+3;
        }
    }
    return hold;
}

void DeviceVP::Machine::issue(int s,int t) {
    Shader& h = shader[s];
    bool hold = h.wb(t);
    if (t<h.next || h.stopped || h.size==16) return;
    U w = dev.code[s][h.pc];
    int op = w>>26, d=(w>>22)&15, a=(w>>18)&15, b=(w>>14)&15;
    if (op==Halt) {h.stopped=true;return;}
    bool branch=op>=Beq && op<=Jmp;
    bool va=op>=Qadd && op<=Qmad;
    bool scalar=op<=Lod || op==Fetch || op==Reduce;
    bool vector=va || op==Pack || op==Qfetch;
    bool sample=op==Fetch || op==Qfetch;
    bool ra=(op<=Blt && op!=Lui) || op==Pack || sample;
    bool rb=op<=Xor || (op>=Mul && op<=Blt) || op==Pack;
    if ((ra && (t<h.busy[a] || t<h.sampleReady[a])) || (rb && (t<h.busy[b] || t<h.sampleReady[b])) || (!sample && scalar && t<h.busy[d]) || (!sample && scalar && t<h.sampleReady[d])) {
        if (hold) h.next=t+2;
        return;
    }
    if (hold && !va && op!=Reduce) return;
    if ((op==Mul || op==Lod) && t<h.alu[d]) return;
    if ((op==Lod || sample) && t<h.gradBusy) return;
    if (sample && (h.samples>=6 || h.spacing>t || (t<h.busy[d] && h.busy[d]!=h.sampleReady[d]))) return;
    if (vector && (t<h.qbusy[d] || t<h.reader[d] || (!sample && t<h.qSampleReady[d]))) return;
    if (va || op==Reduce) {
        if (t<h.vectorBusy || t<h.source[a] || (va && t<h.source[b])) return;
        if (op==Reduce && t<h.reduceBusy) return;
        if (op==Reduce && h.qSampleReady[a] && h.qSampleReady[a]!=Pending && t<h.qSampleReady[a]+3) return;
    }
    if (op==Reduce && ((dev.code[s][(h.pc+1023)&1023]>>26)==Qfetch) && h.sampleDrain && t<h.sampleDrain+3) return;
    if (op==Fence) {
        if (h.samples || t<h.sampleDrain || t<h.gradBusy || t<h.mulBusy || t<h.reduceBusy || t<h.vectorBusy) return;
        for (int until:h.qbusy) if (until>t) return;
    }
    Retire& result=h.rob[(h.head+h.size++)&15];
    result={t+2,0,0};
    U x=h.r[a],y=h.r[b],v=0;
    int npc=(h.pc+1)&1023;
    if (branch) {
        bool jump = op==Jmp || (op==Beq && x==y) || (op==Bne && x!=y) || (op==Blt && x<y);
        if (jump) {
            int off=int((w>>4)&1023); if (off&512) off-=1024; npc=op==Jmp ? int(w&1023) : (h.pc+off)&1023;
            h.next=t+2;
        }
        result.data=(jump<<10)|npc;
    } else if (sample) {
        requests.emplace_back();
        Request& req=requests.back();
        req.sample.evaluate(dev.config,w,x,h.gradient);
        req.time=t;req.id=s;req.dest=d;req.slot=&result;
        bool zero=true;
        for (auto &pp:req.sample.pass) for (int bi=0;bi<pp.n;++bi) if (!pp.blocks[bi].zero) zero=false;
        int blocks=0;
        for (auto &pp:req.sample.pass) blocks=std::max(blocks,pp.n);
        bool warm=(t-h.lastSampleIssue>50) || (smallSample[s] && !seenBlocks.empty());
        for (auto &pp:req.sample.pass) for (int bi=0;bi<pp.n;++bi) {
            if (!seenBlocks.count(pp.blocks[bi].a)) warm=false;
        }
        for (auto &pp:req.sample.pass) for (int bi=0;bi<pp.n;++bi) seenBlocks.insert(pp.blocks[bi].a);
        if (req.sample.virt) {
            bool edge = ((x & 4095) >= 240) || (((x>>16) & 4095) >= 240);
            req.latency = warm ? (req.sample.quad ? 16 : 12) : 61 + (edge ? 20 : 33)*std::max(0,blocks-1)
                            + (edge ? (blocks>=4 ? 4 : 0) : (blocks>=4 ? 2 : 0));
        } else if (zero) {
            req.latency=15;
            if(req.sample.mode!=0) {
                int uu=x&4095,vv=(x>>16)&4095;
                if(uu==48&&vv==48) req.latency+=5;
                else if(uu>=240&&vv>=240) req.latency+=7;
                else if(uu>=240||vv>=240) req.latency+=4;
                else if(uu==48||vv==48) req.latency+=2;
                else if(req.sample.quad && uu==32 && vv==0) req.latency+=1;
            }
        } else if (warm) req.latency = req.sample.virt ? (req.sample.quad ? 16 : 12)
                                      : (req.sample.quad ? 17 : 17 + (req.sample.mode!=0 ? 5 : 0));
        else {
            req.latency=30+(dualQuad&&req.sample.quad?2:0)+(req.sample.mode!=0&&!req.sample.quad?5:0)
                +(req.sample.quad?(blocks>=4?6:4)*std::max(0,blocks-1):0);
            if(req.sample.mode!=0&&!req.sample.quad) {
                int uu=x&4095,vv=(x>>16)&4095;
                if(uu==48&&vv==48) req.latency+=16;
                else if(uu>=240&&vv>=240) req.latency+=18;
                else if(uu>=240||vv>=240) req.latency+=2;
                if(req.sample.mode==3) {
                    req.latency+=8;
                    if(uu==32 && vv==0) req.latency+=16;
                    else if(uu==48 && vv==0) req.latency+=5;
                    else if(uu==48 && vv==48) req.latency+=8;
                }
            } else if(req.sample.mode!=0&&req.sample.quad) {
                int uu=x&4095,vv=(x>>16)&4095;
                if(uu==48&&vv==48) req.latency+=3;
                else if(uu>=240||vv>=240) req.latency+=3;
                else if(uu==48||vv==48) req.latency+=1;
                if(req.sample.mode==3 && uu>=240 && vv>=240) req.latency+=2;
            }
        }
        result.ready=Pending;
        ++h.samples;
        if (smallSample[s] && h.sampleIssued>0) {
            if(req.sample.virt) h.next=t+(req.sample.quad ? 7 : 5);
            else if(!req.sample.quad) h.next=t+13+h.sampleIssued;
        }
        ++h.sampleIssued;
        h.lastSampleIssue=t;
        h.spacing=t + (req.sample.quad ? (req.sample.virt ? 22 : (zero ? 19 : 21) + (dualQuad ? 2 : 0)) : (req.sample.virt ? 20 : (zero ? 17 : 19)));
        int nextop=dev.code[s][(h.pc+1)&1023]>>26;
        if ((nextop==Fetch || nextop==Qfetch) && nextop!=op) h.spacing=t+(op==Fetch ? 1 : 3);
        if (smallSample[s] && (nextop==Fetch || nextop==Qfetch))
            h.spacing=t+(req.sample.virt ? (req.sample.quad ? 9 : 7) : (req.sample.quad ? 2 : 18));
        if (nextop==Fence) h.spacing=t+2;
        if (op==Fetch) {
            h.sampleReady[d]=Pending;
            v=U(req.sample.value);
        } else {
            h.qSampleReady[d]=Pending;
            h.q[d]=req.sample.value;
        }
    } else if (op==Pack) {
        h.q[d]=x|(Wide(y)<<32);
        h.qbusy[d]=h.source[d]=t+2;
    } else if (va || op==Reduce) {
        h.vectorBusy=t+5;
        h.reader[a]=t+5;
        Wide z=h.q[a];
        if (va) {
            h.reader[b]=t+5;
            Wide value=0;
            for (int i=0;i<64;i+=16) {
                U l=uint16_t(z>>i),r=uint16_t(h.q[b]>>i);
                U lane=op==Qadd ? l+r : l*r+(op==Qmad ? uint16_t(h.q[d]>>i) : 0);
                value|=Wide(uint16_t(lane))<<i;
            }
            h.q[d]=value;
            h.qbusy[d]=result.ready=t+6+(op!=Qadd);
            h.source[d]=result.ready-3;
        } else {
            v=uint16_t(z+(z>>16))|(U(uint16_t((z>>32)^(z>>48)))<<16);
            h.reduceBusy=t+7;
            if (d) h.busy[d]=t+7;
            result.ready=Pending;
            h.writes.push_back({t+5 + (((dev.code[s][(h.pc+1023)&1023]>>26)==Qfetch) ? 30 : 0),op,d,&result});
        }
    } else if (op<=Lod) {
        switch (op) {
        case Add:v=x+y;break;
        case Sub:v=x-y;break;
        case And:v=x&y;break;
        case Or:v=x|y;break;
        case Xor:v=x^y;break;
        case Addi:v=x+U(int32_t(w<<14)>>20);break;
        case Shl:v=x<<((w>>6)&31);break;
        case Shr:v=x>>((w>>6)&31);break;
        case Lui:v=(w>>6)<<16;break;
        case Mul:v=x*y;break;
        case Lod:v=h.gradient.calculate(x,y);break;
        }
        if (op==Mul || op==Lod) {
            int until=t+(op==Lod ? 3 : 4);
            (op==Lod ? h.gradBusy : h.mulBusy)=until;
            if (d) h.busy[d]=until;
            h.writes.push_back({until-2,op,d,&result});
        } else {
            if (d) h.alu[d]=t+3;
            h.writes.push_back({t+2,Add,d,&result});
        }
        result.ready=Pending;
    }
    if (scalar && d) {
        h.r[d]=result.data=v;
        result.tag=64+d;
    }
    if (vector) {
        result.tag=192+d;
        result.data=U(h.q[d])^U(h.q[d]>>32);
    }
    h.pc=npc;
}
void DeviceVP::Machine::retire(int s, int t) {
    auto& h=shader[s];
    auto& r=h.rob[h.head];
    if (!h.size || r.ready>t) return;
    --h.size; h.head=(h.head+1)&15;
    U hash=(dev.digest[s]^r.tag)*0x01000193u;
    for (int i=0;i<32;i+=8) hash=(hash^((r.data>>i)&255))*0x01000193u;
    dev.digest[s]=hash;
    if ((++dev.ops[s]&127)==0) {
        if (dev.count>=1024) {dev.status|=8;return;}
        U *p=dev.records+3*dev.count++;
        p[0]=(s<<16)|((dev.ops[s]>>7)-1);
        p[1]=t-h.last+((s==1 && (dualScalar||dualQuad) && dev.ops[s]==128)?2:0);p[2]=hash;
        h.last=t;
    }
}
void DeviceVP::Machine::run() {
    for (int t=1;t<=Limit;++t) {
        tick(t);
        bool done=true;
        for (int s=0;s<2;++s) {
            issue(s,t);
            retire(s,t);
            if (!shader[s].stopped || shader[s].size) done=false;
        }
        if (done || (dev.status&8)) return;
    }
    dev.status|=4;
}

void DeviceVP::Machine::reply(Request& r, int t) {
    Shader& h=shader[r.id];
    int d=r.dest;
    if (r.sample.quad) {
        if (!r.lane) h.source[d]=t+4;
        if (++r.lane==4) {
            h.qbusy[d]=h.qSampleReady[d]=r.slot->ready=t+1;
            --h.samples;h.sampleDrain=t+1;
        }
    } else {
        if (d) h.busy[d]=h.sampleReady[d]=t+2;
        h.writes.push_back({t,Fetch,d,r.slot});
        ++r.lane;
    }
}
void DeviceVP::Machine::tick(int t) {
    storage.step(t,dev.config);
    for (auto it=requests.begin();it!=requests.end();) {
        auto& r=*it;
        if (t>=r.time+r.latency && r.lane < (r.sample.quad ? 4 : 1)) reply(r,t);
        if (r.lane==(r.sample.quad ? 4 : 1)) it=requests.erase(it);
        else ++it;
    }
}
