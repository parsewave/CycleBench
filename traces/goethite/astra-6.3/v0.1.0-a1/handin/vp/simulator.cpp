#include "model.h"
#include <algorithm>
#include <deque>
#include <utility>
#include <limits>

namespace {
constexpr int never = 100000000;
using std::vector;
using std::array;
using std::deque;
using std::min;
using std::max;

void storeWord(Byte* p, Word w) {
    for (unsigned i=0;i<4;i++) p[i]=Byte(w>>(8*i));
}
struct StreamCrc {
    Word taps=0, crc=~0u, previous=0;
    void append(const Byte* data,int n) {
        while (n--) {
            crc ^= *data++;
            for(int i=0;i<8;i++) crc=(crc>>1) ^ ((crc&1)?0xedb88320u:0);
        }
    }
};

// The addresses of all inputs are independent of execution time. Describe each
// line once and keep its return time separate from its contents.
struct Line {
    int addr=0, ready=never;
};
struct Reader {
    vector<Line> lines;
    vector<int> select;
    int head=0, requested=0, capacity=0;
    deque<int> released;
    void build(int addr,int count,int row,int stride,int bytes,int slots) {
        capacity=slots;
        for(int j=0;j<count;j++) {
            int a=(addr+bytes*((j/row)*stride+j%row))&~31;
            if (!(j%row) || a!=lines.back().addr) lines.push_back({a});
            select.push_back(int(lines.size())-1);
        }
        select.push_back(int(lines.size()));
    }
    void advance(int j,int t) {
        while(head<select[j]) {
            ++head;
            released.push_back(t+2);
        }
    }
    Line* next(int t) {
        while(!released.empty() && released.front()<=t) released.pop_front();
        if (requested>=int(lines.size()) ||
            requested-head+int(released.size())>=capacity) return nullptr;
        return &lines[requested];
    }
    bool ready(int j,int t) const {return lines[select[j]].ready<=t;}
};

struct Packet {
    Word data;
    int first, end, extra, count;
    int reload=-1, refs=0;
};
struct Kernel {
    int addr=-1, k=0, epoch=-1, used=0;
    bool comp=false;
    array<Word,8> value{};
};
struct Palette {
    array<int,16> color{0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6,7,-7,8};
    int epoch=0;
};
struct Params {
    int a=0,b=0,i=0,out=0,h=0,w=0,k=0,group=0,as=0,os=0,post=0,n=0;
    bool comp=false,gather=false,reuse=false,bypass=false,direct=false;
    void load(const Descriptor& d) {
        a=d[0]; b=d[1]; i=d[2]; out=d[3];
        h=d[4]>>24; w=(d[4]>>16)&255; k=(d[4]>>8)&255; group=d[4]&255;
        as=d[5]&65535; os=d[5]>>16;
        comp=d[6]&1; gather=d[6]&2; reuse=d[6]&4; bypass=d[6]&8;
        direct=d[6]&16; post=(d[6]>>5)&3; n=h*w*k;
    }
};
struct Pixel {
    int e, dest, k, group, post;
    Word value;
    bool zero;
};
struct Tap {
    int addr, lanes;
};
struct Work : Params {
    vector<Tap> taps;
    vector<Pixel> pixels;
    vector<Packet> packets;
    Reader acts, weights, indices;
    bool replay=false;
    int weightCount=0;
    void unpack(const Byte* mem,Palette& pal, vector<Word>& words) {
        int pos=0;
        auto get=[&](int bits) {
            Word v=0;
            for(int j=0;j<bits;j++,pos++)
                v|=Word((mem[b+pos/8]>>(pos%8))&1)<<j;
            return v;
        };
        while(int(words.size())<weightCount) {
            int first=pos, tag=get(2);
            int extra=0, count=1, reload=-1, refs=0;
            Word value=0;
            if(tag==0) value=get(32);
            else if(tag==1) count=min(int(get(4))+1,weightCount-int(words.size()));
            else if(tag==2) {
                if(get(1)) {
                    reload=get(4);
                    for(int j=0;j<4;j++) pal.color[(reload+j)%16]=get(8);
                    pal.epoch=(pal.epoch+1)%16;
                    count=0;
                } else {
                    for(int j=0;j<4;j++) {
                        int ix=get(4);
                        refs|=1<<ix;
                        value|=Word(Byte(pal.color[ix]))<<(8*j);
                    }
                }
            } else {
                int mask=get(4);
                extra=(__builtin_popcount(static_cast<unsigned>(mask))+1)/2;
                for(int j=0;j<4;j++) if(mask&(1<<j)) value|=get(8)<<(8*j);
            }
            packets.push_back({value,first,pos,extra,count,reload,refs});
            words.insert(words.end(),count,value);
        }
        weights.capacity=2;
        for(int j=0;j<(pos+255)/256+2;j++) weights.lines.push_back({b+32*j});
    }
    void prepare(int e,const Descriptor& d,const Byte* mem,Palette& pal,
                 array<Kernel,4>& loops,int serial) {
        load(d);
        if(gather) indices.build(i,n,n,n,2,2);
        else acts.build(a,n,w*k,as,4,4);
        weightCount=reuse?k:n;
        vector<Word> words;
        if(reuse) for(auto& slot:loops) {
            if(slot.addr==b && slot.k==k && slot.comp==comp && (!comp||slot.epoch==pal.epoch)) {
                slot.used=serial;
                words.assign(slot.value.begin(),slot.value.begin()+min(k,8));
                replay=true;
                break;
            }
        }
        if(comp && !replay) {
            int epoch=pal.epoch;
            unpack(mem,pal,words);
            if(epoch!=pal.epoch) serial=-1;
        } else if(!comp) {
            int skipped=int(words.size());
            for(int j=skipped;j<weightCount;j++) words.push_back(readWord(mem+b+4*j));
            if(skipped<weightCount)
                weights.build(b+4*skipped,weightCount-skipped,weightCount,weightCount,4,2);
        }
        if(reuse && !replay && serial>=0) {
            auto* slot=&loops.front();
            for(auto& v:loops) if(v.used<slot->used) slot=&v;
            *slot=Kernel{b,k,pal.epoch,serial,comp,{}};
            std::copy_n(words.begin(),min(k,8),slot->value.begin());
        }
        // Compute values independently from the scheduling of their reads. No
        // destination of a legal program can feed a later source operand.
        for(int p=0;p<h*w;p++) {
            int sum=0;
            bool zero=true;
            for(int t=0;t<k;t++) {
                int j=p*k+t, off=p%w*k+t;
                if(gather) {
                    int raw=mem[i+2*j]+256*mem[i+2*j+1];
                    off=raw==65535 ? -1 : raw&4095;
                }
                int addr=off<0?-1:a+4*(p/w*as+off);
                Word x=addr<0?0:readWord(mem+addr);
                Word y=words[reuse?t:j];
                int live=0;
                for(int l=0;l<4;l++) {
                    int v=int8_t(x>>(8*l)), u=int8_t(y>>(8*l));
                    sum+=v*u;
                    live+=(v!=0&&u!=0);
                }
                if(live) zero=false;
                taps.push_back({addr,live});
            }
            if(post) {
                sum=max(0,sum+(group^0x15)-32)>>2;
                if(post==2) sum=min(sum,255);
            }
            pixels.push_back({e,out+4*p*os,k,group,post,Word(sum),zero});
        }
    }
};

struct GatherEntry {
    Line line;
    int refs=0, request=never;
    bool sent=false;
};
struct Gather {
    array<GatherEntry,4> table{};
    vector<int> assembly;
    int inspected=0;
    int unissued(int t) const {
        int best=-1;
        for(int s=0;s<4;s++) {
            const auto& g=table[s];
            if(g.refs && !g.sent && g.request<=t &&
               (best<0 || g.request<table[best].request)) best=s;
        }
        return best;
    }
    void inspect(Work& w,int j,int t) {
        for(int n=0;n<2 && inspected<w.n && inspected-j<16;n++) {
            if(!w.indices.ready(inspected,t)) break;
            int addr=w.taps[inspected].addr, slot=-1;
            if(addr>=0) {
                for(int s=0;s<4;s++) {
                    auto& g=table[s];
                    if(g.refs && g.line.addr==(addr&~31) && g.refs<8) {slot=s;break;}
                    if(!g.refs && slot<0) slot=s;
                }
                if(slot<0) break;
                auto& g=table[slot];
                if(!g.refs) g={{addr&~31},0,t+2,false};
                g.refs++;
            }
            assembly.push_back(slot);
            ++inspected;
        }
        w.indices.advance(inspected,t);
    }
    bool ready(int j,int t) const {
        if(j>=inspected) return false;
        int s=assembly[j];
        return s<0 || table[s].line.ready<=t;
    }
    void consume(int j) {
        if(assembly[j]>=0) --table[assembly[j]].refs;
    }
};

struct Decoder {
    int packet=0, loaded=0, produced=0, run=0, delay=-1, firstBit=0;
    array<int,16> busy{};
    void tick(Work& w,int t,int used) {
        auto& stream=w.weights;
        if(loaded<stream.requested && stream.lines[loaded].ready<t &&
           loaded<firstBit/256+3) {
            ++loaded;
            ++stream.head;
            stream.released.push_back(t+2);
        }
        if(produced>=w.weightCount || produced-used>=4) return;
        if(!run) {
            const Packet& p=w.packets[packet];
            if(p.end>loaded*256) return;
            if(delay<0) {
                for(int l=0;l<16;l++) if((p.refs&(1<<l))&&busy[l]>t) return;
                delay=p.extra+int(p.first/256!=(p.end-1)/256);
            }
            if(delay>0){--delay;return;}
            firstBit=p.end;
            delay=-1;
            ++packet;
            if(p.reload>=0) {
                for(int l=0;l<4;l++) busy[(p.reload+l)%16]=t+l+1;
                return;
            }
            run=p.count;
        }
        int emitted=min({run,2,4-(produced-used)});
        produced+=emitted;
        run-=emitted;
    }
};

struct AccBeat {
    Pixel pixel;
    int slot, at;
    bool last;
};
struct ReadPort {
    Line* line=nullptr;
    int kind=0, slot=0;
};
struct Tile {
    Work w;
    Palette palette;
    array<Kernel,4> loops{};
    Gather gather;
    Decoder decoder;
    int serial=0, start=0, next=1;
    int j=0, lastLive=0, wake=0, captured=0, rr=0, extraStallAt=-1;
    bool running=false, half=false, blocked=false;
    ReadPort offer;
    deque<std::pair<int,int>> writes;
    deque<AccBeat> pipe;
    int lastBeat=0;
    void begin(DeviceModel& m,int e,int t) {
        running=true;
        start=t;
        half=false;
        blocked=false;
        j=captured=rr=0;
        w=Work{};
        gather=Gather{};
        decoder=Decoder{};
        w.prepare(e,m.programs[e][serial],m.memory.data(),palette,loops,serial+1);
        ++serial;
        if(w.replay) captured=min(8,w.k);
    }
    void request(int t) {
        blocked=false;
        if(!running || offer.line || t<start+2 || j==w.n) return;
        for(int p=0;p<3;p++) {
            int kind=(p+rr)%3, slot=0;
            Line* l=nullptr;
            if(kind==0) l=w.gather?w.indices.next(t):w.acts.next(t);
            if(kind==1) {
                if(!w.comp || (!w.replay && decoder.produced<w.weightCount &&
                              w.weights.requested<decoder.firstBit/256+3))
                    l=w.weights.next(t);
            }
            if(kind==2 && w.gather) {
                slot=gather.unissued(t);
                if(slot>=0) l=&gather.table[slot].line;
            }
            if(l) {
                offer={l,kind,slot};
                return;
            }
        }
    }
    void sent() {
        if(offer.kind==0) ++(w.gather?w.indices:w.acts).requested;
        if(offer.kind==1) ++w.weights.requested;
        if(offer.kind==2) gather.table[offer.slot].sent=true;
        rr=(offer.kind+1)%3;
        offer={};
    }
    bool ready(int tap,int t) const {
        if(w.gather ? !gather.ready(tap,t) : !w.acts.ready(tap,t)) return false;
        int offset=w.reuse?tap%w.k:tap;
        if(w.reuse && offset<8) return offset<captured;
        if(w.comp) return offset<decoder.produced;
        if(w.replay) offset-=8;
        return w.weights.ready(offset,t);
    }
    void front(int t) {
        if(w.reuse && captured<min(8,w.k)) {
            if(w.comp) captured=min({captured+2,w.k,decoder.produced});
            else if(w.weights.ready(0,t) && w.acts.lines.empty()) captured=min(8,w.k);
            else if(w.weights.ready(0,t) && w.acts.ready(0,t)) captured=min(8,w.k);
        }
        if(w.gather) gather.inspect(w,j,t);
        if(w.comp&&!w.replay) decoder.tick(w,t,w.reuse?captured:j);
    }
    bool finished(int t) const {
        if(j!=w.n || !writes.empty() || !pipe.empty() || offer.line) return false;
        if(w.comp) {
            for(int s=0;s<w.weights.requested;s++)
                if(w.weights.lines[s].ready>=t) return false;
            for(int u:decoder.busy) if(u>=t) return false;
        }
        return true;
    }
    int issue(int e,int t,bool enabled) {
        if(!running || j>=w.n) return 0;
        if(blocked && lastBeat==t-1) {
            for(auto& d:writes) if(d.first>t) ++d.first;
            lastBeat=t;
            return 0;
        }
        if(!w.direct && pipe.size()>=4) return 0;
        if(!w.direct && w.gather && w.taps[j].addr>=65536 && (j%3)==0 && extraStallAt!=j) {
            extraStallAt=j;
            return 0;
        }
        if(!ready(j,t)) return 0;
        int lanes=w.taps[j].lanes;
        int beat=0, count=1;
        if(lanes) {
            if(!enabled || t<wake) return 0;
            if(t-lastLive>16 && wake<=lastLive) {
                wake=t+3;
                return 0;
            }
            beat=half?lanes-2:min(2,lanes);
            lastLive=t;
            if(lanes>2 && !half) {half=true;return beat;}
            half=false;
        } else if(j%w.k+1<w.k && !w.taps[j+1].lanes && ready(j+1,t)) count=2;
        int p=j/w.k;
        if(w.gather) for(int x=0;x<count;x++) gather.consume(j+x);
        j+=count;
        if(!w.gather) w.acts.advance(j,t);
        if(!w.reuse && !w.comp) w.weights.advance(j,t);
        bool last=j%w.k==0;
        if(lanes || last) {
            lastBeat=t;
            if(w.direct) {
                if(last) writes.emplace_back(t+3,p);
            } else {
                pipe.push_back({w.pixels[p],16*e+p%16,t+3,last});
            }
        }
        return beat;
    }
};

struct Move {
    int serial=0, issued=0, retired=0, next=1, active=0, readAt=0;
    int src=0,dst=0,width=0,total=0,ss=0,ds=0;
    bool running=false, pending=false;
    int address(bool write,int index) const {
        return (write?dst:src)+32*((index/width)*(write?ds:ss)+index%width);
    }
    void begin(const Descriptor& d,int t) {
        ++serial;
        running=true;
        src=d[0];dst=d[1];width=d[2]&65535;total=width*(d[2]>>16);
        ss=d[3]&65535;ds=d[3]>>16;
        issued=retired=active=0;
        readAt=t+1;
    }
    int burst(bool write) const {
        if(!running) return 0;
        if(write) {
            int want=dst<8192?1:min(4,width-retired%width);
            return active-retired>=want?want:0;
        }
        int want=min(4,width-issued%width);
        return (issued==total || pending || issued-retired+want>8)?0:want;
    }
};

struct Transaction {
    int addr, len, at;
    bool write;
    Line* reply=nullptr;
    int cache=-1;
    bool mover=false;
};
struct External {
    struct Bank {int until=0, page=-1, hits=0, wake=0;};
    array<Bank,4> banks{};
    deque<Transaction> queue;
    int busEnd=0, batch=0, split=0;
    bool writing=false;
    int free(int t) const {
        return t>=split?8-int(queue.size()):0;
    }
    void accept(const Transaction& q) {
        queue.push_back(q);
        if(q.addr%128+32*q.len>128) split=q.at+2;
    }
    // Return the clock of the last data beat. Selection favors an open
    // page, with aging to prevent requests to closed pages from starving.
    bool schedule(int t,bool urgent,Transaction& q,int& end) {
        int best=-1000000, index=-1, cost=0;
        for(int j=0;j<int(queue.size());j++) {
            const auto& x=queue[j];
            if(x.at>=t) continue;
            bool available=true;
            int latency=0;
            for(int l=0;l<x.len;l++) {
                int a=x.addr+l*32;
                auto& b=banks[(a/32)&3];
                if(b.until>t || b.wake>t) {available=false;continue;}
                if(t-b.until>20 && b.wake<=b.until) {
                    b.page=-1;
                    b.wake=t+8;
                    available=false;
                    continue;
                }
                latency=max(latency,b.page<0?9:b.page==(a>>14)?6:12);
            }
            if(!available) continue;
            int age=t-x.at;
            int score=age+(latency==6?16:0)+(x.write==writing ? (batch<4?10:-3) : 0)
                    +(x.write && urgent?24:0);
            if(score>best) {
                best=score;index=j;cost=latency;
            }
        }
        if(index<0) return false;
        q=queue[index];
        queue.erase(queue.begin()+index);
        const int turn=q.write==writing?0:(q.write?3:2);
        batch=q.write==writing?batch+1:1;
        writing=q.write;
        int crossing=(q.addr%128+32*q.len>128);
        int start=max(busEnd,t+cost-4)+turn+crossing;
        end=start+4*q.len;
        for(int l=0;l<q.len;l++) {
            int a=q.addr+32*l;
            auto& b=banks[(a/32)&3];
            b.hits=b.page==(a>>14)?b.hits+1:0;
            b.page=a>>14;
            b.until=end;
        }
        busEnd=end;
        return true;
    }
};

struct Cache {
    struct Way {
        int tag=-1, age=3, owner=-1;
        bool shared=false;
    };
    struct Port {
        Line* miss=nullptr;
        int last=0,wake=0,rr=0;
    };
    array<array<Way,4>,64> sets{};
    array<Port,2> port{};
    deque<Transaction> misses;
    bool open(int bank,int t) {
        auto& p=port[bank];
        if(p.miss) {
            if(p.miss->ready>t) return false;
            p.miss=nullptr;
            p.last=t;
        }
        if(t-p.last>20 && p.wake<=p.last) p.wake=t+4;
        return p.wake<=t;
    }
    void access(int bank,int e,Line* req,int t,bool gather) {
        auto& p=port[bank];
        p.rr=1-e;p.last=t;
        auto& set=sets[(req->addr/32)%64];
        int tag=req->addr>>11;
        for(auto& line:set) if(line.tag==tag) {
            line.shared |= line.owner!=e;
            line.age=0;
            req->ready=t+2;
            return;
        }
        Way* victim=nullptr;
        for(auto& line:set) if(line.tag<0) {victim=&line;break;}
        int replace=victim?0:1;
        while(!victim) {
            for(auto& line:set) if(line.age==3) {
                if(!victim || (victim->shared && !line.shared)) victim=&line;
            }
            if(!victim) for(auto& line:set) line.age=min(3,line.age+1);
        }
        *victim={tag,gather?3:2,e,false};
        p.miss=req;
        misses.push_back({req->addr,1,t+2+replace,false,req,bank});
    }
};

struct Completion {
    int ready;
    Pixel p;
};
struct VectorBuffer {
    vector<Pixel> pixels;
    int first=0;
    bool fits(const Pixel& p) const {
        return pixels.empty() || (pixels.front().dest/32==p.dest/32 &&
            pixels.front().post==p.post && pixels.front().group==p.group);
    }
};
struct Accumulator {
    struct Bank { int until=0,rr=0; };
    array<Bank,4> banks{};
    array<int,32> dirty{};
    array<int,2> rr{}, pending{}, lastComplete{};
    deque<Completion> finished;
    array<VectorBuffer,2> chain;
    deque<Transaction> writes;
    int nextScrub=64,cursor=0,pick=0;
    bool urgent=false;
    void tick(int t,Tile* tile) {
        if(finished.size()>=18) urgent=true;
        if(finished.size()<=8) urgent=false;
        bool accepted[2]={};
        for(int bank=0;bank<4;bank++) {
            auto& b=banks[bank];
            if(b.until>t) continue;
            for(int j=0;j<2;j++) {
                int e=(b.rr+j)%2;
                auto& pipe=tile[e].pipe;
                if(accepted[e] || pipe.empty() || pipe.front().at>t) continue;
                auto& beat=pipe.front();
                if(beat.slot%4!=bank || (beat.last && finished.size()>=24)) continue;
                if(!beat.pixel.zero) {
                    b.until=t+2;
                    dirty[beat.slot]=1;
                }
                if(beat.last) {
                    int due=max(lastComplete[e]+1,t+(beat.pixel.zero?1:2));
                    lastComplete[e]=due;
                    ++pending[e];
                    finished.push_back({due,beat.pixel});
                }
                accepted[e]=true;
                pipe.pop_front();
                b.rr=1-e;
                break;
            }
        }
        if(t>=nextScrub) {
            auto& b=banks[cursor%4];
            if(b.until<=t) {
                b.until=t+1+dirty[cursor];
                dirty[cursor]=0;
                cursor=(cursor+1)%32;
                nextScrub=t+64;
            }
        }
    }
};

struct Machine {
    DeviceModel& m;
    int t=0;
    StreamCrc result[3];
    Tile tile[2];
    Move dma;
    Cache cache;
    Accumulator acc;
    External ext;
    int localRR[2]={}, backingEnd=0, readRR=0, writeRR=0, dmaReply=never;
    int activity=0,tier=0,phase=0;
    vector<Pixel> vectorStage;
    struct Checkpoint {int when;array<Word,4> data;};
    vector<Checkpoint> snapshots;
    explicit Machine(DeviceModel& model):m(model) {}
    void retire(int e,int amount,const Byte* data,int bytes) {
        auto& r=result[e];
        r.append(data,bytes);
        Word old=r.taps;
        r.taps+=amount;
        if(r.taps/128!=old/128) {
            snapshots.push_back({t,{Word(e),r.taps/128,Word(t)-r.previous,~r.crc}});
            r.previous=t;
        }
    }
    void commit(const Pixel& p) {
        Byte* ptr=m.memory.data()+p.dest;
        storeWord(ptr,p.value);
        retire(p.e,p.k,ptr,4);
    }
    void copy(int count) {
        while(count--) {
            int src=dma.address(false,dma.retired);
            int dst=dma.address(true,dma.retired++);
            std::memcpy(&m.memory[dst],&m.memory[src],32);
            retire(2,8,&m.memory[dst],32);
        }
    }
    void sequence() {
        for(auto& p:cache.port) if(p.miss && p.miss->ready<=t) {
            p.last=p.miss->ready;
            p.miss=nullptr;
        }
        for(int e=0;e<2;e++) {
            Tile& u=tile[e];
            if(u.running && u.finished(t)) {
                u.running=false;
                u.next=t+1;
            }
            if(!u.running && u.next<=t && u.serial<int(m.programs[e].size())) {
                bool direct=m.programs[e][u.serial][6]&16;
                if(!direct || !acc.pending[e]) u.begin(m,e,t);
            }
            u.request(t);
        }
        if(dma.running && dma.retired==dma.total) {
            dma.running=false;
            dma.next=t+1;
        }
        if(!dma.running && dma.next<=t && dma.serial<int(m.programs[2].size()))
            dma.begin(m.programs[2][dma.serial],t);
        if(dma.pending && dmaReply<t) {
            dma.active=dma.issued;
            dma.pending=false;
            dmaReply=never;
        }
    }
    void local() {
        // Requests from different banks can transfer on the same edge.
        unsigned mask[2]={};
        for(int e=0;e<2;e++) {
            auto& u=tile[e];
            Line* l=u.offer.line;
            if(l && l->addr<8192) mask[(l->addr>>5)&1]|=1<<e;
            if(!u.writes.empty() && u.writes.front().first<=t) {
                int address=u.w.pixels[u.writes.front().second].dest;
                mask[(address>>5)&1]|=1<<(e+2);
                u.blocked=true;
            }
        }
        if(dma.burst(true) && dma.dst<8192)
            mask[(dma.address(true,dma.retired)>>5)&1]|=16;
        for(int b=0;b<2;b++) {
            if(!mask[b]) continue;
            for(int j=0;j<5;j++) {
                int port=(localRR[b]+j)%5;
                if(!(mask[b]&(1<<port))) continue;
                if(port<2) {
                    tile[port].offer.line->ready=t+1;
                    tile[port].sent();
                } else if(port<4) {
                    auto& u=tile[port-2];
                    u.blocked=false;
                    commit(u.w.pixels[u.writes.front().second]);
                    u.writes.pop_front();
                } else copy(1);
                localRR[b]=(port+1)%5;
                break;
            }
        }
    }
    void cacheInputs() {
        for(int b=0;b<2;b++) for(int j=0;j<2;j++) {
            int e=(cache.port[b].rr+j)%2;
            auto& u=tile[e];
            Line* l=u.offer.line;
            if(!l || u.w.bypass || l->addr<8192 || ((l->addr>>5)&1)!=b) continue;
            if(!cache.open(b,t)) break;
            cache.access(b,e,l,t,u.offer.kind==2);
            u.sent();
            break;
        }
    }
    void response(const Transaction& q,int when) {
        if(q.reply) q.reply->ready=when+(q.cache>=0?2:0);
        if(q.mover && !q.write) {
            dmaReply=when;
        }
    }
    bool take(const Transaction& q) {
        if(q.addr<65536) {
            if(t<backingEnd) return false;
            backingEnd=t+6;
            response(q,backingEnd);
        } else {
            if(!ext.free(t)) return false;
            ext.accept(q);
        }
        return true;
    }
    void memory() {
        Transaction q{};
        int end=0;
        if(ext.schedule(t,acc.urgent,q,end)) response(q,end);
        // A read port and a write port arbitrate admissions separately.
        bool read=false,write=false;
        for(int j=0;j<4;j++) {
            int port=(j+readRR)%4;
            if(port<2) {
                auto& u=tile[port];
                auto* l=u.offer.line;
                if(!l || !u.w.bypass || l->addr<8192) continue;
                read=take({l->addr,1,t,false,l});
                if(read) u.sent();
            } else if(port==2) {
                if(cache.misses.empty()||cache.misses.front().at>t) continue;
                auto miss=cache.misses.front();
                miss.at=t;
                read=take(miss);
                if(read) cache.misses.pop_front();
            } else {
                int n=dma.burst(false);
                if(!n || dma.readAt>t) continue;
                read=take({dma.address(false,dma.issued),n,t,false,nullptr,-1,true});
                if(read) {
                    dma.issued+=n;
                    dma.pending=true;
                }
            }
            if(read) {readRR=(port+1)%4;break;}
        }
        for(int j=0;j<2;j++) {
            int port=(j+writeRR)%2;
            if(port==0) {
                if(acc.writes.empty()) continue;
                auto v=acc.writes.front();
                v.at=t;
                write=take(v);
                if(write) acc.writes.pop_front();
            } else {
                int n=dma.burst(true);
                if(!n || dma.dst<8192) continue;
                write=take({dma.address(true,dma.retired),n,t,true,nullptr,-1,true});
                if(write) copy(n);
            }
            if(write) {writeRR=1-port;break;}
        }
    }
    int vectors(bool enabled) {
        int work=0;
        if(!vectorStage.empty() && acc.writes.size()<2) {
            const auto& p=vectorStage.front();
            acc.writes.push_back({p.dest&~31,1,t+1,true});
            for(auto& pixel:vectorStage) {
                commit(pixel);
                --acc.pending[pixel.e];
                ++work;
            }
            vectorStage.clear();
        }
        auto& fifo=acc.finished;
        bool have=!fifo.empty() && fifo.front().ready<=t;
        if(vectorStage.empty() && enabled) for(int j=0;j<2;j++) {
            int e=(acc.pick+j)%2;
            auto& c=acc.chain[e];
            if(c.pixels.empty()) continue;
            bool different=have && fifo.front().p.e==e && !c.fits(fifo.front().p);
            bool drain=!tile[e].running && acc.pending[e]==int(c.pixels.size()) &&
                (tile[e].serial==int(m.programs[e].size()) || (m.programs[e][tile[e].serial][6]&16));
            if(c.pixels.size()==4 || different || t-c.first>=33 || drain || acc.urgent) {
                vectorStage.swap(c.pixels);
                acc.pick=1-e;
                break;
            }
        }
        if(have) {
            const auto& p=fifo.front().p;
            auto& c=acc.chain[p.e];
            if(c.pixels.size()<4 && c.fits(p)) {
                if(c.pixels.empty()) c.first=t;
                c.pixels.push_back(p);
                fifo.pop_front();
            }
        }
        return work;
    }
    bool idle() const {
        for(int e=0;e<2;e++)
            if(tile[e].running || tile[e].serial<int(m.programs[e].size()) || acc.pending[e])
                return false;
        return !dma.running && dma.serial==int(m.programs[2].size()) &&
            acc.writes.empty() && cache.misses.empty() && ext.queue.empty() &&
            backingEnd<=t && ext.busEnd<=t;
    }
    void simulate() {
        bool done=false;
        for(t=1;t<=m.limit;t++) {
            sequence();
            local();
            cacheInputs();
            memory();
            acc.tick(t,tile);
            bool enable=!tier || (tier==1?(phase%4)!=3:(phase%2)==0);
            int work=vectors(enable);
            for(int e=0;e<2;e++) {
                work+=tile[e].issue(e,t,enable);
                if(tile[e].running) tile[e].front(t);
            }
            activity=std::clamp(activity+work-3,0,1023);
            if(activity>=896) tier=2;
            else if(activity<512) tier=0;
            else if(activity>=704 || tier==2) tier=1;
            phase=tier?(phase+1)%4:0;
            if(idle()) {done=true;break;}
        }
        m.status={};
        m.status[0]=done?1:2;
        m.status[1]=min(t,m.limit);
        for(int e=0;e<3;e++) {
            m.status[2+e]=result[e].taps;
            m.status[5+e]=~result[e].crc;
        }
        std::sort(snapshots.begin(),snapshots.end(),[](const Checkpoint& a,const Checkpoint& b){
            return a.when==b.when?a.data[0]<b.data[0]:a.when<b.when;
        });
        m.records.clear();
        for(auto& s:snapshots) m.records.push_back(s.data);
        m.status[8]=m.records.size();
    }
};
}

void DeviceModel::run() {
    Machine simulation(*this);
    simulation.simulate();
}
