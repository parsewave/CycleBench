// Public program loader shared by the test bench and probe validation tool.
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace program {
using U = uint32_t;
using Bytes = std::vector<unsigned char>;
constexpr U memory_size = 1u << 24, cycle_limit = 2000000;
constexpr U control = 0x10000000;
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
U number(const std::string& s, U lo = 0, U hi = UINT32_MAX, bool hex = false) {
    bool prefix = s.size() >= 2 && s[0]=='0' && (s[1]=='x' || s[1]=='X');
    U value = 0;
    auto end = s.data()+s.size();
    auto r = std::from_chars(s.data()+(prefix?2:0),end,value,(prefix||hex)?16:10);
    check(r.ec==std::errc{} && r.ptr==end && value>=lo && value<=hi,"invalid number or range");
    return value;
}
U choice(const std::string& s, std::initializer_list<std::string> values) {
    auto p = std::find(values.begin(),values.end(),s);
    check(p!=values.end(),"unknown option");
    return p-values.begin();
}
void append(Bytes& data, U v, U bytes=4) {
    for (U j=0;j<bytes;++j) data.push_back(v>>(8*j));
}
struct Draw {
    U x;
    explicit Draw(U seed): x(seed?seed:0x9e3779b9u) {}
    U next() {
        x ^= x<<13;
        x ^= x>>17;
        x ^= x<<5;
        return x;
    }
    static int lane(U r, U pct) {
        if (r%100<pct) return 0;
        int v = int((r>>8)%31)-15;
        return v?v:1;
    }
};
Bytes pattern(U count, const std::string& fmt, Draw rnd, U pct) {
    choice(fmt,{"DENSE4","ZRUN","PAL4","SBM4","MIXED"});
    std::array<int,16> cb{0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6,7,-7,8};
    auto index = [&](int v)->U { return std::find(cb.begin(),cb.end(),v)-cb.begin(); };
    Bytes out;
    U pos=0, ptr=0, run=0;
    auto emit = [&](U v,U n) {
        for (U i=0;i<n;++i,++pos) {
            if (!(pos%8)) out.push_back(0);
            out.back() |= ((v>>i)&1)<<(pos%8);
        }
    };
    auto flush = [&] {
        if (run) { emit(1,2); emit(run-1,4); run=0; }
    };
    for (U i=0;i<count;++i) {
        if (i && ((fmt=="PAL4" && i%32==0) || (fmt=="MIXED" && i%64==0))) {
            flush();
            emit(6,3); emit(ptr,4);
            for (U j=0;j<4;++j) {
                int v = int((rnd.next()>>8)%31)-15;
                cb[(ptr+j)%16]=v;
                emit(v,8);
            }
            ptr=(ptr+4)%16;
        }
        std::array<int,4> v{};
        std::array<U,4> idx{};
        U mask=0, pop=0;
        bool palette=true;
        for (U j=0;j<4;++j) {
            U r=rnd.next();
            if (fmt=="PAL4") idx[j]=(r%100<pct)?index(0)%16:((r>>8)&15);
            else {
                v[j]=Draw::lane(r,pct);
                idx[j]=index(v[j]);
                palette &= idx[j]<16;
                if (v[j]) { mask|=1u<<j; ++pop; }
            }
        }
        if ((fmt=="ZRUN" || fmt=="MIXED") && !mask) {
            if (++run==16) flush();
            continue;
        }
        flush();
        if (fmt=="PAL4" || (fmt=="MIXED" && palette)) {
            emit(2,3);
            for (auto m:idx) emit(m,4);
        } else if (fmt=="SBM4" || (fmt=="MIXED" && pop<=2)) {
            emit(3,2); emit(mask,4);
            for (int b:v) if (b) emit(b,8);
        } else {
            emit(0,2);
            for (int b:v) emit(b,8);
        }
    }
    flush();
    out.resize((out.size()+31)/32*32);
    return out;
}
struct Write { U address; Bytes data; };
struct Program {
    std::vector<Write> writes;
    std::array<U,3> ops{};
    std::array<U,3> entries{};
    Bytes mem = Bytes(memory_size), use = Bytes(memory_size/4);
    U preload_bytes=0, draws=0;
    static U boundary(U a) {
        return a<4096?4096:a<8192?8192:a<65536?65536:memory_size;
    }
    void preload(const std::vector<std::string>& f) {
        check(writes.size()<65536 && !entries[0] && !entries[1] && !entries[2],"preloads must precede descriptors and fit the directive limit");
        check(f.size()>=3,"short preload");
        U a=number(f[1],0,memory_size-1);
        check(a%4==0,"unaligned preload");
        Bytes data;
        if (f[0]=="MEM_WORD") {
            for (size_t j=2;j<f.size();++j) append(data,number(f[j],0,UINT32_MAX,true));
        } else {
            bool fill=f[0]=="MEM_FILL", pat=f[0]=="MEM_PAT";
            check((fill || pat || f[0]=="MEM_IDX") && f.size()==(fill?5u:6u),"invalid preload");
            U n=number(f[2],1,memory_size);
            draws+=n;
            check(draws<=memory_size,"generated item limit");
            Draw rnd(number(f[pat?4:3]));
            U pct=number(f.back(),0,100);
            if (pat) data=pattern(n,f[3],rnd,pct);
            else if (fill) {
                check(n<=(memory_size-a)/4,"fill exceeds memory");
                for (U j=0;j<4*n;++j) data.push_back(Draw::lane(rnd.next(),pct));
            } else {
                U maxoff=number(f[4],1,4095);
                check(n<=(memory_size-a)/2,"index array exceeds memory");
                for (U j=0;j<n;++j) {
                    U r=rnd.next();
                    append(data,r%100<pct?65535:(r>>8)%(maxoff+1),2);
                }
                data.resize((data.size()+31)/32*32);
            }
        }
        check(data.size()<=memory_size-a && data.size()<=memory_size-preload_bytes,"preload byte limit");
        preload_bytes+=data.size();
        std::copy(data.begin(),data.end(),mem.begin()+a);
        writes.push_back({a,std::move(data)});
    }
    void read(U base,U a,U bytes) {
        check(a<boundary(base) && bytes<=boundary(base)-a,"input outside window");
        for (U i=a/4;i<(a+bytes+3)/4;++i) {
            check(use[i]<=1,"input overlaps destination");
            use[i]=1;
        }
    }
    void output(U a,U owner) {
        check(a<memory_size,"output outside memory");
        auto& tag=use[a/4];
        check(!tag || (owner<=3 && tag==owner),"destination conflict");
        tag=owner;
    }
    // Locate the end of the packed input without evaluating any weights.
    void packed(U base,U vectors) {
        U bit=base*8, end=boundary(base)*8;
        auto get = [&](U n) {
            check(bit<=end && n<=end-bit,"truncated compressed weights");
            U v=0;
            for (U j=0;j<n;++j,++bit) v|=((mem[bit/8]>>(bit%8))&1u)<<j;
            return v;
        };
        while (vectors) {
            switch (get(2)) {
            case 0: bit+=32; --vectors; break;
            case 1: vectors-=std::min(vectors,get(4)+1); break;
            case 2:
                if (get(1)) bit+=36;
                else { bit+=16; --vectors; }
                break;
            case 3: bit+=8*__builtin_popcount(get(4)); --vectors; break;
            }
        }
        read(base,base,((bit-8*base+255)/256+2)*32);
    }
    static U base(const std::string& s) {
        U a=number(s,0,memory_size-1);
        check(!(a%32),"descriptor address alignment");
        return a;
    }
    void tile(const std::vector<std::string>& f) {
        check(f.size()==18,"TILE field count");
        U e=number(f[1],0,1), act=base(f[2]), wt=base(f[3]), idx=base(f[4]), out=base(f[5]);
        U h=number(f[6],4,32), w=number(f[7],4,32), k=number(f[8],1,16), group=number(f[9],0,63);
        U as=number(f[10],4,256), os=number(f[11],1,64);
        U comp=choice(f[12],{"DENSE","COMP"}), gather=choice(f[13],{"STRIDED","GATHER"});
        U reuse=number(f[14],0,1), bypass=number(f[15],0,1);
        U direct=choice(f[16],{"ACC","DIRECT"}), post=choice(f[17],{"PASS","RELU","QUANT"});
        U taps=h*w*k;
        ops[e]+=taps;
        check(++entries[e]<=64 && taps>=128 && ops[e]<=8192,"tile work or descriptor limit");
        check(!comp || !reuse || k<=8,"compressed reuse size");
        check(direct?(out<4096 && !post):out>=8192,"output region or post mode");
        U vectors=reuse?k:taps;
        if (comp) packed(wt,vectors);
        else read(wt,wt,4*vectors);
        if (gather) read(idx,idx,2*taps);
        for (U p=0;p<h*w;++p) {
            U dest=out+4*p*os;
            check(dest<boundary(out),"output outside window");
            output(dest,direct?2+e:4);
            for (U t=0;t<k;++t) {
                U off=(p%w)*k+t;
                if (gather) {
                    U a=idx+2*(p*k+t), raw=mem[a]+256u*mem[a+1];
                    if (raw==65535) continue;
                    off=raw&4095;
                }
                read(act,act+4*((p/w)*as+off),4);
            }
        }
        U flags=comp|(gather<<1)|(reuse<<2)|(bypass<<3)|(direct<<4)|(post<<5);
        Bytes data;
        for (U v:{act,wt,idx,out,(h<<24)|(w<<16)|(k<<8)|group,(os<<16)|as,flags,0u}) append(data,v);
        writes.push_back({control+32+32*e,std::move(data)});
    }
    void dma(const std::vector<std::string>& f) {
        check(f.size()==7,"DMA field count");
        U src=base(f[1]), dst=base(f[2]), lines=number(f[3],1,16), rows=number(f[4],1,16);
        U ss=number(f[5],1,64), ds=number(f[6],1,64);
        ops[2]+=8*lines*rows;
        check(++entries[2]<=32 && lines*rows>=16 && ops[2]<=8192,"DMA work or descriptor limit");
        check(src>=65536 && ((dst>=4096 && dst<8192) || dst>=0x800000),"DMA address window");
        for (U r=0;r<rows;++r) {
            read(src,src+32*r*ss,32*lines);
            U a=dst+32*r*ds;
            check(a+32*lines<=boundary(dst),"DMA destination outside window");
            for (U j=0;j<8*lines;++j) output(a+4*j,5);
        }
        Bytes data;
        for (U v:{src,dst,(rows<<16)|lines,(ds<<16)|ss,0u}) append(data,v);
        writes.push_back({control+96,std::move(data)});
    }
    void load(std::istream& in, std::ostream* canonical=nullptr) {
        constexpr U cap=4*1024*1024;
        std::string raw(cap+1,'\0');
        in.read(raw.data(),raw.size());
        check(in.eof() && !in.bad() && in.gcount()<=cap,"unreadable or oversized program");
        raw.resize(in.gcount());
        std::istringstream input(raw);
        U line=0;
        try {
            for (std::string s;std::getline(input,s);) {
                ++line;
                if (!input.eof() && !s.empty() && s.back()=='\r') s.pop_back();
                check(s.size()<=65536,"line too long");
                for (unsigned char c:s) check(c=='\t' || (c>=32 && c<127),"invalid ASCII");
                std::istringstream tokens(s.substr(0,s.find('#')));
                std::vector<std::string> f;
                for (std::string v;tokens>>v;) f.push_back(v);
                if (f.empty()) continue;
                if (f[0]=="TILE") tile(f);
                else if (f[0]=="DMA") dma(f);
                else preload(f);
                if (canonical) {
                    for (size_t j=0;j<f.size();++j) {
                        auto v=f[j];
                        if (j>=2 && f[0]=="MEM_WORD") {
                            if (v.compare(0,2,"0x") && v.compare(0,2,"0X")) v="0x"+v;
                        } else if (v.size()>1 && v[0]=='0' && v[1]!='x' && v[1]!='X') {
                            auto nz=v.find_first_not_of('0');
                            v=nz==std::string::npos?"0":v.substr(nz);
                        }
                        *canonical<<(j?" ":"")<<v;
                    }
                    *canonical<<'\n';
                }
            }
            check(ops[0]+ops[1]+ops[2]>0,"missing descriptor");
        } catch (const std::runtime_error& ex) {
            throw std::runtime_error("line "+std::to_string(line)+": "+ex.what());
        }
    }
};
} // namespace program

#ifndef PROGRAM_READER_ONLY
#include "device_vp.h"
#include <tlm_utils/simple_initiator_socket.h>

namespace {
using namespace program;
using namespace sc_core;
struct Bench : sc_module {
    tlm_utils::simple_initiator_socket<Bench> socket{"socket"};
    Program& program;
    U limit;
    int result=1;
    SC_HAS_PROCESS(Bench);
    Bench(sc_module_name name, Program& p, U n):sc_module(name),program(p),limit(n) {
        SC_THREAD(run);
    }

    void transfer(U address, Bytes& data, tlm::tlm_command cmd) {
        tlm::tlm_generic_payload tx;
        tx.set_command(cmd);
        tx.set_address(address);
        tx.set_data_ptr(data.data());
        tx.set_data_length(data.size());
        tx.set_streaming_width(data.size());
        tx.set_response_status(tlm::TLM_INCOMPLETE_RESPONSE);
        sc_time delay=SC_ZERO_TIME;
        socket->b_transport(tx,delay);
        if (delay!=SC_ZERO_TIME) wait(delay);
        check(tx.is_response_ok(),"transaction failed");
    }
    void write(U a,U v) {
        Bytes d;
        append(d,v);
        transfer(a,d,tlm::TLM_WRITE_COMMAND);
    }
    template<size_t N> std::array<U,N> read(U a) {
        Bytes d(4*N);
        transfer(a,d,tlm::TLM_READ_COMMAND);
        std::array<U,N> words{};
        for (size_t i=0;i<d.size();++i) words[i/4]|=U(d[i])<<(8*(i%4));
        return words;
    }
    static void crc(std::ostream& out,U value) {
        out << ' ' << std::hex << std::setw(8) << std::setfill('0') << value << std::dec;
    }
    void execute() {
        write(control,2);
        write(control+4,limit);
        for (auto& w:program.writes) transfer(w.address,w.data,tlm::TLM_WRITE_COMMAND);
        auto start=sc_time_stamp();
        write(control,1);
        auto elapsed=sc_time_stamp()-start;
        auto s=read<12>(control+0x100);
        check(s[0]==1 || s[0]==2,"missing terminal status");
        bool done=s[0]==1;
        check(s[1]>0 && s[1]<=limit && elapsed==sc_time(s[1],SC_NS),"invalid total or START duration");
        check(done || s[1]==limit,"premature timeout");
        check(s[8]<=192 && !s[9] && !s[10] && !s[11],"invalid result header");
        std::array<U,3> counts{},last{},snap{};
        std::ostringstream out;
        U prev=0,prev_eng=0;
        for (U i=0;i<s[8];++i) {
            auto [e,idx,delta,sum]=read<4>(control+0x1000+i*16);
            check(e<3 && idx==++counts[e] && delta && delta<=s[1]-last[e],"invalid interval");
            last[e]+=delta;
            check(last[e]>prev || (last[e]==prev && e>prev_eng),"unordered checkpoints");
            prev=last[e]; prev_eng=e; snap[e]=sum;
            out<<"CKPT "<<e<<' '<<idx<<' '<<delta;
            crc(out,sum);
            out<<'\n';
        }
        check(sc_time_stamp()==start+elapsed && start==SC_ZERO_TIME,"unexpected MMIO time");
        for (U e=0;e<3;++e) {
            U retired=s[2+e];
            check(retired<=program.ops[e] && (!done || retired==program.ops[e]),"invalid retirement total");
            check(counts[e]==retired/128 && (retired || !s[5+e]),"invalid count or empty CRC");
            if (retired%128==0) check(snap[e]==s[5+e],"final CRC mismatch");
        }
        if (done) {
            out<<"DONE "<<s[1]<<' '<<s[2]<<' '<<s[3]<<' '<<s[4];
            for (U e=0;e<3;++e) crc(out,s[5+e]);
            out<<'\n';
        } else std::cerr<<"timeout\n";
        std::cout<<out.str()<<std::flush;
        result=done?0:2;
    }
    void run() {
        try { execute(); }
        catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; }
        sc_stop();
    }
};
}

int sc_main(int argc,char** argv) {
    sc_core::sc_report_handler::set_actions(sc_core::SC_INFO,sc_core::SC_DO_NOTHING);
    try {
        std::string file="-";
        bool have_file=false, have_limit=false;
        U limit=cycle_limit;
        for (int i=1;i<argc;i+=2) {
            check(i+1<argc,"missing option value");
            std::string key=argv[i];
            if (key=="--prog" && !have_file) { file=argv[i+1]; have_file=true; }
            else if (key=="--max-cycles" && !have_limit) {
                limit=number(argv[i+1],0,cycle_limit);
                if (!limit) limit=cycle_limit;
                have_limit=true;
            } else throw std::runtime_error("expected --prog FILE or --max-cycles N");
        }
        Program p;
        if (file=="-") p.load(std::cin);
        else { std::ifstream in(file,std::ios::binary); p.load(in); }
        Bench bench("bench",p,limit);
        DeviceVp device("device");
        bench.socket.bind(device.target_sock);
        sc_core::sc_start(sc_core::sc_time(limit+1,sc_core::SC_NS));
        return bench.result;
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}

int main(int argc,char** argv) {
    return sc_core::sc_elab_and_sim(argc,argv);
}
#endif
