// Source assembly is shared with the probe service.
#include <algorithm>
#include <array>
#include <charconv>
#include <cctype>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace program {
using namespace std;
using Word = uint32_t;
using Args = vector<string>;
constexpr size_t max_bytes = 1048576;
constexpr Word limit = 200000;
void check(bool valid, const char* message) {
    if (!valid) throw runtime_error(message);
}
string trim(const string& s) {
    auto i = s.find_first_not_of(" \t");
    return i == string::npos ? "" : s.substr(i,s.find_last_not_of(" \t")-i+1);
}
bool name_ok(const string& s) {
    return !s.empty() && !isdigit(s[0]) &&
        all_of(s.begin(),s.end(),[](char c){ return isalnum(c) || c=='_'; });
}
int64_t number(string s, int64_t lo, int64_t hi, int base=0) {
    bool neg = s.size() && s[0]=='-';
    if (neg) {
        check(lo<0,"negative field");
        s.erase(0,1);
    }
    if (base!=10 && (s.substr(0,2)=="0x" || s.substr(0,2)=="0X")) {
        base=16;
        s.erase(0,2);
    }
    uint64_t n=0;
    auto r=from_chars(s.data(),s.data()+s.size(),n,base?base:10);
    check(r.ec==errc{} && r.ptr==s.data()+s.size() && n<=UINT32_MAX,"invalid number");
    int64_t v=neg ? -int64_t(n) : int64_t(n);
    check(v>=lo && v<=hi,"field out of range");
    return v;
}
Word reg(const string& s) {
    check(s.size()>=2 && s[0]=='x' && (s[1]!='0'||s.size()==2),"expected x0..x31");
    return number(s.substr(1),0,31,10);
}
struct Source {
    int line;
    string op;
    Args a;
    int width() const { return op.substr(0,2)=="c." ? 2 : 4; }
    void arity(size_t n) const { check(a.size()==n,"wrong operand count"); }
};
using Labels = map<string,int>;
struct Core {
    vector<Source> code;
    Labels labels;
    int bytes=0;
    void append(Source s) {
        bytes+=s.width();
        check(bytes<=16384,"instruction memory overflow");
        code.push_back(move(s));
    }
    void add(Source s) {
        auto& a=s.a;
        if(s.op=="li") {
            s.arity(2);
            Word v=number(a[1],INT32_MIN,UINT32_MAX);
            int low=int((v+2048)&4095)-2048;
            Word high=(v-Word(low))>>12;
            if(high) append({s.line,"lui",{a[0],to_string(high)}});
            if(!high || low) append({s.line,"addi",{a[0],high?a[0]:"x0",to_string(low)}});
        } else if(s.op=="mv") {
            s.arity(2); append({s.line,"addi",{a[0],a[1],"0"}});
        } else if(s.op=="nop") {
            s.arity(0); append({s.line,"addi",{"x0","x0","0"}});
        } else if(s.op=="j") {
            s.arity(1); append({s.line,"jal",{"x0",a[0]}});
        } else if(s.op=="ret") {
            s.arity(0); append({s.line,"jalr",{"x0","0(x1)"}});
        } else append(move(s));
    }
};
struct Image {
    array<Core,2> core;
    map<Word,Word> mem;
    array<vector<Word>,2> words;
};

pair<Word,int> address(const string& s,int lo,int hi) {
    auto p=s.find('(');
    check(p!=string::npos && s.back()==')',"expected offset(base)");
    return {reg(s.substr(p+1,s.size()-p-2)),number(s.substr(0,p),lo,hi)};
}

Word encode(const Source& s, const Labels& labels, int pc) {
    const auto& a=s.a;
    const auto& op=s.op;
    auto dist=[&](size_t k,int span)->Word {
        auto it=labels.find(a[k]);
        int d=it==labels.end() ? int(number(a[k],-span,span-2)) : it->second-pc;
        check(d>=-span && d<span && d%2==0,"branch displacement");
        return d;
    };
    if(op=="ebreak" || op=="fence" || op=="fence.i" || op=="c.nop") {
        s.arity(0);
        if(op=="ebreak") return 0x00100073;
        if(op=="fence") return 0x0ff0000f;
        return op=="fence.i" ? 0x100f : 1;
    }
    if(op=="c.j") {
        s.arity(1); Word d=dist(0,2048);
        return 0xa001 | (d&2048)<<1 | (d&16)<<7 | (d&768)<<1 | (d&1024)>>2 |
            (d&64)<<1 | (d&128)>>1 | (d&14)<<2 | (d&32)>>3;
    }
    check(!a.empty(),"missing operands");
    Word x=reg(a[0]);
    if(op=="c.beqz" || op=="c.bnez") {
        s.arity(2); check(x>=8 && x<=15,"compact register");
        Word d=dist(1,256);
        return (op=="c.beqz"?0xc001:0xe001) | (x-8)<<7 | (d&256)<<4 |
            (d&24)<<7 | (d&192)>>1 | (d&6)<<2 | (d&32)>>3;
    }
    if(op=="c.lw" || op=="c.sw") {
        s.arity(2); auto [b,d]=address(a[1],0,124);
        check(x>=8 && x<=15 && b>=8 && b<=15 && d%4==0,"compact word access");
        return (op=="c.lw"?0x4000:0xc000) | (x-8)<<2 | (b-8)<<7 |
            (d&56)<<7 | (d&4)<<4 | (d&64)>>1;
    }
    if(op=="c.li" || op=="c.addi") {
        s.arity(2); Word d=number(a[1],-32,31);
        return (op=="c.li"?0x4001:1) | x<<7 | (d&31)<<2 | (d&32)<<7;
    }
    if(op=="c.mv" || op=="c.add") {
        s.arity(2); Word y=reg(a[1]); check(y!=0,"reserved compact source");
        return (op=="c.mv"?0x8002:0x9002) | x<<7 | y<<2;
    }
    if(op=="lui" || op=="auipc") {
        s.arity(2); Word d=number(a[1],-524288,1048575);
        return d<<12 | x<<7 | (op=="lui"?0x37:0x17);
    }
    if(op=="jal") {
        s.arity(2); Word d=dist(1,1048576);
        return (d&0x100000)<<11 | (d&2046)<<20 | (d&2048)<<9 | (d&0xff000) | x<<7 | 0x6f;
    }
    static const map<string,Word> mem={{"lb",0},{"lh",1},{"lw",2},{"lbu",4},{"lhu",5},
        {"sb",0},{"sh",1},{"sw",2},{"jalr",0}};
    if(mem.count(op)) {
        s.arity(2); auto [b,i]=address(a[1],-2048,2047);
        Word d=i, f=b<<15 | mem.at(op)<<12;
        if(op[0]=='s') return (d>>5)<<25 | x<<20 | f | (d&31)<<7 | 0x23;
        return d<<20 | f | x<<7 | (op=="jalr"?0x67:3);
    }
    s.arity(3);
    Word y=reg(a[1]);
    static const map<string,Word> br={{"beq",0},{"bne",1},{"blt",4},{"bge",5},{"bltu",6},{"bgeu",7}};
    if(br.count(op)) {
        Word d=dist(2,4096);
        return (d&4096)<<19 | (d&2016)<<20 | y<<20 | x<<15 | br.at(op)<<12 |
            (d&30)<<7 | (d&2048)>>4 | 0x63;
    }
    static const map<string,Word> ri={{"addi",0},{"slli",1},{"slti",2},{"sltiu",3},
        {"xori",4},{"srli",5},{"srai",5},{"ori",6},{"andi",7}};
    Word fields=y<<15 | x<<7;
    if(ri.count(op)) {
        Word f=ri.at(op);
        Word d=(f==1 || f==5) ? number(a[2],0,31) : number(a[2],-2048,2047);
        if(op=="srai") d|=1024;
        return d<<20 | fields | f<<12 | 0x13;
    }
    static const map<string,Word> rr={{"add",0},{"sub",256},{"sll",1},{"slt",2},{"sltu",3},
        {"xor",4},{"srl",5},{"sra",261},{"or",6},{"and",7},{"mul",8},{"mulh",9},
        {"mulhsu",10},{"mulhu",11},{"div",12},{"divu",13},{"rem",14},{"remu",15}};
    check(rr.count(op),"unknown instruction");
    Word f=rr.at(op);
    return (f>>3)<<25 | reg(a[2])<<20 | fields | (f&7)<<12 | 0x33;
}

Image assemble(istream& input) {
    Image im;
    int core=-1, repeat=0, lineno=0;
    size_t count=0, nbytes=0;
    vector<Source> body;
    string line;
    try {
        while(getline(input,line)) {
            ++lineno;
            nbytes+=line.size()+!input.eof();
            check(nbytes<=max_bytes,"program too large");
            if(!input.eof() && !line.empty() && line.back()=='\r') line.pop_back();
            for(unsigned char c:line) check(c=='\t'||(c>=32 && c<=126),"non-ASCII or control byte");
            line=trim(line.substr(0,line.find('#')));
            if(line.empty()) continue;
            if(line=="CORE0:" || line=="CORE1:") {
                check(!repeat && ++core==line[4]-'0',"expected CORE0 then CORE1");
                continue;
            }
            if(core<0) {
                istringstream row(line);
                string op,addr,v;
                check((row>>op>>addr) && op=="MEM","expected MEM or CORE0");
                Word p=number(addr,0,UINT32_MAX,16), base=p&0xfffc0000;
                check((base==0x10000000 || base==0x20000000) && !(p&3),"bad MEM address");
                check(bool(row>>v),"empty MEM");
                do {
                    check(++count<=1024 && p-base<262144,"MEM overflow");
                    im.mem[p]=number(v,0,UINT32_MAX,16);
                    p+=4;
                } while(row>>v);
                continue;
            }
            auto& c=im.core[core];
            auto colon=line.find(':');
            if(colon!=string::npos) {
                string key=line.substr(0,colon);
                check(!repeat && key.size()<=128 && name_ok(key) && key!="CORE0" && key!="CORE1" &&
                      c.labels.emplace(key,c.bytes).second,"invalid or duplicate label");
                line=trim(line.substr(colon+1));
                if(line.empty()) continue;
            }
            auto end=line.find_first_of(" \t");
            string op=line.substr(0,end);
            check(op.size()<=16,"invalid mnemonic");
            string tail=end==string::npos ? "" : trim(line.substr(end));
            if(op==".repeat") {
                check(colon==string::npos,"label on repeat directive");
                check(!repeat,"nested repeat"); repeat=number(tail,1,256,10);
                continue;
            }
            if(op==".endr") {
                check(colon==string::npos,"label on repeat directive");
                check(repeat && tail.empty() && !body.empty(),"invalid repeat end");
                for(int i=0;i<repeat;++i) for(auto& ins:body) c.add(ins);
                body.clear(); repeat=0;
                continue;
            }
            Args a;
            for(size_t p=0;!tail.empty();) {
                auto comma=tail.find(',',p);
                string arg=trim(tail.substr(p,comma-p));
                check(!arg.empty() && arg.size()<=128 && arg.find_first_of(" \t")==string::npos && a.size()<3,"invalid operands");
                a.push_back(arg);
                if(comma==string::npos) break;
                p=comma+1;
            }
            Source s{lineno,op,a};
            if(repeat) {
                check(body.size()<8192,"repeat too large");
                body.push_back(move(s));
            } else c.add(move(s));
        }
        check(input.eof() && core==1 && !repeat,"incomplete program");
        for(int i=0;i<2;++i) {
            auto& c=im.core[i];
            check(!c.code.empty() && c.code.back().op=="ebreak","each core must end in ebreak");
            for(const auto& item:c.labels) check(item.second<c.bytes,"label past program end");
            auto& w=im.words[i]; w.resize((c.bytes+3)/4);
            int pc=0;
            for(auto& s:c.code) {
                lineno=s.line;
                Word v=encode(s,c.labels,pc);
                w[pc/4]|=v<<(8*(pc%4));
                if(pc%4 && s.width()==4) w[pc/4+1]=v>>16;
                pc+=s.width();
            }
        }
        return im;
    } catch(const runtime_error& e) {
        throw runtime_error("line "+to_string(lineno)+" "+e.what());
    }
}
} // namespace program

#ifndef PROGRAM_READER_ONLY
#include "../device_vp.h"
#include <tlm_utils/simple_initiator_socket.h>

namespace {
using program::Word;
using program::check;
using namespace sc_core;

struct Bench : sc_module {
    tlm_utils::simple_initiator_socket<Bench> bus{"bus"};
    const program::Image& image;
    std::string result, error;

    Bench(sc_module_name n, const program::Image& i) : sc_module(n), image(i) {
        SC_THREAD(run);
    }

    Word transfer(tlm::tlm_command cmd, Word addr, Word v=0) {
        tlm::tlm_generic_payload tx;
        unsigned char bytes[4];
        for(int i=0;i<4;i++) bytes[i]=v>>(8*i);
        tx.set_command(cmd);
        tx.set_address(addr);
        tx.set_data_ptr(bytes);
        tx.set_data_length(4);
        tx.set_streaming_width(4);
        tx.set_byte_enable_ptr(nullptr);
        tx.set_response_status(tlm::TLM_INCOMPLETE_RESPONSE);
        sc_time delay=SC_ZERO_TIME;
        bus->b_transport(tx,delay);
        if(delay!=SC_ZERO_TIME) wait(delay);
        check(tx.get_response_status()==tlm::TLM_OK_RESPONSE,"TLM access failed");
        Word value=0;
        for(int i=0;i<4;i++) value|=Word(bytes[i])<<(8*i);
        return value;
    }
    void write(Word addr,Word v) { transfer(tlm::TLM_WRITE_COMMAND,addr,v); }
    Word read(Word addr) { return transfer(tlm::TLM_READ_COMMAND,addr); }

    void run() {
        try {
            constexpr Word ctrl=0x40000000;
            write(ctrl,2);
            for(Word c=0;c<2;++c) {
                Word addr=c*16384;
                for(auto word:image.words[c]) {
                    write(addr,word);
                    addr+=4;
                }
            }
            for(auto [addr,value]:image.mem) write(addr,value);
            check(read(ctrl+4)==program::limit,"bad cycle limit");
            write(ctrl,1);
            Word status;
            while(!((status=read(ctrl+8))&1)) wait(1,SC_NS);
            Word n=(status>>8)&255;
            check(n<=64 && !(status&~0xff03u),"invalid status");
            Word index[2]{}, elapsed[2]{}, previous=0, last=0;
            std::ostringstream out;
            for(Word i=0;i<n;++i) {
                Word addr=ctrl+0x100+i*16;
                Word id=read(addr), c=id&1, k=id>>1;
                Word delta=read(addr+4), crc=read(addr+8);
                check(read(addr+12)==0 && k==index[c]++ && k<32,"bad checkpoint");
                check(delta && delta<=program::limit-elapsed[c],"bad duration");
                elapsed[c]+=delta;
                check(elapsed[c]>previous || (elapsed[c]==previous && last<c),"checkpoint order");
                previous=elapsed[c]; last=c;
                out<<"CKPT c="<<c<<" idx="<<k<<" delta="<<delta<<" crc="
                   <<std::hex<<std::setfill('0')<<std::setw(8)<<crc<<std::dec<<'\n';
            }
            out<<(status&2 ? "STATUS TIMEOUT\n" : "STATUS OK\n");
            result=out.str();
        } catch(const std::exception& e) {
            error=e.what();
        }
        sc_stop();
    }
};
}

int sc_main(int argc,char** argv) {
    try {
        check(argc==3 && std::string(argv[1])=="--program","usage: device_vp --program FILE|-");
        std::ifstream file;
        if(std::string(argv[2])!="-") {
            file.open(argv[2],std::ios::binary);
            check(file.good(),"cannot read program");
        }
        auto image=program::assemble(file.is_open()?file:std::cin);
        sc_report_handler::set_actions(SC_INFO,SC_DO_NOTHING);
        DeviceVP model("device");
        Bench bench("bench",image);
        bench.bus.bind(model.target);
        sc_start(1,SC_MS);
        if(!bench.error.empty()) throw std::runtime_error(bench.error);
        check(!bench.result.empty(),"simulation ended without DONE");
        std::cout<<bench.result;
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}

int main(int argc,char** argv) {
    setenv("SC_COPYRIGHT_MESSAGE","DISABLE",1);
    return sc_core::sc_elab_and_sim(argc,argv);
}
#endif
