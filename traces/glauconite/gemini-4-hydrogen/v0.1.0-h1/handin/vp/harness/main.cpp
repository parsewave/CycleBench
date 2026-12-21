#include <algorithm>
#include <array>
#include <charconv>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace assembly {
using namespace std;
using Word = uint32_t;
constexpr unsigned byte_limit = 1048576;
constexpr unsigned cycle_limit = 300000;

void require(bool ok, const char* message) {
    if (!ok) throw runtime_error(message);
}

Word number(const string& s, Word limit, int base = 10) {
    Word value = 0;
    auto end = s.data() + s.size();
    auto result = from_chars(s.data(), end, value, base);
    require(result.ec == errc{} && result.ptr == end && value <= limit, "invalid integer");
    return value;
}

struct Line {
    string s;
    size_t i = 0;
    void spaces() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
    }
    void gap() {
        auto old = i;
        spaces();
        require(i > old, "missing separator");
    }
    bool take(char c) {
        if (i == s.size() || s[i] != c) return false;
        ++i;
        return true;
    }
    bool empty() { spaces(); return i == s.size(); }
    void delim(char c) {
        spaces();
        require(take(c), "bad punctuation");
        spaces();
    }
    string token() {
        size_t start = i;
        while (i < s.size() && (isalnum(static_cast<unsigned char>(s[i])) || s[i]=='_')) ++i;
        require(start < i, "expected token");
        return s.substr(start, i-start);
    }
    string name() {
        auto n = token();
        require(!isdigit(n[0]), "invalid name");
        return n;
    }
    Word reg() {
        auto n = token();
        require(n.size() >= 2 && n[0]=='r' && (n.size()==2 || n[1]!='0'), "invalid register");
        return number(n.substr(1),15);
    }
    Word imm(bool upper) {
        bool neg = take('-');
        bool hex = s.compare(i,2,"0x")==0;
        if (hex) i+=2;
        require(!(upper && neg), "negative upper immediate");
        Word n = number(token(),upper ? 65535 : (neg ? 2048 : 2047),hex ? 16 : 10);
        return neg ? ((0u-n)&4095u) : n;
    }
};

struct Image {
    Word ops = 0;
    array<vector<Word>,3> text;
    map<Word,Word> memory;
    string normalized;
};

Image parse(istream& stream) {
    static const vector<string> names = {
        "ADD","SUB","AND","OR","XOR","SLT","SHADD","ROTXOR","MUL16","SRLV","DIVU","REMU",
        "ADDI","LDW","LDH","LRW","LUI","STW","STH","FENCE","SCW","BEQ","BNE","BLTU","JMP","CALL","RET"
    };
    string input(byte_limit+1,'\0');
    stream.read(input.data(),input.size());
    require(!stream.bad() && stream.gcount()>0 && stream.gcount()<=byte_limit,"bad input size");
    input.resize(stream.gcount());
    for (size_t j=0;j<input.size();++j) {
        char c=input[j];
        require((c>=32 && c<=126) || c=='\n' || c=='\t' ||
                (c=='\r' && j+1<input.size() && input[j+1]=='\n'),"invalid input byte");
    }
    istringstream lines(input);
    ostringstream out;
    Image image;
    int core=-1;
    array<map<string,Word>,3> labels;
    array<map<Word,string>,3> fixups;
    for (string line; getline(lines,line);) {
        Line l{line.substr(0,line.find_first_of("#\r"))};
        if (l.empty()) continue;
        string op=l.name();
        if (!image.ops) {
            require(op=="OPS","expected OPS");
            l.gap();
            image.ops=number(l.token(),4096);
            require(image.ops && image.ops%128==0 && l.empty(),"invalid OPS");
            out<<"OPS "<<image.ops<<'\n';
            continue;
        }
        if (core<0 && op=="MEM") {
            l.gap();
            auto addr=l.token();
            l.gap();
            auto data=l.token();
            require(addr.size()==4 && data.size()==8 && l.empty(),"invalid MEM");
            Word a=number(addr,65535,16), d=number(data,UINT32_MAX,16);
            require(a%4==0 && image.memory.emplace(a,d).second,"unaligned or repeated MEM");
            out<<"MEM "<<addr<<' '<<data<<'\n';
            continue;
        }
        if (op=="CORE" && l.s.compare(l.i,1,":")!=0) {
            l.gap();
            require(++core<3 && l.token()==to_string(core),"invalid core order");
            l.delim(':');
            require(l.empty(),"bad core header");
            out<<"CORE "<<core<<":\n";
            continue;
        }
        require(core>=0,"expected CORE");
        auto& code=image.text[core];
        if (l.take(':')) {
            require(labels[core].emplace(op,code.size()).second,"duplicate label");
            out<<op<<":\n";
            if (l.empty()) continue;
            op=l.name();
        }
        auto it=find(names.begin(),names.end(),op);
        require(it!=names.end() && code.size()<1024,"unknown opcode or instruction overflow");
        unsigned id=it-names.begin();
        Word bits=id<<26;
        out<<op;
        auto reg=[&](unsigned shift) {
            Word regno=l.reg();
            bits|=regno<<shift;
            out<<'r'<<regno;
        };
        auto comma=[&]() { l.delim(','); out<<", "; };
        auto target=[&]() {
            auto tag=l.name();
            fixups[core].emplace(code.size(),tag);
            out<<tag;
        };
        auto imm=[&](bool upper=false) {
            Word val=l.imm(upper);
            bits|=val;
            out<<(int(val)-(!upper && val>=2048 ? 4096 : 0));
        };
        if (id!=19 && id!=26) {
            l.gap();
            out<<' ';
        }
        if (id<=12) {
            reg(22); comma(); reg(18); comma();
            if (id==12) imm(); else reg(14);
        } else if (id==16) {
            reg(22); comma(); imm(true);
        } else if (id==19) {
            // No operands.
        } else if (id<=20) {
            reg(22); comma();
            if (id==20) { reg(14); comma(); }
            imm(); l.delim('('); out<<'('; reg(18); l.delim(')'); out<<')';
        } else if (id<=25) {
            if (id<=23) { reg(22); comma(); reg(18); comma(); }
            target();
        } else {
            bits|=14u<<22;
        }
        require(l.empty(),"trailing input");
        code.push_back(bits);
        out<<'\n';
    }
    require(core==2,"missing core");
    for (int c=0;c<3;++c) {
        auto& code=image.text[c];
        require(!code.empty(),"empty core");
        for (auto& item:labels[c]) require(item.second<code.size(),"label past end");
        for (auto& [pc,name]:fixups[c]) {
            auto it=labels[c].find(name);
            require(it!=labels[c].end(),"unknown label");
            code[pc]|=it->second;
        }
    }
    image.normalized=out.str();
    return image;
}
} // namespace assembly

#ifndef ASSEMBLER_ONLY
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_initiator_socket.h>
#include "device_vp.h"

namespace {
using namespace assembly;
using namespace sc_core;

struct Driver : sc_module {
    tlm_utils::simple_initiator_socket<Driver> bus{"bus"};
    const Image& image;
    const Word cap;
    bool complete=false;
    string result, error;

    Driver(sc_module_name name, const Image& img, Word bound)
        : sc_module(name), image(img), cap(bound) { SC_THREAD(run); }

    Word transfer(tlm::tlm_command cmd, Word addr, Word value=0) {
        unsigned char bytes[4];
        for (int j=0;j<4;++j) bytes[j]=static_cast<unsigned char>(value>>(8*j));
        tlm::tlm_generic_payload tx;
        tx.set_command(cmd);
        tx.set_address(addr);
        tx.set_data_ptr(bytes);
        tx.set_data_length(4);
        tx.set_streaming_width(4);
        tx.set_response_status(tlm::TLM_INCOMPLETE_RESPONSE);
        sc_time delay=SC_ZERO_TIME;
        auto before=sc_time_stamp();
        bus->b_transport(tx,delay);
        require(tx.is_response_ok(),"transaction failed");
        require(sc_time_stamp()==before && (addr==0x20004 || delay==SC_ZERO_TIME),
                "only run may annotate time");
        if (delay!=SC_ZERO_TIME) wait(delay);
        Word result=0;
        for (int j=0;j<4;++j) result|=Word(bytes[j])<<(8*j);
        return result;
    }
    void wr(Word addr,Word value) { transfer(tlm::TLM_WRITE_COMMAND,addr,value); }
    Word rd(Word addr) { return transfer(tlm::TLM_READ_COMMAND,addr); }

    void execute() {
        for (unsigned c=0;c<3;++c)
            for (unsigned i=0;i<image.text[c].size();++i)
                wr(4096*c+4*i,image.text[c][i]);
        for (auto [addr,value]:image.memory) wr(0x10000+addr,value);
        wr(0x20000,image.ops);
        wr(0x2000c,cap);
        require(rd(0x2000c)==cap,"cap readback failed");
        wr(0x20004,1);
        Word status=rd(0x20008);
        Word n=status&0xffff, steps=image.ops/128;
        bool timeout=(status>>16)==2;
        require(timeout || (status>>16)==1,"invalid terminal status");
        require(n<=3*steps && (timeout || n==3*steps),"bad checkpoint count");
        array<Word,3> counts{}, sums{};
        ostringstream output;
        int previous=-1;
        for (Word i=0;i<n;++i) {
            Word base=0x30000+16*i;
            Word c=rd(base), k=rd(base+4), dt=rd(base+8), digest=rd(base+12);
            require(c<3 && int(c)>=previous && k==counts[c] && k<steps,"bad checkpoint index");
            require(dt>0 && dt<=cap-sums[c],"bad duration");
            previous=int(c);
            ++counts[c];
            sums[c]+=dt;
            output<<"CKPT c="<<c<<" idx="<<k<<" dt="<<dt<<" digest="
                  <<hex<<setw(8)<<setfill('0')<<digest<<dec<<'\n';
        }
        if (timeout) {
            require(sc_time_stamp()==sc_time(cap*10,SC_NS),"incorrect timeout duration");
            result=output.str();
            error="cycle limit";
            return;
        }
        output<<"DONE";
        for (Word c=0;c<3;++c) {
            require(rd(0x20010+4*c)==sums[c],"bad total");
            output<<" c"<<c<<'='<<sums[c];
        }
        output<<" mem_crc="<<hex<<setw(8)<<setfill('0')<<rd(0x2001c)<<'\n';
        require(sc_time_stamp()==sc_time(*max_element(sums.begin(),sums.end())*10,SC_NS),
                "incorrect elapsed time");
        result=output.str();
        complete=true;
    }

    void run() {
        try { execute(); }
        catch (const exception& e) { error=e.what(); }
        sc_stop();
    }
};
}

int sc_main(int argc,char** argv) {
    using namespace assembly;
    try {
        string path, out;
        Word cap=cycle_limit;
        bool has_cap=false;
        for (int i=1;i<argc;i+=2) {
            require(i+1<argc,"missing option value");
            string option=argv[i], arg=argv[i+1];
            require(!arg.empty(),"empty argument");
            if (option=="--prog" && path.empty()) path=arg;
            else if (option=="--out" && out.empty()) out=arg;
            else if (option=="--max-cycles" && !has_cap) {
                cap=number(arg,cycle_limit);
                has_cap=true;
                require(cap>0,"invalid cap");
            } else throw runtime_error("invalid option");
        }
        require(!path.empty(),"use --prog FILE or --prog -");
        ifstream file;
        if (path!="-") file.open(path,ios::binary);
        auto image=parse(path=="-" ? cin : file);
        sc_report_handler::set_actions(SC_INFO,SC_DO_NOTHING);
        DeviceVp device("device");
        Driver driver("driver",image,cap);
        driver.bus.bind(device.socket);
        sc_start(sc_time(cap*10,SC_NS)+sc_get_time_resolution(),SC_RUN_TO_TIME);
        if (!driver.result.empty()) {
            ofstream sink;
            if (!out.empty()) sink.open(out,ios::binary);
            ostream& stream=out.empty() ? cout : sink;
            stream<<driver.result<<flush;
            require(stream.good(),"cannot write output");
        }
        if (!driver.complete) {
            cerr<<(driver.error.empty() ? "simulation horizon reached" : driver.error)<<'\n';
            return 1;
        }
        return 0;
    } catch (const exception& e) {
        cerr<<e.what()<<'\n';
        return 1;
    }
}
#endif

int main(int argc,char** argv) {
#ifdef ASSEMBLER_ONLY
    // The run service compiles just the input validator.
    (void)argc;
    (void)argv;
    try {
        std::cout<<assembly::parse(std::cin).normalized;
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
#else
    return sc_core::sc_elab_and_sim(argc,argv);
#endif
}
