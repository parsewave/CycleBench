// Validate the text with the harness assembler. Count dynamic operations for
// billing when the simulator omits diagnostics. No timing or output prediction.
#define PROGRAM_READER_ONLY
#include "main.cpp"

namespace {
using namespace program;

int32_t sx(Word v,int bits) {
    return int32_t(v<<(32-bits))>>(32-bits);
}

// This count is usable only for a complete execution with matching intervals.
// A timeout can end mid-instruction and must be billed from simulator evidence.
int count_ops(const Core& c,map<Word,Word> mem) {
    map<Word,const Source*> at;
    Word pc=0;
    for(const auto& s:c.code) { at[pc]=&s; pc+=s.width(); }
    pc=0;
    Word x[32]={};
    for(int count=0;count<=8192;++count) {
        const Word local=pc&16383;
        auto it=at.find(local);
        if(it==at.end()) return -1;
        const Source& s=*it->second;
        if(s.op=="ebreak") return count;
        Word next=pc+s.width();
        const auto& op=s.op;
        const auto& a=s.a;
        Word d=(a.empty() || op=="c.j") ? 0 : reg(a[0]);
        Word u=encode(s,c.labels,local);
        Word l=x[(u>>15)&31], r=x[(u>>20)&31];
        auto dest=[&]() {
            auto pos=c.labels.find(a.back());
            if(pos!=c.labels.end()) return pc-local+Word(pos->second);
            return pc+Word(number(a.back(),-1048576,1048574));
        };
        bool load=op=="lb"||op=="lbu"||op=="lh"||op=="lhu"||op=="lw"||op=="c.lw";
        if(load || op=="sw" || op=="sh" || op=="sb" || op=="c.sw") {
            auto [b,i]=address(a[1],-2048,2047);
            Word addr=x[b]+i, space=addr>>28;
            int bits=op=="lb"||op=="lbu"||op=="sb" ? 8 :
                      op=="lh"||op=="lhu"||op=="sh" ? 16 : 32;
            if(addr%(bits/8)) return -1;
            int shift=8*(addr&3);
            Word mask=UINT32_MAX>>(32-bits), key=addr&0xf003fffc;
            Word v=mem[key];
            if(load) {
                Word data=(v>>shift)&mask;
                x[d]=op=="lbu"||op=="lhu" ? data : Word(sx(data,bits));
            } else if(space==1 || space==2)
                mem[key]=(v&~(mask<<shift)) | ((x[d]&mask)<<shift);
        } else if(op=="c.j" || op=="jal") {
            if(op=="jal") x[d]=next;
            next=dest();
        } else if(op=="jalr") {
            Word target=(l+sx(u>>20,12))&~1u;
            x[d]=next;
            next=target;
        } else if(op=="c.beqz" || op=="c.bnez") {
            if((x[d]==0)==(op=="c.beqz")) next=dest();
        } else if(op=="c.li" || op=="c.addi") {
            x[d]=(op=="c.li"?0:x[d])+number(a[1],-32,31);
        } else if(op=="c.mv" || op=="c.add") {
            x[d]=(op=="c.mv"?0:x[d])+x[reg(a[1])];
        } else if(op=="lui" || op=="auipc") {
            x[d]=(u&~4095u)+(op=="lui"?0:pc);
        } else if((u&127)==0x63) {
            bool taken=op=="beq"?l==r:op=="bne"?l!=r:op=="bltu"?l<r:op=="bgeu"?l>=r:
                       op=="blt"?int32_t(l)<int32_t(r):int32_t(l)>=int32_t(r);
            if(taken) next=dest();
        } else if((u&127)==0x13 || (u&127)==0x33) {
            if((u&127)==0x13) r=sx(u>>20,12);
            int64_t p=int32_t(l), q=int32_t(r);
            if(op=="mul") x[d]=l*r;
            else if(op=="mulh") x[d]=uint64_t(p*q)>>32;
            else if(op=="mulhsu") x[d]=uint64_t(p*r)>>32;
            else if(op=="mulhu") x[d]=(uint64_t(l)*r)>>32;
            else if(op=="div") x[d]=r?Word(p/q):UINT32_MAX;
            else if(op=="divu") x[d]=r?l/r:UINT32_MAX;
            else if(op=="rem") x[d]=r?Word(p%q):l;
            else if(op=="remu") x[d]=r?l%r:l;
            else switch((u>>12)&7) {
                case 0: x[d]=op=="sub"?l-r:l+r; break;
                case 1: x[d]=l<<(r&31); break;
                case 2: x[d]=p<q; break;
                case 3: x[d]=l<r; break;
                case 4: x[d]=l^r; break;
                case 5: x[d]=(op=="sra"||op=="srai")?Word(p>>(r&31)):l>>(r&31); break;
                case 6: x[d]=l|r; break;
                case 7: x[d]=l&r; break;
            }
        }
        x[0]=0;
        pc=next;
    }
    return -1;
}

// Keep expanded source bounded even for repeated, zero-padded operands.
// Resolve targets at their expanded PC, including labels named like registers.
std::string operand(const Source& s, size_t j, const Labels& labels, int pc) {
    const auto& a=s.a[j];
    if(j+1==s.a.size() && (s.op=="jal" || s.op=="c.j" || s.op[0]=='b' ||
                           s.op=="c.beqz" || s.op=="c.bnez")) {
        auto it=labels.find(a);
        if(it!=labels.end()) return to_string(it->second-pc);
    }
    if(a[0]=='x') return a;
    auto split=a.find('(');
    auto value=number(a.substr(0,split),INT32_MIN,UINT32_MAX);
    return to_string(value)+(split==string::npos ? "" : a.substr(split));
}
}

int main() {
    try {
        auto im=program::assemble(std::cin);
        std::cout<<count_ops(im.core[0],im.mem)<<" "<<count_ops(im.core[1],im.mem)<<"\n";
        // Emit the same instruction stream with short numeric operands.
        for(auto [addr,value]:im.mem)
            std::cout<<"MEM 0x"<<std::hex<<addr<<" 0x"<<value<<std::dec<<"\n";
        for(int i=0;i<2;++i) {
            std::cout<<"CORE"<<i<<":\n";
            auto& c=im.core[i];
            int pc=0;
            for(auto& s:c.code) {
                std::cout<<s.op;
                for(size_t j=0;j<s.a.size();++j)
                    std::cout<<(j?", ":" ")<<operand(s,j,c.labels,pc);
                std::cout<<"\n";
                pc+=s.width();
            }
        }
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<"\n";
        return 1;
    }
}
