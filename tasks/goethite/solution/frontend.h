#pragma once
#include "common.h"

namespace conv {
// Allocation follows request order. Responses can mark any slot ready,
// but only a contiguous prefix is visible at the consumer.
template<U Depth>
struct Reorder {
    struct Entry {
        U offset, count;
        std::optional<Line> data;
    };
    std::deque<Entry> q;
    U head=0;
    bool full() const { return q.size()==Depth; }
    bool ready() const { return !q.empty() && q.front().data.has_value(); }
    U tail() const { return (head+q.size())%Depth; }
    void reserve(U offset=0, U count=8) { q.push_back({offset,count,{}}); }
    void receive(const Response& r) { q.at((Depth+r.read.slot-head)%Depth).data=r.data; }
    std::optional<U> peek(U n) const {
        for (auto& e:q) {
            if (!e.data) break;
            if (n<e.count) return (*e.data)[e.offset+n];
            n-=e.count;
        }
        return {};
    }
    void release() {
        q.pop_front();
        head=(head+1)%Depth;
    }
    void consume(U n) {
        while (n--) {
            ++q.front().offset;
            if (!--q.front().count) release();
        }
    }
};

struct Strided {
    Reorder<4> acts;
    Reorder<2> weights;
    U rows=0, rowStart=0, cursor=0, left=0, weightLine=0, weightCount=0;

    void start(const TileDesc& d, bool hit) {
        acts.head=weights.head=0;
        rows=d.gather ? 0 : d.h;
        rowStart=cursor=d.act*8;
        left=d.w*d.k;
        weightLine=d.wt+hit;
        weightCount=(d.taps()+7)/8;
        if (d.reuse) weightCount=(!hit)+(d.k>8 ? d.w*d.h : 0);
        if (d.packed) weightCount=0;
    }
    void accept(const TileDesc& d, Port port) {
        if (port==Port::Stride) {
            U n=std::min(left,8-cursor%8);
            acts.reserve(cursor%8,n);
            cursor+=n;
            left-=n;
            if (!left) {
                cursor=rowStart+=d.rowStride;
                left=d.w*d.k;
                --rows;
            }
        } else {
            U n=d.reuse ? (weightLine==d.wt ? std::min(8u,d.k) : d.k-8)
                        : std::min(8u,d.taps()-8*(weightLine-d.wt));
            weights.reserve(0,n);
            weightLine=d.reuse ? d.wt+1 : weightLine+1;
            --weightCount;
        }
    }
};

struct Gather {
    struct Slot {
        U line=0, refs=0;
        bool sent=false;
        std::optional<Line> data;
    } slots[4];
    struct Ref { int slot; U offset; };
    Reorder<2> indices;
    std::deque<Ref> order;
    U base=0, offset=0, scanned=0, next=0, lines=0, remaining=0;

    void start(const TileDesc& d) {
        indices.head=offset=scanned=0;
        base=d.act*8;
        next=d.idx;
        remaining=d.taps();
        lines=(remaining+15)/16;
    }
    bool idle() const { return !remaining && order.empty() && indices.q.empty(); }
    std::optional<Read> request(U engine) const {
        for (auto& ref:order) {
            if (ref.slot>=0 && !slots[ref.slot].sent)
                return Read{slots[ref.slot].line,engine,Port::Gather,U(ref.slot)};
        }
        return {};
    }
    std::optional<U> peek(U n) const {
        if (n>=order.size()) return {};
        auto ref=order[n];
        if (ref.slot<0) return 0;
        auto& data=slots[ref.slot].data;
        if (!data) return {};
        return (*data)[ref.offset];
    }
    void scan(const TileDesc& d) {
        bool allocated=false;
        for (U j=0; j<2 && remaining && order.size()<16 && indices.ready(); ++j) {
            U raw=((*indices.q.front().data)[offset/2]>>(16*(offset%2)))&65535;
            U word=base+(raw&4095);
            int match=-1;
            if (raw!=65535) {
                int vacant=-1;
                for (int i=3; i>=0; --i) {
                    if (!slots[i].refs) vacant=i;
                    else if (slots[i].line==word/8) match=i;
                }
                if (match<0) {
                    if (allocated || vacant<0) break;
                    match=vacant;
                    slots[match].line=word/8;
                    allocated=true;
                }
                if (slots[match].refs==8) break;
                ++slots[match].refs;
            }
            order.push_back({match,word%8});
            if (++scanned==d.w*d.k) {
                scanned=0;
                base+=d.rowStride;
            }
            --remaining;
            if (++offset==16 || !remaining) {
                indices.release();
                offset=0;
            }
        }
    }
    void consume(U n) {
        while (n--) {
            int s=order.front().slot;
            order.pop_front();
            if (s>=0 && !--slots[s].refs) slots[s]=Slot{};
        }
    }
};

struct Decoder {
    Reorder<2> refills;
    std::array<Byte,768> bits{};
    U position=0, valid=0, next=0, remaining=0;
    bool held=false;
    std::deque<U> output;
    U zeros=0, mask=0, bytes=0, partial=0, aligned=0;
    std::array<Byte,16> palette{0,1,255,2,254,3,253,4,252,5,251,6,250,7,249,8};
    U epoch=0, base=0, pending=0, busy=0, written=4;

    void start(const TileDesc& d) {
        position=valid=refills.head=0;
        next=d.wt;
        remaining=d.reuse ? d.k : d.taps();
    }
    bool idle() const {
        return !remaining && !held && !busy && output.empty() && refills.q.empty();
    }
    bool request(const Timing& t) const {
        return held || (remaining && valid<t.refillBelow && !refills.full() &&
                        valid+256*(refills.q.size()+1)<=bits.size());
    }
    U field(U offset, U width) const {
        U x=0;
        for (U j=0; j<width; ++j) x|=U(bits[(position+offset+j)%bits.size()])<<j;
        return x;
    }
    void emit(U word) {
        --remaining;
        output.push_back(word);
    }
    void expand(const Timing& t) {
        for (U j=0; j<t.runWidth && zeros && output.size()<4; ++j) {
            emit(0);
            --zeros;
        }
    }
    void unpack(const Timing& t) {
        for (U j=0; j<t.unpackBytes && mask; ++j) {
            partial|=(bytes&255)<<(8*__builtin_ctz(mask));
            mask&=mask-1;
            bytes>>=8;
        }
        if (!mask) emit(partial);
    }
    // Return true exactly when a reload has launched. Neither a blocked
    // palette reference nor an incomplete packet consumes any bits.
    bool decode(const Timing& t) {
        if (!remaining || output.size()==4) return false;
        if (zeros) { expand(t); return false; }
        if (mask) { unpack(t); return false; }
        if (valid<6) return false;
        U tag=field(0,2), arg=field(2,4);
        bool reload=tag==2 && (arg&1);
        U size=tag==0 ? 34 : tag==1 ? 6 : tag==2 ? (reload ? 39 : 19)
                                                   : 6+8*__builtin_popcount(arg);
        if (valid<size) return false;
        if (position%256+size>256 && aligned<t.alignCycles) {
            ++aligned;
            return false;
        }
        if (!tag) emit(field(2,32));
        else if (tag==1) {
            zeros=std::min(remaining,arg+1);
            expand(t);
        } else if (tag==3) {
            mask=arg;
            bytes=field(6,size-6);
            partial=0;
            if (!mask) emit(0);
        } else if (reload) {
            if (busy) return false;
            base=field(3,4);
            pending=field(7,32);
            written=0;
            epoch=(epoch+1)%16;
            for (U j=0; j<4; ++j) busy|=1u<<((base+j)%16);
        } else {
            U word=0;
            for (U j=0; j<4; ++j) {
                U index=field(3+4*j,4);
                if ((busy>>index)&1) return false;
                word|=U(palette[index])<<(8*j);
            }
            emit(word);
        }
        aligned=0;
        position=(position+size)%bits.size();
        valid-=size;
        return reload;
    }
    bool advance(const Timing& t, U consumed, bool accepted) {
        held=request(t) && !accepted;
        while (consumed--) output.pop_front();
        bool reload=decode(t);
        if (!reload) {
            for (U j=0; j<t.palettePorts && written<4; ++j,++written) {
                U index=(base+written)%16;
                palette[index]=Byte(pending>>(8*written));
                busy&=~(1u<<index);
            }
        }
        if (refills.ready()) {
            for (U word:*refills.q.front().data)
                for (U j=0; j<32; ++j) bits[(position+valid++)%bits.size()]=(word>>j)&1;
            refills.release();
        }
        if (accepted) {
            refills.reserve();
            ++next;
        }
        return reload;
    }
};
} // namespace conv
