#include "model.h"
#include <algorithm>
#include <cstring>
#include <deque>
#include <utility>

namespace conv {
void Device::reset() {
    std::fill(mem.begin(), mem.end(), 0);
    for (auto& queue : tiles) queue.clear();
    moves.clear();
    checkpoints.clear();
    counts.fill(0);
    sums.fill(0);
    status = elapsed = 0;
    max_cycles = limit;
}

namespace {
constexpr int pending = 0x3fffffff;
constexpr int local_end = 0x2000 / 32;
constexpr int backing_end = 0x10000 / 32;
using std::array;
using std::deque;
using std::vector;

int lane(Word data, int index) {
    return static_cast<int8_t>(data >> (index * 8));
}

Word crc(Word sum, const unsigned char* data, int n) {
    sum = ~sum;
    for (int i = 0; i < n; ++i) {
        sum ^= data[i];
        for (int bit = 0; bit < 8; ++bit)
            sum = (sum >> 1) ^ ((sum & 1) ? 0xedb88320u : 0u);
    }
    return ~sum;
}

struct Pixel {
    int engine, slot, taps, group, post;
    Word addr, value;
    bool zero;
};
struct Completion {
    int cycle;
    Pixel pixel;
    bool last = true;
};

// Completion times are held in the stream buffers. An unissued entry has
// time zero. An issued entry stays occupied through the last consumer.
struct Line {
    int address = 0, ready = 0;
};
struct Request {
    int address = -1;
    int engine = 0;
    int type = 0;
    int* ready = nullptr;
    bool bypass = false;
    bool gather = false;
};
struct BusOp {
    int line, size, earliest;
    int* ready;
    int cache_bank;
    bool write;
    bool dma;
    int setup = 0;
    int order = 0;
};
struct Way {
    int tag = -1, owner = -1, rank = 3;
    bool shared = false;
};
struct CacheBank {
    int free = 0, active = 0, turn = 0;
};
struct RamBank {
    int free = 0, page = -1, wake = 0;
};

struct Fabric {
    array<array<Way, 4>, 64> sets{};
    array<CacheBank, 2> banks{};
    array<RamBank, 4> ram{};
    array<int, 2> local_turn{};
    deque<BusOp> queue, data;
    deque<BusOp> misses, responses, split;
    int sram = 0, drain = 0, bus = 0, cmd = 0, direction = 0;
    int full_at = 0, turning_to_write = 0, sequence = 0;
    int bypass_turn=0;
    int admit_read = 0, admit_write = 0, batch = 0;

    static bool is_external(int line) { return line >= backing_end; }

    bool can_submit(int t, const BusOp& op) const {
        if (!is_external(op.line)) return t >= sram;
        return queue.size() < 8 && t > full_at && t >= (op.write ? admit_write : admit_read);
    }
    void complete(const BusOp& op, int at) {
        if (op.ready) *op.ready = at;
        if (op.cache_bank >= 0) {
            auto& b = banks[op.cache_bank];
            b.free = b.active = at - 1;
        }
        drain = std::max(drain, at - 1);
    }
    void submit(int t, BusOp op) {
        if (!is_external(op.line)) {
            sram = t + 6;
            complete(op, t + (op.cache_bank >= 0 ? 8 : 7));
        } else {
            op.earliest = t + 1;
            if (op.write) admit_write = t + 1;
            else admit_read = t + 1;
            op.setup = (op.line & 3) + op.size > 4;
            queue.push_back(op);
        }
    }
    // A cached read reserves its bank from tag lookup to refill. The
    // request to the backing port can wait independently of the tile.
    bool cache_read(int t, const Request& req) {
        int bank = req.address & 1;
        auto& b = banks[bank];
        if (b.free > t) return false;
        if (t - b.active >= 21) {
            b.free = b.active = t + 4;
            return false;
        }
        auto& set = sets[req.address & 63];
        auto way = std::find_if(set.begin(), set.end(),
                      [&](const Way& w) { return w.tag == req.address; });
        if (way != set.end()) {
            way->shared |= way->owner != req.engine;
            way->rank = 0;
            *req.ready = t + 3;
            b.active = t + 2;
            b.free = t + 1;
        } else {
            if (misses.size() >= 2) return false;
            way = std::find_if(set.begin(), set.end(),
                               [](const Way& w) { return w.tag < 0; });
            while (way == set.end()) {
                way = std::find_if(set.begin(), set.end(),
                                   [](const Way& w) { return w.rank == 3; });
                if (way == set.end())
                    for (auto& w : set) ++w.rank;
            }
            *way = {req.address, req.engine, req.gather ? 3 : 2, false};
            b.free = pending;
            *req.ready = pending;
            misses.push_back({req.address, 1, t + 3, req.ready, bank, false, false});
        }
        b.turn = 1 - req.engine;
        return true;
    }
    bool read(int t, const Request& req) {
        if (req.address < local_end) {
            *req.ready = t + 2;
            return true;
        }
        if (!req.bypass) return cache_read(t, req);
        BusOp op{req.address, 1, t, req.ready, -1, false, false};
        if (!can_submit(t, op)) return false;
        *req.ready = pending;
        submit(t, op);
        return true;
    }
    // The address and data phases overlap. A bank remains occupied after
    // its array access until its four beats have used the shared bus.
    void transfer(int t) {
        if (t < bus) return;
        auto next = data.end();
        for (auto it = data.begin(); it != data.end(); ++it) {
            if (it->earliest <= t && (next == data.end() || it->order < next->order))
                next = it;
        }
        if (next == data.end()) return;
        bus = t + 4;
        ram[next->line & 3].free = bus;
        if (next->dma || next->write) {
            complete(*next, bus + 1);
        } else {
            *next->ready = bus + 1 + (next->cache_bank >= 0);
        }
        data.erase(next);
    }
    void retention(int t) {
        for (int i = 0; i < 4; ++i) {
            auto& bank = ram[i];
            if (bank.wake) continue;
            const bool asleep = t - bank.free > (bank.free ? 23 : 24);
            if (asleep) bank.page = -1;
            for (const auto& op : queue) {
                if ((op.line & 3) != i || op.earliest > t) continue;
                bank.wake = t + (asleep ? 8 : 0);
                break;
            }
        }
        // Wake the other banks of a burst during the setup of its first
        // access. Data can subsequently arrive out of line order.
        for (const auto& op : queue) {
            if (op.earliest > t) continue;
            for (int j = 1; j < op.size; ++j) {
                auto& b = ram[(op.line + j) & 3];
                if (!b.wake) b.wake = t + (t - b.free > (b.free ? 23 : 24) ? 7 : 0);
            }
        }
    }
    bool available(int t, int line) const {
        const auto& b = ram[line & 3];
        return b.free <= t && b.wake <= t;
    }
    void access_bank(int t, BusOp op) {
        auto& bank = ram[op.line & 3];
        const int page = op.line >> 9;
        const int delay = bank.page == page ? 0 : bank.page < 0 ? 3 : 6;
        bank.page = page;
        bank.free = pending;
        bank.wake = 0;
        if (!op.write && !op.dma) {
            responses.push_back(op);
            responses.back().earliest = pending;
            op.ready = &responses.back().earliest;
        }
        op.earliest = t + 2 + delay;
        data.push_back(op);
    }
    void command(int t, bool urgent) {
        for (auto it = split.begin(); it != split.end();) {
            if (!available(t, it->line)) {
                ++it;
                continue;
            }
            access_bank(t, *it);
            it = split.erase(it);
        }
        if (t < cmd) return;
        int writes = 0;
        for (const auto& op : queue) writes += op.write;
        const bool reading = int(queue.size()) > writes;
        if (t <= turning_to_write) ++writes;
        if (writes >= 4 || urgent) batch = 1;
        if (writes <= 1 && !urgent) batch = 0;

        // A low write watermark lets the fill path run without breaking
        // up a sequence of reads. Once in write mode, drain the batch.
        int best = -1, priority = -pending;
        const bool read_waiting = reading || (!misses.empty() && misses.front().earliest <= t);
        for (int i = 0; i < int(queue.size()); ++i) {
            const auto& op = queue[i];
            if (op.earliest > t || !available(t, op.line)) continue;
            if (op.write && !batch && read_waiting && writes < 3) continue;
            int rank = t - op.earliest;
            if (op.write == batch) rank += batch ? 128 : 12;
            if (direction == int(op.write)) rank += 5;
            if (!op.write) {
                bool hit = true, conflict = false;
                for (int j = 0; j < op.size; ++j) {
                    const auto page = ram[(op.line+j)&3].page;
                    const bool match = page == ((op.line+j) >> 9);
                    hit &= match;
                    conflict |= page >= 0 && !match;
                }
                rank += hit ? 12 : conflict ? -4 : 0;
                if (op.dma) rank -= 6;
            }
            if (rank > priority) {
                priority = rank;
                best = i;
            }
        }
        if (best < 0) return;
        const auto next = queue[best];
        const int turn = direction == int(next.write) ? 0 : next.write ? 3 : 4;
        if (turn && (!data.empty() || !split.empty() || t < bus)) return;
        if (turn && next.write) turning_to_write = t + turn + 1;
        // A burst can start several banks. Hold remaining beats of a split
        // operation until each of their banks can begin its array access.
        for (int j = 0; j < next.size; ++j) {
            auto op = next;
            op.order=++sequence;
            op.line += j;
            if (op.ready) op.ready += j;
            if (available(t, op.line)) access_bank(t + turn + op.setup, op);
            else split.push_back(op);
        }
        direction = next.write;
        cmd = t + 1 + turn + next.setup;
        queue.erase(queue.begin() + best);
    }
    void tick(int t, bool urgent) {
        // Admission sees occupancy at the start of the clock.
        if (queue.size() == 8) full_at = t;
        transfer(t);
        // Array accesses can finish out of order. Returns to the input
        // ports use a single ordered path, one line per clock.
        if (!responses.empty() && responses.front().earliest <= t + 1) {
            complete(responses.front(), t + 1);
            responses.pop_front();
        }
        retention(t);
        command(t,urgent);
        if (!misses.empty() && misses.front().earliest <= t && can_submit(t, misses.front())) {
            submit(t, misses.front());
            misses.pop_front();
        }
    }
    bool empty(int t) const {
        return t >= drain && responses.empty() && split.empty() && queue.empty() && data.empty() && misses.empty();
    }
};

struct Packet {
    Word value;
    int first, end, work, run;
    unsigned busy;
    int reload;
};
struct Kernel {
    Word addr = 0;
    int taps = 0, epoch = 0, used = 0;
    bool comp = false;
    array<Word, 8> values{};
};
struct GatherSlot {
    Line line;
    int refs = 0;
};

struct Engine {
    int id = 0, number = 0, next = 3;
    Tile tile{};
    bool running = false, replay = false;
    int epoch = 0;
    array<int,16> palette{0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6,7,-7,8};
    array<Kernel,4> kernels{};
    int clock = 0;
    vector<Line> act, weight, index;
    vector<int> act_line, wt_line, assembly, assembled_at;
    vector<Word> words;
    vector<Packet> packets;
    array<GatherSlot,4> gather{};
    int inspected = 0, a_next = 0, w_next = 0, i_next = 0, arb = 0;
    int decoded = 0, packet = 0, decoding = 0, remaining = 0;
    Request held{};
    int bit_pos = 0, capture = 0;
    array<int,16> palette_ready{};
    int last_nonzero = 1, wake = 0;
    int j = 0, half = 0, last_issued = 0;
    int sum = 0;
    bool nonzero = false, blocked = false;
    deque<Completion> pipe;
    int outstanding = 0, last_acc = 0;
    bool had_reload = false;
    int active_lanes = 0;

    void decode_stream(const Bytes& data, int n) {
        int pos = 0;
        auto getbits = [&](int width) {
            Word result = 0;
            for (int i = 0; i < width; ++i, ++pos)
                result |= Word((data[tile.wt + (pos >> 3)] >> (pos & 7)) & 1) << i;
            return result;
        };
        while (int(words.size()) < n) {
            Packet p{0,pos,0,1,1,0,-1};
            int tag = getbits(2);
            if (tag == 0) p.value = getbits(32);
            else if (tag == 1) {
                p.run = std::min(n-int(words.size()), int(getbits(4))+1);
            } else if (tag == 2) {
                if (getbits(1)) {
                    p.reload = getbits(4);
                    for (int i=0; i<4; ++i) palette[(p.reload+i)&15] = int8_t(getbits(8));
                    epoch = (epoch+1)&15;
                    had_reload = true;
                    p.run = 0;
                } else {
                    for (int i=0; i<4; ++i) {
                        int k = getbits(4);
                        p.busy |= 1u << k;
                        p.value |= Word(uint8_t(palette[k])) << (8*i);
                    }
                }
            } else {
                int mask = getbits(4);
                p.work += (__builtin_popcount(mask)+1)/2;
                for (int i=0; i<4; ++i)
                    if (mask & (1<<i)) p.value |= getbits(8) << (8*i);
            }
            p.end = pos;
            p.work += (p.end-1)/256 != p.first/256;
            words.insert(words.end(),p.run,p.value);
            packets.push_back(p);
        }
        for (int i=0; i<(pos+255)/256+2; ++i) weight.push_back({int(tile.wt/32)+i});
    }

    void begin(const Bytes& data, Tile d) {
        tile = d;
        running = true;
        j = half = sum = last_issued = 0;
        nonzero = replay = had_reload = false;
        inspected = a_next = w_next = i_next = 0;
        decoded = packet = decoding = remaining = bit_pos = capture = 0;
        palette_ready.fill(0);
        gather = {};
        act.clear(); weight.clear(); index.clear(); words.clear(); packets.clear();
        int n = d.count(), k = d.taps(), row = d.width()*k;
        act_line.resize(n+1); wt_line.resize(n+1);
        assembly.assign(n,-1); assembled_at.assign(n,pending);
        if (d.gather()) {
            for (int i=0; i<(n+15)/16; ++i) index.push_back({int(d.idx/32)+i});
        } else {
            for (int i=0; i<n; ++i) {
                int line = d.act/32 + (i/row*d.row_stride() + i%row)/8;
                if (!(i%row) || line != act.back().address) act.push_back({line});
                act_line[i] = int(act.size())-1;
            }
            act_line[n] = act.size();
        }
        if (d.reuse()) {
            for (auto& entry : kernels) {
                if (entry.taps != k || entry.addr != d.wt || entry.comp != d.comp() ||
                    (d.comp() && entry.epoch != epoch)) continue;
                replay = true;
                words.assign(entry.values.begin(),entry.values.begin()+std::min(k,8));
                entry.used = ++clock;
                break;
            }
        }
        if (d.comp()) {
            if (!replay) decode_stream(data, d.reuse() ? k : n);
        } else {
            for (int i = int(words.size()); i < (d.reuse() ? k : n); ++i)
                words.push_back(get(&data[d.wt + 4*i]));
            // Only the low eight taps fit in a loop slot. For a longer
            // dense kernel the second line is streamed once per pixel.
            for (int i = 0; i < n; ++i) {
                int tap = d.reuse() ? i % k : i;
                if (d.reuse() && (replay || i >= k) && tap < 8) {
                    wt_line[i] = int(weight.size());
                    continue;
                }
                if (tap % 8 == 0) weight.push_back({int(d.wt/32) + tap/8});
                wt_line[i] = int(weight.size()) - 1;
            }
            wt_line[n] = int(weight.size());
        }
    }

    int consumed() const { return tile.reuse() ? std::min(tile.taps(), j) : j; }

    void decode(int t) {
        if (!tile.comp() || replay || packet == int(packets.size())) return;
        const auto& p = packets[packet];
        int space = 4 - (decoded - consumed());
        if (!space) return;
        if (!remaining) {
            int ready = weight[(p.end-1)/256].ready;
            if (!ready || ready >= t) return;
            if (p.busy)
                for (int i=0; i<16; ++i)
                    if ((p.busy & (1u<<i)) && t<palette_ready[i]) return;
            if (++decoding < p.work) return;
            decoding = 0;
            if (p.reload >= 0)
                for (int i=0; i<4; ++i) palette_ready[(p.reload+i)&15] = t+i+1;
            remaining = p.run;
            bit_pos = p.end;
        }
        int emit = std::min({space, remaining, 2});
        decoded += emit;
        remaining -= emit;
        if (!remaining) ++packet;
    }
    void inspect(int t, const Bytes& mem) {
        if (!tile.gather()) return;
        for (int i=0; i<2 && inspected<tile.count() && inspected-j<16; ++i) {
            int at = index[inspected/16].ready;
            if (!at || at > t) break;
            int addr = tile.idx+2*inspected;
            int ix = mem[addr]+256*mem[addr+1];
            if (ix != 65535) {
                int base = tile.act/32 + (inspected/(tile.width()*tile.taps()) *
                                         tile.row_stride() + (ix&4095))/8;
                int slot = -1;
                for (int s=0; s<4; ++s) {
                    if (gather[s].refs && gather[s].line.address==base) {
                        if (gather[s].refs==8) return;
                        slot = s; break;
                    }
                    if (!gather[s].refs && slot<0) slot=s;
                }
                if (slot < 0) break;
                if (!gather[slot].refs) gather[slot].line = {base};
                ++gather[slot].refs;
                assembly[inspected] = slot;
            }
            assembled_at[inspected++] = t+1;
        }
    }
    Request offer(int t) {
        if (held.address>=0) return held;
        if (!running || j==tile.count()) return {};
        Line* r[3]{};
        if (!tile.gather()) {
            if (a_next < std::min(int(act.size()),act_line[j]+4)) r[0]=&act[a_next];
        } else {
            if (i_next < std::min(int(index.size()),inspected/16+2)) r[2]=&index[i_next];
            for (int i=j; i<inspected; ++i) {
                int slot = assembly[i];
                if (slot>=0 && !gather[slot].line.ready) {r[0]=&gather[slot].line;break;}
            }
        }
        if (w_next<int(weight.size())) {
            if (!tile.comp()) {
                if (w_next < wt_line[j]+2) r[1]=&weight[w_next];
            } else if (w_next < bit_pos/256+3 && packet < int(packets.size())) {
                int count=0;
                for (int i=std::max(0,w_next-2);i<w_next;++i) count+=weight[i].ready>t;
                if (count < 2) r[1]=&weight[w_next];
            }
        }
        for (int i=0; i<3; ++i) {
            int type=(arb+2*i)%3;
            if (r[type]) return {r[type]->address,id,type,&r[type]->ready,
                                 tile.bypass(),type==0 && tile.gather()};
        }
        return {};
    }
    void accepted(int type) {
        held={};
        arb = (type+2)%3;
        if (type==0) ++a_next;
        else if (type==1) ++w_next;
        else ++i_next;
    }
    bool ready(int pos, int t) const {
        if (tile.gather()) {
            if (assembled_at[pos]>t) return false;
            int s=assembly[pos];
            if (s>=0 && (!gather[s].line.ready || gather[s].line.ready>t)) return false;
        } else {
            int at = act[act_line[pos]].ready;
            if (!at || at>t) return false;
        }
        if (tile.reuse() && (replay || pos>=tile.taps()) && pos%tile.taps()<8) return true;
        if (tile.comp()) return pos<decoded;
        int at = weight[wt_line[pos]].ready;
        return at && at<=t;
    }
    struct Dot {int lanes=0, value=0;};
    Dot product(int pos, const Bytes& mem) const {
        int row = tile.width()*tile.taps();
        int off = pos % row;
        if (tile.gather()) {
            int a = tile.idx+2*pos;
            int ix = mem[a]+256*mem[a+1];
            if (ix == 65535) return {};
            off = ix&4095;
        }
        Word av = get(&mem[tile.act + 4*(pos/row*tile.row_stride()+off)]);
        Word wt = words[tile.reuse() ? pos%tile.taps() : pos];
        Dot dot{};
        for (int l=0; l<4; ++l) {
            int term = lane(av,l)*lane(wt,l);
            dot.lanes += term!=0;
            dot.value += term;
        }
        return dot;
    }
    void issue(int t, const Bytes& mem, bool enable) {
        active_lanes = 0;
        if (j==tile.count()) return;
        int k = tile.taps();
        if (tile.reuse() && !replay && !capture && j>=k) {capture=1;return;}
        if (!ready(j,t)) return;
        auto dot=product(j,mem);
        int step=1;
        if (!dot.lanes && j%k+1<k && ready(j+1,t) && !product(j+1,mem).lanes)
            step=2;
        bool end=(j+step)%k==0;
        if (dot.lanes) {
            if (!wake && t-last_nonzero>16) wake = t+3;
            if (wake>t || !enable) return;
        }
        if (blocked && (!tile.direct() || end || dot.lanes)) return;
        if (dot.lanes) {
            last_nonzero = t; wake = 0;
            active_lanes = std::min(2,dot.lanes-2*half);
            if (dot.lanes>2 && !half) {half=1;return;}
            half=0;
            nonzero=true;
            sum+=dot.value;
        }
        for (int i=0; i<step; ++i,++j)
            if (tile.gather() && assembly[j]>=0) --gather[assembly[j]].refs;
        if (!end && dot.lanes && !tile.direct()) {
            int p=j/k;
            Pixel px{id,id*16+(p&15),k,tile.group(),tile.post(),
                     tile.out+4*p*tile.out_stride(),Word(sum),false};
            pipe.push_back({t+2,px,false});
        }
        if (end) {
            int p = j/k-1;
            Word value = sum;
            if (tile.post()) {
                int v = sum+(tile.group()^0x15)-32;
                value = v<0 ? 0 : v>>2;
                if (tile.post()==2) value=std::min(value,255u);
            }
            Pixel px{id,id*16+(p&15),k,tile.group(),tile.post(),
                     tile.out+4*p*tile.out_stride(),value,!nonzero};
            pipe.push_back({t+2,px});
            if (nonzero) last_acc = t;
            ++outstanding;
            sum = 0; nonzero = false;
            last_issued=t;
        }
    }
    bool drained(int t) const {
        if (held.address>=0 || j != tile.count() || !pipe.empty() || t < last_issued+2) return false;
        for (int i=0;i<w_next;++i) if (weight[i].ready>=t) return false;
        for (int at : palette_ready) if (at>t) return false;
        return true;
    }
    void close(int t) {
        if (tile.reuse() && !replay && !had_reload) {
            auto& entry = *std::min_element(kernels.begin(),kernels.end(),
                [](const Kernel& a, const Kernel& b){return a.used<b.used;});
            entry={tile.wt,tile.taps(),epoch,++clock,tile.comp(),{}};
            std::copy_n(words.begin(),std::min(tile.taps(),8),entry.values.begin());
        }
        running=false;
        next=t+4;
    }
};

struct Chain {
    deque<Pixel> pixels;
    int start = 0;
    bool matches(const Pixel& other) const {
        if (pixels.empty()) return true;
        const auto& p = pixels.front();
        return p.group == other.group && p.post == other.post && p.addr/32 == other.addr/32;
    }
};
struct WriteVector {
    int time;
    deque<Pixel> pixels;
};

struct Mover {
    int number = 0, next = 2, read = 0, write = 0;
    int response[4]{}, commit[8]{}, burst = 0, staged = 0;
    bool running = false;
    Move desc{};
    int count() const { return desc.lines()*desc.rows(); }
    int addr(int i, bool source) const {
        int base = (source ? desc.src : desc.dst) / 32;
        int stride = source ? desc.source_step() : desc.dest_step();
        return base + i / desc.lines()*stride + i % desc.lines();
    }
    int group(int i) const { return std::min(4,desc.lines()-i%desc.lines()); }
    void begin(Move d) {
        running=true;
        desc=d;
        read=write=burst=staged=0;
    }
    void fetch(int t, Fabric& f, bool urgent) {
        if (!running) return;
        if (burst) {
            if (staged<read && response[staged-read+burst]<=t) {
                commit[staged&7]=t+1;
                ++staged;
            }
            if (staged==read) burst=0;
        }
        if (burst || read==count() || (urgent && read>write)) return;
        int n=group(read);
        if (read-write+n>8) return;
        BusOp op{addr(read,true),n,t,response,-1,false,true};
        if (f.can_submit(t,op)) {
            std::fill_n(response,4,pending);
            f.submit(t,op);
            burst=n;
            read+=n;
        }
    }
};

struct Machine {
    Device& dev;
    Fabric fabric;
    array<Engine,2> engines{};
    Mover dma;
    array<int,3> last{};
    deque<Completion> completions;
    array<Chain,2> chain{};
    deque<WriteVector> vectors;
    deque<BusOp> writes;
    array<int,4> bank_busy{};
    array<bool,32> slots{};
    array<bool,32> dirty{};
    int scrub=0, scrub_deadline=127, vector_turn=0, result_turn=0;
    int activity=0, tier=0, phase=0;
    bool urgent=false;
    int finish=0;
    explicit Machine(Device& device): dev(device) { engines[1].id=1; }

    void retire(int t, int e, int count, const unsigned char* data, int bytes) {
        Word previous = dev.counts[e];
        dev.counts[e]+=count;
        dev.sums[e]=crc(dev.sums[e],data,bytes);
        if (dev.counts[e]/128 != previous/128) {
            dev.checkpoints.push_back({Word(e),dev.counts[e]/128,Word(t-last[e]),dev.sums[e]});
            last[e]=t;
            finish=std::max(finish,t+1);
        }
    }
    void pixel(int t,const Pixel& p) {
        put(&dev.mem[p.addr],p.value);
        retire(t,p.engine,p.taps,&dev.mem[p.addr],4);
        --engines[p.engine].outstanding;
    }
    void dma_write(int t, int n) {
        for (int l=0;l<n;++l) {
            auto* src=&dev.mem[dma.addr(dma.write,true)*32];
            auto* dst=&dev.mem[dma.addr(dma.write,false)*32];
            std::memcpy(dst,src,32);
            retire(t,2,8,src,32);
            ++dma.write;
        }
        if (dma.write==dma.count()) {
            dma.running=false;
            dma.next=t+2;
        }
    }
    void forward(int t) {
        if (!writes.empty() && fabric.can_submit(t,writes.front())) {
            fabric.submit(t,writes.front());
            writes.pop_front();
        }
        if (!vectors.empty() && vectors.front().time<=t && writes.size()<2) {
            auto& v=vectors.front();
            writes.push_back({int(v.pixels.front().addr/32),1,t,nullptr,-1,true,false});
            for (const auto& p:v.pixels) pixel(t,p);
            vectors.pop_front();
        }
    }
    void accumulate(int t) {
        if (completions.size()>=18) urgent=true;
        if (completions.size()<=4) urgent=false;
        for (int n=0;n<2;++n) {
            int e=(vector_turn+n)&1;
            auto& v=chain[e];
            if (v.pixels.empty()) continue;
            const auto& eng=engines[e];
            bool change = !completions.empty() && completions.front().cycle<=t && completions.front().pixel.engine==e &&
                          !v.matches(completions.front().pixel);
            bool drain = eng.outstanding==int(v.pixels.size()) && !eng.running &&
                         (eng.number==int(dev.tiles[e].size()) || dev.tiles[e][eng.number].direct());
            if (v.pixels.size()<4 && t-v.start<33 && !change && !drain && (!urgent || v.pixels.size()<2)) continue;
            if (!vectors.empty() || writes.size()>=2 || (tier==2 && (phase&1))) break;
            int latency=1+v.pixels.front().post;
            ++activity;
            vectors.push_back({t+latency,{}});
            vectors.back().pixels.swap(v.pixels);
            vector_turn=1-e;
            break;
        }
        // The chaining buffer and postprocessor share a transfer path.
        // Leave the next pixel queued when the output skid is full.
        if (vectors.empty() && writes.size()<2 && !completions.empty() &&
            completions.front().cycle<=t) {
            auto& p=completions.front().pixel;
            auto& v=chain[p.engine];
            if (v.pixels.size()<4 && v.matches(p)) {
                if (v.pixels.empty()) v.start=t;
                if (!p.zero) slots[p.slot]=false;
                v.pixels.push_back(p);
                completions.pop_front();
            }
        }
        bool contended = false;
        for (const auto& e:engines)
            if (e.running && !e.tile.direct() && !e.pipe.empty() && e.pipe.front().cycle<=t &&
                (e.pipe.front().pixel.slot&3)==(scrub&3)) contended=true;
        if (t>=scrub_deadline && t>=bank_busy[scrub&3] &&
            (!contended || t>=scrub_deadline+4)) {
            bank_busy[scrub&3]=t+(dirty[scrub]?2:1);
            dirty[scrub]=false;
            scrub=(scrub+1)&31;
            scrub_deadline=t+128;
        }
        int first=result_turn;
        for (int i=0;i<2;++i) {
            auto& eng=engines[(first+i)&1];
            if (!eng.running || eng.tile.direct() || eng.pipe.empty() ||
                eng.pipe.front().cycle>t) continue;
            auto p=eng.pipe.front().pixel;
            int bank=p.slot&3;
            if (completions.size()>=24 || (p.zero && t < eng.last_acc + 2) ||
                (!p.zero && slots[p.slot]) ||
                (!p.zero && t<bank_busy[bank])) {
                eng.blocked=eng.pipe.size()>=3;
                continue;
            }
            if (!p.zero) {
                bank_busy[bank]=t+2;
                dirty[p.slot]=true;
            }
            if (eng.pipe.front().last) {
                if (!p.zero) {
                    slots[p.slot]=true;
                }
                completions.push_back({t+(p.zero?1:2),p});
            }
            eng.pipe.pop_front();
            result_turn=1-eng.id;
        }
    }

    // Local reads and completed DIRECT stores arbitrate independently for
    // each parity. The cursor advances only when the port accepts work.
    void ports(int t) {
        array<Request,2> requests{};
        array<int,5> local{-1,-1,-1,-1,-1};
        for (auto& e:engines) {
            if (!e.running) continue;
            auto r=e.offer(t);
            requests[e.id]=r;
            // Keep a stalled offer selected until the transfer is accepted.
            if (r.address>=0) e.held=r;
            if (r.address>=0 && r.address<local_end) local[e.id]=r.address&1;
            if (e.tile.direct() && !e.pipe.empty() && e.pipe.front().cycle<=t) {
                local[e.id+2]=(e.pipe.front().pixel.addr/32)&1;
                e.blocked=true;
            }
        }
        if (dma.running && dma.staged>dma.write && dma.desc.dst<8192)
            local[4]=dma.addr(dma.write,false)&1;
        for (int bank=0;bank<2;++bank) {
            int turn=fabric.local_turn[bank];
            for (int j=0;j<5;++j) {
                int port=(turn+j)%5;
                if (local[port]!=bank) continue;
                fabric.local_turn[bank]=(port+1)%5;
                if (port<2) {
                    fabric.read(t,requests[port]);
                    engines[port].accepted(requests[port].type);
                } else if (port<4) {
                    auto& e=engines[port-2];
                    pixel(t,e.pipe.front().pixel);
                    e.pipe.pop_front();
                    e.blocked=false;
                } else dma_write(t,1);
                break;
            }
        }
        int first=0;
        if (requests[0].address>=local_end && requests[1].address>=local_end &&
            (requests[0].address&1)==(requests[1].address&1))
            first=fabric.banks[requests[0].address&1].turn;
        if (requests[0].bypass && requests[1].bypass) first=fabric.bypass_turn;
        for (int j=0;j<2;++j) {
            const auto& req=requests[(first+j)&1];
            if (req.address>=local_end && fabric.read(t,req)) {
                if (req.bypass) fabric.bypass_turn=1-req.engine;
                engines[req.engine].accepted(req.type);
            }
        }
        if (dma.running && dma.staged>dma.write && dma.desc.dst>=8192 &&
            dma.commit[dma.write&7]<=t) {
            int n=1;
            while (n<dma.group(dma.write) && dma.write+n<dma.staged &&
                   dma.commit[(dma.write+n)&7]<=t) ++n;
            BusOp op{dma.addr(dma.write,false),n,t,nullptr,-1,true,true};
            if (dma.write+n<=dma.staged && fabric.can_submit(t,op)) {
                fabric.submit(t,op);
                dma_write(t,n);
            }
        }
    }
    bool step(int t) {
        const auto first=dev.checkpoints.size();
        fabric.tick(t,urgent);
        if (!dma.running && dma.number<int(dev.moves.size()) && t>=dma.next)
            dma.begin(dev.moves[dma.number++]);
        for (auto& e:engines) {
            e.blocked=false;
            if (!e.running && e.number<int(dev.tiles[e.id].size()) && t>=e.next) {
                const auto& d=dev.tiles[e.id][e.number];
                if (!d.direct() || !e.outstanding) {
                    e.begin(dev.mem,d);
                    ++e.number;
                }
            }
        }
        forward(t);
        accumulate(t);
        dma.fetch(t,fabric,urgent);
        ports(t);
        bool busy=dma.running || dma.number<int(dev.moves.size());
        for (auto& e:engines) {
            if (e.running) {
                e.inspect(t,dev.mem);
                bool enable=tier==0 || (tier==1 ? phase%4!=3 : phase%2==0);
                e.issue(t,dev.mem,enable);
                activity+=e.active_lanes;
                e.decode(t);
                if (e.drained(t)) {
                    e.close(t);
                    finish=std::max(finish,t+1);
                }
            }
            busy |= e.running || e.number<int(dev.tiles[e.id].size()) || e.outstanding;
        }
        activity=std::min(1023,std::max(0,activity-2));
        if (activity>=320) tier=2;
        else if (activity<=128) tier=0;
        else if ((tier==2 && activity<=192) || (tier==0 && activity>=192)) tier=1;
        phase=(phase+1)&3;
        if (dev.checkpoints.size()>first+1) {
            std::sort(dev.checkpoints.begin()+first,dev.checkpoints.end(),
                      [](const Checkpoint& a,const Checkpoint& b){return a.eng<b.eng;});
        }
        return !busy && writes.empty() && vectors.empty() && fabric.empty(t) && t>=finish;
    }
};
}

void Device::run() {
    Machine machine(*this);
    for (Word cycle=1;cycle<=max_cycles;++cycle) {
        if (machine.step(cycle)) {
            elapsed=cycle;
            status=1;
            return;
        }
    }
    status=2;
    elapsed=max_cycles;
}
}
