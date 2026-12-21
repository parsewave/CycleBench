#pragma once
#include <algorithm>
#include <memory>
#include <vector>

// The clocked state lives for the duration of a blocking START transaction.
// Each tick samples registered offers, consumes handshakes and forms the next
// set of offers. Queue elements are kept alive until their last consumer.
struct DeviceVP::Engine {
  using Word = std::uint32_t;
  enum Mode { Spmv, Update, Constant };
  struct Entry {
    Mode mode = Spmv;
    int dst = 0, col = 0, tag = 0;
    Word val = 0;
    bool last = false;
    bool store() const { return last && mode != Update; }
    bool request() const { return val && mode != Constant; }
    int line() const { return col >> 2; }
  };
  struct Rob {
    Entry op;
    int stream, ready = 0;
    Word operand = 0;
    bool captured = false;
  };
  struct Store { int addr; Word data; int issue; };
  struct Stream {
    unsigned row = 0, rows = 0, base = 0, pos = 0, left = 0;
    Entry header;
    std::deque<Entry> fifo;
    // A deque keeps ROB identities stable while other operations retire.
    // The tail slot is reserved at dispatch. A blocked offer keeps this
    // exact slot and payload until the gather service accepts it.
    std::deque<Rob> rob;
    unsigned outstanding = 0;
    Rob *offer = nullptr;
    Rob mac{};
    int finish = 0;
    Word acc = 0;
    std::deque<Store> stores;
    int next_store = 0;
    bool empty() const {
      return !rows && !left && fifo.empty() && rob.empty() &&
             !outstanding && !finish && stores.empty();
    }
  } lane[2];

  DeviceVP& dev;
  int now = 0, last_checkpoint = 0;
  bool error = false, done = false;
  explicit Engine(DeviceVP &device) : dev(device) {
    gather.reserve(8);
    window.reserve(8);
    for (int s = 0; s < 2; ++s) {
      auto &p = lane[s];
      p.row = dev.stream_regs_[3*s];
      p.rows = dev.stream_regs_[3*s+1];
      p.base = dev.stream_regs_[3*s+2];
      if (p.row > 4096 || p.rows > 4096 - p.row || p.base > 4096) error = true;
    }
  }

  // The CSR port fetches one header or entry per edge. A zero-length
  // row emits its operation on the header access itself.
  void fetch(int s) {
    auto &p = lane[s];
    if (p.fifo.size() == 8) return;
    auto csr = s ? dev.csr1_.data() : dev.csr0_.data();
    if (!p.left) {
      if (!p.rows) return;
      --p.rows;
      auto ptr = csr + 8*p.row++;
      Word lo = load_le32(ptr), hi = load_le32(ptr+4);
      p.pos = p.base + (hi >> 16);
      p.left = hi & 65535;
      unsigned mode = (lo >> 17) & 3;
      if (mode > Constant || (mode == Update && !p.left) ||
          p.pos + p.left > 4096) { error = true; return; }
      p.header = Entry{Mode(mode), int(lo & 131071), 0, 0, 0, !p.left};
      if (!p.left) p.fifo.push_back(p.header);
    } else {
      auto ptr = csr + 8*p.pos++;
      Word lo = load_le32(ptr);
      Entry e = p.header;
      e.col = lo & 131071;
      e.tag = (lo >> 17) & 31;
      e.val = load_le32(ptr+4);
      e.last = --p.left == 0;
      p.fifo.push_back(e);
    }
  }

  void dispatch(int s) {
    auto &p = lane[s];
    if (p.offer || p.rob.size() == 8 || p.fifo.empty()) return;
    Entry e = p.fifo.front();
    Word operand = 0;
    bool send = e.request();
    if (send) {
      // A load cannot pass a result for the same word that is still in
      // execution. Once enqueued, the newest buffered store can bypass.
      if (p.finish && p.mac.op.store() && p.mac.op.dst == e.col) return;
      for (const auto &r : p.rob)
        if (r.op.store() && r.op.dst == e.col) return;
      if (e.mode == Spmv) {
        for (auto it = p.stores.rbegin(); it != p.stores.rend(); ++it)
          if (it->addr == e.col) {
            operand = it->data;
            send = false;
            break;
          }
      }
    } else if (e.mode == Constant) {
      operand = Word(e.col ^ 0x10000) - 0x10000u;
    }
    p.fifo.pop_front();
    p.rob.push_back({e, s, send ? 0 : now+1, operand});
    if (send) p.offer = &p.rob.back();
  }

  void execute(Stream &p) {
    if (p.finish || p.rob.empty()) return;
    auto &r = p.rob.front();
    if (!r.ready || r.ready > now) return;
    p.mac = r;
    p.rob.pop_front();
    const auto &e = p.mac.op;
    p.finish = now + 1;
    if (e.mode != Update && e.val) {
      // One magnitude byte per multiplier iteration.
      Word magnitude = e.val >> 31 ? 0u - e.val : e.val;
      while ((magnitude >>= 8) != 0) ++p.finish;
      if (e.last) ++p.finish;
    }
  }

  void retire(int s) {
    auto &p = lane[s];
    if (!p.finish || now < p.finish) return;
    const auto &e = p.mac.op;
    if (e.store() && p.stores.size() == 4) return;
    Word result = p.mac.operand;
    if (e.mode != Update) {
      result *= e.val;
      p.acc += result;
      if (e.last) {
        result = p.acc;
        p.acc = 0;
        snoop(e.dst, result);
        p.stores.push_back({e.dst, result, now+2});
      }
    }
    Word &d = dev.digest_[s];
    d = ((d << 5) | (d >> 27)) ^ result;
    ++dev.total_ops_;
    p.finish = 0;
  }

  struct Line {
    int id = -1, owner = 0, stamp = 0;
    bool dirty = false, speculative = false;
    std::array<Word,4> data{};
  };
  std::array<Line,4> cache[32], victim;
  struct Writeback { Line line; int sent = 0; };
  std::deque<Writeback> writes;
  struct Miss {
    int id = -1, sent = 0, got = 0, offer = 0;
    bool speculative = false;
    std::array<Word,4> data{};
    std::vector<Rob*> wait;
  } misses[4];
  struct Trainer { int key = -1, last = 0, stride = 0, confidence = 0; } train[8];
  int marked[32]{}, debt = 0;
  struct Reservation { int id, ready; };
  std::deque<Reservation> reservations;
  struct Request { Rob *rob; int arrival; };
  std::vector<Request> gather;
  int admission = 0, grant = 0, recent = -1, starve[2]{}, lookup_ready = 0;
  struct Reply { Rob *rob; int due; };
  std::deque<Reply> hits[2], wake[2];

  // One response port per stream. Cache hits have priority over merged
  // waiters waking up from an earlier miss.
  void respond(int s) {
    auto &q = !hits[s].empty() && hits[s].front().due <= now ? hits[s] : wake[s];
    if (!q.empty() && q.front().due <= now) {
      --lane[s].outstanding;
      q.front().rob->ready = now;
      q.pop_front();
    }
  }

  // The externally accessible array is DRAM. Read through the pending
  // writes as well, so a refill can use a word whose write has not issued.
  Word read_data(int addr) const {
    int id = addr >> 2, offset = addr & 3;
    for (auto &l : cache[id&31]) if (l.id == id) return l.data[offset];
    for (auto &l : victim) if (l.id == id) return l.data[offset];
    const Store *newest = nullptr;
    for (auto &p : lane)
      for (auto &w : p.stores)
        if (w.addr == addr && (!newest || w.issue >= newest->issue)) newest = &w;
    if (newest) return newest->data;
    for (auto it = writes.rbegin(); it != writes.rend(); ++it)
      if (it->line.id == id) return it->line.data[offset];
    for (auto it = window.rbegin(); it != window.rend(); ++it)
      if (it->client && it->addr == addr) return it->data;
    return load_le32(dev.data_.data()+addr*4);
  }

  // At DONE the target exposes a coherent memory view over MMIO. Preserve
  // resident dirty words before disposing of the per-START clocked state.
  void publish_dirty() {
    auto publish = [&](const Line &l) {
      if (l.dirty)
        for (int i = 0; i < 4; ++i)
          store_le32(dev.data_.data() + 4*(l.id*4+i), l.data[i]);
    };
    for (const auto &set : cache) for (const auto &l : set) publish(l);
    for (const auto &l : victim) publish(l);
  }

  void snoop(int addr, Word v) {
    const int id = addr >> 2, offset = addr & 3;
    // A prior read already attached to this fill observes the older word.
    // Later waiters on the same line see the snooped value.
    if (auto *m = pending(id)) {
      for (auto *r : m->wait) {
        if (r->op.col == addr && r->op.mode == Spmv && !r->captured) {
          r->operand = read_data(addr);
          r->captured = true;
        }
      }
      m->data[offset] = v;
    }
    for (auto &l : cache[id&31]) if (l.id == id) l.data[offset] = v;
    for (auto &l : victim) if (l.id == id) l.data[offset] = v;
    for (auto &w : writes) if (w.line.id == id) w.line.data[offset] = v;
  }
  static Line *find(std::array<Line,4>& set, int id) {
    for (auto &l : set) if (l.id == id) return &l;
    return nullptr;
  }
  static Line &replace(std::array<Line,4>& set) {
    for (auto &l : set) if (l.id < 0) return l;
    return *std::min_element(set.begin(), set.end(),
      [](const Line &a, const Line &b){ return a.stamp < b.stamp; });
  }
  Miss *pending(int id) {
    for (auto &m : misses) if (m.id == id) return &m;
    return nullptr;
  }
  void answer(Rob &r, Line &l, int ready, bool miss = false) {
    auto &e = r.op;
    Word v = l.data[e.col & 3];
    if (e.mode == Update) {
      v += e.val;
      snoop(e.col,v);
      l.dirty = true;
      l.owner = r.stream;
    }
    if (!r.captured) r.operand = v;
    (miss ? wake : hits)[r.stream].push_back({&r,ready});
    l.stamp = now;
    if (l.speculative) {
      l.speculative = false;
      debt = std::max(0,debt-1);
    }
  }
  void fill() {
    for (auto &m : misses) {
      if (m.got != 4) continue;
      auto &l = replace(cache[m.id&31]);
      int extra = l.id>=0;
      if (extra) lookup_ready = std::max(lookup_ready, now+2);
      if (l.id >= 0) {
        auto &v = replace(victim);
        if (v.dirty && writes.size() == 4) continue;
        if (v.dirty) {
          if (writes.empty()) next_writeback = std::max(next_writeback,now+2);
          writes.push_back({v,0});
        }
        if (v.speculative) debt = std::min(7,debt+1);
        v = l;
        v.stamp = now;
      }
      const int owner = m.wait.empty() ? -1 : m.wait.front()->stream;
      l = Line{m.id, owner, now, false, m.speculative, m.data};
      for (auto *r : m.wait) answer(*r,l,now+1+extra,true);
      m = Miss{};
    }
  }

  // Train on demand allocations, leaving speculative fills out of the
  // history. A reservation competes only for an unused miss slot.
  void train_stride(const Entry &e, int stream) {
    int key = 32*stream + e.tag;
    auto &h = train[key&7];
    int id = e.line(), stride = id - h.last;
    if (h.key != key) { h = {key,id,0,0}; return; }
    if (!stride) return;
    h.confidence = stride == h.stride ? std::min(7,h.confidence+1) : 1;
    h.stride = stride;
    h.last = id;
    int next = id + stride;
    if (h.confidence < 2 || stride < -7 || stride > 7 ||
        next < 0 || next >= 32768 || (id>>6) != (next>>6) ||
        debt >= 5 || marked[next&31] > now || reservations.size() == 4) return;
    reservations.push_back({next,now+2});
    marked[next&31] = now+16;
  }
  void prefetch() {
    if (reservations.empty() || reservations.front().ready > now) return;
    int id = reservations.front().id;
    if (pending(id) || find(cache[id&31],id) || find(victim,id)) {
      reservations.pop_front();
      return;
    }
    auto *m = pending(-1);
    if (!m) return;
    reservations.pop_front();
    m->id = id;
    m->speculative = true;
    m->offer = now+2;
  }

  void admit(unsigned slots) {
    int first = admission;
    for (int s : {first,1-first}) {
      auto &p = lane[s];
      if (p.offer && slots && p.outstanding < 8) {
        ++p.outstanding;
        --slots;
        gather.push_back({p.offer,now});
        p.offer = nullptr;
        admission = 1-first;
      }
    }
  }

  // Grant at most one line per tick. The other lane may join a read on
  // the same line. Updates are serialized against older matching words.
  void service() {
    if (now < lookup_ready || gather.empty()) return;
    int pick = -1, best = -1;
    bool waiting[2]{};
    for (int i = 0; i < int(gather.size()); ++i) {
      auto &q = gather[i];
      Rob &r = *q.rob;
      int s = r.stream, id = r.op.line();
      waiting[s] = true;
      auto *m = pending(id);
      if (m && (m->wait.size() >= 4 || r.op.mode == Update ||
                 (!m->wait.empty() && m->wait.front()->op.mode == Update))) continue;
      if (!m && !find(cache[id&31],id) && !find(victim,id) && !pending(-1)) continue;
      bool hazard = false;
      for (int j = 0; j < i; ++j) {
        const auto &prior = gather[j].rob->op;
        if (prior.col == r.op.col && (prior.mode == Update || r.op.mode == Update))
          hazard = true;
      }
      if (hazard) continue;
      int age = now-q.arrival;
      int score = 4*age + (s==grant) + (id==recent ? 2 : 0) + (starve[s]>=8 ? 128 : 0);
      if (score > best) { best = score; pick = i; }
    }
    if (pick < 0) return;
    Rob *r = gather[pick].rob;
    int s = r->stream, id = r->op.line();
    Rob *pair = nullptr;
    if (r->op.mode == Spmv) {
      auto *m = pending(id);
      if (!m || m->wait.size() <= 2)
        for (auto &q : gather) {
          Rob *b = q.rob;
          if (b->op.mode == Update && b->op.line() == id) break;
          if (b->stream != s && b->op.mode == Spmv && b->op.line()==id) {
            pair = b; break;
          }
        }
    }
    auto &set = cache[id&31];
    Line *hit = find(set,id);
    int delay = 2;
    if (!hit) {
      if (auto *v = find(victim,id)) {
        hit = &replace(set);
        std::swap(*v,*hit);
        v->stamp = now;
        delay = 3;
      }
    }
    if (hit) {
      answer(*r,*hit,now+delay);
      if (pair) answer(*pair,*hit,now+delay);
    } else {
      auto *m = pending(id);
      if (!m) {
        m = pending(-1);
        m->id = id;
        m->offer = now+2;
        train_stride(r->op,s);
        if (pair) train_stride(pair->op,1-s);
      }
      m->wait.push_back(r);
      if (pair) m->wait.push_back(pair);
    }

    if (r->op.mode == Update) lookup_ready = now+2;
    grant = 1-s;
    starve[s] = 0;
    starve[1-s] = !pair && waiting[1-s] ? starve[1-s]+1 : 0;
    recent = id;
    gather.erase(std::remove_if(gather.begin(),gather.end(),
      [r,pair](Request q){ return q.rob==r || q.rob==pair; }),gather.end());
  }

  // The memory port accepts a word at a time into a shared request window.
  // Read returns carry the MSHR index and word offset independently of the
  // order in which the four banks run their column commands.
  struct Command {
    int addr, client, slot, arrival;
    Word data = 0;
    int bank() const { return addr >> 15; }
    int row() const { return (addr >> 8) & 127; }
  };
  struct Bank { int row = -1, ready = 0, close = 0, last = 0; } banks[4];
  std::vector<Command> window;
  std::deque<Command> returns;
  int client = 0, held_fill = -1, column = 0, next_refresh = 1024;
  int next_writeback = 0;
  int can_read = 0, can_write = 0, activate = 0, precharge = 0;
  int refreshing = 0, refresh_debt = 0;

  // An idle window can pay one outstanding refresh immediately. Two
  // outstanding refreshes force a drain of active bank commands.
  void issue() {
    if (now >= next_refresh) {
      next_refresh += 1024;
      ++refresh_debt;
    }
    if (refreshing > now) return;
    if (refresh_debt && (window.empty() || refresh_debt >= 2)) {
      if (!returns.empty()) return;
      for (auto &b : banks) if (b.row >= 0 && b.close > now) return;
      --refresh_debt;
      refreshing = now + 15;
      for (auto &b : banks) b = Bank{};
      return;
    }
    for (auto &b : banks) {
      if (b.row >= 0 && now - b.last >= 33 && now >= b.close) {
        b.row = -1;
        b.ready = now+2;
      }
    }
    // Favor open rows until an aged request locks its bank. Other
    // banks can still progress while that request is waiting.
    int pick = -1, best = -1;
    for (int i = 0; i < int(window.size()); ++i) {
      const auto &c = window[i];
      auto &b = banks[c.bank()];
      int age = now-c.arrival;
      bool hit = b.row == c.row();
      if (i && now-window[0].arrival >= 16 && c.bank()==window[0].bank()) continue;
      if (hit && (now < b.ready || now < column || now < (c.client ? can_write : can_read))) continue;
      if (!hit && (now < b.close || now < b.ready)) continue;
      if (!hit && (b.row == -1 ? activate : precharge) > now) continue;
      int score = age + (hit ? 64 : 0) + (age >= 16 ? 128 : 0);
      if (score > best) { best = score; pick = i; }
    }
    if (pick < 0) return;
    Command c = window[pick];
    auto &b = banks[c.bank()];
    b.last = now;
    if (b.row == -1) {
      activate = now+2;
      b.row = c.row();
      b.ready = now+3;
      b.close = now+7;
    } else if (b.row != c.row()) {
      precharge = now+2;
      b.row = -1;
      b.ready = now+3;
    } else {
      column = now+2;
      if (c.client) can_read = now+4;
      else can_write = now+3;
      b.close = std::max(b.close, now+(c.client ? 5 : 2));
      if (!c.client) {
        c.arrival = now+4;
        returns.push_back(c);
      } else {
        store_le32(dev.data_.data()+4*c.addr, c.data);
      }
      window.erase(window.begin()+pick);
    }
  }

  // Four clients share one ready/valid input. Keep the selected fill
  // word stable even if a lower MSHR slot becomes free during a stall.
  void send(bool full) {
    if (held_fill < 0) {
      for (int i = 0; i < 4; ++i) {
        auto &m = misses[i];
        if (m.id >= 0 && m.sent < 4 && m.offer <= now) { held_fill = i; break; }
      }
    }
    if (full) return;
    for (int n = 0; n < 4; ++n) {
      int src = (client+n)&3, addr = 0, slot = 0;
      Word data = 0;
      if (src == 0) {
        if (held_fill < 0) continue;
        slot = held_fill;
        auto &m = misses[slot];
        addr = 4*m.id + m.sent++;
        held_fill = -1;
      } else if (src == 1) {
        if (writes.empty() || now < next_writeback) continue;
        next_writeback = now+2;
        auto &w = writes.front();
        data = w.line.data[w.sent];
        addr = 4*w.line.id + w.sent++;
        if (w.sent == 4) writes.pop_front();
      } else {
        auto &p = lane[src-2];
        if (p.stores.empty() || p.stores.front().issue > now || p.next_store > now) continue;
        addr = p.stores.front().addr;
        data = p.stores.front().data;
        p.stores.pop_front();
        p.next_store = now + 2;
      }
      client = src == 1 && !writes.empty() && writes.front().sent ? 1 : (src+1)&3;
      if (src >= 2) {
        Line *resident = find(cache[(addr>>2)&31],addr>>2);
        if (!resident) resident = find(victim,addr>>2);
        if (resident) {

          resident->dirty = true;
          resident->owner = src-2;
          resident->stamp = now;
          break;
        }
      }
      window.push_back({addr,src,slot,now,data});
      break;
    }
  }

  void memory() {
    while (!returns.empty() && returns.front().arrival <= now) {
      auto c = returns.front();
      returns.pop_front();
      auto &m = misses[c.slot];
      m.data[c.addr&3] = read_data(c.addr);
      ++m.got;
    }
    bool full = window.size() == 8;
    issue();
    send(full);
  }

  bool tick(int cycle) {
    now = cycle;
    // A boundary samples both retire ports, even if they cross the
    // boundary together. Drain ticks only affect the annotated delay.
    unsigned before = dev.total_ops_;
    for (int s : {0,1}) retire(s);
    if ((before >> 7) != (dev.total_ops_ >> 7)) {
      if (dev.pending_checkpoints_.size() == 128) { error = true; return false; }
      dev.pending_checkpoints_.push_back({Word(now-last_checkpoint),
                                         dev.digest_[0],dev.digest_[1]});
      last_checkpoint = now;
    }
    fill();
    for (int s : {0,1}) respond(s);
    bool full[2] = {lane[0].rob.size()==8, lane[1].rob.size()==8};
    for (auto &p : lane) execute(p);
    // Ready depends on capacity at the start of the edge.
    unsigned slots = 8 - gather.size();
    service();
    admit(slots);
    prefetch();
    memory();
    for (int s : {0,1}) {
      if (!full[s]) dispatch(s);
      fetch(s);
    }

    done = lane[0].empty() && lane[1].empty() && writes.empty() &&
           window.empty() && returns.empty() && reservations.empty();
    for (auto &m : misses) if (m.id >= 0) done = false;
    if (done) publish_dirty();
    return done;
  }
};
