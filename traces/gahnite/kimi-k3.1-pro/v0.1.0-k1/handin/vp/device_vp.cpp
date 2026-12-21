#include "device_vp.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>

using Word = std::uint32_t;

DeviceVP::DeviceVP(sc_core::sc_module_name name) : sc_core::sc_module(name) {
    target_socket.register_b_transport(this, &DeviceVP::transport);
    config_reset();
    soft_reset();
}

void DeviceVP::config_reset() {
    surfaces_ = {};
    zmask_ = {};
    for (Word v = 0; v < ptmap_.size(); ++v) {
        Word ty = (v >> 4) & 15;
        ptmap_[v] = (v ^ ty) & 8191;
    }
}

void DeviceVP::soft_reset() {
    ops_ = {};
    digests_ = {0x811c9dc5u,0x811c9dc5u};
    checkpoints_.clear();
    status_ = 2;
    control_ = 0;
}

Word DeviceVP::read(Word a) {
    if (a == 0) return status_;
    if (a == 4) return execution_limit_;
    if (a == 0x20 || a == 0x24) return ops_[(a >> 2) & 1];
    if (a == 0x28 || a == 0x2c) return digests_[(a >> 2) & 1];
    if (a == 0x30) return static_cast<Word>(checkpoints_.size());
    if (a >= 0x1000 && a < 0x4000 && (a - 0x1000) % 12 < 12) {
        Word off = a - 0x1000, i = off / 12, field = (off % 12) / 4;
        if (i < checkpoints_.size()) {
            const auto& c = checkpoints_[i];
            return field == 0 ? c.id : field == 1 ? c.elapsed : c.digest;
        }
        return 0;
    }
    return 0;
}

void DeviceVP::write(Word a, Word v) {
    switch (a) {
    case 0:
        control_ = v;
        if (v & 4) config_reset();
        if (v & 1) soft_reset();
        else if ((v & 2) && !(status_ & 1)) start();
        break;
    case 8: stream_select_ = v & 1; break;
    case 12: imem_index_ = v & 1023; break;
    case 16:
        if (imem_[stream_select_].size() <= imem_index_) imem_[stream_select_].resize(imem_index_ + 1);
        imem_[stream_select_][imem_index_] = v;
        break;
    case 20: config_index_ = v & 16383; break;
    case 24:
        if (status_ & 1) status_ |= 8;
        else config_write(config_index_, v);
        break;
    default: break;
    }
}

void DeviceVP::config_write(Word a, Word v) {
    if (a < 4) {
        surfaces_[a].virt = v & 1;
        surfaces_[a].clamp = v & 2;
    } else if (a >= 0x10 && a < 0x30) {
        Word s = (a - 0x10) >> 3, w = a & 7;
        zmask_[s][w] = v;
    } else if (a >= 0x2000) {
        Word tile = a - 0x2000;
        if (tile < ptmap_.size()) ptmap_[tile] = v & 8191;
    }
}

void DeviceVP::transport(tlm::tlm_generic_payload& tx, sc_core::sc_time&) {
    auto* p = tx.get_data_ptr();
    if (!p || tx.get_data_length() != 4 || (tx.get_address() & 3)) {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        return;
    }
    Word a = static_cast<Word>(tx.get_address()), v = 0;
    if (tx.get_command() == tlm::TLM_WRITE_COMMAND) {
        for (unsigned i = 0; i < 4; ++i) v |= Word(p[i]) << (8*i);
        write(a,v);
    } else if (tx.get_command() == tlm::TLM_READ_COMMAND) {
        v = read(a);
        for (unsigned i = 0; i < 4; ++i) p[i] = v >> (8*i);
    } else {
        tx.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
        return;
    }
    tx.set_response_status(tlm::TLM_OK_RESPONSE);
}

static std::int32_t sx16(Word v) { return static_cast<std::int16_t>(v); }
static Word lane(std::uint64_t q, unsigned k) { return (q >> (16*k)) & 65535; }
static void set_lane(std::uint64_t& q, unsigned k, Word v) {
    q = (q & ~(std::uint64_t(65535) << (16*k))) | (std::uint64_t(v & 65535) << (16*k));
}

void DeviceVP::execute_stream(unsigned sn, StreamState& st) {
    st.trace.clear();
    const auto& code = imem_[sn];
    while (st.pc < code.size() && st.trace.size() < execution_limit_) {
        Operation o;
        o.insn = code[st.pc];
        o.pc = st.pc;
        Word w = o.insn, op = w >> 26, rd = (w >> 22) & 15, ra = (w >> 18) & 15, rb = (w >> 14) & 15;
        o.source_a = ra;
        o.source_b = rb;
        if ((op >= 5 && op <= 8) || op == 14 || op >= 16) o.source_b = -1;
        if (op == 8 || op == 14 || (op >= 16 && op <= 19)) o.source_a = -1;
        o.next_pc = (st.pc + 1) & 1023;
        auto scalar = [&](unsigned r) { return r ? st.r[r] : 0; };
        Word result = 0;
        bool writes_scalar = false, writes_quad = false;
        switch (op) {
        case 0: case 1: case 2: case 3: case 4: {
            Word a = scalar(ra), b = scalar(rb);
            result = op == 0 ? a+b : op == 1 ? a-b : op == 2 ? a&b : op == 3 ? a|b : a^b;
            writes_scalar = true; break;
        }
        case 5: result = scalar(ra) + (std::int32_t((w >> 6) & 4095) << 20 >> 20); writes_scalar = true; break;
        case 6: result = scalar(ra) << ((w >> 6) & 31); writes_scalar = true; break;
        case 7: result = scalar(ra) >> ((w >> 6) & 31); writes_scalar = true; break;
        case 8: result = ((w >> 6) & 65535) << 16; writes_scalar = true; o.source_a = -1; break;
        case 9: result = scalar(ra) * scalar(rb); writes_scalar = true; break;
        case 10: {
            std::int64_t dux = sx16(scalar(ra)), dvx = sx16(scalar(ra) >> 16);
            std::int64_t duy = sx16(scalar(rb)), dvy = sx16(scalar(rb) >> 16);
            auto length = [](std::int64_t a, std::int64_t b) {
                std::int64_t aa = std::llabs(a), bb = std::llabs(b);
                return std::max(aa,bb) + (std::min(aa,bb) >> 1);
            };
            std::int64_t lx = length(dux,dvx), ly = length(duy,dvy);
            std::int64_t major = std::max(lx,ly), minor = std::max<std::int64_t>(16,std::min(lx,ly));
            Word lod = 0; while ((minor >> (lod+5)) && lod < 7) ++lod;
            Word lf = (minor >> lod) & 15;
            Word taps = std::min<std::int64_t>(8,std::max<std::int64_t>(1,(major+minor-1)/minor));
            std::int64_t gu = lx >= ly ? dux : duy, gv = lx >= ly ? dvx : dvy;
            Word du = gu < 0 ? 3 : gu > 0 ? 1 : 0, dv = gv < 0 ? 3 : gv > 0 ? 1 : 0;
            st.gradient = (taps << 11) | (du << 9) | (dv << 7) | (lod << 4) | lf;
            result = st.gradient << 17;
            writes_scalar = true; break;
        }
        case 11: case 12: case 13: {
            Word a = scalar(ra), b = scalar(rb);
            bool take = op == 11 ? a == b : op == 12 ? a != b : a < b;
            if (take) o.next_pc = (st.pc + (std::int32_t((w >> 4) & 1023) << 22 >> 22)) & 1023;
            o.tag = 0; o.value = (take ? 1024 : 0) | o.next_pc;
            break;
        }
        case 14:
            o.next_pc = w & 1023; o.value = 1024 | o.next_pc; o.source_a = o.source_b = -1; break;
        case 15: {
            unsigned qd = rd & 7;
            st.q[qd] = std::uint64_t(scalar(ra)) | (std::uint64_t(scalar(rb)) << 32);
            writes_quad = true; break;
        }
        case 16: case 17: case 18: {
            unsigned qd = rd & 7, qa = ra & 7, qb = rb & 7;
            std::uint64_t old = st.q[qd], out = 0;
            for (unsigned k = 0; k < 4; ++k) {
                Word a = lane(st.q[qa],k), b = lane(st.q[qb],k), v;
                if (op == 16) v = a+b;
                else if (op == 17) v = a*b;
                else v = a*b + lane(old,k);
                set_lane(out,k,v);
            }
            st.q[qd] = out;
            o.source_qa = qa; o.source_qb = qb;
            writes_quad = true; break;
        }
        case 19: {
            Word a0 = lane(st.q[ra&7],0), a1 = lane(st.q[ra&7],1), a2 = lane(st.q[ra&7],2), a3 = lane(st.q[ra&7],3);
            result = ((a3^a2) << 16) | ((a1+a0)&65535);
            o.source_qa = ra & 7; o.source_b = -1; writes_scalar = true; break;
        }
        case 20: case 21:
            result = execute_sample(st,o,op == 21);
            if (op == 20) writes_scalar = true; else writes_quad = true;
            break;
        case 22: o.source_a = o.source_b = -1; break;
        case 23: return;
        default: return;
        }
        if (writes_scalar) {
            if (rd) st.r[rd] = result;
            o.tag = rd ? 0x40 | rd : 0;
            o.value = rd ? result : 0;
        } else if (writes_quad) {
            unsigned qd = rd & 7;
            o.tag = 0xc0 | qd;
            o.value = Word(st.q[qd]) ^ Word(st.q[qd] >> 32);
        }
        st.trace.push_back(o);
        st.pc = o.next_pc;
    }
}

Word DeviceVP::execute_sample(StreamState& st, Operation& o, bool quad) {
    Word w = o.insn;
    Word uv = o.source_a ? st.r[o.source_a] : 0;
    unsigned s = (w >> 16) & 3, bias = (w >> 13) & 7, mode = (w >> 11) & 3;
    unsigned u = uv & 4095, v = (uv >> 16) & 4095;
    unsigned taps_grad = (st.gradient >> 11) & 15;
    int du = (st.gradient >> 9) & 3, dv = (st.gradient >> 7) & 3;
    du = du == 3 ? -1 : du; dv = dv == 3 ? -1 : dv;
    unsigned lod = (st.gradient >> 4) & 7, lf = st.gradient & 15;
    unsigned m = std::min(7u,lod+bias);
    o.uv = (v << 16) | u; o.mip = m; o.gradient = st.gradient;
    unsigned taps = mode == 3 ? std::max(1u,taps_grad) : (mode == 2 && lf && m != 7) ? 2 : 1;
    Word scalar_result = (taps << 28) | (m << 25);
    Word scalar_pixel = 0, scalar_sum = 0;
    std::uint64_t qout = 0;

    auto texel = [&](unsigned h, int x, int y) -> Word {
        unsigned dim = 256 >> h;
        int limit = static_cast<int>(dim);
        if (surfaces_[s].clamp) { x = std::max(0,std::min(limit-1,x)); y = std::max(0,std::min(limit-1,y)); }
        else { x &= limit-1; y &= limit-1; }
        unsigned tx = unsigned(x) >> 4, ty = unsigned(y) >> 4;
        Word mask = zmask_[s][ty >> 1];
        bool zero = (mask >> (16*(ty&1)+tx)) & 1;
        unsigned vtile = (s << 11) | (h << 8) | (ty << 4) | tx;
        unsigned physical = surfaces_[s].virt ? ptmap_[vtile] : vtile;
        unsigned bx = (unsigned(x) >> 2) & 3, by = (unsigned(y) >> 2) & 3;
        unsigned a = (physical << 4) | (by << 2) | bx;
        Word tagged_a = a | (zero ? 0x80000000u : 0);
        if (std::find(o.blocks.begin(),o.blocks.end(),tagged_a) == o.blocks.end()) {
            o.blocks.push_back(tagged_a);
            o.logical_blocks.push_back((ty*4+by)*64 + tx*4+bx);
        }
        if (std::find(o.vtiles.begin(),o.vtiles.end(),vtile) == o.vtiles.end()) o.vtiles.push_back(vtile);
        if (zero) return 0;
        unsigned p = 4*(unsigned(y)&3) + (unsigned(x)&3), wordno = p >> 2;
        Word word = (((a << 2) | wordno) * 0x04010201u) + 0x13572468u;
        return (word >> (8*(p&3))) & 255;
    };
    auto bilinear = [&](unsigned h, int ix, int iy) -> Word {
        unsigned U = u >> h, V = v >> h, fu = U & 15, fv = V & 15;
        Word t00 = texel(h,ix,iy), t10 = texel(h,ix+1,iy), t01 = texel(h,ix,iy+1), t11 = texel(h,ix+1,iy+1);
        return (16-fu)*(16-fv)*t00 + fu*(16-fv)*t10 + (16-fu)*fv*t01 + fu*fv*t11;
    };
    for (unsigned k = 0; k < (quad ? 4u : 1u); ++k) {
        unsigned U = u >> m, V = v >> m;
        int ix = (U >> 4) + (k&1), iy = (V >> 4) + (k>>1);
        Word pixel = 0, sum = 0;
        if (mode == 0) pixel = texel(m,ix,iy) << 8;
        else if (mode == 1) pixel = bilinear(m,ix,iy);
        else if (mode == 2) {
            Word p0 = bilinear(m,ix,iy);
            if (taps == 1) pixel = p0;
            else {
                unsigned U1 = u >> (m+1), V1 = v >> (m+1);
                int ix1 = (U1 >> 4) + (k&1), iy1 = (V1 >> 4) + (k>>1);
                Word p1 = bilinear(m+1,ix1,iy1);
                pixel = ((16-lf)*p0 + lf*p1) >> 4;
            }
        } else {
            for (unsigned j = 0; j < taps; ++j) sum += bilinear(m,ix+du*int(j),iy+dv*int(j));
            static constexpr Word recip[9] = {0,256,128,85,64,51,42,36,32};
            pixel = (sum*recip[taps]) >> 8;
        }
        if (quad) set_lane(qout,k,pixel);
        else { scalar_pixel = pixel; scalar_sum = sum; }
    }
    if (quad) {
        unsigned qd = (w >> 22) & 7;
        st.q[qd] = qout;
        return Word(qout) ^ Word(qout >> 32);
    }
    scalar_result |= mode == 3 ? (scalar_sum & 0xffffff) : (scalar_pixel & 0xffffff);
    return scalar_result;
}

void DeviceVP::retire(unsigned sn, const Operation& o, Word cycle, Word& last, Word& hash,
                      Word& elapsed) {
    (void)last;
    Word value = o.value;
    hash = ((hash ^ (o.tag & 255)) * 0x01000193u);
    for (unsigned i = 0; i < 4; ++i) hash = ((hash ^ ((value >> (8*i)) & 255)) * 0x01000193u);
    ++ops_[sn];
    if ((ops_[sn] & 127) == 0) {
        Word delta = cycle - elapsed;
        elapsed = cycle;
        if (checkpoints_.size() < 1024) {
            checkpoints_.push_back({(sn << 16) | (ops_[sn]/128-1),delta,hash,cycle});
        } else status_ |= 8;
    }
    digests_[sn] = hash;
}

void DeviceVP::start() {
    ops_ = {};
    digests_ = {0x811c9dc5u,0x811c9dc5u};
    checkpoints_.clear();
    status_ = 1;
    std::array<StreamState,2> states;
    execute_stream(0,states[0]);
    execute_stream(1,states[1]);
    timing(states);
}
