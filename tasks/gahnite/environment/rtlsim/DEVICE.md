# Dual-stream texture processor

Two independent shader programs start together at PC 0 on a common clock. They share a texture sampler, translation hardware, cache and backing store. The host supplies complete programs and surface settings before START. There is one operating mode. A probe starts from reset, and all execution state carries across checkpoints within the probe.

## Program format

Use printable ASCII, spaces or horizontal tabs between tokens, and LF or CRLF line endings. The last newline is optional. Blank lines and text from `#` to end of line are ignored. Spelling is case-sensitive. Use one statement per line, without commas. The file must contain 1 through 1,048,576 bytes.

1. An optional first line `TEXMAP` introduces the configuration. Zero or more configuration writes may precede the streams with or without this marker.
2. Write `STREAM 0` and its program, then `STREAM 1` and its program. Each stream has 1 through 1024 instruction words after expansion, ending in `HALT`. A stream may consist of just `HALT`.
3. A label `name:` precedes an instruction on the same line or names the next instruction. Names are stream-local, unique and 1 through 64 characters, starting with a letter or underscore and continuing with letters, digits or underscores. Forward and backward references are legal.
4. `REPEAT N` and `ENDREP` on separate lines statically expand a nonempty instruction sequence N times. N is 1 through 1024. Nesting is limited to 16 levels. Define labels outside repeats, on their own lines or on instructions. Resolve references after expansion.

Integer operands use one to eight decimal digits or one to eight hexadecimal digits prefixed by `0x` or `0X`. Leading zeros are decimal without a prefix. A leading minus is allowed only on the signed immediate. Mask words are hexadecimal with an optional prefix. Register names and stream headers use the exact spellings given here. Invalid bytes, syntax, operands, labels, branch displacements, lengths and unmatched directives are rejected before execution. Loops are legal. There is no host scheduling field or idle instruction.

## Configuration and texture space

The following operations write a separate word-indexed configuration space via the configuration address and data registers. Writes occur in file order. Repeated writes replace the previous value. Unused bits are zero.

| Statement | Word index | Data and ranges |
|---|---|---|
| `SURF s VIRT=b WRAP=mode` | `s` | s = 0..3, bit 0 = b (0 or 1), bit 1 = 0 for WRAP or 1 for CLAMP |
| `ZMASK s w mask` | `0x10 + 8*s + w` | s = 0..3, w = 0..7, bits 31..0 = mask |
| `PTMAP s m ty tx physical` | `0x2000 + vtile` | s = 0..3, m = 0..7, ty and tx = 0..15, bits 12..0 = physical (0..8191) |

Each of the four surfaces has eight square mip levels of side `dim = 256 >> m`. Each sample addresses unsigned byte texels. Apply the surface boundary rule to each signed integer coordinate c after adding all offsets. WRAP gives `c & (dim-1)`. CLAMP gives `min(dim-1,max(0,c))`. Keep signed intermediate coordinates throughout.

For a bounded coordinate pair (x,y), set `bx=x>>2`, `by=y>>2`, `tx=x>>4` and `ty=y>>4`. A block is 4 by 4 texels. A macro-tile is 16 by 16. The mask bit at word `ty>>1`, bit `16*(ty&1)+tx`, applies to that surface at every mip. A set bit supplies zero texels for the tile.

Braces concatenate fields from most to least significant. The 13-bit virtual tile number is `vtile={s[1:0],m[2:0],ty[3:0],tx[3:0]}`. Direct surfaces use this number as the physical tile. Virtual surfaces use the 8192-entry page map with a custom-entry bit per tile. The default mapping is `(vtile XOR ty) & 0x1fff`. Reset selects direct addressing, WRAP, clear masks and default mappings.

The directory key is `{s[1:0],m[2:0],ty[3:2]}`. Directory and page entries reside at walk addresses `0x18000 OR key` and `0x10000 OR vtile`. Their 13-bit values are respectively `key << 6` and the mapped tile number.

The 17-bit physical block address is `a={physical[12:0],by[1:0],bx[1:0]}`. Each 128-bit block holds four little-endian 32-bit words. Its read-only contents and row-major texel selection are

```text
p = 4*(y & 3) + (x & 3)
w = p >> 2
word = ((((a << 2) OR w) * 0x04010201) + 0x13572468) & 0xffffffff
texel = (word >> (8*(p & 3))) & 255
```

## Instructions

All instructions are 32 bits. Opcode numbers below are hexadecimal, in bits 31..26. Unused bits are zero. Each stream has scalar registers r0..r15 and quad registers q0..q7, initially zero. Scalar r0 always reads zero and discards writes. Quad q0 is writable. Scalar arithmetic wraps to 32 bits. Arithmetic, jumps and branches have no implicit flags. Quad lanes are unsigned 16-bit integers, lane k in bits `16*k+15..16*k`. All sources, including an accumulating destination, use their input values.

| Opcode | Assembly operands in order | Effect |
|---|---|---|
| 00..04 | `ADD/SUB/AND/OR/XOR rd ra rb` | rd receives ra plus, minus, AND, OR or XOR rb respectively |
| 05 | `ADDI rd ra imm` | add signed imm in −2048..2047 |
| 06..07 | `SHLI/SHRI rd ra n` | logical left or right shift by n in 0..31 |
| 08 | `LUI rd imm` | imm in 0..65535 shifted left 16 bits |
| 09 | `MUL rd ra rb` | low 32 bits of product |
| 0A | `LODCALC rd ra rb` | update gradients and write the packed result |
| 0B..0D | `BEQ/BNE/BLT ra rb label` | branch on equality, inequality or unsigned less-than |
| 0E | `JMP label` | unconditional jump |
| 0F | `QPACK qd ra rb` | qd = {rb,ra}, lane 0 uses ra bits 15..0 |
| 10..12 | `QADD/QMUL/QMAD qd qa qb` | per lane add, multiply or multiply plus old qd, low 16 bits |
| 13 | `QREDUCE rd qa` | high half = lane 3 XOR lane 2, low half = lane 1 plus lane 0 modulo 65536 |
| 14 | `SAMPLE rd uv s bias mode` | scalar filtered sample |
| 15 | `QSAMPLE qd uv s bias mode` | four adjacent filtered pixels |
| 16 | `FENCE` | synchronize earlier outstanding samples, vector, multiply, reduction and gradient work in this stream |
| 17 | `HALT` | drain earlier instructions and end this stream, without retiring HALT |

Register fields are destination 25..22, first source 21..18 and second source 17..14. Use the low three bits of each field for quad registers. ADDI uses 17..6 for the two's complement immediate, shifts use 10..6, LUI uses 21..6. QREDUCE uses only the destination and first source.

PCs are zero-based word indices. Sequential PC is `(pc+1)&1023`. Conditional branches use bits 13..4 for signed `target-pc` in −512..511. The taken PC is `(pc+sign_extend(offset))&1023`. JMP uses an absolute PC in bits 9..0. A taken transfer discards younger instructions on the old path.

For samples, uv is a scalar first source. Surface s occupies 17..16, unsigned bias 15..13 (0..7), and mode 12..11. Mode names NEAR, BILIN, TRILIN and ANISO encode 0, 1, 2 and 3. The destination is scalar or quad according to the instruction.

## Gradient and filter arithmetic

LODCALC reads signed 16-bit fixed point components with four fractional bits. The low and high halves of ra are du/dx and dv/dx. The halves of rb are du/dy and dv/dy. Work on raw integers with widened absolute values, products and sums. Division rounds down.

```text
length(a,b) = max(abs(a),abs(b)) + (min(abs(a),abs(b)) >> 1)
lx = length(du/dx,dv/dx)
ly = length(du/dy,dv/dy)
major = max(lx,ly)
minor = max(16,min(lx,ly))
lod = min(7,floor(log2(minor >> 4)))
lf = (minor >> lod) & 15
taps = min(8,max(1,(major+minor-1) / minor))
(gu,gv) = (du/dx,dv/dx) if lx >= ly else (du/dy,dv/dy)
(dir_u,dir_v) = (sign(gu),sign(gv))
```

The per-stream gradient register packs taps in bits 14..11, dir_u in 10..9, dir_v in 8..7, lod in 6..4 and lf in 3..0. Directions are two-bit two's complement −1, 0 or +1. Write this register shifted left 17 bits to rd. The gradient update also applies for rd = r0. Reset selects one tap, zero directions and zero LOD fields.

Use unsigned Q8.4 coordinates `u=uv[11:0]` and `v=uv[27:16]`. Ignore other bits. Base mip `m=min(7,lod+bias)`. At any mip h form `U=u>>h`, `V=v>>h`, `fu=U&15`, `fv=V&15`. The lane origin is `ix=(U>>4)+(k&1)`, `iy=(V>>4)+(k>>1)` for quad lanes k = 0..3. Scalar uses k = 0.

Write B(h,x,y) for the bilinear value using the fractions at h. With `tij` the texel at (x+i,y+j) on this surface and mip, use

```text
B = (16-fu)*(16-fv)*t00 + fu*(16-fv)*t10
    + (16-fu)*fv*t01 + fu*fv*t11
```

- **NEAR** uses the texel at the origin shifted left 8 as pixel. The tap count used is 1.
- **BILIN** uses B(m,ix,iy) as pixel with 1 tap.
- **TRILIN** uses p0 = B(m,ix,iy) with 1 tap if lf = 0 or m = 7. Otherwise recompute the lane origin and fractions at m+1 from the original u and v. Let p1 be B at that mip and origin. Pixel is `((16-lf)*p0+lf*p1)>>4` with 2 taps.
- **ANISO** uses the gradient tap count. Sum `B(m,ix+dir_u*j,iy+dir_v*j)` over j = 0 through taps−1 with unchanged fractions. Pixel is the low 16 bits of `(sum*reciprocal[taps])>>8`. Reciprocals for taps 1..8 are 256, 128, 85, 64, 51, 42, 36 and 32.

QSAMPLE writes each lane's 16-bit pixel. SAMPLE writes the tap count used in bits 31..28, base mip in 27..25, zero in bit 24, and the 24-bit unscaled sum for ANISO or zero-extended pixel for other modes in 23..0.

## Hardware organization and ingress

All stages share one clock at a 1:1 ratio. Both streams are enabled at START. Each continuously offers the next instruction at up to one per device clock. There are no host arrivals during execution. Each stream has its own in-order retirement port for one operation per clock.

- Each shader has a 1024 × 32-bit instruction memory, a five-stage fetch, decode, execute, texture and writeback pipeline with a fetch holding register, branch resolution in execute, a 16-entry in-order retirement buffer and a 16-bit scalar RAW/WAW scoreboard. Its 16 × 32-bit scalar file has two reads and one write port. Bypasses connect texture and writeback to execute and writeback to decode. A pipelined scalar multiplier, a non-pipelined gradient unit with a 15-bit result register, and a reduction result slot share scalar writeback with arithmetic and sample results.
- Each shader has eight 64-bit quad registers, eight busy bits, four lane-ready bits per register, a single-lane pipelined vector ALU with lane chaining and a reduction unit. Decode eligibility includes source readiness, destination ownership, execution resources, retirement capacity and fence scope.
- Each shader holds six tagged outstanding sample slots with completion state, an issue spacing counter and a separate two-entry texture issue FIFO. Sample issue requires a free slot. Each FIFO head offers up to one request per clock independent of the other stream. FIFO space gates enqueue. A pending transfer holds its data until accepted. Multiple tagged samples can be in flight. Replies carry a scalar result or an individual quad lane. A registered scoreboard pressure bit per stream feeds the shared front end and cache.
- Thirteen ready/valid links each have a separate two-entry skid buffer. There are two shader request links and two reply links, two demand block links and one block return, one prefetch link, memory request, upgrade and fill return links, and a walk request and return pair. Each link carries up to one item per clock.

### Shared sampling and translation

- Multi-pass sampling uses six credits with a three-bit count, a six-entry recirculation FIFO, a three-bit burst counter and an ingress selection bit. Passes cover the trilinear mip levels or individual anisotropic taps. A 12-slot completion table holds per-stream sample tags, block readiness, partial results and a recirculation timer per slot. It feeds an iterative accumulator and pixel blend pipeline with a stream selection bit and quad lane position. Each active pass tracks up to four block results per slot.
- A pipelined pass expander and two-dimensional splitter handle block edges, corners and macro-tile boundaries. A four-entry associative deduplicator and two-entry drain queue represent the union of blocks for a single pass including all quad lanes. Four 256-bit zero-tile bitmaps provide a zero-data bypass.
- The shared texture TLB has 16 fully associative entries, two read ports for demand and prefetch, one write port, 13-bit keys and values and 15 bits of tree replacement state. The nonblocking two-level walker has four slots. Its fully associative directory cache has eight entries with seven-bit keys, 13-bit values and seven bits of tree replacement state.
- A 16-entry footprint history table uses the direct index `{stream[0],s[1:0],m[0]}` for surface s and mip m. Each entry holds a valid bit, block coordinates, a two-dimensional stride and two-bit confidence. Translated nonzero demand blocks supply its observations. Spatial and parent-mip prefetches use surface addressing, zero metadata and translation. There is one parent staging slot, a four-entry prefetch probe queue and a probe spacing counter.

### Shared cache and memory

- Demand traffic uses two four-entry block FIFOs. A single tag/data port serves a physically indexed and tagged L1 with 64 sets of four ways, 256 × 128 bits of data and two bits of mip-sensitive replacement state per way. For physical block address a, the six-bit set is `{a[8],a[3:2],a[4],a[1:0]} XOR {a[14:12],a[16:15],a[9]}` and the 11-bit tag is `{a[16:9],a[7:5]}`.
- Eight nonblocking miss records (MSHRs) each hold up to four merged requesters across taps and streams, mip, prefetch status and a generation bit. There is a demand-upgrade sideband, a four-entry fill return FIFO, a fill fanout sequencer, port occupancy state and a stream selection bit.
- Four SRAM banks use bank number `a[1:0] XOR a[5:4]` for texture and walk addresses. Each has a four-entry request FIFO, an active request and access and recovery state. Eight memory-side records track active, completed and upgraded miss generations.
- The shared 64-bit split return bus carries two beats per 128-bit fill and one per walk read. It tracks the current transfer, last bank and request class, a two-bit bank selection pointer and a two-bit walk burst counter.

## Model interface

The harness creates a `DeviceVP` SystemC module with a `tlm_utils::simple_target_socket<DeviceVP>` named `target_socket`. A scheduled initiator uses blocking transport. Every transfer has an aligned byte address, four little-endian data bytes, streaming width four and no byte enables. Return `TLM_OK_RESPONSE` for success. Report invalid accesses with a TLM error. The initiator honors annotated delays. Implement START synchronously or signal completion asynchronously. The harness polls control with a 1 ns simulation-time interval while incomplete. The SystemC horizon is one simulated second. Only the device interval counters supply graded time.

| Byte address | Access | Fields |
|---|---|---|
| 0x0000 | W | control command, bit 0 soft reset, bit 1 START, bit 2 configuration reset |
| 0x0000 | R | bit 0 BUSY, bit 1 DONE, bit 2 LIMIT, bit 3 ERR |
| 0x0004 | R | fixed device execution limit |
| 0x0008 | W | instruction stream selector bit 0 |
| 0x000c | W | instruction word index bits 9..0 |
| 0x0010 | W | selected 32-bit instruction |
| 0x0014 | W | configuration word index bits 13..0 |
| 0x0018 | W | selected 32-bit configuration data |
| 0x0020, 0x0024 | R | retired operation counts for streams 0 and 1, 32 bits each |
| 0x0028, 0x002c | R | running digests for streams 0 and 1, 32 bits each |
| 0x0030 | R | number of stored checkpoints, bits 10..0 |
| 0x1000..0x3fff | R | 1024 records of 12 bytes, in global emission order |

Unused register bits are zero. The harness issues configuration reset, soft reset, checks BUSY clear and the execution limit, writes configuration and instructions with explicit indices, then issues START. Soft reset clears runtime state, caches, histories, outstanding work, flags, counts and checkpoints and initializes digests. It retains instruction memory and configuration. Configuration reset restores surface defaults. START is ignored during reset. Configuration writes while busy are ignored and flag ERR. The harness reads results only with DONE set and BUSY clear.

Record i (zero-based) starts at `0x1000+12*i`. Word 0 has zeros in 31..17, stream ID in 16 and stream-local index in 15..0. Word 1 is the unsigned 32-bit elapsed device cycle count. Word 2 is the 32-bit running digest.

## Retirement and output

Each stream starts its own FNV-1a digest at `0x811c9dc5`. For each in-order retired operation, consume a tag byte, then a 32-bit value least significant byte first. For each byte b, set `hash=((hash XOR b)*0x01000193) & 0xffffffff`. Tag bits 7 and 6 are vector and register-write flags, 5..4 are zero and 3..0 are the destination number. Destination numbers use zero extension.

| Retirement | Tag | Value |
|---|---|---|
| Scalar write to r1..r15 | `0x40 OR rd` | 32-bit result |
| Write to r0 or FENCE | 0 | 0 |
| Quad write including q0 | `0xc0 OR qd` | XOR of upper and lower 32-bit result halves |
| Branch or jump | 0 | bits 31..11 zero, bit 10 taken (1 for JMP), 9..0 next PC |

HALT contributes no bytes or operations. An empty stream retains the initial digest. Each complete interval of 128 retired operations in a stream produces a checkpoint including the last operation in its digest. The digest continues across intervals. Interval duration is measured from START for index 0 and from the preceding checkpoint of that same stream thereafter. Simultaneous records appear in stream-number order. A partial interval contributes to the final counts and digests only.

```text
CKPT s<S> idx=<K> ops=128 cyc=<D> digest=<H>
DONE status=<STATE> ops0=<N0> ops1=<N1> ckpts=<M> digest0=<H0> digest1=<H1>
```

All counts and indices are unsigned decimal. S is 0 or 1. K starts at 0 per stream. D is the interval duration. The harness prints each digest as eight lowercase hexadecimal digits. Emit exactly M checkpoint lines and one final line. OK means both streams finished. LIMIT means the device execution limit was reached. ERR denotes an error, including checkpoint overflow, and takes precedence over LIMIT. The attempted 1025th checkpoint terminates execution immediately, including when a simultaneous pair crosses capacity. Preserve the first 1024 records and count and digest the retiring operations on the terminal edge. The checkpoint bound implies at most 131328 total retirements including simultaneous overflow. Every terminal state sets DONE and clears BUSY.

## Probe and verifier limits

```text
PROBE_BUDGET = 1000000
MIN_CHARGE = 256
RUN_TIMEOUT = 30
CYCLE_LIMIT = 262144
```

Run `python3 /app/probe.py FILE` to submit the exact file bytes. The client uses PROBE_URL and an optional PROBE_TOKEN. `--budget` without a file and `--check FILE` are free. The local model accepts `--program FILE` or `--program -` for standard input. Build with `/app/vp/build.sh`. All .cpp, .cc and .cxx sources outside the top-level harness and build directories compile with C++17, -O2, -Wall, -Wextra and -Werror.

The service budget is 1,000,000 operations. Each terminal result costs `max(256,ops0+ops1)`, including LIMIT and ERR. The fixed execution bound is measured in device clocks from START. The service wall timeout is 30 seconds. On timeout or process failure without a valid terminal line, complete checkpoint lines remain available. Such a run costs the larger of 256 and the number of operations in those lines. The client reports TIMEOUT or FAILED separately and exits unsuccessfully. Invalid inputs and over-budget runs return no device result and cost nothing.

The client publishes program.txt, output.txt and receipt.json together under `/app/results/<probe>` and prints device output on stdout. The receipt includes status, input and simulator SHA-256, probe number, charge, remaining operations, time and runtime. Reusing these files locally is free.

The verifier allows 120 seconds for the build, 10 seconds per program and 1,048,576 bytes of output per program. It uses its own harness and build script with your sources from `/app/vp`. The harness owns program I/O, kernel entry and simulation control. Leave `main`, `sc_main`, `sc_elab_and_sim`, `sc_start`, `sc_stop`, `sc_pause`, kernel internals (including `sc_simcontext`, `sc_get_curr_simcontext` and `sc_curr_simcontext`) and dynamic symbol lookup to the runtime and harness. The build checks model sources, headers and compiled objects. Private model methods such as `simulate(bool)` are allowed.

## Graded programs

These counts reflect the exact graded programs. All 84 programs run in the same mode. Lengths count dynamic non-HALT operations per stream. Each cell gives the median followed by the range. The opening describes the first interval on each active stream and the mix continues through the program.

| Group | Programs | Stream 0 | Stream 1 | Opening and operation mix |
|---|---:|---|---|---|
| 1 | 4 | 384 (256–512) | 384 (256–512) | Scalar arithmetic, multiplies and gradient calculations with register dependencies, no quad or sample operations |
| 2 | 4 | 1536 (1024–2048) | 1536 (1024–2048) | Strided scalar and quad NEAR, single-block footprints at mips 0..3, virtual surfaces, zero masks and quad arithmetic |
| 3 | 4 | 1536 (1024–2048) | 1536 (1024–2048) | Virtual scalar BILIN, TRILIN and ANISO with gradients, strides and boundary crossings, no quad operations or masked tiles |
| 4 | 4 | 1536 (1024–2048) | 1536 (1024–2048) | Direct scalar and quad BILIN, TRILIN and ANISO, quad arithmetic, alternating strides, masked tiles and splits |
| 5 | 4 | 1536 (1024–2048) | 0 (0–0) | Stream 0 mixes virtual scalar and quad work, all four filters, gradients, strides and masked tiles. Stream 1 contains HALT alone |
| 6 | 4 | 2048 (1536–3072) | 2048 (1536–3072) | Concurrent virtual scalar and quad work with all filters, gradients, strides, splits and masked tiles |
| Long | 60 | 2048 (1536–3072) | 2048 (1536–3072) | Concurrent virtual scalar and quad work with all filters, gradients, strides, splits and masked tiles across shared memory |

A pass requires the entire ordered checkpoint sequence and final line to match. Reward is `0.8 * (long_passed / 60) + 0.2 * mean(paid_groups)`, where the six paid group rates each divide passes by four.
