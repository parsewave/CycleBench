# Dual convolution engine

Two tile engines numbered 0 and 1 process signed byte vectors. Engine 2 transfers rectangular blocks of lines. All three share one clock and one byte address space. The only execution mode is concurrent operation. There are no unpaid modes. The result is a sequence of interval durations and accumulated checksums, followed by totals through final drain.

## Programs and admission

An input is 1 to 4194304 bytes of ASCII. Use LF or CRLF, with an optional final newline. Each line contains at most 65536 bytes excluding its terminator, including any comment. Printable ASCII and horizontal tabs are legal. A `#` starts a comment. Blank lines are ignored. Separate fields with spaces or tabs. Keywords are case sensitive. Integers are unsigned 32-bit decimal (including leading zeros) or hexadecimal with `0x` or `0X`. Data words of `MEM_WORD` are always hexadecimal with optional prefix. Signs, separators within numbers, and trailing fields outside the grammar are invalid.

Zero or more preloads come first, then at least one work descriptor. There are no scheduled offers, explicit waits, live host writes or user checkpoints. Any subset of engines may be active. A malformed line, missing field, unknown option, bound violation, address conflict or incomplete input rejects the program before execution.

```text
MEM_FILL addr n_words seed zero_pct
MEM_PAT addr n_vecs format seed zero_pct
MEM_IDX addr n_indices seed max_off zero_pct
MEM_WORD addr word [word ...]
TILE eng act wt idx out h w k ch_grp act_row_stride_w out_stride_w wt_fmt act_mode wt_reuse bypass acc_mode post
DMA src dst lines_per_row rows src_row_stride_lines dst_row_stride_lines
```

All ranges are inclusive. Preload addresses are word aligned. Counts are positive. At most 65536 preload directives may generate at most 16777216 items in total (sum of the three named counts) and write at most 16777216 bytes including raw words, repeated writes and padding. Each write must fit memory. Later preloads replace earlier bytes. All descriptor addresses, including unused `idx`, are 32-byte aligned and in memory.

| TILE field | Legal values |
|---|---|
| eng | 0 or 1 |
| h, w | 4–32 each |
| k | 1–16 |
| ch_grp | 0–63 |
| act_row_stride_w, out_stride_w | 4–256 and 1–64 respectively, in words |
| wt_fmt, act_mode | DENSE or COMP, STRIDED or GATHER |
| wt_reuse, bypass | 0 or 1 each |
| acc_mode, post | ACC or DIRECT, PASS or RELU or QUANT |

Each tile uses `h*w*k` tap operations, at least 128. Each engine accepts up to 64 tiles and 8192 tap operations, for at most 16384 across both. COMP with reuse requires `k <= 8`. DIRECT requires PASS.

For DMA, `lines_per_row` and `rows` are each 1–16 and their product must be at least 16. Both row strides are 1–64 lines. At most 32 descriptors transfer at most 8192 words total. Each line is 32 bytes or eight words.

## Memory and reset

Memory is 16 MiB, initially zero. All multibyte values use little-endian order.

| Byte range | Use |
|---|---|
| 0x000000–0x000fff | Local tile inputs and DIRECT outputs |
| 0x001000–0x001fff | Local inputs and DMA destinations |
| 0x002000–0x00ffff | Backing SRAM for tile inputs and ACC outputs |
| 0x010000–0xffffff | External tile inputs, ACC outputs and DMA sources. DMA destinations are restricted to 0x800000–0xffffff here. |

Every descriptor operand stays within its base window, including row strides, actual gathered addresses and compressed input padding. Inputs may overlap. The words used as destinations must be disjoint from all input words and from one another across the program. Successive DIRECT tiles of the same engine may reuse that engine's local output words. Counts for an odd number of indices include the word containing the final index. For COMP reserve the occupied stream rounded up to a line plus two more readable lines in the same window. No address arithmetic wraps.

Reset clears all queues, in-flight work, valid bits, page and replacement state, counters, activity state, sleep state and checkpoint history. Each engine starts with an empty checksum stream. Each tile engine starts with codebook epoch zero and the palette below. Preloads and descriptors are delivered after reset. Checkpoints change no processing state.

## Preload generation and packed weights

Every generating directive has its own unsigned 32-bit state `x` initialized to its seed, substituting `0x9e3779b9` for zero. A draw successively applies `x ^= x << 13`, `x ^= x >> 17`, `x ^= x << 5`, truncating after each operation, and returns the new state. Right shifts are logical. Use `zero_pct` in 0–100. A draw `r` is selected when `r % 100 < zero_pct`.

* MEM_FILL emits four signed bytes per word, low lane first, with one draw per byte. Selected draws yield zero. Otherwise compute `((r >> 8) % 31) - 15`, replacing a zero result by +1.
* MEM_IDX uses one draw per 16-bit index. Selected draws yield `0xffff`, others yield `(r >> 8) % (max_off + 1)` with `max_off` in 1–4095. Pack two indices per word, low half first, and zero-pad to a multiple of 32 bytes.
* MEM_WORD writes the supplied 32-bit words consecutively with no padding.
* MEM_PAT encodes `n_vecs` four-byte vectors. It starts with a private copy of the reset palette, reload pointer zero and no pending zeros. It does not initialize the engines' palettes.

The reset palette in index order is `[0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6,7,-7,8]`. Append packed fields in the order shown, least significant bit first within each field, starting at bit zero of the first byte. Values in the tag column are the numeric low two bits. Packets have no intervening alignment. Signed bytes use two's complement.

| Packet | Tag | Following fields and meaning |
|---|---|---|
| DENSE4 | 00 | Four 8-bit lane values in lane order |
| ZRUN | 01 | Four-bit run length minus one, representing 1–16 zero vectors |
| PAL4 | 10 | One zero bit, then four 4-bit palette indices in lane order |
| PAL_RELOAD | 10 | One set bit, 4-bit base, then four bytes replacing consecutive palette entries modulo 16. Produces no vector. |
| SBM4 | 11 | Four-bit mask with bit i for lane i, then one byte per set bit in ascending lane order. Other lanes are zero. |

MEM_PAT uses the following generation order for zero-based vector index i.

1. Before each positive multiple of 32 in PAL4 format or 64 in MIXED format, flush any pending run and emit PAL_RELOAD at the current pointer. Draw four times, using `((r >> 8) % 31) - 15` without zero replacement. Update the private palette and advance the pointer by four modulo 16.
2. Draw once per lane in ascending order. For PAL4, use the lowest index of a zero entry for a selected draw, falling back to index zero if none exists. Use `(r >> 8) & 15` otherwise. For all other formats use the MEM_FILL byte rule.
3. DENSE4, PAL4 and SBM4 formats emit their named packets. In ZRUN and MIXED accumulate whole all-zero vectors, flushing a run at length 16 or before any other packet. Each flush of a nonempty run emits one ZRUN and clears it. For nonzero vectors ZRUN uses DENSE4. MIXED uses PAL4 if every lane value is in the palette (lowest matching indices), otherwise SBM4 for at most two nonzero lanes, otherwise DENSE4.
4. After the last vector flush the remaining run and zero-pad the stream to a multiple of 32 bytes.

## Execution

The harness preloads independent, non-fall-through descriptor FIFOs of 64 × 256 bits per tile engine and 32 × 160 bits for DMA. It writes one complete descriptor per transaction in file order with no simulated time between offers. Admission uses FIFO space, with capacity checked before START. At START each nonempty engine presents its head independently. In operation each engine can offer one head per clock, holding it until accepted by its descriptor sequencer. An engine works in FIFO order with one current descriptor. There is no host scoreboard or cross-engine barrier between descriptors. Internal requests use ready/valid transfers and occupied slots account for in-flight work. The host supplies no further traffic.

For each TILE visit rows r, columns c and taps t in increasing nested order, all zero-based. Let `p = r*w+c` and `j = p*k+t`. The two operands are four signed 8-bit lanes each.

* STRIDED reads the activation word at `act + 4*(r*act_row_stride_w + c*k + t)`. It ignores idx.
* GATHER reads a 16-bit index at `idx + 2*j`. A value of `0xffff` supplies an all-zero word without an activation fetch. Otherwise read `act + 4*(r*act_row_stride_w + (index & 0xfff))`.
* DENSE reads the weight word at `wt + 4*(wt_reuse ? t : j)`. COMP decodes from bit zero at wt using the packet table. Consume k vectors for reuse or `h*w*k` otherwise. Truncate a final run to the remaining count. Ignore padding. With reuse, every pixel uses the first pixel's kernel. Reloads update the engine palette in stream order, including for immediately following packet references, and increment the epoch modulo 16. The palette and epoch persist across descriptors on that engine.
* Each pixel starts at zero. Sum the four signed lane products for each tap and accumulate across all k taps with 32-bit wrap. Skipped products contribute zero. No previous output memory enters the sum.
* PASS writes the accumulated bits. For the other modes add `(ch_grp XOR 0x15) - 32` to the signed accumulator to obtain s. RELU returns zero for negative s and `s >> 2` otherwise. QUANT further limits that result to 255. Write the 32-bit result to `out + 4*p*out_stride_w`.

DMA copies line l of row r from `src + 32*(r*src_row_stride_lines + l)` to `dst + 32*(r*dst_row_stride_lines + l)`. Both indices start at zero. The commit stream follows descriptor, row, then line order.

## Datapath and retained state

**Inputs and arithmetic per tile engine.** One shared read port arbitrates activation, weight and index requests. STRIDED has a four-entry activation line reorder buffer. DENSE has a two-entry weight line reorder buffer. Each holds 256-bit lines. A same-pixel zero-skip scanner examines two taps. A compactor selects lanes with both operands nonzero. A two-stage, two-lane signed byte multiply-accumulate array tracks partial beats, first nonzero and pixel completion, including all-zero pixels. State includes row, column, tap, a skip-run counter and a private 32-bit DIRECT accumulator.

**Gather per engine.** A two-entry index line reorder buffer holds 16 halfwords per line. A four-entry coalescing table holds line address, ready state, data and a reference count for up to eight merged taps per slot. A 16-entry assembly FIFO restores tap order using a zero flag, slot and word selector. Index inspection and assembly are two taps wide.

**Compression and reuse per engine.** The compressed stream decoder has a circular 768-bit buffer in three 256-bit segments, a two-slot out-of-order refill buffer, segment alignment and bit position state, a remaining vector count and a four-word decoded queue with two output ports. It tracks the remaining zero run, mask and byte count for sparse unpacking. The 16 × 8-bit palette has a background write pipeline for four bytes with base and phase, per-entry busy bits and a four-bit epoch. Each reuse-enabled kernel can occupy one of four fully associative eight-word loop buffer slots. Tags contain wt, k, format and the compressed palette epoch where applicable. Slots have recency state. Capture tracks valid words and reloads. Dense taps beyond eight use the weight input stream. Replay supplies captured words directly. Descriptor changes drain outstanding reads, decoder writes and arithmetic, clear stream-local buffers and retain loop and palette state.

**Shared input memory.** The 8 KiB local store has two single-port banks of 128 × 256 bits selected by address bit 5, shared by both tile reads, both DIRECT writes and local DMA writes. For addresses at or above 0x2000, tile reads with bypass zero use an 8 KiB read-only cache of 64 sets × four ways × 32 bytes. Offset is [4:0], set [10:5], tag [23:11]. Two physical banks use set parity. Each bank has one blocking miss controller tracking address, engine and gather origin, plus a two-entry 26-bit miss request skid buffer toward external memory. Each line has a valid bit, two-bit replacement state, an owner and sticky sharing state. Gather origin and sharing feed replacement. Bypass routes reads to backing or external memory directly. Output writes and DMA do not allocate cache lines.

**Shared accumulation.** Each tile has a two-entry 74-bit skid buffer into the ACC path. The accumulator SRAM contains four single-port banks of eight 32-bit words each. Slot number is `16*eng + (p & 15)`, with low two bits selecting bank and upper three selecting row. Each bank has a two-stage read-modify-write path. Completed values enter a 24-entry 72-bit FIFO with pixel, destination, zero, tap-count and postprocessing metadata. All-zero pixels have a separate completion path. State includes a 32-bit pending-drain mask for slot reuse, per-engine last-tap reservations and upstream and commit counts, occupancy hysteresis, admission phase and a shared urgency flag feeding completion, chaining, DMA and memory arbitration. A periodic parity scrubber shares the bank ports, with a bank/row cursor, dirty bit per slot, interval, deferral and busy counters and a preemption flag. It performs clean verification or dirty read/check/writeback.

**Vector output.** Each tile's four-word chaining buffer collects completed ACC pixels from the FIFO. It tracks line, group, post mode, count, age and per-word position, tap count and checksum snapshot. Context changes, age, urgency and drain participate in partial vector formation. A shared four-lane arithmetic unit feeds a two-entry 284-bit masked write skid buffer for backing or external memory. ACC state can span adjacent ACC descriptors. Switching to DIRECT drains that engine's pending ACC pixel commits. Direct writes use the local store.

**Mover and memory fabric.** DMA has independent read and write cursors, an eight-line 256-bit staging FIFO and bursts of up to four lines within a row. The 56 KiB backing SRAM has a single port and 1792 lines. External memory has a shared eight-entry transaction queue with a read and a write admission port, eight split tags with ordered reassembly, split setup state and a 128-byte burst boundary. Four banks each have 128 columns of 32 bytes per page (4 KiB per bank). Offset is [4:0], bank [6:5], column [13:7] and page [23:14]. Each bank tracks an open page, busy state and page-hit count. Scheduling state includes request age, page conflicts, read/write batch hysteresis, bus direction, turnaround and occupancy of the 64-bit data bus. Arbitration state is shared at each contended port, including per-bank access, pixel completion, vector issue and fabric admission.

**Activity and retention.** A shared ten-bit activity accumulator integrates active nonzero lanes of both arrays and vector processing with passive cooling. It feeds two hysteretic throttle tiers with phase state controlling arithmetic and vector enables. Each tile arithmetic array, each cache bank and each external bank has its own inactivity counter, retention state and wake sequencer. External bank sleep closes its open page. These states persist across descriptors and checkpoints.

## Retirement and records

A DIRECT pixel retires on local write acceptance. An ACC pixel retires on vector commit into the write skid buffer. Process pixels within a vector in pixel order. Each retired pixel adds its full k to the tile's tap count. Each DMA destination line commit adds eight words to the mover count. Counts are 14 bits per engine and span descriptors.

Each engine has an independent CRC-32 stream. Start with state `0xffffffff`, XOR each successive byte into its low byte, then repeat eight times, replacing state by `(state >> 1) XOR ((state & 1) ? 0xedb88320 : 0)` using unsigned 32-bit state. This is reflected input and output with polynomial `0x04c11db7`. Report state XOR `0xffffffff` without changing the state. An empty stream reports zero. Feed every tile output word after postprocessing in pixel order, least significant byte first, including zeros and reused addresses. Feed each DMA line in ascending byte address order. Do not include addresses, masks or padding between outputs.

```text
CKPT eng idx delta_cycles crc32_hex
DONE total_cycles ops_e0 ops_e1 words_dma crc0_hex crc1_hex crc_dma_hex
```

Fields other than CRCs are unsigned decimal. CRCs are eight hexadecimal digits without a prefix. Emit one record per line, single spaces and LF. A checkpoint occurs when an engine's cumulative count crosses or reaches a new multiple of 128. Its idx is the multiple number starting at 1 per engine. Include the crossing pixel or line in the CRC snapshot, excluding any later pixel of the same vector. A single commit crosses at most one boundary per engine. Use the difference between this commit's clock count and that engine's preceding checkpoint clock count, with initial origin at START. Count completed clocks after START. Records are chronological, with simultaneous records in increasing engine number. No partial checkpoint is emitted.

DONE includes partial tails in all counts and CRCs. Its total includes final drain of descriptors, reorder and decode state, gather and arithmetic, accumulator and vector work, write skids, DMA data, cache misses, backing SRAM, fabric queues, split tags, bus transfers and bank service timers. Quiescent sleep and scrub timers do not extend the run. There is no final reset or cache flush before the result.

## Model transport

The harness binds one initiator to `DeviceVp::target_sock`, a `tlm_utils::simple_target_socket<DeviceVp>`. Implement blocking transport. Payloads are little-endian, without byte enables, streaming width equal to length. Return `TLM_OK_RESPONSE` for valid transfers. All offsets in this table are hexadecimal byte offsets and all fields are 32-bit words unless noted.

| Address | Access | Payload |
|---|---|---|
| 0x00000000–0x00ffffff | write | One preload's generated bytes, including any padding |
| 0x10000000 | write 4 bytes | Control, bit 1 RESET or bit 0 START |
| 0x10000004 | write 4 bytes | Maximum device cycles, zero selects the simulation cap |
| 0x10000020, 0x10000040 | write 32 bytes | Tile descriptor for engine 0 or 1 |
| 0x10000060 | write 20 bytes | DMA descriptor |
| 0x10000100 | read 48 bytes | Result block |
| 0x10001000 + 16*n | read 16 bytes | Checkpoint n in emission order, n from zero through count minus one, up to 192 records |

Tile offsets +00, +04, +08 and +0c carry act, wt, idx and out. Offset +10 carries `(h<<24) | (w<<16) | (k<<8) | ch_grp`. Offset +14 carries `(out_stride_w<<16) | act_row_stride_w`. At +18, bits 0 through 4 respectively indicate COMP, GATHER, reuse, bypass and DIRECT. Bits [6:5] encode PASS=0, RELU=1, QUANT=2. Other bits and +1c are zero.

DMA offsets +00 and +04 carry src and dst. Offset +08 carries `(rows<<16) | lines_per_row`. Offset +0c carries `(dst_row_stride_lines<<16) | src_row_stride_lines`. Offset +10 is zero.

The harness writes RESET, maximum, all preloads and descriptors, then START. Only START consumes simulation time. Its elapsed time, including the annotated transport delay honored by the initiator, must equal `sc_time(total_cycles, SC_NS)`. The harness reads the terminal block after that interval. One nanosecond represents one device clock. The graded interval durations come from the checkpoint words and the graded total from the result block. The harness checks the elapsed time against that total.

The result block contains status at +00 (bit 0 done, bit 1 timeout, exactly one set), total at +04, counts for engines 0, 1, 2 at +08 through +10, then their CRCs at +14 through +1c, checkpoint count at +20 and three zero words. Each checkpoint contains eng, idx, delta_cycles and CRC. A completed drain through the inclusive limit succeeds. A timeout reports elapsed limit, committed counts, CRCs and completed checkpoints only. It exits unsuccessfully with no DONE.

Build under `/app/vp` with `./build.sh`. Run `./device_vp --prog FILE [--max-cycles N]`. Omit the file option or use `-` for stdin. N ranges from zero through the simulation cap. The scheduled harness owns `main`, `sc_main`, `sc_elab_and_sim`, `sc_start`, `sc_stop`, `sc_pause`, `sc_initialize` and `sc_cycle`. These names and `sc_get_curr_simcontext`, `sc_simcontext`, `prepare_to_simulate`, `elaborate`, `dlopen` and `dlsym` are reserved in model sources. Do not call internal kernel simulation methods.

## Probe service and limits

Probe budget 2500000 operations.
Probe timeout 30 seconds.
Simulation cap 2000000 cycles.

Run `python3 /app/probe.py FILE` or use `-` for stdin. The client uses PROBE_URL and optional PROBE_TOKEN. The default service is `http://127.0.0.1:8790`. GET /budget (`--budget`) and GET /health (`--health`) are free. POST /run takes the raw program with a single positive Content-Length within the program byte limit. Use a bearer credential only if a token is configured.

The charge for an admitted program is `max(128, ops_e0 + ops_e1 + words_dma)` using its full descriptor counts. Admission failures, including insufficient remaining operations, cost zero. Simulation errors, interruption and timeout retain the charge. The client saves the program, output and JSON receipt atomically under `/app/results` or the directory given by `--out DIR`. It prints records to stdout and the receipt location and charge to stderr. Success requires DONE. A timeout may return complete checkpoint records through the interruption. Local runs and reuse of saved results are unlimited by the probe ledger.

The verifier allows 30 seconds per program, 180 seconds for a build and 4800 seconds for the whole grading run. Each program has a 65536-byte stdout limit. Build and execution share a verifier allocation of 4 CPUs and 4096 MiB.

## Graded workloads

These counts reflect the exact graded programs. Length is the sum of tap operations and DMA words in one program. When both tile engines run, they process equal numbers of taps. All programs use the same execution mode.

| Group | Programs | Minimum | Median | Maximum | Opening interval |
|---|---:|---:|---:|---:|---|
| G0 | 4 | 256 | 384 | 512 | tile 0 sparse local DENSE STRIDED DIRECT |
| G1 | 4 | 3072 | 4096 | 5120 | both tiles cached external DENSE STRIDED ACC and DMA |
| G2 | 4 | 3072 | 4096 | 5120 | both tiles bypassed external COMP GATHER ACC and DMA |
| G3 | 4 | 3072 | 4096 | 5120 | both tiles cached external COMP GATHER DIRECT and DMA |
| G4 | 4 | 2048 | 3072 | 4096 | both tiles sparse cached backing COMP GATHER ACC |
| G5 | 4 | 4096 | 5120 | 6144 | both tiles cached external COMP GATHER ACC and DMA |
| long | 60 | 6144 | 8192 | 10240 | both tiles cached external COMP GATHER ACC and DMA |

Operation counts below are totals over each group. Each tile column counts taps with that attribute, so columns for different attributes overlap. Reuse and bypass count taps in descriptors with the corresponding flag set. DMA counts 32-bit words.

| Group | DENSE | COMP | STRIDED | GATHER | REUSE | BYPASS | ACC | DIRECT | PASS | RELU | QUANT | DMA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G0 | 1536 | 0 | 1536 | 0 | 0 | 0 | 0 | 1536 | 1536 | 0 | 0 | 0 |
| G1 | 8192 | 0 | 8192 | 0 | 8192 | 0 | 8192 | 0 | 0 | 4096 | 4096 | 8192 |
| G2 | 0 | 7424 | 0 | 7424 | 0 | 7424 | 7424 | 0 | 0 | 0 | 7424 | 8960 |
| G3 | 0 | 8192 | 0 | 8192 | 5120 | 0 | 0 | 8192 | 8192 | 0 | 0 | 8192 |
| G4 | 0 | 12288 | 0 | 12288 | 7168 | 0 | 12288 | 0 | 0 | 5120 | 7168 | 0 |
| G5 | 1280 | 8960 | 768 | 9472 | 6400 | 1280 | 9984 | 256 | 768 | 0 | 9472 | 10240 |
| long | 53760 | 168960 | 53760 | 168960 | 142848 | 38400 | 207360 | 15360 | 38400 | 19200 | 165120 | 268800 |

The long score is the fraction of long programs passed. Each of G0 through G5 contributes its own fraction passed to the paid-group mean. The reward is `0.8 * long + 0.2 * mean(paid_groups)`.
