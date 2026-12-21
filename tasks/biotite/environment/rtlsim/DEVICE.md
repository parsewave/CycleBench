# Dual-stream sparse vector device

## Function

The device accepts two CSR streams. A `SPMV` row computes
`acc += val * x[col]` modulo 2^32 and stores `acc` in `y[dst_addr]` on the
last entry. A `CONST_MAC` row uses the signed 17-bit immediate in place of
`x[col]`. An `UPD` entry atomically computes `x[col] + val` modulo 2^32 and
stores it back. `UPD` destinations are zero. Empty `SPMV` and `CONST_MAC`
rows write zero. A zero-valued entry skips its data access and retires zero,
except that a row-final zero entry retires the accumulated row value and writes
that value. An empty row also writes zero.

Uninitialized data words read as zero. Each stream digest starts at zero after
reset or start. For every retired operation, digest is `rotl32(digest,5) XOR
result`. The result is zero for an empty row, a non-final zero skip, or a zero
`UPD`; it is the new word for a nonzero `UPD`, the product for a non-final
`SPMV` or `CONST_MAC`, and the row accumulator for a final entry. Arithmetic
wraps modulo 2^32.

The core clock is 100 MHz. The memory-command clock has a 1:1 tick ratio with
the core clock. Reported durations are core-clock cycles per checkpoint
interval.

## Transfer protocol and memory map

The target implements TLM-2.0 blocking transport. Transfers are aligned,
four-byte, little-endian accesses with no byte enables. Invalid size,
alignment, byte enables, streaming width, or address returns
`TLM_ADDRESS_ERROR_RESPONSE`. A preload write while `REG_STATUS.busy` is set
returns `TLM_COMMAND_ERROR_RESPONSE`.

| Address | Access | Meaning |
|---|---|---|
| `0x00000000..0x0007ffff` | read/write | 131072-word data memory, four banks |
| `0x00080000..0x00087fff` | read/write | stream 0 CSR SRAM, 4096 entries by 64 bits |
| `0x00088000..0x0008ffff` | read/write | stream 1 CSR SRAM, 4096 entries by 64 bits |
| `0x00100000` | write | `REG_CTRL`, bit 0 `START`, bit 1 `SOFT_RESET` |
| `0x00100004` | read | `REG_STATUS`, busy, done, error, and checkpoint count |
| `0x00100008..0x0010001c` | read/write | stream row-base, row-count, and entry-base registers |
| `0x00100020..0x00100028` | read | stream 0 digest, stream 1 digest, total operations |
| `0x00100030` | read | `CKPT_POP` |
| `0x00100034..0x0010003c` | read | popped duration and stream digests |

The six configuration registers are ordered `S0_ROW_BASE`, `S0_NUM_ROWS`,
`S0_ENT_BASE`, `S1_ROW_BASE`, `S1_NUM_ROWS`, and `S1_ENT_BASE`.
`REG_STATUS[0]` is busy, `[1]` is done, `[2]` is error, and `[23:8]` is the
number of queued checkpoint records. Digest and operation outputs remain
latched after completion. `SOFT_RESET` clears execution state and checkpoint
shadows. External reset clears data and CSR memories. A start clears execution
state while preserving preloaded memories. Completion waits for both streams
and pending store and write-back state.
Writing `REG_CTRL` bit 0 (`START`) runs synchronously inside the target `b_transport` call through `DONE`; the call advances its annotated delay by `total_cycles * 10 ns` (`sc_time += total_cycles * 10 ns`).

A row header at `row_base+r` has `ent_off` relative to `ent_base`; its low word `{13'b0,mode[1:0],dst_addr[16:0]}`
and high word `{ent_off[15:0],nnz[15:0]}`. Modes are `0=SPMV`, `1=UPD`, and
`2=CONST_MAC`. An entry at `ent_base+k` has low word
`{10'b0,row_tag[4:0],col_or_imm[16:0]}` and high word `val[31:0]`. Each CSR
SRAM uses two consecutive 32-bit words for one 64-bit entry.

Data word addresses use `addr[16:2]` as the cache line address, with
`addr[1:0]` selecting a word. The line address uses bits `[4:0]` for the 32
cache sets and bits `[14:5]` for the tag. DRAM addresses use
`{bank[16:15],row[14:8],column[7:0]}`.

## Ingress and response contract

There are two requesters, one per stream. Each may offer at most one complete
entry per core edge starting with the first active edge. A refused offer keeps
valid and payload unchanged until accepted. Accepted offers consume requester
scoreboard credit. Each private entry FIFO and eight-entry in-order ROB must
have room before dispatch. The shared gather service has eight resident slots
and sixteen requester ROB credits. With two free resident slots both requesters
may be accepted, with one free slot at most one is accepted, and with none
both are backpressured. Responses retain stream and ROB identity through
retirement.

## Persistent state structures

| Structure | Public size |
|---|---|
| Data memory | 131072 32-bit words, four banks, 128 rows per bank, 256 words per row |
| CSR memories | Two private 4096-entry by 64-bit SRAMs |
| Checkpoint FIFO | 128 interval records and three 32-bit shadow words per record |
| Per-stream front end | 8-entry CSR FIFO, 8-entry in-order gather ROB, row accumulator, operand-dependent iterative multiplier, 4-entry forwarding/snoop store buffer |
| Gather service | 8 entries, cross-stream line-coalescing state, arrival-order state, per-entry age state, recent-line state, two starvation counters, admission and grant state |
| Vector cache | Shared 32-set, 4-way, 4-word-line write-back cache with valid, dirty, owner, and replacement state |
| Miss tracking | Four MSHRs, each with four words of data and up to four merged waiters |
| Eviction storage | Four-entry fully associative victim buffer and four-entry write-back buffer |
| Stride tracking | Eight training rows, 32 per-set marks, four reservation slots, and a 0..7 debt state |
| Memory scheduling | Four-bank open-row scheduler, eight-entry request window, per-bank row and age state, idle state, refresh phase and debt state |
| DRAM clients | Four sources for miss fills, write-back traffic, stream 0 stores, and stream 1 stores |

An all-bank refresh event exists in the memory scheduler. The public contract
does not specify scheduler order, replacement choice, thresholds, watermarks,
wait ties, or timing parameters.

## Probe grammar

Probe text is ASCII and line-oriented. `#` starts a comment. Integer fields
accept decimal or `0x` hexadecimal syntax, and signed fields accept a leading
sign.

```text
VEC <addr> <val32>
VEC_SEQ <addr> <count> <seed> <step>
STREAM <0|1>
ROW <SPMV|UPD|CONST_MAC> <dst_addr>
NZ <col_or_imm> <val32> [row_tag]
```

`VEC` writes one data word. `VEC_SEQ` writes consecutive words using wrapping
32-bit arithmetic. `STREAM` selects a CSR memory. `ROW` starts a row and `NZ`
appends an entry. For `SPMV` and `UPD`, the operand is a non-negative data-word
address. For `CONST_MAC`, it is a signed 17-bit immediate. The optional row
tag is in `0..31` and defaults to zero.

Legal bounds are `0 <= addr < 0x20000`, `count > 0`,
`0 <= col < 0x20000`, `-65536 <= imm <= 65535`, `0 <= row_tag <= 31`, and
`-0x80000000 <= val32 < 0x100000000`. `seed` and `step` use signed 32-bit
input bounds and wrap on generation. Stream 0 has at least one row. Stream 1
may have no rows. For each stream, `num_rows + total_nnz <= 4096`. The
combined operation count is 128 through 3072 and divisible by 128. An
operation count is `total_nnz + empty_rows` for each stream.

The parser rejects non-ASCII text, unknown commands, missing or extra fields,
malformed integers, invalid modes, `ROW` before `STREAM`, `NZ` before `ROW`,
out-of-range fields, CSR overflow, empty `UPD` rows, and operation counts
outside the stated bounds. `IDLE`, `WAIT`, explicit checkpoint commands, and
host writes during an active run are not grammar operations.

## Output

A checkpoint is queued whenever the combined retired-operation count reaches a
128-operation boundary. Reading `CKPT_POP` first pops the oldest record into
the three shadow registers. Read the duration shadow, stream 0 digest shadow,
and stream 1 digest shadow in that order. The index `<k>` is zero-based and
hexadecimal digests are eight lowercase hexadecimal digits.

```text
CKPT <k> <delta_cycles> <digest_s0_hex8> <digest_s1_hex8>
DONE <total_ops> <final_digest_s0_hex8> <final_digest_s1_hex8>
```

There is one duration per complete interval. Partial intervals, an error,
timeout, output-limit result, or incomplete drain is rejected.

## Hidden set and graded-set shape

There are 88 programs and 1232 intervals in five paid groups. All use one
normal mode. Operation counts and opening forms are public; individual
program text is withheld. These counts describe the exact graded programs.

| Group | Programs | Operations (median; range) | Intervals (median; total) | Mix SPMV/CONST_MAC/UPD/zero/empty | Opening interval form |
|---|---:|---|---:|---|---|
| `mac_iter` | 6 | 256; 256..256 | 2; 12 | 0/100/0/0/0% | One 128-NNZ `CONST_MAC` row per stream with nonzero values |
| `skip_store_fwd` | 6 | 512; 512..512 | 4; 24 | 25/55/0/15/5% | Small `CONST_MAC` and empty rows to two banks, followed by `SPMV` reads of buffered destinations |
| `gather_mshr_vb` | 8 | 768; 768..768 | 6; 48 | 100/0/0/0/0% | Nonzero `SPMV` rows with shared lines and disjoint destination lines |
| `upd_wbb_prefetch` | 8 | 1280; 1024..1536 | 10; 80 | 70/0/30/0/0% | Strided `SPMV` traffic interleaved with dirtying `UPD` rows |
| `full_long` | 60 | 2304; 1536..3072 | 18; 1068 | 50/10/20/15/5% | Dense mixed rows using all four banks, cache lines, updates, zeros, empty rows, and varied access patterns |

The budget is 600000 operations, with a minimum charge of 128 operations per
accepted probe. The reward is exactly `0.8 * long + 0.2 * mean(paid_groups)`.
`long` is the exact-full count for `full_long` divided by 60. Each paid-group
score is its exact matched checkpoint count divided by the published interval
total, and matching final completion digests are required.

## Runtime limits

| Limit | Value |
|---|---:|
| `budget_ops` | 600000 |
| `minimum_charge` | 128 |
| `max_total_ops` | 3072 |
| `run_timeout_seconds` | 120 |
| `build_seconds` | 300 |
| `max_bytes` | 1048576 |
| `default_cycle_limit` | 2000000 |
