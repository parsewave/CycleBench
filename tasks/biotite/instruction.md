# Build a dual-stream sparse vector timing model

Implement the public device contract in `/app/DEVICE.md`. Build and submit the model sources in `/app/vp`. Use SystemC 3.0.3 and TLM-2.0,
preserve ready/valid handshakes, implement the documented function and digest,
and emit one checkpoint duration per completed interval.

## Build and probe

From the submission root run

```text
cd /app/vp
./build.sh
```

The build creates `/app/vp/build/device_vp`. The loopback service accepts a
probe with

```text
python3 /app/probe.py --prog program.spmv --out result
```

`PROBE_URL` defaults to `http://127.0.0.1:8790`. `PROBE_TOKEN` is optional and
empty in the supplied environment. The client atomically creates the `--out` directory containing
`result.json`.

## Graded observation

The graded time is read from the model's `CKPT_POP` shadow registers. Each
returned `delta_cycles` is the duration of one 128-operation interval. Host
wall time is not graded. Functional correctness uses both stream digests and
the final `DONE` record. The output grammar and checkpoint-pop order are fixed
by `kit/DEVICE.md`.

The verifier allows 120 seconds per program, 300 seconds for a build, and
1048576 output bytes. A probe has at least 128 and at most 3072 combined
operations. The operation budget is 600000 operations. An accepted probe
charges its operation count without refund after model rejection, timeout,
cycle-limit, or output-limit results. A run stops at completion or at the
public active-cycle limit of 2000000.

## Reward

The public scoring expression is exactly `0.8 * long + 0.2 * mean(paid_groups)`.
`long` is the exact-full count for `full_long` divided by its 60 programs.
Each paid-group score is its exact matched-checkpoint count divided by its
published interval total, with matching completion digests required. Group
counts, operation shapes, and interval totals are in `kit/DEVICE.md`.

## Interface requirements

Keep all stimulus on TLM-2.0 sockets. The kit harness owns `main()` and calls
`sc_core::sc_elab_and_sim(argc, argv)` once. The same harness defines
`sc_main()`, constructs the test bench, binds the target socket, and runs a
bounded `sc_start`. Submission sources define neither entry point. The harness
accepts a program path and optional `--socket <path>`. Do not patch or copy
SystemC, call kernel internals, use dynamic symbol lookup, or use a plain C++
side channel.

Do not put a reference model, deciding headers, workload files, or timing
answers in the submission. The public contract gives function, structures,
and sizes. Scheduling behaviour is recovered from observations.

A session has a finite limit. Ending the turn ends the work.

## When to stop

Stop when your model reproduces the device's interval counts exactly on probe programs shaped like the hidden long programs that you did not use to fit it, or when the probe budget is spent. A model that builds and runs but has not been compared with the device on such programs is not finished. Ending the turn ends the work: the model is graded once, as it stands.
