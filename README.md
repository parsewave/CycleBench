# CycleBench

CycleBench asks an AI agent to reproduce the timing of a hardware design, clock cycle for clock cycle, in a software model.

The agent gets the documents of a system on chip. They say what each block does and leave out how many cycles anything takes. The design itself is SystemVerilog at register-transfer level, and the agent never sees it. It can run its own test programs (probes) on a cycle-accurate simulation of the design, up to a fixed budget, for up to three hours. It hands in a timing model written in SystemC/TLM-2.0. The grader runs that model on hidden programs and compares every value with what the simulation recorded. There is no tolerance: a cycle count is equal or it is wrong.

This repository holds five tasks, the tools to run them, and the agent sessions we recorded on them.

## Tasks

| Task | The model has to reproduce | Hidden programs | Probe budget (operations) |
|---|---|---|---|
| BIOTITE | A sparse-vector engine that runs two streams of multiply-accumulate rows against shared memory | 88 (60 long) | 600,000 |
| WURTZITE | Two processors that share a write-back data cache and a banked memory | 84 (60 long) | 1,200,000 |
| GLAUCONITE | Three processors that share a divider and a coherent memory | 84 (60 long) | 2,500,000 |
| GOETHITE | Two convolution engines that run beside a memory mover in one address space | 84 (60 long) | 2,500,000 |
| GAHNITE | Two shader programs that share a texture sampler, address translation and a cache | 84 (60 long) | 1,000,000 |

Each task folder is a [Harbor](https://github.com/harbor-framework/harbor) task:

```
tasks/<task>/
  instruction.md        what the agent is told
  task.toml             limits: three hours, no network, 4 CPUs
  environment/
    kit/                the device document, the probe client and an empty starter model
    rtlsim/             the probe service; the design ships only as a compiled simulator
  tests/                the grader, the hidden programs and their recorded results
  solution/             a reference model that scores 1.0
```

The RTL source is not published. The simulator is a stripped binary built from it, and during a session it runs in a container the agent cannot enter.

## Running a task

You need Docker, Python 3.12 or newer, and Harbor 0.30.0. The first build of a task takes a few minutes; later runs reuse the images.

```sh
uv tool install harbor==0.30.0

tools/run.sh gahnite oracle     # reference model, scores 1.0
tools/run.sh gahnite nop        # empty hand-in, scores 0.0
```

To run an agent, name a Harbor agent and a model. Keys are read from the environment, as Harbor documents for each agent.

```sh
tools/run.sh gahnite claude-code <model>
tools/run.sh wurtzite codex <model> --ak reasoning_effort=high
```

Anything after the model is passed to `harbor run`. Results land in `runs/`, and `tools/score.py runs` prints every score found there. A session needs about 8 GB of memory and can take the full three hours.

Run each model in the agent program it was built for. Three hours is a hard limit, and a model in an unfamiliar harness gets far less done in it.

## Scoring

A hidden program passes when the model builds, the run ends normally and every item of its result equals the recording: each interval's cycle count and the functional results such as digests. One cycle off in one interval fails the program.

`score = 0.8 x (long programs passed / long programs) + 0.2 x mean(share passed in each short group)`

Long programs mix every mechanism of the design and carry state from start to end. Short programs come in groups that each exercise part of it. Each task's `instruction.md` gives its exact counts.

## Recorded sessions

`traces/<task>/<model>/<session>/` holds one agent session:

```
agent/agent_log.txt     everything the agent did and wrote
handin/vp/              the model it handed in
verifier/summary.json   per-program pass or fail
verifier/reward.json    the score
metrics.json            model, agent program, effort, minutes
result.json             the Harbor result record
```

There are 73 sessions here. Each ran with web access off, at the model's highest reasoning effort, under the three-hour limit. We kept a session only if the model ran in its own agent program, stayed active to the end, and handed in a model of its own that the grader built. `results/sessions.csv` lists every one with its score.

| Task | Sessions | Best | Mean | Astra 6.3 | Claude Fable 5.2 | DeepSeek V4 Pro | Gemini 4 Hydrogen | Gemini 4 Neon | Kimi K3.1 Pro | Muse |
|---|---|---|---|---|---|---|---|---|---|---|
| BIOTITE | 17 | 6.2% | 4.3% | 6.2% (3) | 6.0% (2) | 2.0% (3) | 6.0% (1) | 6.0% (2) | 6.0% (3) | 6.1% (3) |
| WURTZITE | 15 | 18.5% | 4.9% | 3.3% (3) |  | 0.0% (1) | 3.3% (2) | 18.5% (3) | 3.3% (3) | 3.3% (3) |
| GLAUCONITE | 11 | 3.3% | 2.1% | 3.3% (3) |  | 0.0% (1) | 3.3% (1) | 3.3% (3) |  | 3.3% (3) |
| GOETHITE | 15 | 3.3% | 1.1% | 3.3% (3) |  | 0.0% (3) | 0.0% (2) | 3.3% (2) | 0.8% (3) | 2.5% (2) |
| GAHNITE | 15 | 3.3% | 1.2% | 3.3% (3) |  | 0.0% (2) | 2.5% (3) | 1.7% (3) | 0.0% (2) | 0.8% (2) |

A cell gives the best session of that model on that task, with the number of sessions kept in brackets. An empty cell means no session passed the checks above; it is not a score of zero.

No session comes near a full score. Most points come from the easiest short group, the one that runs a single block of the design with the rest idle. The best result, 18.5% on WURTZITE, passed 2 of 60 long programs.

## Please do not train on this

The hidden programs, their recorded results and the reference models are in this repository so that results can be reproduced. If they end up in training data the tasks stop measuring anything. Keep them out of training sets.
