# BERT-SQuAD KV260 demo

Extractive question answering with **BERT-base** (ONNX model zoo
`bertsquad-12`: 12 layers, hidden 768, 12 heads, sequence 256, 108.7 M
parameters, fine-tuned on SQuAD 1.1) running on the KV260's
**ConvKernel** (the MatMuls, with swapped operand roles — BERT_PLAN §2 2A),
**MatmulKernel** (the two MatMuls ConvKernel cannot take),
**VectorOPKernel** (with the GELUs on its activation unit and the Softmaxes
on its softmax unit) and the row-ops unit (**RowOpsKernel**: the LayerNorms
and 48 of the 49 Transposes), with the embedding lookup on the A53 host.
The demo

  1. tokenizes SQuAD 1.1 dev questions (WordPiece, one 256-token window),
  2. schedules the model with `inference-scheduler` into a C project,
  3. uploads the 208 MB of weights once to a persistent board directory,
     builds the project on the board and runs every question,
  4. decodes the answer spans on the host and reports SQuAD EM / F1 next to
     the float model and the Q8.8 emulation, compares the board logits
     **bit for bit** with the scheduler's simulation, and prints the latency
     and (optionally) the per-layer time by kind.

Background, numerics and the phase plan: [`doc/plans/BERT_PLAN.md`](../../doc/plans/BERT_PLAN.md).

```mermaid
flowchart LR
    A["prepare_inputs.py<br/>WordPiece + SQuAD features<br/>inputs.bin / features.json"]
      --> B["generate_project.py<br/>schedule bertsquad-12<br/>+ bench_glue.h"]
      --> C["deploy_and_run.py<br/>weights once, build, run squad_bench<br/>EM/F1 + bit-exact + profile"]
    R["reference.py<br/>float / emulation / simulation<br/>(host, in parallel)"] --> C
```

## Layout

```
demo/bert_squad/
├── README.md
├── bert_squad_config.json.example
├── run_demo.py                     — prepare -> generate -> deploy
├── scripts/
│   ├── prepare_inputs.py           — tokenize the first N single-window dev questions
│   ├── generate_project.py         — schedule the model, drivers, glue, CMake patch
│   ├── reference.py                — host reference logits (float / emulation / simulation)
│   ├── deploy_and_run.py           — upload, build, smoke test, run, score, report
│   ├── _common.py                  — config / paths / input readers
│   ├── fetch_assets.py             — download + md5-check the model, vocab and SQuAD dev set
│   ├── squad_text.py               — WordPiece tokenizer, SQuAD features (one window or
│   │                                 sliding windows), span decoding, EM/F1 — stdlib only,
│   │                                 shared with the chat server (demo/chat/)
│   ├── bert_study.py               — numpy float model + Q8.8 emulation (the study);
│   │                                 re-exports squad_text
│   ├── bert_sched_check.py         — scheduler simulation vs study emulation (gate b)
│   └── bert_schedule_stats.py      — work per engine in the generated schedule
├── src/
│   ├── bert_api.h / bert_api.c     — C API over the generated project (bert_open / bert_run /
│   │                                 bert_close); squad_bench and libbert_squad.so use it
│   └── squad_bench.c               — board-side runner (compiled on the board)
├── assets/                         — not in git; downloaded on first use (fetch_assets.py)
│   ├── vocab.txt, dev-v1.1.json
│   ├── models/bertsquad-12-simplified.onnx
│   └── preprocessed/{inputs.bin, features.json}
└── build/                          — not in git
    ├── project/                    — generated CMake project (+ weights/, layers.json);
    │                                 targets squad_bench and bert_squad (libbert_squad.so)
    ├── project.json                — project summary (roles -> buffers, kernels)
    ├── reference/                  — reference.npz + per-example cache
    ├── logits.bin, results.json
    └── logs/<step>.log
```

## Prerequisites

### Host

* The scheduler's virtualenv (`inference-scheduler/.venv`, from
  `inference-scheduler/requirements.txt`, see the root README): numpy,
  onnx, paramiko.  All commands below use it.
* Driver sources for VectorOPKernel, MatmulKernel, ConvKernel and
  RowOpsKernel (from `build/`: `make driver_vectorop_rtl driver_matmul_rtl
  driver_conv_rtl driver_rowops_rtl`).
* ~6 GB RAM per reference worker (`reference.workers`, default 2) and
  ~3 GB for the project generation.
* Internet access on the first run: the scripts download ~440 MB of
  assets (see [Assets](#assets)).

### KV260 board

* The all-kernels bitstream, loaded with `fabric_vecop` / `fabric_matmul` /
  `fabric_conv` / `fabric_rowops` UIO devices.  With the scheduler's default
  `--matmul-on-conv auto` (what `generate_project.py` uses) 96 of the 98
  MatMuls run on ConvKernel; the K = 2 token-type MatMul and the M = 2 span
  head stay on MatmulKernel.  With
  `--no-matmul-on-conv` (phase 1; a scheduler CLI option, not exposed by
  `generate_project.py`) MatmulKernel
  needs `kernels.matmul.max_k` ≥ 3072 (the FFN down-projection has
  K = 3072; `platforms/kv260.json` has 4096).
* `gcc`, `cmake ≥ 3.19`, `make`, XRT, root or passwordless `sudo`.
* ~220 MiB of free CMA (the pool BO is 216 MiB) and 210 MB of disk for the
  persistent weights directory.

### Assets

The scripts download what is missing on first use (`prepare_inputs.py`: the
vocabulary and the SQuAD dev set; `generate_project.py` and
`reference.py`: the model) into `assets/` (not in git), checking each
file's size and md5.  To fetch them ahead of time or check them:

```bash
cd demo/bert_squad
../../inference-scheduler/.venv/bin/python scripts/fetch_assets.py            # all three, skips present files
../../inference-scheduler/.venv/bin/python scripts/fetch_assets.py --verify   # md5 of present files vs the reference
```

| asset | file | source | size |
|---|---|---|---|
| `model` | `assets/models/bertsquad-12-simplified.onnx` | [Google Drive](https://drive.google.com/file/d/1hdlHoD0VaAumbCcbL0y2iOEL9GLdYPY2/view) | 434 997 241 bytes, md5 `f6818d482d18e703fbd8d7c3b609a98a` |
| `vocab` | `assets/vocab.txt` | bert-base-uncased WordPiece vocabulary ([Hugging Face](https://huggingface.co/bert-base-uncased/resolve/main/vocab.txt)) | 231 508 bytes (30 522 lines) |
| `squad_dev` | `assets/dev-v1.1.json` | SQuAD 1.1 dev set ([rajpurkar.github.io](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json)) | 4 854 279 bytes |

- **Downloads.**
  - An interrupted download resumes from its `.part` file.
  - A file that fails the size / md5 check is removed.
  - A file that is already present is kept as it is.
- **The model** is bertsquad-12 from the ONNX model zoo with its inputs
  pinned to [1, 256] and simplified.  It is the file every result below was
  measured with.
- **Building it yourself.** If the Google Drive copy is unavailable,
  `scripts/fetch_assets.py model --from-zoo` rebuilds the model from the zoo
  (it needs onnxsim).  By hand, the same steps are:

  ```bash
  curl -L -o assets/models/bertsquad-12.onnx \
    https://github.com/onnx/models/raw/main/validated/text/machine_comprehension/bert-squad/model/bertsquad-12.onnx
  ../../inference-scheduler/.venv/bin/python ../../inference-scheduler/simplify_onnx.py \
    assets/models/bertsquad-12.onnx -o assets/models/bertsquad-12-simplified.onnx \
    --input-shape input_ids:0=1,256 --input-shape input_mask:0=1,256 \
    --input-shape segment_ids:0=1,256 --input-shape unique_ids_raw_output___9:0=1
  ```

  The zoo download is 435 852 736 bytes.  The simplified file's size and md5
  depend on the installed onnx / onnxsim versions.  A newer onnxsim writes a
  slightly different file (e.g. 434 997 888 bytes with onnx 1.23.0 /
  onnxsim 0.7.3) that gives the same results.
- **Another location** works too: set `model` (and `inputs.vocab` /
  `inputs.squad_dev`) in the config.  The scripts download to those paths
  when the files are missing.
- **The scheduler test** `inference-scheduler/test/test_bert_base.py` uses
  these files and downloads them the same way.

## Run

```bash
cd demo/bert_squad
cp bert_squad_config.json.example bert_squad_config.json
$EDITOR bert_squad_config.json          # ssh.*, local.driver_dirs, remote.uio_devices

PY=../../inference-scheduler/.venv/bin/python
$PY scripts/fetch_assets.py             # optional: the model, vocab and SQuAD dev set (once, ~440 MB)
$PY scripts/prepare_inputs.py           # 50 questions -> assets/preprocessed/ (fetches vocab / dev set if missing)
$PY scripts/generate_project.py         # -> build/project/ (~30 s, 3 GB RAM; fetches the model if missing)
$PY scripts/deploy_and_run.py --n 20 --profile-layers
$PY scripts/deploy_and_run.py           # all 50, no profiling
# or: $PY run_demo.py [--regenerate] [deploy_and_run options]
```

`run_demo.py` runs `prepare_inputs.py` and `generate_project.py` only when
their outputs are missing (`--regenerate` forces both) and forwards every
other option to `deploy_and_run.py`.

`generate_project.py` also takes `--out-dir DIR`, `--check-only` and the
scheduler's planning options (`--plan`, `--perf-model FILE`,
`--plan-report`, `--pool-budget-mib MIB`;
[`doc/plans/TACTICS_PLAN.md`](../../doc/plans/TACTICS_PLAN.md) §9): tactics
and issue order from the bitstream's performance model, results bit-identical.
Without `--plan` / `--plan-report` / `--perf-model` it uses the config's
`plan` key.

## Sample run

**Phase 1** (2026-09-26: every MatMul on MatmulKernel, host ops unoptimised
— the current schedule is 45.6× faster, see *Results* below).  Host
`demo/bert_squad`, board at `192.168.100.8` (KV260, Ubuntu 22.04,
MatmulKernel `max_k` 4096 bitstream, 100 MHz), first 50 single-window
questions prepared.  The first run uploaded the weights (76 files, 217 MB,
121 s); this is the second one (`--n 20 --profile-layers`):

```
$ ../../inference-scheduler/.venv/bin/python scripts/deploy_and_run.py --n 20 --profile-layers --top 20

Preflight (local)
    OK      project  .../demo/bert_squad/build/project
    OK      driver/xvectoropkernel.h  VectorOPKernel
    ...
    OK      weights/*.dat  76 files, 217 MB
    OK      inputs.bin  50 examples (first), seq 256
    OK      seq_len matches the model  inputs 256 / model 256
    OK      ssh.host  192.168.100.8

host reference started in the background (log: .../build/logs/reference.log)

Connecting to root@192.168.100.8:22 ...

Preflight (remote)
    OK      cmake                                cmake version 3.22.1
    OK      gcc                                  gcc (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0
    OK      xrt headers                          xrt via pkg-config
    OK      uio (VectorOPKernel: fabric_vecop)   /dev/uio4
    OK      uio (MatmulKernel: fabric_matmul)    /dev/uio5
    OK      writable /root  4387 MB free
    info    CmaTotal: 1024000 kB CmaFree: 1013620 kB

Deploy (profile=on, smoke test=on)
  weights  -> OK               0.4s  0 uploaded (0 MB), 76 already on the board
  upload   -> OK               1.2s  27 project files + inputs.bin
  cmake    -> OK               0.9s
  make     -> OK              16.6s
  smoke    -> OK              12.7s  test_inference PASSED

squad_bench: 20 examples, warm-up 1
    squad_bench: model=bertsquad-12-simplified examples=20 (of 50) seq_len=256 warmup=1
    squad_bench: inference_init 311 ms
    squad_bench: per-layer profiling ENABLED (386 layers)
    warmup 1/1: 12134.4 ms
    example 1/20: latency=12132.1 ms  argmax start=46 (6.14) end=47 (6.15)  uid=0
    example 2/20: latency=12130.4 ms  argmax start=57 (7.71) end=58 (7.70)  uid=1
    ...
    example 20/20: latency=12133.6 ms  argmax start=58 (3.82) end=60 (4.60)  uid=19
  run      -> OK             255.4s
cleanup /tmp/bert_squad_demo (weights kept in /root/bert_squad_weights)
waiting for the host reference ...

  ── BERT-SQuAD KV260 ──

  examples 20 (warm-up 1), seq 256:  latency mean 12131.8 ms  min 12128.8  max 12134.3  (0.082 inferences/s);  inference_init 0.3 s;  unique_ids passed through 20/20

                   EM     F1   same span as float   EM / F1 vs float answer
  float          90.0   91.7                    -                         -
  emulation      90.0   91.7                19/20               95.0 / 95.0
  board          90.0   91.7                19/20               95.0 / 95.0

  board vs scheduler simulation (first 3): BIT-EXACT  3/3 examples
  board vs emulation (all 20): 20/20 examples bit-exact

  per-layer profile (per inference, warm-up excluded; sum 12140 ms vs wall 12132 ms — kernel windows are issue -> wait and can overlap host work):
    MatMul linear         7661.4 ms   63.1 %   (74 layers)
    MatMul attention       749.7 ms    6.2 %   (24 layers)
    VectorOP                96.5 ms    0.8 %   (126 layers)
    LayerNorm              339.9 ms    2.8 %   (25 layers)
    GELU                  2048.7 ms   16.9 %   (12 layers)
    Softmax               1071.6 ms    8.8 %   (12 layers)
    Transpose              169.4 ms    1.4 %   (49 layers)
    other                    3.0 ms    0.0 %   (5 layers)
  top 20 layers:
    [161] MatMul linear     _gemm_matmul_29                                     217.4 ms  n,k,m,b=[256, 768, 3072, 1]
    [ 41] MatMul linear     _gemm_matmul_5                                      216.9 ms  n,k,m,b=[256, 768, 3072, 1]
    ...
    [ 44] MatMul linear     _gemm_matmul_6                                      204.2 ms  n,k,m,b=[256, 3072, 768, 1]
```

The same run without `--n` / `--profile-layers` (all 50 questions):

```
  examples 50 (warm-up 1), seq 256:  latency mean 12130.9 ms  min 12128.0  max 12134.0  (0.082 inferences/s);  inference_init 0.3 s;  unique_ids passed through 50/50

                   EM     F1   same span as float   EM / F1 vs float answer
  float          88.0   90.3                    -                         -
  emulation      88.0   90.3                49/50               98.0 / 98.0
  board          88.0   90.3                49/50               98.0 / 98.0

  board vs scheduler simulation (first 3): BIT-EXACT  3/3 examples
  board vs emulation (all 50): 50/50 examples bit-exact
```

## Results (2026-09-26)

**Accuracy** — SQuAD 1.1 dev, first N single-window questions (all from the
"Super Bowl 50" article), official EM / F1 normalisation:

| N | model | EM | F1 | same span as float |
|---:|---|---:|---:|---:|
| 20 | float32 (numpy, = onnxruntime to 4e-6) | 90.0 | 91.7 | – |
| 20 | Q8.8 emulation (`bert_study.py` `sched`) | 90.0 | 91.7 | 19/20 |
| 20 | **KV260** | **90.0** | **91.7** | **19/20** |
| 50 | float32 | 88.0 | 90.3 | – |
| 50 | Q8.8 emulation | 88.0 | 90.3 | 49/50 |
| 50 | **KV260** | **88.0** | **90.3** | **49/50** |

The one span that moves (#16, "What year did the Denver Broncos secure a
Super Bowl title for the third time?") answers "2015" instead of the float
model's "2016," — both are gold answers.  The board logits equal the
scheduler simulation bit for bit on the checked examples and the emulation
on all 50, so the board's accuracy *is* the emulation's (the 60-question
study set of `doc/plans/BERT_PLAN.md` §3: float 93.3 / 96.5, emulation
93.3 / 97.1).

**Latency, phase 1** (every MatMul on MatmulKernel) — 12.13 s per
inference (min 12.128 s, max 12.134 s over 50;
profiling adds < 0.1 %), `inference_init` 0.3 s with the weights in the
page cache.  Per-layer profile, per inference:

| kind | layers | ms | share | rate |
|---|---:|---:|---:|---|
| MatMul linears (Q/K/V/O 768², FFN 768×3072, 3072×768, QA head) | 74 | 7661 | 63.1 % | 2.8–3.0 GMAC/s (21.7 GMAC) |
| GELU (tanh form, host, double) | 12 | 2049 | 16.9 % | 217 ns / element |
| Softmax (host, double) | 12 | 1072 | 8.8 % | 114 ns / element |
| attention MatMuls (QKᵀ, P·V, batch 12) | 24 | 750 | 6.2 % | 1.3 (QKᵀ, K = 64) / 2.2 (P·V) GMAC/s |
| LayerNorm (host, double) | 25 | 340 | 2.8 % | 69 ns / element |
| Transpose (host) | 49 | 169 | 1.4 % | 18 ns / element |
| VectorOP (bias / residual / mask adds, scale) | 126 | 97 | 0.8 % | 0.4–0.8 G element/s |
| other (Gather, OneHot, Cast, Slice) | 5 | 3 | 0.0 % | |

**Phase 2A — MatMuls on ConvKernel** (scheduler default since
`feat/bertconv`, same bitstream; BERT_PLAN §3): **4.337 s per inference**
(min 4.334, max 4.341 over 20, 2.80× faster), logits still bit-exact with
the simulation (3 / 3) and the emulation (20 / 20), EM / F1 90.0 / 91.7
unchanged.  MatMul linears 7661 → **492 ms** (ConvKernel 1×4 convs,
~44 GMAC/s), attention MatMuls 750 → **136 ms** (one ConvKernel call per
head); the host ops (GELU 2046 ms, Softmax 1070, LayerNorm 338, Transpose
165) are now 83 % of the time.

**Phase 2A + 2B — current main** (MatMuls on ConvKernel, cacheable buffer
pool, GELU / exp tables, 4 host threads; same bitstream; BERT_PLAN §3):
**971 ms per inference** (min 963, max 997 over 20; **12.5× faster than
phase 1**, ~1.03 inferences/s), logits bit-exact with the simulation
(3 / 3) and the emulation (20 / 20), EM / F1 90.0 / 91.7 unchanged.
Per inference:

| kind | layers | phase 1 | now |
|---|---:|---:|---:|
| MatMul linears (ConvKernel) | 74 | 7661 ms | 492 ms |
| attention MatMuls (ConvKernel, per head) | 24 | 750 ms | 136 ms |
| Softmax (host, exp table, 4 threads) | 12 | 1072 ms | 125 ms |
| VectorOP | 126 | 97 ms | 94 ms |
| LayerNorm (host, 4 threads) | 25 | 340 ms | 83 ms |
| Transpose (host, cacheable) | 49 | 169 ms | 31 ms |
| GELU (host, table) | 12 | 2049 ms | 17 ms |
| other | 5 | 3 ms | 0.2 ms |
| **wall** | | **12131 ms** | **971 ms** |

**2026-09-28** (bitstream hw_128 d7ce129; 10 examples, no
profiling): p50 **962.3 ms** per inference; generated with `--plan` (issue
order from the performance model) **951.3 ms**, bit-exact
(`doc/plans/TACTICS_PLAN.md` §9, T4).  On the RTL MatmulKernel bitstream
1d28630fbfa4 with the attention P·V on MatmulKernel (2026-10-04): p50
919.8 ms.  On the RTL ConvKernel bitstream c2b2a6e5e50e with the same
project (2026-10-06): p50 865.1 ms.  **Latest**, regenerated with the RTL
ConvKernel's cost model, which puts the 12 attention P·V MatMuls on
ConvKernel too (CONV_RTL_PLAN phase 3, 2026-10-06, all 50
examples): p50 839.2 ms.  **Latest**, the kernels at 250 MHz (bitstream
986cef4866a0, FMAX_250_PLAN, 2026-10-06, the same project, all 50
examples): p50 541.2 ms, bit-exact (3 / 3, 50 / 50), EM / F1 88.0 / 90.3.
The GELUs on VectorOPKernel's activation unit, fused into the FFN bias Adds
(bitstream 6436623029f7, ACTIVATIONS_PLAN, 2026-10-06, regenerated, all 50
examples): p50 525.0 ms, bit-exact (3 / 3, 50 / 50), EM / F1 88.0 / 90.3.
The 12 Softmaxes on VectorOPKernel's softmax unit (bitstream
588d721997cb, SOFTMAX_PLAN, 2026-10-07, regenerated, all 50
examples): p50 427.3 ms, bit-exact (3 / 3, 50 / 50 against the `sched+vsmx`
emulation), EM / F1 88.0 / 90.3.
VectorOPKernel's b read port on its own PS port, HPC1 (bitstream
8599aa7a5f12, PS_PORTS_PLAN, 2026-10-08, the same project, all 50
examples): p50 418.3 ms, bit-exact (3 / 3, 50 / 50 against the `sched+vsmx`
emulation), EM / F1 88.0 / 90.3.
ConvKernel's x read port on HP2 past the CCI plus its overlapped
line-buffer loads (bitstream f70ce632a97a, DEPTHWISE_PLAN §8, 2026-10-10,
the same project — its MatMul-on-ConvKernel calls stream the activations
through that port): p50 363.9 ms, bit-exact, EM / F1 88.0 / 90.3.
The 25 LayerNorms on the row-ops unit (bitstream 1cedaf2ed816,
HOSTOPS_PLAN phase 3, 2026-10-12, the project regenerated — its LayerNorms
are `run_rowops()` calls, the host emulation of `reference.py` follows with the
`sched+vsmx+iln` policy): p50 288.4 ms, bit-exact (3 / 3 against the
simulation), EM / F1 88.0 / 90.3.
**Latest**, 48 of its 49 Transposes on the row-ops unit as well (RPU_PLAN
track A1, 2026-10-13; measured 2026-10-15 on bitstream de968ccc45da,
production until 2026-10-16, with the same `sched+vsmx+iln`
policy): p50 **266.3 ms**, bit-exact (3 / 3 against the simulation, 50 / 50
against the emulation), EM / F1 88.0 / 90.3.

**Against the CPU** (2026-10-19, production bitstream 04259a7af917, the same
50 examples in one session, the chat server stopped): onnxruntime 1.23.2 on
the board's four Cortex-A53 cores with the published `bertsquad-12.onnx`
and its int8 dynamic quantisation (`doc/plans/BERT_PLAN.md` §4: setup,
method, how to reproduce):

| engine | per inference (mean) | FPGA speed-up | EM / F1 | same span as float |
|---|---:|---:|---|---:|
| **KV260 FPGA, Q8.8** | **266.9 ms** | – | **88.0 / 90.3** | 49 / 50 |
| onnxruntime fp32, 4 threads | 3128.6 ms | 11.7× | 88.0 / 90.3 | 50 / 50 |
| onnxruntime int8 (dynamic), 4 threads | 2054.3 ms | 7.7× | 84.0 / 86.5 | 44 / 50 |
| onnxruntime fp32, 1 thread | 10 855 ms | 40.7× | | |

onnxruntime fp32 gives the float model's answers (its logits equal the float
reference to 1e-5) but needs 674 MB of RAM and all four cores; int8 takes
34 % less time and loses 4 EM points.

## The 8-bit configuration

On the 8-bit bitstream ([INT8_PLAN](../../doc/plans/INT8_PLAN.md) §11.11 step 5; production
8-bit bitstream `88c703d97c53`, 285.7 MHz) the demo runs the graph of
`inference-scheduler/src/bert8.py`, not the ONNX model as it is:

- every linear with int8 weights per output column on ConvKernel8, its Q8.8 input rounded
  into int8 blocks of 32 as the kernel loads it (`kernels.conv.w16blk`);
- each layer's attention as Piper's 8-bit encoder runs it: the K and V caches int8 per head
  (written by the row-ops unit with the biases), q·Kᵀ and P·V on ConvKernel8, the softmax unit
  over the valid keys (`BertMaskLen` counts the input mask's ones; the mask is a prefix);
- the embeddings, the residual adds, the LayerNorms and the GELUs as in the int16 library.

Its specification is `bert_study.py`'s policy `sched+vsmx+iln+w8eb`, with the formats in
[`bertsquad-12_w8_formats.json`](bertsquad-12_w8_formats.json) (per layer the q, logits and
attention-output exponents, the K / V caches' per head; `bert_study.py --save-formats FILE
--calibrate-only`: 16 calibration examples outside the evaluation set).

```bash
cd demo/bert_squad
export AXI_PLATFORM=kv260_i8                 # the scripts' build directory is then build_kv260_i8/
../../inference-scheduler/.venv/bin/python scripts/generate_project.py
../../inference-scheduler/.venv/bin/python scripts/deploy_and_run.py
```

The config's `platforms.kv260_i8` block gives the 8-bit kernels' drivers and the board's
weights directory, `i8` the formats file and `eb` (see [Configuration](#configuration)).

**Results** (2026-12-21, `88c703d97c53`, the first 50 examples):

| | int16 (`04259a7af917`) | 8-bit |
|---|---:|---:|
| per inference, the R5 driving | 267.1 ms | **144.6 ms** (−46 %) |
| per inference, the A53 driving | | 146.2 ms |
| EM / F1 | 88.0 / 90.3 | 88.0 / 90.3 |
| same span as float | 49 / 50 | 50 / 50 |
| weights | 208 MB | 136 MB |

Bit-exact: 50 / 50 examples against the emulation, 3 / 3 against the scheduler's simulation,
with either processor driving.  On `bert_study.py`'s 60 examples: float 93.3 / 96.5, int16
93.3 / 97.1, 8-bit 95.0 / 97.1 (59 / 60 spans as float for both).

## Options (`deploy_and_run.py`)

| Flag | Effect |
|------|--------|
| `--n N` | run the first N prepared examples (default: all) |
| `--warmup N` | warm-up inferences before timing (default `run.warmup`, 1) |
| `--profile-layers` | build with `INFERENCE_PROFILING=ON`; per-kind breakdown + top layers |
| `--top K` | layers listed with `--profile-layers` (default 15) |
| `--no-smoke` / `--smoke-only` | skip / only run the generated `test_inference` |
| `--no-reference` | skip the host reference (no bit-exact check, no float / emulation columns) |
| `--board-lock FILE` | the board lock to hold for the whole session (default: the config's `board_lock`, else `/tmp/kv260-board-<ssh.host>.lock`, the lock every board tool takes — [REMOTE_TESTING §Board lock](../../inference-scheduler/doc/REMOTE_TESTING.md#board-lock)) |
| `--no-cleanup` | keep `remote.work_dir` (the weights directory is always kept) |
| `--check-only` | local + remote preflight only |
| `-v` | print cmake / make / smoke-test output |

Exit code 0 = ran and bit-exact on the checked examples, 3 = ran but the
board logits differ from the simulation, 1 = a step failed.

## Configuration

* **`model`**, **`inputs.vocab`**, **`inputs.squad_dev`** — the asset
  paths, relative to `demo/bert_squad/`.
  - Defaults: `assets/models/bertsquad-12-simplified.onnx`,
    `assets/vocab.txt` and `assets/dev-v1.1.json`.
  - A missing file is downloaded to its configured path (see
    [Assets](#assets)).
* **`inputs.num_examples`** / **`inputs.selection`** — `first` takes the
  first N dev questions whose question + context fit one 256-token window
  (in dataset order, so N = 50 are all from the first article, "Super Bowl
  50"); `study` takes `bert_study.py`'s set (N drawn with seed 0 from the
  first 4N, the set of the BERT_PLAN §0 / §3 tables).
* **`io`** — the ONNX tensor of each role (ids, segments, mask, unique id,
  start / end logits).  `generate_project.py` maps them to `inference_run()`
  arguments from the graph, so the C names are never hard-coded.
* **`remote.weights_dir`** — persistent; `weights/*.dat` plus a
  `MANIFEST.json` of sizes and SHA-1s.  A file is uploaded again only when
  its size or checksum changes (e.g. a new MatmulKernel packing, or the
  ConvKernel x layout of a MatMul's constant B).  Point different schedules
  (e.g. `--no-matmul-on-conv`) at different directories: the files keep
  their names across layouts.
* **`reference.bitexact_examples`** (K) — the first K board results are
  compared with `CodeGenerator._forward_pass`, the simulation the generated
  `test_inference.c` expectations come from; with `reference.emulation` every
  example is also compared with `bert_study.py`'s `sched` emulation (the two
  references are identical bit for bit — BERT_PLAN gate (b)).
* **`run.smoke_test`** — build and run the generated `test_inference` first
  (fixed ramp inputs, expected outputs from the simulation; prints PASSED).
* **`platforms`** (optional) — per platform (`AXI_PLATFORM`), settings merged over the
  others: `kv260_i8`'s 8-bit kernels' drivers (`local.driver_dirs`) and its own
  `remote.weights_dir`.  On a platform other than `kv260` the scripts build in
  `build_<platform>/`.
* **`i8`** (optional) — the 8-bit library's `formats` (default
  `bertsquad-12_w8_formats.json`) and `eb` (default `true`: the linears' input rounded
  into int8 blocks on load; `false` keeps it int16, policy `sched+vsmx+iln+w8`).
* **`plan`** (optional) — `true`, or an object with `enabled`, `perf_model`,
  `report`, `pool_budget_mib`: `generate_project.py` (also
  through `run_demo.py --regenerate` and the chat demo's `deploy.py
  --regenerate`) generates the project in planning mode; see *Run*.

## How it works

* **Integer inputs.**  `input_ids`, `segment_ids`, `input_mask` and
  `unique_ids` are raw int16 in `inference_buf_t` (`inference.h`); the host
  Gather / OneHot / Cast nodes read them as integers.  `squad_bench` sets
  `unique_ids` to the example index and checks the pass-through output.
* **Logits** are Q8.8: `squad_bench` writes the raw int16 bits
  (`logits.bin`, start[256] then end[256] per example); the host divides by
  256 and decodes the best span (`squad_text.best_span`: top-20 start / end
  candidates inside the context, length ≤ 30; equal logits are ranked by
  position, the order of a stable argsort).
  - **Why the tie order changed.**  `best_span` moved to `squad_text.py`,
    which the chat server shares.  numpy's unstable `argsort` ranked equal
    logits in an order that depends on the numpy build.
  - **Real logits: unchanged.**  The spans are the same on every real logit
    set checked: the board, float and emulation logits (60 / 60),
    `bert_study.py --policies q88,sched --n 5`, `prepare_inputs.py`
    (byte-identical inputs) and `bert_sched_check.py --n 2`.
  - **Synthetic tie-heavy logits.**  2844 / 3000 spans are unchanged; the
    rest differ only by the tie order.  Against the old code with a stable
    sort, 3000 / 3000 agree.
* **Bit-exactness.**  The host ops compute in double with
  `-ffp-contract=off` and libm's `exp` / `tanh` (since phase 2B GELU and
  Softmax's `exp` are 65 536-entry tables filled at init with the same
  formulas), round half to even on write-back; the scheduler's simulation
  mirrors that in numpy with Python's `math` (the host's glibc).  The
  kernels are exact integer arithmetic.
* **Weights** stay in `build/project/weights/` locally and are not part of
  the per-run upload; `INFERENCE_WEIGHTS_DIR` points the board build at the
  persistent copy.
