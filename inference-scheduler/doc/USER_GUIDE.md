# Inference Scheduler — User Guide

The inference scheduler is a Python tool that reads an ONNX neural network model
and emits a complete, self-contained C project that runs inference on the
**Xilinx KV260 FPGA** using up to five PL kernels — **VectorOPKernel**,
**MatmulKernel**, **ConvKernel**, **PoolingKernel** and **RowOpsKernel** — plus host-CPU code for
the ops no kernel implements. The generated code handles weight loading, DMA
buffer management, cache coherency, and the full per-layer execution loop — all
without any Python or ONNX runtime on the target.

This document is the user guide (CLI, generated project, C API, building,
testing, `report.md`).  What each operator maps to, the graph
transformations, host ops, numerics, cache coherency and multi-entry projects
are specified in the technical reference
[`doc/scheduler/INFERENCE_SCHEDULER.md`](../../doc/scheduler/INFERENCE_SCHEDULER.md).

---

## Table of Contents

1. [What It Does](#1-what-it-does)
2. [Supported ONNX Operators](#2-supported-onnx-operators)
3. [Installation and Setup](#3-installation-and-setup)
4. [Command-Line Interface](#4-command-line-interface)
5. [Generated Project Layout](#5-generated-project-layout)
6. [Generated C API Reference](#6-generated-c-api-reference)
7. [Usage Examples](#7-usage-examples)
8. [Large Tensor Handling](#8-large-tensor-handling)
9. [Building the Generated Project](#9-building-the-generated-project)
10. [Running Tests](#10-running-tests)
11. [Generated Report (`report.md`)](#11-generated-report-reportmd)

**Related:** [Technical reference](../../doc/scheduler/INFERENCE_SCHEDULER.md) ·
[Internal Architecture](ARCHITECTURE.md) ·
[Model Preparation — Pre-Scheduler ONNX Normalisation](MODEL_PREPARATION.md) ·
[Scheduler DAG — Algorithm Reference](SCHEDULER_DAG.md) ·
[Buffer Reuse — Live-Interval Optimisation](BUFFER_REUSE.md) ·
[Remote Hardware Testing](REMOTE_TESTING.md)

---

## 1. What It Does

Consider a simple ONNX graph: `X + bias → Y` where `bias` is a constant weight
tensor. The scheduler turns this into:

```mermaid
flowchart LR
    subgraph M["model.onnx"]
        direction TB
        MG["X ──Add──► Y\n         │\n       bias"]
    end

    IS[["inference_scheduler.py"]]

    subgraph OUT["output project/"]
        direction TB
        F1["CMakeLists.txt"]
        F2["include/inference.h"]
        F3["src/inference.c"]
        F4["src/inference_buf.c"]
        F5["test/test_inference.c"]
        F6["driver/"]
    end

    M --> IS --> OUT
```

The generated `inference.c` contains (abridged):

```c
// Constant weight embedded as a C ROM array
static const uint16_t _rom_bias[256] = { 0x0080, 0x0080, ... };
static inference_buf_t *bias = NULL;

int inference_init(const char *vectoropkernel_instance) {
    inference_buf_pool_init();
    // One contiguous DMA allocation; every weight / intermediate is a view
    s_alloc_pool = inference_buf_alloc(256u);
    inference_buf_init_view(&_s_buf_bias, s_alloc_pool, 0u, 256u);
    bias = &_s_buf_bias;
    memcpy(inference_buf_ptr(bias), _rom_bias, sizeof(_rom_bias));
    inference_buf_sync_to_device(s_alloc_pool);   // flush weights once
    return XVectoropkernel_Initialize(&s_vectoropkernel, vectoropkernel_instance);
}

void inference_run(inference_buf_t *X, inference_buf_t *Y) {
    inference_buf_sync_to_device(X);     // flush user input
    inference_buf_sync_to_device(Y);     // clean the output (no dirty line may be
                                         // evicted over the kernel's result)
    run_op(X, bias, Y, 256u, VECTOROP_ADD, 1u, 0u, 0u);  // start the kernel
    kernel_wait(KERNEL_VECTOROP);        // drain the lane
    inference_buf_sync_from_device(Y);   // invalidate output cache
}
```

The FPGA kernel reads `X` and `bias` from DDR, computes element-wise addition,
and writes the result to `Y` — all via AXI DMA master ports. The CPU only needs
to program the AXI-Lite control registers, start the kernel and wait for it
(`kernel_wait()` sleeps on the kernel's interrupt on Linux —
`INFERENCE_WAIT=poll` polls — and polls on bare metal; kernels on different
lanes run concurrently).

---

## 2. Supported ONNX Operators

The scheduler maps ONNX operators to one of five hardware kernels, handles
them as zero-cost CPU-side transformations, or runs them as host-CPU code
inside `inference_run()`.  Full semantics and restrictions:
[technical reference](../../doc/scheduler/INFERENCE_SCHEDULER.md).

### VectorOPKernel (element-wise, 1-D)

| ONNX op | Op code | Arity | Expression |
|---------|---------|-------|------------|
| `Add` | `VECTOROP_ADD` (0) | binary | `c[i] = saturate(a[i] + b[i])` |
| `Sub` | `VECTOROP_SUB` (1) | binary | `c[i] = saturate(a[i] - b[i])` |
| `Mul` | `VECTOROP_MUL` (2) | binary | `c[i] = saturate(a[i] * b[i])` |
| `Div` | `VECTOROP_DIV` (3) | binary | `c[i] = saturate(a[i] / b[i])` |
| `Relu` | `VECTOROP_RELU` (4) | unary | `c[i] = max(a[i], 0)` |
| `Clip(min=0, max=6)` | `VECTOROP_RELU6` (5) | unary | `c[i] = min(max(a[i], 0), 6)` |
| `LeakyRelu` | `VECTOROP_LEAKY_RELU` (6) | unary | `c[i] = a[i] ≥ 0 ? a[i] : alpha · a[i]` — alpha quantised to 2⁻¹⁶, 0 ≤ alpha < 1 |
| `x · Sigmoid(x)` (`Mul` + `Sigmoid`) | `VECTOROP_SILU` (7) | unary | `c[i] = a[i] · sigmoid(a[i])` (SiLU / Swish) |
| `Gelu` (`approximate` none / tanh, or a fused GELU pattern) | `VECTOROP_GELU` (8), `VECTOROP_GELU_TANH` (9) | unary | `c[i] = a[i] · Φ(a[i])` — or the host op when its constants give another Q8.8 function |
| `Softmax` (last axis, rows ≤ 2048, 16-byte aligned rows) | `VECTOROP_SOFTMAX` (10) | unary | the softmax unit's integer softmax of each row (within 1 LSB of the exact one; `src/vectorop_smx.py`) — only where the platform has the unit, else the host op |

The LeakyRelu, SiLU and Gelu rows run in VectorOPKernel's activation unit
([ACTIVATIONS_PLAN](../../doc/plans/ACTIVATIONS_PLAN.md)): the exact function
of the Q8.8 value rounded to nearest, ties to even — bit-identical to the host
GELU.  They need a bitstream with the unit: the platform JSON's
`kernels.vectorop.activations` (true for the KV260); `AXI_VECTOROP_ACTIVATIONS=0`
models an older bitstream (then `Gelu` runs on the host, `LeakyRelu` and SiLU
are rejected), and a program that uses the unit checks the IP in
`inference_init()`.  Only on `ap_fixed<16,8>` tensors without a power-of-two
exponent.

`Softmax` runs in VectorOPKernel's softmax unit
([SOFTMAX_PLAN](../../doc/plans/SOFTMAX_PLAN.md), `src/smx_nodes.py`) where the
platform JSON's `kernels.vectorop.softmax` (or `AXI_VECTOROP_SOFTMAX=1`) says the
bitstream has it: an integer approximation (a 4 096-entry exponential table,
an exact sum, one division per row) within one LSB of the exact softmax — not
bit-identical to the host op, whose numbers it replaces in the simulation and
the expected outputs.  The unit also runs the attention softmax of the Llama
prefill and the vision encoder when their frontends are built with `vsmx=True`
(the chat generators' `--vsmx`).

**The row-ops unit (RowOpsKernel)** — where the platform JSON's
`kernels.rowops.unit` (or `AXI_ROWOPS=1`) says the bitstream has it
([HOSTOPS_PLAN](../../doc/plans/HOSTOPS_PLAN.md); true for the KV260 since
bitstream `1cedaf2ed816`), a `LayerNormalization` of 16-byte-aligned rows of at most 4 096
elements runs on it (`run_rowops()`, the integer specification of
`src/rowops_spec.py`: within one LSB of the exact function, not bit-identical
to the host op), a `Transpose` of a 16-bit DMA tensor whose permutation the
unit's COPY / TRANSPOSE jobs can do runs there as a bit-identical copy
(`src/rowops_nodes.py`), and the chat / TTS generators' `--rowops` moves the Llama
decoder's residual adds, RMSNorms and SiLU·up, the vision encoder's residual
adds and LayerNorms and the Piper encoder's residual LayerNorms there, with
the residual stream as an int32 DMA tensor.  The program loads the unit's
tables once in `inference_init()`.

**Broadcasting**: Binary ops support partial ONNX multidirectional broadcasting.
One input may be smaller than the output — see
[Architecture: Broadcasting on VectorOPKernel](ARCHITECTURE.md#7-broadcasting-on-vectoropkernel).

**Activation fusion**: a `Relu` / `Clip(0,6)` — or a `LeakyRelu`, SiLU or
`Gelu` on the activation unit — whose input is produced by a VectorOP node
(and read by nothing else, and not a graph output) is folded into that
node's call through the kernel's `act` register (CLI default; `--no-fuse-act`
disables it): a bias `Add` → `Gelu` is one pass.  Nothing is folded into an
activation op itself (the kernel ignores `act` after one).

### MatmulKernel (matrix multiply, tiled)

| ONNX op | Notes |
|---------|-------|
| `MatMul` | `C[n,m] = A[n,k] @ B[k,m]`; supports batched matmul and broadcast weight. MatMuls the cost model estimates faster on ConvKernel are lowered there instead (`--matmul-on-conv`, below); MatmulKernel reads B in ConvKernel's image (its GEMV / image path, `--matmul-gemv`, below) where that is faster or the weight's shared layout |

### ConvKernel (2-D convolution, NCHW)

| ONNX op | Notes |
|---------|-------|
| `Conv` | NCHW layout; `group=1` or depthwise (`group=in_channels`); configurable kernel, stride, pad (incl. `auto_pad`), dilation |
| `MatMul` | Lowered with swapped operand roles (A = conv weight, B = conv input, 1×kw kernel) — bit-identical to MatmulKernel |

Bias (`Conv` with three inputs) is supported: the bias add is fused into the
`run_conv()` dispatch call alongside the convolution.  A stride-2 `Conv` on
≤ 4 input channels is rewritten as a host-side `SpaceToDepth(2)` plus a
stride-1 `Conv` (CLI default; `--no-s2d-stem` disables it).  A
fully-connected `Conv` (the kernel covers the whole unpadded input: one
output pixel) runs as a `MatMul` on MatmulKernel where the cost model
estimates it faster (`--fc-conv`, default `auto`).

### PoolingKernel (2-D pooling, NCHW)

| ONNX op | Pool type | Notes |
|---------|-----------|-------|
| `MaxPool` | `POOL_MAX` (0) | Sliding-window maximum |
| `AveragePool` | `POOL_AVG` (1) | Sliding-window average; `count_include_pad` supported |
| `LpPool` (p=1 or 2) | `POOL_LP` (2) | Lp-norm pooling |
| `GlobalMaxPool` | `POOL_MAX` (0) | Equivalent to `MaxPool` with `kernel = input spatial dims` |
| `GlobalAveragePool` | `POOL_AVG` (1) | Equivalent to `AveragePool` with `kernel = input spatial dims` |
| `GlobalLpPool` (p=1 or 2) | `POOL_LP` (2) | Equivalent to `LpPool` with `kernel = input spatial dims` |

All pool variants support configurable stride, padding, and dilation.
`ceil_mode=1` is not supported.

### Zero-Cost Transformations (CPU-side only)

| ONNX op | Handling | Notes |
|---------|----------|-------|
| `Reshape`, `Squeeze`, `Unsqueeze`, `Flatten`, `Dropout`, `Identity` | Buffer alias | Output pointer is assigned `= source pointer`; no hardware call, no data copy |
| `Cast` within one storage kind | Buffer alias | float → float, int → int |
| `Constant` | Folded at load time | Becomes an initializer |
| `Split`, `Slice` | Sub-buffer view | Contiguous pieces at a 64-byte offset of an internal buffer; other pieces are host copies (below) |
| `Gemm` | Decomposed at load time | `Gemm(A, B, C)` → `MatMul(A, B) → tmp` + `Add(tmp, C) → Y`; `Gemm(A, B)` → `MatMul(A, B) → Y`. Requires `alpha=1, beta=1, transA=0`; `transB=1` only with a constant 2-D B (transposed offline). |

### Host-CPU ops

Run on the A53 inside `inference_run()` (double arithmetic, round-half-even
write-back, multi-threaded): `Softmax` (last axis; on VectorOPKernel where the platform has the softmax unit, above), `LayerNormalization`,
`Gelu`, `Transpose` (`LayerNormalization` and `Transpose` on the row-ops unit where the platform has it, above), `Slice` / `Split` copies, `Concat`, `Resize` (nearest,
integer upsampling), `Gather` (axis 0), `OneHot`,
`Cast` (integer ↔ `Data_t`), `SpaceToDepth`, and the Llama decoder,
vision-encoder (SmolVLM), text-to-speech (Piper), stereo-depth (LightStereo-S)
and speech-to-text (Moonshine) ops of the custom domain `axi.llm`.
TensorFlow-style LayerNorm and GELU (tanh / erf)
subgraphs are fused into single host ops first (`--no-fuse-patterns`
disables it); an unmatched `ReduceMean` / `Pow` / `Sqrt` / `Reciprocal` /
`Tanh` / `Erf` is rejected.

Any other ONNX op causes the scheduler to exit with a `SchedulerError`.
See [MODEL_PREPARATION.md](MODEL_PREPARATION.md) for the standard pipeline
(`simplify_onnx.py` + BN fusion + tail trimming) that converts stock ONNX
Model Zoo / torchvision exports into a form the scheduler accepts.

**Data types**: The ONNX model's float weights and activations are quantized
to the target element type (default: `ap_fixed<16,8>`) during code generation
and simulation.  Integer / bool tensors (token ids, masks) are kept as raw
int16 values in the same buffers and may only be read by host ops and
aliases.

---

## 3. Installation and Setup

```bash
cd inference-scheduler

# Create a virtual environment and install dependencies
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Generate all test ONNX models (needed before running the test suite)
.venv/bin/python test/gen_test_models.py              # VectorOPKernel models
.venv/bin/python test/gen_mixed_kernel_models.py      # MatMul + VectorOP
.venv/bin/python test/gen_matmul_models.py            # MatMul-only models
.venv/bin/python test/gen_conv_models.py              # Conv models
.venv/bin/python test/gen_pool_models.py              # Pooling models
.venv/bin/python test/gen_reshape_gemm_models.py      # Reshape + Gemm models
.venv/bin/python test/gen_mixed_all_kernels_models.py # All-kernel combination models
.venv/bin/python test/gen_parallel_models.py          # Parallel + NOP corner cases
.venv/bin/python test/gen_bert_models.py              # Tiny BERT-like models (host ops)
.venv/bin/python test/gen_llama_models.py             # Tiny random Llama (axi.llm ops)
.venv/bin/python test/gen_activation_models.py        # Activation-unit models (LeakyRelu / SiLU / Gelu)
.venv/bin/python test/gen_softmax_models.py           # Softmax-unit models
# or all of them at once:
.venv/bin/python test/gen_all_models.py
```

Dependencies (from `requirements.txt`): `onnx`, `numpy`, `paramiko`
(remote-test runners), `pytest` (the test suite), `pyyaml` (the fact registry checker
`../tools/facts/facts.py`), plus `onnxsim`, `onnxoptimizer`, `onnxruntime`
(used by [`simplify_onnx.py`](../simplify_onnx.py) — see
[MODEL_PREPARATION.md](MODEL_PREPARATION.md)).

---

## 4. Command-Line Interface

```
python inference_scheduler.py <model.onnx> [options]
python inference_scheduler.py --entry NAME=MODEL.onnx [--entry ...] [options]
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--entry NAME=MODEL.onnx` | *(none)* | Multi-entry project (`src/codegen/multi.py`): one library with `inference_run_NAME()` per graph over one weight pool (weights deduplicated by name and image, states shared by name). Repeat per entry; replaces the positional model. Default output dir `./multi_inference/`; no `report.md`. See [technical reference §Multi-entry projects](../../doc/scheduler/INFERENCE_SCHEDULER.md#multi-entry-projects). |
| `--out-dir DIR` | `./<stem>_inference/` | Output project directory. Created if absent; existing files are overwritten. |
| `--driver-dir DIR` | *(none)* | Copy the driver sources of every kernel the model uses (`x<kernel>.h / .c / _hw.h / _sinit.c / _linux.c`) from this directory into `driver/`. If omitted, `driver/` is left empty with a README. |
| `--embed-large-weights` | off | Inline all weight tensors as C arrays, even those exceeding the 4096-element threshold that would normally be written to external `.dat` files. |
| `--embed-large-expected` | off | Inline all GT expected arrays in `test_inference.c` instead of writing them to `expected/*.dat` files. |
| `--no-report` | off | Skip writing `report.md`. Default is to always emit a human-readable model summary alongside the C project — see [§11](#11-generated-report-reportmd). |
| `--no-fuse-act` | off | Do not fold `Relu` / `Clip(0,6)` into the VectorOP call that produces their input (the kernel's `act` register). |
| `--no-s2d-stem` | off | Do not rewrite stride-2 `Conv` layers with ≤ 4 input channels as host `SpaceToDepth(2)` + stride-1 `Conv` ([§Space-to-depth stem](../../doc/scheduler/INFERENCE_SCHEDULER.md#space-to-depth-stem)). |
| `--fc-conv {auto,always,off}` | `auto` | Run fully-connected `Conv` layers (kernel = the whole unpadded input, one output pixel, e.g. LeNet's 7×7 conv on a 7×7 map) as Flatten + `MatMul` + Reshape + bias `Add` on MatmulKernel (GEMV for one image): `auto` where the cost model estimates it ≥ 20 % faster, `always`, `off` ([§Fully-connected Convs](../../doc/scheduler/INFERENCE_SCHEDULER.md#fully-connected-convs)). Bit-identical unless the sum before the bias saturates. |
| `--dw-slice {auto,off}` | `auto` | Issue a batch-1 depthwise `Conv` as several ConvKernel calls of 16, 32 or 64 channels (`run_conv_dw_at()`): a call of fewer channels gets taller output-row chunks, so fewer halo rows are read again — `auto` where the cost model estimates it ≥ 5 % faster, `off` keeps one call ([§Depthwise channel slices](../../doc/scheduler/INFERENCE_SCHEDULER.md#depthwise-channel-slices)). Bit-identical.  LightStereo-S: 659 → 599 ms per pair on the board. |
| `--bank-phase {on,off}` | `on` | Lay the DMA pool out so that a binary VectorOP's a, b and c start in different DRAM banks (byte address bits 14–15 on the KV260): the kernel's three streams then do not collide in one bank — ~20 % faster memory-bound VectorOP calls on the board ([§DRAM bank phases](../../doc/scheduler/INFERENCE_SCHEDULER.md#dram-bank-phases)); `off` packs the slots as before.  Bit-identical; the pool grows by at most 48 KB per constrained slot (ResNet-18 +16 KB). |
| `--no-fuse-patterns` | off | Do not fuse TensorFlow-style LayerNorm / GELU (tanh, erf) subgraphs into host-CPU ops and do not reshape constant VectorOP operands for the kernel's broadcast (`src/fusion.py`, [`doc/scheduler/INFERENCE_SCHEDULER.md` §Pattern fusion](../../doc/scheduler/INFERENCE_SCHEDULER.md#pattern-fusion)). Fusion only changes graphs that contain these patterns. |
| `--matmul-on-conv {auto,always,off}` | `auto` | Run MatMuls on ConvKernel with swapped operand roles: `auto` where the cost model estimates it faster, `always` for every eligible MatMul, `off` for none ([§MatMul on ConvKernel](../../doc/scheduler/INFERENCE_SCHEDULER.md#matmul-on-convkernel)). Bit-identical either way. |
| `--no-matmul-on-conv` | off | Same as `--matmul-on-conv off`. |
| `--matmul-gemv {auto,always,off}` | `auto` | Run MatMuls on MatmulKernel's GEMV / image path, which reads B in ConvKernel's image through both of the kernel's read ports — any row count on the RTL MatmulKernel (`kernels.matmul.impl = "rtl"`, the KV260's), single-row MatMuls on the HLS kernel of older bitstreams: `auto` where the cost model estimates it faster, `always` for every eligible MatMul, `off` for none ([§MatMul GEMV streaming](../../doc/scheduler/INFERENCE_SCHEDULER.md#matmul-gemv-streaming)). Needs a kernel built with `kernels.matmul.gemv_max_m > 0`. Bit-identical either way. |
| `--plan` | off | Choose MatMul tactics and the issue order from the target bitstream's performance model (`perf_models/kv260/<bitstream-id>.json`, made once with `perf_calibrate.py`) instead of the cost model's defaults; a choice changes only where measurements show it faster ([§Planning](../../doc/scheduler/INFERENCE_SCHEDULER.md#planning---plan)). Bit-identical results. |
| `--perf-model FILE` | by bitstream | The performance model `--plan` uses. |
| `--plan-report` | off | Add the report's "Planning" section (predicted time, lane busy times, where the CPU waits) without changing the project. With `--plan` or `--plan-report`, `timeline.html` is written next to `report.md` ([Timeline](#timeline)). |
| `--pool-budget-mib MIB` | unplanned pool | `--plan`: the intermediates' pool a new issue order may use. |
| `--timeline-profile [PHASE=]FILE` | none | With `--plan` / `--plan-report`: a board profile of the project whose measured per-layer times `timeline.html` shows next to the prediction ([Timeline](#timeline)). |
| `--entry-weights NAME=W,...` | decode 64, head 64, others 1 | `--plan`: how often each entry runs, for the kernel widths a Llama project's entries share (`llm_entries.entry_graphs`, i.e. `generate_llm_project.py`, which takes the same planning options). |

**Memory.**  While it runs, the scheduler keeps the model's weights in a temporary
weight store next to the output directory (`axi-weights-*`, removed at the end): every
large array is written there and read back through memory mapping, so the run needs
little RAM even for a large model, and about 7 bytes of disk per parameter
(what nothing reads any more is deleted as the run goes on; the project's weight files are
hard links to the store's, so they take no second copy).
`AXI_WEIGHT_STORE=DIR` makes the store inside `DIR` instead; `AXI_WEIGHT_STORE=off` keeps
the weights in memory.  The generated project is the same either way
([§Generator memory](../../doc/scheduler/INFERENCE_SCHEDULER.md#generator-memory-the-weight-store)).

### Examples

```bash
# Minimal: generate a project in ./single_add_inference/
python inference_scheduler.py test/models/single_add.onnx

# Specify output directory
python inference_scheduler.py model.onnx --out-dir /tmp/my_project

# Copy driver sources from the build's driver output (one directory holding
# the files of every kernel the model uses)
python inference_scheduler.py model.onnx --out-dir /tmp/my_project \
    --driver-dir ../build/kernels/vectorop_rtl/driver/VectorOPKernel_v1_0/src

# Embed everything inline (no external files, larger C sources)
python inference_scheduler.py model.onnx --embed-large-weights --embed-large-expected

# Multi-entry project (e.g. an LLM's decode step and LM head)
python inference_scheduler.py --entry decode=test/models/llama_tiny_decode.onnx \
    --entry head=test/models/llama_tiny_head.onnx --out-dir /tmp/multi

# Planned project: tactics and issue order from the bitstream's performance
# model (perf_models/kv260/<bitstream-id>.json, made once per bitstream with
# perf_calibrate.py; technical reference §Planning)
python inference_scheduler.py model.onnx --out-dir /tmp/my_project --plan
```

### Console Output

The scheduler prints a summary to stderr:

```
Model      : test/models/single_add.onnx
Inputs     : ['X[1, 256]']
Outputs    : ['Y[1, 256]']
Nodes      : 1
  [  0] Add          [1, 256] x [1, 256] -> [1, 256]
Output dir : /tmp/single_add_inference
Driver     : driver/ is empty — see driver/README.md

Generated project:
  /tmp/single_add_inference/CMakeLists.txt
  /tmp/single_add_inference/include/inference.h
  /tmp/single_add_inference/include/inference_prof.h
  /tmp/single_add_inference/include/inference_ddr.h
  /tmp/single_add_inference/src/inference.c
  /tmp/single_add_inference/src/inference_buf.c
  /tmp/single_add_inference/src/inference_prof.c
  /tmp/single_add_inference/src/inference_ddr.c
  /tmp/single_add_inference/src/ddr/
  /tmp/single_add_inference/test/test_inference.c
  /tmp/single_add_inference/scripts/check_inference_setup.sh
  /tmp/single_add_inference/rpu/rpu_host.c
  /tmp/single_add_inference/driver/
  /tmp/single_add_inference/report.md
```

When MatMuls are lowered onto ConvKernel the summary adds a
`MatMul->Conv:` line (MatMuls moved, ConvKernel calls, estimated ms on both
engines at the 250 MHz kernel clock); large weights / host tables / GT arrays add
`Weights :`, `Host tables:` and `Expected :` lines.

---

## 5. Generated Project Layout

```
<out_dir>/
│
├── CMakeLists.txt
│     Cross-platform build system. Selects bare-metal, Linux or the BCU-1525 card
│     (x86 host, doc/plans/BCU1525_PLAN.md §3.2) via
│     -DINFERENCE_TARGET=BARE_METAL|LINUX|LINUX_PCIE at cmake configure time.
│     Produces static library libinference.a and test executable test_inference.
│
├── include/
│   ├── inference.h
│   │     Public API: Data_t typedef, array-size macros, DMA buffer API,
│   │     inference_init() / inference_run() / inference_deinit() declarations,
│   │     UIO instance-name defaults, kernel_id_t and the Cortex-R5 policy
│   │     (INFERENCE_RPU_*), per-layer name table accessors.
│   ├── inference_prof.h          Per-layer profiler (no-ops unless
│   │                             -DINFERENCE_PROFILING=ON; doc/scheduler/PROFILER.md)
│   ├── inference_ddr.h           DDR-traffic counters used by the profiler
│   ├── inference_irq.h           kernel_wait() on the kernels' UIO interrupts (Linux)
│   ├── inference_rpu.h           The Cortex-R5 recorder (Linux; doc/plans/RPU_PLAN.md §9)
│   ├── rpu_ctrl.h                Its protocol with the R5 firmware
│   └── inference_pcie.h          The BCU-1525 card from an x86 host (LINUX_PCIE)
│
├── src/
│   ├── inference.c
│   │     Core implementation. Contains weight ROM arrays, DMA buffer views,
│   │     the run_*() kernel dispatch helpers, kernel_wait(), host-op helpers
│   │     (when the model has host ops), and the generated inference_init() /
│   │     inference_deinit() and inference_run() function bodies.
│   │
│   ├── inference_buf.c
│   │     Platform-specific DMA buffer allocator and cache sync.
│   │     Three implementations selected at compile time:
│   │       LINUX_PCIE: host copies and card ranges, DMA at every sync, the
│   │                   kernel drivers' Initialize on their BAR0 slots
│   │       Linux:      XRT buffer objects (xclAllocBO / xclMapBO / xclSyncBO),
│   │                   mapped cacheable by default
│   │       Bare-metal: the inference_buf_pool_set() region, else malloc(),
│   │                   + Xil_DCacheFlushRange / Xil_DCacheInvalidateRange
│   │
│   ├── inference_prof.c, inference_ddr.c, inference_ddr_backend.h
│   ├── inference_irq.c, inference_rpu.c   (LINUX target only)
│   ├── inference_pcie.c, inference_seq.c  (LINUX_PCIE only: the card, its command sequencer)
│   └── ddr/zuplus_apm.c          ZynqMP APM DDR-counter backend
│
├── test/
│   └── test_inference.c
│         On-device smoke test. Fills inputs with a deterministic ramp pattern,
│         runs inference_run(), prints the first 8 output elements, and compares
│         every output element against gold-standard values pre-computed by the
│         Python fixed-point simulator.
│
├── scripts/
│   └── check_inference_setup.sh
│         Preflight checker for the Linux/XRT path. Verifies that xrt.h,
│         libxrt_core.so, and /dev/dri/renderD* are accessible before a build.
│
├── rpu/
│   └── rpu_host.c                The gate of the project on the Cortex-R5 (LINUX:
│                                 make rpu_host; rpu_board.py): R5 vs A53, bit for bit
│
├── driver/
│   │   Hardware kernel driver sources for every active kernel, copied
│   │   verbatim (flat layout, no per-kernel sub-directories) from the
│   │   --driver-dir argument.  When --driver-dir is omitted the
│   │   directory contains a stub README listing the files that would
│   │   be needed for the kernels this model uses.
│   ├── xvectoropkernel.h / .c / _hw.h / _sinit.c / _linux.c
│   ├── xmatmulkernel.h   / .c / _hw.h / _sinit.c / _linux.c
│   ├── xconvkernel.h     / .c / _hw.h / _sinit.c / _linux.c
│   ├── xpoolingkernel.h  / .c / _hw.h / _sinit.c / _linux.c
│   └── xrowopskernel.h   / .c / _hw.h / _sinit.c / _linux.c
│
├── weights/                      (only when model has large weight tensors
│   │                              or large host tables)
│   └── <name>.dat                Raw little-endian binary weight data; loaded
│                                 at runtime by fread() in inference_init().
│
├── expected/                     (only when model has large output tensors)
│   └── <name>.dat                Raw little-endian binary GT expected data;
│                                 loaded at runtime by fread() in test_inference.c.
│
├── report.md                     Model summary (unless --no-report; §11)
└── timeline.html                 With --plan / --plan-report: the predicted execution (§11)
```

---

## 6. Generated C API Reference

### Data Type and Size Macros (inference.h)

```c
/* Element type — ap_fixed<16,8>: 16-bit two's-complement, value = (int16_t)bits / 256.0 */
typedef uint16_t Data_t;
#define INFERENCE_BYTES_PER_ELEM  2u

/* AXI burst alignment — all broadcast chunk strides are multiples of this */
#define INFERENCE_ALIGN_BYTES  16u
#define INFERENCE_ALIGN_ELEMS  (INFERENCE_ALIGN_BYTES / INFERENCE_BYTES_PER_ELEM)
#define INFERENCE_ALIGN_UP(n)  (((n) + INFERENCE_ALIGN_ELEMS - 1u) & ~(INFERENCE_ALIGN_ELEMS - 1u))

/* DMA buffer sizes for model inputs and outputs */
#define INFERENCE_X_SIZE  256u   /* shape=[1, 256] */
#define INFERENCE_Y_SIZE  256u   /* shape=[1, 256] */

/* For broadcast models, chunk macros are also emitted: */
#define INFERENCE_Y_CHUNK         64u    /* data elements per kernel call */
#define INFERENCE_Y_CHUNK_STRIDE  INFERENCE_ALIGN_UP(INFERENCE_Y_CHUNK)

/* Advisory DMA size (Linux; printed by scripts/check_inference_setup.sh) */
#define INFERENCE_BUF_POOL_SIZE_BYTES  4096u
```

> **Pool sizing note:** `INFERENCE_BUF_POOL_SIZE_BYTES` is a conservative
> upper bound — every weight, intermediate and graph I/O buffer 64-byte
> aligned, **without** slot reuse (or the laid-out pool, when bank-phase
> padding makes it larger), rounded up to 4 KiB.  The pool that
> `inference_init()` actually allocates is smaller: intermediate tensors with
> non-overlapping execution lifetimes share a slot (event-stream liveness,
> [SCHEDULER_DAG.md](SCHEDULER_DAG.md) §5–§6); `report.md` lists the real
> pool size under "Activation memory".

### DMA Buffer API (inference.h)

The `inference_buf_t` type abstracts DMA-capable memory. The same type works on
both Linux (XRT buffer objects) and bare-metal (malloc with identity mapping).

```c
/* Defined in the header (not opaque) so inference.c can declare static views */
struct inference_buf { void *virt; uint64_t phys; unsigned count; ... };
typedef struct inference_buf inference_buf_t;

/* Bare metal: the DMA region the pool is carved from (call before
 * inference_init(); without it the standalone heap) */
void   inference_buf_pool_set(uintptr_t base, size_t bytes);

/* Allocate a buffer for n_elem Data_t elements (Linux: one XRT BO, 64-byte
 * rounded, cleaned once) */
inference_buf_t *inference_buf_alloc(unsigned n_elem);

/* Reference counting; inference_buf_free() == inference_buf_release() */
void inference_buf_retain(inference_buf_t *buf);
void inference_buf_release(inference_buf_t *buf);
void inference_buf_free(inference_buf_t *buf);

/* Sub-buffer view of base (no allocation; never freed) */
void inference_buf_init_view(inference_buf_t *view, inference_buf_t *base,
                             unsigned offset_elems, unsigned count_elems);

/* CPU-accessible virtual pointer (for reading/writing from the CPU) */
Data_t  *inference_buf_ptr(inference_buf_t *buf);

/* Physical DDR address — programmed into AXI-Lite DMA registers */
uint64_t inference_buf_phys(const inference_buf_t *buf);

/* Number of Data_t elements allocated */
unsigned inference_buf_count(const inference_buf_t *buf);

/* 1 when the CPU mapping is cacheable (Linux default; -DINFERENCE_BUF_CACHEABLE=OFF
 * or env INFERENCE_BUF_CACHEABLE=0 selects the non-cacheable mapping) */
static inline int inference_buf_is_cached(const inference_buf_t *buf);

/* Cache sync — called automatically by inference_run() */
void inference_buf_sync_to_device(inference_buf_t *buf);   /* clean: before a kernel reads OR writes */
void inference_buf_sync_from_device(inference_buf_t *buf); /* invalidate: after a kernel wrote */

/* Conversion between float and Data_t's number format (see the note in §7) */
void inference_buf_fill_float(inference_buf_t *buf, const float *src, unsigned n);
void inference_buf_read_float(const inference_buf_t *buf, float *dst, unsigned n);
```

### Inference API (inference.h)

```c
/*
 * inference_init() — open the hardware kernel(s), allocate DMA buffers for all
 * internal weights and intermediate tensors, load weight data, and flush to DDR.
 *
 * One const char * parameter per hardware kernel active in the model, in
 * registry order: VectorOPKernel, MatmulKernel, ConvKernel, PoolKernel,
 * RowOpsKernel.
 * Only kernels actually used by the model appear in the signature.
 *
 * Each instance name:
 *   Linux:      UIO sysfs name (the DT node label, e.g. "fabric_vecop" for
 *               dts/kv260/cormorant.dts; `cat /sys/class/uio/uio*/name`)
 *   Bare-metal: the parameters are UINTPTR AXI-Lite base addresses instead
 *               (INFERENCE_RPU_INIT_ARGS, from xparameters.h)
 * inference.h provides defaults as INFERENCE_<KERNEL>_INSTANCE macros
 * ("VectorOPKernel_0", "MatmulKernel_0", "ConvKernel_0", "PoolKernel_0",
 * "RowOpsKernel_0"),
 * overridable with -DINFERENCE_<KERNEL>_INSTANCE=... at CMake configure time.
 *
 * Returns 0 on success, non-zero on failure.
 * On failure, inference_deinit() is called internally — do not call it again.
 */

/* VectorOP only (element-wise models): */
int inference_init(const char *vectoropkernel_instance);

/* VectorOP + MatmulKernel (FC / dense layers with activations): */
int inference_init(const char *vectoropkernel_instance,
                   const char *matmulkernel_instance);

/* Full CNN — four kernels (actual signature is model-specific; a model with
 * row-ops nodes adds const char *rowopskernel_instance last): */
int inference_init(const char *vectoropkernel_instance,
                   const char *matmulkernel_instance,
                   const char *convkernel_instance,
                   const char *poolkernel_instance);

/*
 * inference_run() — execute the full inference graph.
 *
 * Signature varies by model: all graph inputs first, then all graph outputs.
 * Examples:
 *   Single input, single output: inference_run(X, Y)
 *   Two inputs, one output:      inference_run(X1, X2, Y)
 *   One input, two outputs:      inference_run(X, Yadd, Yrelu)
 *   Two inputs, two outputs:     inference_run(X1, X2, Yadd, Yrelu)
 *
 * The caller allocates input and output buffers with inference_buf_alloc() and
 * fills inputs via inference_buf_ptr() before calling this function.
 * After the call, results are available at inference_buf_ptr(output).
 *
 * Flushes all graph inputs and cleans all graph outputs, executes the full
 * kernel / host-op sequence, drains every lane, then invalidates all graph
 * outputs.
 *
 * Integer inputs / outputs (token ids, masks) hold raw int16 values; tensors
 * the model's axi.numeric metadata places in host memory are plain pointers
 * (const int32_t *ids, float *logits).  A multi-entry project (--entry)
 * declares one inference_run_<entry>() per graph instead.
 */
void inference_run(inference_buf_t *<inputs...>, inference_buf_t *<outputs...>);

/*
 * inference_deinit() — release all DMA buffers and close the pool.
 * Call once when done. Safe to call even if inference_init() partially failed.
 */
void inference_deinit(void);

/* Per-layer names (one entry per scheduled node) for the profiler */
#define INFERENCE_NUM_LAYERS  N
unsigned            inference_num_layers(void);
const char *const  *inference_layer_names_ptr(void);
```

Build / run-time knobs of the generated library (`INFERENCE_BUF_CACHEABLE`,
`INFERENCE_HOST_THREADS`, `INFERENCE_PROFILING`, `INFERENCE_WAIT`) are listed in the technical
reference, [§Generated C API](../../doc/scheduler/INFERENCE_SCHEDULER.md#generated-c-api).

---

## 7. Usage Examples

### Minimal Usage (C application)

```c
#include "inference.h"
#include <stdio.h>

int main(void)
{
    inference_buf_t *X, *Y;
    Data_t          *x_ptr, *y_ptr;
    unsigned         i;

    /* 1. Initialise: open UIO device, allocate weight buffers, load weights.
     *    The argument is the UIO sysfs name, not a /dev path. */
    if (inference_init(INFERENCE_VECTOROPKERNEL_INSTANCE) != 0) {
        fprintf(stderr, "init failed\n");
        return 1;
    }

    /* 2. Allocate I/O buffers from the DMA pool */
    X = inference_buf_alloc(INFERENCE_X_SIZE);
    Y = inference_buf_alloc(INFERENCE_Y_SIZE);

    /* 3. Fill input (e.g., 1.0 for all elements) */
    x_ptr = inference_buf_ptr(X);
    for (i = 0; i < INFERENCE_X_SIZE; i++)
        x_ptr[i] = (Data_t)0x0100;   /* ap_fixed<16,8>: 1.0 = 0x0100 */

    /* 4. Run inference — handles all DMA sync internally */
    inference_run(X, Y);

    /* 5. Read results via the CPU virtual pointer */
    y_ptr = inference_buf_ptr(Y);
    printf("Y[0] = %.4f\n",
           (double)(int16_t)y_ptr[0] / 256.0);  /* ap_fixed<16,8> decode */

    /* 6. Cleanup */
    inference_buf_free(X);
    inference_buf_free(Y);
    inference_deinit();
    return 0;
}
```

### Converting Floats

For the default `ap_fixed<16,8>` element type `Data_t` is `uint16_t` holding
the raw two's-complement bits (`value = (int16_t)bits / 256.0`).
`inference_buf_fill_float` / `inference_buf_read_float` convert values in
`Data_t`'s own number format: `fill_float` scales by 2^F, rounds half to
even and saturates (the same encoding the scheduler uses for weights, NaN
→ 0); `read_float` returns `bits / 2^F`.  With a `float32` build they are
plain casts.

```c
float xin[INFERENCE_X_SIZE], yout[INFERENCE_Y_SIZE];
for (i = 0; i < INFERENCE_X_SIZE; i++)
    xin[i] = (float)i * 0.01f;
inference_buf_fill_float(X, xin, INFERENCE_X_SIZE);

inference_run(X, Y);

inference_buf_read_float(Y, yout, INFERENCE_Y_SIZE);
printf("Y[0] = %.4f\n", yout[0]);
```

### Repeated Inference (streaming use case)

Weights are loaded once in `inference_init()`. Calling `inference_run()` in a
loop just updates the input buffer and fetches a new output — no re-initialization:

```c
inference_init(INFERENCE_VECTOROPKERNEL_INSTANCE);
X = inference_buf_alloc(INFERENCE_X_SIZE);
Y = inference_buf_alloc(INFERENCE_Y_SIZE);

for (frame = 0; frame < n_frames; frame++) {
    load_frame(frame, inference_buf_ptr(X));
    inference_run(X, Y);
    process_result(inference_buf_ptr(Y));
}

inference_buf_free(X);
inference_buf_free(Y);
inference_deinit();
```

---

## 8. Large Tensor Handling

For models with large weight tensors or large output tensors, embedding them
directly as C array literals would produce megabyte-sized source files that
are slow to compile and hard to read. The scheduler splits them into external
binary files instead.

### Large Weights (> 4096 elements)

Weight tensors exceeding 4096 elements are written to `weights/<name>.dat`
instead of being embedded in `inference.c`:

```
# Small weight — embedded inline:
static const uint16_t _rom_bias[64] = { 0x0100, 0x0100, ... };

# Large weight — external file:
/* External weight 'kernel'  shape=[64,64,3,3]  numel=36864
 * Loaded at inference_init() from weights/kernel.dat */
static inference_buf_t *kernel = NULL;
```

At runtime, `inference_init()` calls `_load_weight(kernel, "kernel", 36864u)`,
which opens `weights/kernel.dat` and `fread()`s the binary data directly into
the DMA buffer.

The `.dat` file format is raw little-endian `uint16_t` values (for `ap_fixed<16,8>`),
in the same encoding and layout as the inline ROM arrays (the kernel's packed
image for Conv weights and constant MatMul B). No header or metadata.  Host
tables of the `axi.llm` ops larger than 64 KiB (`TABLE_FILE_BYTES` in
`src/llm_nodes.py`, e.g. an `LlmEmbed` table) are written to
`weights/<name>.dat` the same way.

**Threshold**: `LARGE_WEIGHT_THRESHOLD = 4096` (in `src/tensor.py`)

**Override**: `--embed-large-weights` forces all weights inline regardless of size.

### Large Expected GT Arrays (> 4096 elements)

The same approach is applied to the expected output arrays in `test_inference.c`:

```c
/* Small expected — embedded inline: */
static const uint16_t expected_Y[256] = { 0x0200, 0x0200, ... };

/* Large expected — loaded from file: */
static uint16_t *expected_Y = NULL;  /* 8192 elem — loaded from expected/Y.dat */
```

The test program loads large expected arrays with `_load_expected()` before the
comparison loop, and frees them in the cleanup section.

**Threshold**: `LARGE_EXPECTED_THRESHOLD = 4096` (in `src/codegen/_simulate.py`)

**Override**: `--embed-large-expected` forces all GT arrays inline.

### Runtime Path Configuration

Both helpers take their directory from a compile-time macro:

```cmake
# CMake cache variable: the directory that contains weights/ on the target
# (default: the generated project's source directory)
cmake -DINFERENCE_WEIGHTS_DIR=/mnt/sd/my_model
```

`_load_expected()` reads `INFERENCE_EXPECTED_DIR "/expected/<name>.dat"`;
that macro defaults to `"."` (the current working directory) and is not a
CMake option — pass it as a compile definition
(`-DCMAKE_C_FLAGS='-DINFERENCE_EXPECTED_DIR=\"/mnt/sd/my_model\"'`) or run
`test_inference` from the project directory.

---

## 9. Building the Generated Project

### Bare-Metal (Xilinx Vitis / SDK)

```bash
cd <out_dir>
mkdir build && cd build
cmake .. \
    -DINFERENCE_TARGET=BARE_METAL \
    -DCMAKE_TOOLCHAIN_FILE=/path/to/toolchain-aarch64-none-elf.cmake \
    -DBSP_INCLUDE_DIR=<bsp>/psu_cortexa53_0/include
make
```

`BARE_METAL` is the default `INFERENCE_TARGET`.  CMake compiles against the
Xilinx standalone BSP headers (xil_cache, xparameters); no `_sinit.c` is
built: `inference_init()` takes the kernels' AXI-Lite base addresses
(`INFERENCE_RPU_INIT_ARGS` from `xparameters.h`) and calls each driver's
`CfgInitialize`.

### Linux (KV260 Ubuntu / PetaLinux)

```bash
# On target or with sysroot:
cd <out_dir>
sh scripts/check_inference_setup.sh   # verify XRT prerequisites
mkdir build && cd build
cmake .. -DINFERENCE_TARGET=LINUX \
    -DINFERENCE_VECTOROPKERNEL_INSTANCE=\"fabric_vecop\" \
    -DINFERENCE_MATMULKERNEL_INSTANCE=\"fabric_matmul\" \
    -DINFERENCE_CONVKERNEL_INSTANCE=\"fabric_conv\" \
    -DINFERENCE_POOLKERNEL_INSTANCE=\"fabric_pool\" \
    -DINFERENCE_ROWOPSKERNEL_INSTANCE=\"fabric_rowops\"
make
```

CMake selects each active kernel's `driver/x<kernel>_linux.c` and links
against XRT (`pkg-config xrt`, else `-DXRT_DIR=<prefix>`, default
`/opt/xilinx/xrt`, for `libxrt_core.so`).  The
`-DINFERENCE_<KERNEL>_INSTANCE=<uio name>` defines fix the kernel instance
names `test_inference` opens (`-DINFERENCE_BUILD_TEST=OFF` skips building
it): the generated `inference.h` defaults (`VectorOPKernel_0`, …) are not
the names of the Cormorant overlay (`fabric_*`, `dts/kv260/cormorant.dts`),
and without the defines `inference_init()` fails.  Defines of kernels the
model does not use are ignored (CMake warns that they were not used).

### Driver Sources

If `--driver-dir` was not supplied, copy the driver sources of every kernel
the model uses before building (flat, no per-kernel sub-directories):

```bash
cp <repo>/build/kernels/vectorop_rtl/driver/VectorOPKernel_v1_0/src/*.{c,h} <out_dir>/driver/
cp <repo>/build/kernels/conv_rtl/driver/ConvKernel_v1_0/src/*.{c,h} <out_dir>/driver/
cp <repo>/build/kernels/matmul_rtl/driver/MatmulKernel_v1_0/src/*.{c,h} <out_dir>/driver/
cp <repo>/build/kernels/pool_rtl/driver/PoolingKernel_v1_0/src/*.{c,h} <out_dir>/driver/
cp <repo>/build/kernels/rowops_rtl/driver/RowOpsKernel_v1_0/src/*.{c,h} <out_dir>/driver/
```

The drivers are the RTL kernels' (the HLS drivers' API), written by `make
driver_vectorop_rtl` / `make driver_conv_rtl` / `make driver_matmul_rtl` /
`make driver_pool_rtl` / `make driver_rowops_rtl`.
See `driver/README.md`.

---

## 10. Running Tests

### Python Unit Tests (development)

```bash
cd inference-scheduler

# Run the full test suite (2072 tests; test_bert_base.py downloads the 435 MB
# bertsquad-12 model into demo/bert_squad/assets/ on its first run)
.venv/bin/python -m pytest test/ -v

# Run a specific test module
.venv/bin/python -m pytest test/test_source.py -v

# Run tests matching a keyword
.venv/bin/python -m pytest test/ -k "broadcast" -v
```

Most test classes require the test models. Run all model generators before running
the test suite (see [Installation and Setup](#3-installation-and-setup)).

### On-Device Test (C)

After building the generated project:

```bash
# On Linux target (run from the project directory so ./expected/ resolves):
sudo ./build/test_inference

# Expected output:
inference_init OK
Output 'Y' (256 elem, first 8):
  [0] (0.5000)
  [1] (0.5039)
  ...
test_inference PASSED
```

The test passes when every output element matches the gold-standard value
computed by the Python fixed-point simulator (exact integer comparison on
`Data_t` values; host-memory outputs are compared bit for bit).

`test_inference` takes no arguments: the UIO instance names are the
`INFERENCE_<KERNEL>_INSTANCE` macros, fixed at configure time:

```bash
cmake .. -DINFERENCE_TARGET=LINUX \
    -DINFERENCE_VECTOROPKERNEL_INSTANCE=\"fabric_vecop\"
```

### Automated Remote Testing

```mermaid
flowchart TD
    M["ONNX model\ntest/models/model.onnx"]
    GEN["inference_scheduler.py\nGenerate C project locally"]
    DRV["Bundle driver sources\nfrom local.driver_dirs"]
    UP["Upload project to board\nSSH / SFTP"]
    BUILD["Build on board\ncmake -DINFERENCE_TARGET=LINUX\nmake"]
    RUN["Execute test_inference binary\non board (sudo -n)"]
    CMP["Compare every output element\nvs Python GT simulation\nexact Data_t match"]
    RES{all elements match?}
    PASS(["PASSED ✓"])
    FAIL(["FAILED — mismatch at element N"])

    M --> GEN --> DRV --> UP --> BUILD --> RUN --> CMP --> RES
    RES -->|yes| PASS
    RES -->|no| FAIL
```

`run_remote_tests.py` automates the full generate → upload → build → run cycle
for a list of models on a physical KV260. It handles SSH connectivity, driver
bundling, CMake build, and result comparison, reporting a PASSED/FAILED summary
for each model.

See **[doc/REMOTE_TESTING.md](REMOTE_TESTING.md)** for full setup and usage,
including the kernel benchmark runner `run_remote_perf.py` and the
calibration campaign `perf_calibrate.py` that makes the performance model
`--plan` needs.

---

## 11. Generated Report (`report.md`)

Every generated project includes a `report.md` file — a self-contained,
human-readable summary of what the scheduler did with the input model.
Disable with `--no-report`.

The report opens with a metadata table (model basename, full path,
SHA-256, timestamp, output directory, active dtype, hardware lanes
used) followed by these sections:

| Section | Contents |
|---------|----------|
| Inputs and outputs | Per-tensor shape, element count, byte count |
| Parameters | Total weight tensors / parameters / bytes; inline-vs-external `.dat` split |
| Weight quantization error *(fixed-point only)* | Per-weight `Max \|abs\|` / `NRMSE` / `SQNR (dB)`, with a "Used by" column linking each tensor to the consuming layer and role |
| Activation memory | Pool slot count after coloring, total pool size, naive baseline, saving in elements/bytes/percent |
| Hardware lanes | Per-lane usage check (`✓` / `–`) and node count |
| Cortex-R5 *(models with kernel calls)* | Who drives the kernels when the R5 firmware runs (`INFERENCE_RPU_RECOMMENDED`): kernel calls and batches per inference, the R5's overhead against the predicted time (`src/rpu_policy.py`) |
| Applied transformations | Gemm decomposition, activation fusion, MatMul on ConvKernel, planning (`--plan`), space-to-depth stem, fully-connected Conv → MatMul, pattern fusion, SiLU fusion, activation unit, constant-broadcast normalisation, host-CPU ops, ReshapeNode folding, buffer-pool reuse summary, cross-lane parallelism (overlapping starts / total starts) — each line only when it applies |
| Planning *(`--plan` / `--plan-report` only)* | Predicted time of one `inference_run()` from the performance and host-op models, CPU busy / waiting time, the issue-order result, busy time per lane, and where the CPU waits (the nodes whose kernels it waits for longest) |
| Layers | One row per `ScheduledNode` with op-specific notes (Conv: `k=⋯·s=⋯·p=⋯`, Pool: type+window, Matmul: shape sizes) plus, for fixed-point dtypes, per-layer truncation `Max \|abs\|` / `NRMSE` / `SQNR (dB)` |
| Generated artifacts | Every file written for this run |

### Timeline

With `--plan` or `--plan-report` the project also gets `timeline.html`: the
predicted execution of one `inference_run()` as an interactive timeline,
styled like Nsight Systems.  It is one self-contained file that opens in any
browser.

[![timeline.html of BERT-base: CPU and kernel lanes, a selected MatMul with its kernel registers, the lanes and longest nodes tables](../../doc/images/timeline_bert.png)](../../doc/images/timeline_bert.png)

*BERT-base (`inference_scheduler.py bertsquad-12-simplified.onnx --plan-report`),
965.5 ms predicted, zoomed to 160–340 ms.*
- **The selected node.** `_gemm_matmul_20` is a MatMul lowered to
  ConvKernel. The selection shows:
  - its one kernel call, with every register;
  - its inputs, with the weight marked;
  - its spans: 3 µs of CPU issue, then 3.4 ms of waiting while ConvKernel
    runs it;
  - arrows to its input and to its consumer, `_gemm_add_20` on
    VectorOPKernel.
- **Where the time goes.** The Lanes table shows ConvKernel busy for
  63.5 % of the run, and the CPU waiting 487.7 ms on it.

- **Rows.**  One row per lane: the CPU and each kernel. On the CPU row,
  host ops are colored, red hatching means the CPU is blocked on a kernel,
  amber a synchronous call, and gray-blue the register writes that start a
  kernel.
- **Navigation:**
  - wheel = zoom at the cursor;
  - drag = pan;
  - the Zoom in / Zoom out buttons (1.5× per click, around the selected node
    when it is in view) or W/S; A/D pan; F or the Fit button fits the run;
  - drag on the ruler to measure a range, then Z to zoom to it;
  - the overview strip on top shows the whole run and the visible window.
- **Selection.**  Click a node to see its time, whether the price was
  measured (`exact`) or fitted (`model`), its input shapes and tensors
  (weights marked), its output shape, and arrows to its inputs and
  consumers.
  - **Kernel calls:** every distinct call with its count and its predicted µs
    per call; a call shows its own price source only when the node's is
    `mixed`.
  - **Registers:** each call's register values (strides, padding, flags,
    opcodes …), with codes decoded, e.g. `op 4 (relu)`,
    `pool_type 0 (max)`.  These are the fields of `src/perf_calls.FIELDS`,
    and hovering a call shows its performance-model key. Double-click zooms to it.
- **Search:** `/` searches names, ops and classes.
- **The details panel.**  Drag the divider above it to resize it;
  double-click the divider to collapse or restore it. The page remembers
  the height.
- **Sharing.**  The view (entry, time window, selection) is kept in the
  URL, so a link reopens the same view.
- **Large graphs.**  Spans narrower than a pixel are merged, so the page
  stays smooth at any size.

**Measured per-layer times.**  `--timeline-profile FILE` adds a board
profile of the project, i.e. the per-layer times of a build with
`-DINFERENCE_PROFILING=ON`.  The file can be any of these:
- the program's output with the `LAYERS_JSON:` line of
  `inference_prof_dump_json()` (`PROFILE_PHASE: <entry>` before it names a
  multi-entry project's entry);
- a demo's `results.json` from `--profile-layers` (the image demo's list
  takes `resnet18=FILE`, the model's name, to pick one);
- `llm_board.py` / `tts_board.py --profile --out`.

Layers match nodes by the generated layer names.  The page then shows:
- **In the selection:** a `measured` row with the mean per run, the
  minimum and the number of runs, next to the predicted time of the same
  interval and the error.  On the timeline, a dashed yellow box from the
  node's start shows the measured time; a solid tick marks where the
  predicted interval ends.
- **"Measured vs predicted":** a table of the nodes with the largest
  differences.
- **"color: error vs measured":** in the header, it colors every bar by its
  error: ≤ 5 %, 5–15 %, 15–30 %, > 30 %, or not measured.

The profiler brackets a started kernel from its issue to the CPU passing
its wait.  So the measured time includes whatever the CPU did in between,
and it is compared with that same interval of the simulation
(`Timeline.windows`), not with the kernel's bar.  A host op or a
synchronous call is just its own time.

`perf_calibrate.py simulate --html FILE` writes the same view for the
shipped models' measured phases, with each prediction next to the board's
time and the per-layer times of every results file that has a profile.

A browser installed as a snap (Ubuntu's default Firefox) has a private
`/tmp`.  It reports "file not found" for a project generated under `/tmp`
(e.g. `--out-dir /tmp/out`).  Generate into your home directory, copy the
file there, or open it with a non-snap browser.

### Quantization metrics

For fixed-point dtypes (`ap_fixed<W,I>`), the report measures encoding
quality with three magnitude-weighted residual statistics on each
constant tensor and each kernel-bearing layer's output:

- **`Max |abs|`** — absolute upper bound on the residual `r` between the
  full-precision (float64) value and the value the kernel actually
  reads/writes. Round-to-nearest weights are bounded by ½ LSB; floor-
  truncation activations by 1 LSB.
- **`NRMSE`** — normalised RMS error, `‖r‖₂ / ‖signal‖₂`, expressed as
  a percentage. Magnitude-weighted, so a single near-zero element
  rounding across zero cannot inflate it the way per-element max-
  relative error does. This is the metric to track for end-to-end
  accuracy impact.
- **`SQNR (dB)`** — signal-to-quantisation-noise ratio,
  `20·log₁₀(‖signal‖₂ / ‖r‖₂)`. Standard fixed-point quality metric;
  higher is better. Round-to-nearest 16-bit on roughly-Gaussian
  weights typically yields ≥ 60 dB; values below ~30 dB indicate
  quantisation is starting to hurt accuracy.

The Layers table includes the same three columns for activations.
Layers whose output stays on the fixed-point grid (`Relu`, `MaxPool`,
integer `Add`/`Sub`) report `0` residual and `∞` SQNR.

For Float32 dtypes the quantisation columns and the weight-quant
sub-section are omitted entirely.

### Applied-transformations summary

The transformations section enumerates everything the scheduler did to
reshape the input graph before code generation:

- **Gemm decomposition** count — Gemm nodes rewritten to `MatMul + Add`
  by `OnnxGraph._preprocess_model`.
- **Activation fusion**, **MatMul on ConvKernel**, **Space-to-depth stem**,
  **Fully-connected Conv → MatMul**, **Pattern fusion**, **SiLU fusion**,
  **Activation unit**, **Constant broadcast normalisation**, **Host-CPU ops**
  — counts of the load-time rewrites described in the
  [technical reference](../../doc/scheduler/INFERENCE_SCHEDULER.md) (listed only when
  non-zero).
- **Planning** (`--plan` only) — the performance model used, how many
  MatMul choices it changed (each listed with old → new tactic and
  predicted ms), the predicted MatMul time before → after and, when the
  issue order changed, its simulated time
  ([§Planning](../../doc/scheduler/INFERENCE_SCHEDULER.md#planning---plan)).
- **Reshape folding** count — `ReshapeNode` outputs aliased to their
  source buffer (no kernel call, no allocation).
- **Buffer-pool reuse** — number of intermediates packed into how many
  pool slots, with shared-slot pair count. See
  [`SCHEDULER_DAG.md`](SCHEDULER_DAG.md) §5–§6 for the algorithm
  (event-stream liveness intervals, greedy slot colouring).
- **Cross-lane parallelism** — `<X> of <N> kernel starts dispatched
  while another lane was still in flight (overlap windows)`. Pulls
  directly from the event stream computed by
  `CodeGenerator._compute_event_stream`. See
  [`SCHEDULER_DAG.md`](SCHEDULER_DAG.md) for what counts as overlap.

### Sample

A truncated fragment from the report for `parallel_two_chains.onnx`:

```markdown
| Field             | Value                                |
|-------------------|--------------------------------------|
| Model             | `parallel_two_chains.onnx`           |
| Data type         | `ap_fixed<16,8>` (2 byte/elem)       |
| Hardware lanes used | VectorOPKernel, ConvKernel, PoolKernel |

…

### Weight quantization error (vs original float32)

| Tensor | Shape     | Elements | Used by           | Max |abs|  | NRMSE    | SQNR (dB) |
|--------|-----------|----------|-------------------|------------|----------|-----------|
| **All weights (worst)**       | -                 |`1.905e-03` | `0.417%` | `47.6 dB` |
| `Wa`   | [4,4,1,1] | 32       | [0] Conv (weight) |`1.905e-03` | `0.417%` | `47.6 dB` |
| `Wb`   | [4,4,1,1] | 32       | [3] Conv (weight) |`1.786e-03` | `0.408%` | `47.8 dB` |

…

| # | Op       | Lane             | Inputs     | Output | Notes | Out max |abs|| NRMSE    | SQNR (dB) |
|---|----------|------------------|------------|--------|-------|--------------|----------|-----------|
| 0 | `Conv`   | `ConvKernel`     | …          | `ca0`  | …     | `3.891e-03`  | `0.738%` | `42.6 dB` |
| 1 | `Relu`   | `VectorOPKernel` | …          | `ca1`  | …     | `0.000e+00`  | `0.000%` | `∞`       |
| 2 | `MaxPool`| `PoolKernel`     | …          | `ca2`  | …     | `0.000e+00`  | `0.000%` | `∞`       |
```

The report is regenerated on every scheduler run — there is no need
to delete `report.md` before re-running. It can also be inspected
without checking out the project: it's just markdown, viewable in any
editor or git web UI.
