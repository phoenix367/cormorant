# CLAUDE.md — inference-scheduler

Python code-generator that parses an ONNX model and emits a complete C project
that runs inference on the Xilinx KV260 FPGA using up to five hardware kernels:
VectorOPKernel (element-wise), MatmulKernel (matmul/FC), ConvKernel (2-D conv,
incl. depthwise, and MatMuls lowered with swapped operand roles),
PoolingKernel (2-D pooling) and, where the platform has it, RowOpsKernel (the
row-ops unit: LayerNorm and the frontends' residual adds, RMSNorms, SiLU·up on
int16 / int32 DMA rows — `src/rowops_nodes.py`, `../doc/plans/HOSTOPS_PLAN.md`).
Ops no kernel implements (Softmax, LayerNorm,
Gelu, Transpose, Slice / Split copies, Concat, Resize, Gather, OneHot, Cast,
SpaceToDepth and the `axi.llm` Llama decoder, vision-encoder, text-to-speech,
stereo depth and speech-to-text ops) run as host-CPU code inside `inference_run()`. Reshape-class ops are buffer aliases with no hardware call;
Gemm is decomposed to MatMul + Add at load time. Several graphs can share one
library and weight pool (multi-entry projects, `--entry`). The opt-in `--plan`
mode picks MatMul tactics and the issue order from the bitstream's measured
performance model (`perf_models/`, `../doc/plans/TACTICS_PLAN.md`).

The technical reference is `../doc/scheduler/INFERENCE_SCHEDULER.md`; the user guide is
`doc/USER_GUIDE.md`.

## Quick Start

```bash
cd inference-scheduler
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# Generate all test ONNX models (required before running tests)
.venv/bin/python test/gen_all_models.py      # runs every gen_*_models.py below
# or individually:
.venv/bin/python test/gen_test_models.py
.venv/bin/python test/gen_matmul_models.py
.venv/bin/python test/gen_mixed_kernel_models.py
.venv/bin/python test/gen_conv_models.py
.venv/bin/python test/gen_pool_models.py
.venv/bin/python test/gen_reshape_gemm_models.py
.venv/bin/python test/gen_mixed_all_kernels_models.py
.venv/bin/python test/gen_parallel_models.py
.venv/bin/python test/gen_bert_models.py
.venv/bin/python test/gen_llama_models.py    # imports ../demo/chat/scripts/llm_study.py
.venv/bin/python test/gen_activation_models.py
.venv/bin/python test/gen_softmax_models.py

# Run all tests
.venv/bin/python -m pytest test/ -v

# Lint — same invocation CI uses; configuration lives in pyproject.toml.
# Run from inference-scheduler/ (the dot scopes ruff to the whole package,
# including the top-level run_remote_*.py / upload_bitstream.py scripts).
.venv/bin/ruff check .        # ruff is in requirements.txt ('ruff>=0.15,<0.16', CI's version)

# Generate a C inference project
.venv/bin/python inference_scheduler.py test/models/mixed_ops.onnx --out-dir /tmp/out
```

## CLI

```
python inference_scheduler.py <model.onnx> [options]
python inference_scheduler.py --entry NAME=MODEL.onnx [--entry ...] [options]

Options:
  --entry NAME=MODEL.onnx    Multi-entry project (src/codegen/multi.py): one library,
                             inference_run_NAME() per graph, one weight pool; repeat
                             per entry, replaces the positional model
  --out-dir DIR              Output directory (default: ./<stem>_inference/,
                             ./multi_inference/ with --entry)
  --driver-dir DIR           Copy the drivers of every active kernel from this path
  --embed-large-weights      Inline all weights as C arrays (skip .dat files)
  --embed-large-expected     Inline all GT arrays in test_inference.c
  --no-report                Skip report.md
  --no-fuse-act              Keep Relu / Clip(0,6) as separate VectorOP calls
  --no-s2d-stem              Keep stride-2 Convs on <= 4 channels as they are
  --fc-conv {auto,always,off}
                             Fully-connected Convs (kernel = whole input, one output
                             pixel) as MatMul on MatmulKernel (default auto: >= 20 %
                             faster by the cost model; src/fc_conv.py)
  --dw-slice {auto,off}      Batch-1 depthwise Convs as several 16- / 32- / 64-channel
                             ConvKernel calls (taller output-row chunks; default auto:
                             >= 5 % faster by the cost model)
  --bank-phase {on,off}      A binary VectorOP's a, b, c in different DRAM banks
                             (pool slots at 16 KB bank phases; default on, ~20 %
                             faster memory-bound VectorOP calls; src/bank_phase.py)
  --no-fuse-patterns         No LayerNorm / GELU fusion, no constant-broadcast
                             normalisation
  --matmul-on-conv {auto,always,off}
                             Run MatMuls on ConvKernel with swapped operand roles
                             (default auto: where the cost model says it is faster)
  --no-matmul-on-conv        Same as --matmul-on-conv off
  --matmul-gemv {auto,always,off}
                             MatMuls on MatmulKernel's GEMV / image path (B in
                             ConvKernel's image, both read ports; HLS kernel: single-row
                             only; default auto: where the cost model says it is faster)

Planning (src/planning.py, ../doc/plans/TACTICS_PLAN.md; bit-identical results):
  --plan                     MatMul tactics and the issue order from the performance model
  --perf-model FILE          Model file (default: perf_models/kv260/<bitstream-id>.json of
                             the bitstream named in bitstream_config_kv260.json)
  --plan-report              Add the "Planning" section to report.md, change nothing
                             (--plan / --plan-report also write timeline.html: the predicted
                             execution as an interactive Nsight-style timeline)
  --pool-budget-mib MIB      --plan: pool limit for a new order (default: the unplanned pool)
  --entry-weights NAME=W,... --plan: entry frequencies for the kernel widths a Llama
                             project's entries share (llm_entries.entry_graphs, i.e.
                             generate_llm_project.py; default decode 64, head 64, others 1)
  --timeline-profile [PHASE=]FILE
                             a board profile (LAYERS_JSON: output, a demo results.json,
                             llm_board.py / tts_board.py --out): measured per-layer times
                             in timeline.html, next to the prediction
```

The CLI enables `fuse_act`, `s2d_stem`, `fuse_patterns`,
`matmul_on_conv="auto"`, `matmul_gemv="auto"`, `fc_conv="auto"` and
`dw_slice="auto"`; the `OnnxGraph` library defaults are `fuse_act=False`,
`s2d_stem=False`, `fuse_patterns=True`, `matmul_on_conv="auto"`,
`matmul_gemv="auto"`, `fc_conv="auto"`, `dw_slice="auto"`, `plan=None` (off).

## Preprocessing ONNX models — `simplify_onnx.py`

Most pre-trained ONNX models ship with a dynamic batch dim (`'N'`) and
trailing BatchNormalization layers that the scheduler can't consume
directly.  `simplify_onnx.py` is the one-shot fix:

```bash
# Pin batch=1, run onnxsim, fuse BN→Conv, write <stem>-simplified.onnx
python simplify_onnx.py model.onnx --batch 1

# Multi-input or non-batch dynamic dims need explicit shape(s) (repeatable)
python simplify_onnx.py bertsquad-12.onnx \
    --input-shape input_ids:0=1,256 --input-shape input_mask:0=1,256 \
    --input-shape segment_ids:0=1,256 --input-shape unique_ids_raw_output___9:0=1

# Custom output + post-save onnxruntime smoke test (random input)
python simplify_onnx.py model.onnx -o out.onnx --check

# Keep BN nodes for inspection (skips fuse_bn_into_conv; onnxsim may still fold them)
python simplify_onnx.py model.onnx --no-fuse-bn
```

Pipeline: `onnxsim.simplify(overwrite_input_shapes=…)` → optional
`onnxoptimizer.fuse_bn_into_conv` → `onnx.checker.check_model` → save.
Default output path is `<stem>-simplified.onnx` next to the input.  The
script prints a node-count delta with per-op-type changes highlighted —
e.g. resnet50-v1-12 collapses from 175 to 122 nodes with all 53 BNs
absorbed into the preceding Convs.

`--batch N` errors out on non-batch dynamic dims rather than guessing —
use `--input-shape NAME=D1,D2,…` for those.  The `*-simplified.onnx` and
`*_simplified.onnx` model files in this directory (local, not tracked) were
produced by (or can be regenerated with) this script; `resnet18-simplified-fused.onnx`
came from a different BN-fusion pipeline (see `doc/MODEL_PREPARATION.md` §1).

See `doc/MODEL_PREPARATION.md` for the full workflow, including handling
of unsupported ops that survive simplification (e.g. `BatchNormalization`
left in place, non-depthwise grouped Conv) and a worked example on
`resnet50-v1-12.onnx`.

## Generated Project Layout

```
<out_dir>/
├── CMakeLists.txt            INFERENCE_TARGET=BARE_METAL (default)|LINUX|LINUX_PCIE (the BCU-1525 card)
├── include/
│   ├── inference.h           Public API: Data_t, size macros, DMA buffer API,
│   │                         init/run/deinit declarations, UIO instance defaults
│   ├── inference_prof.h      Per-layer profiler (-DINFERENCE_PROFILING=ON)
│   ├── inference_ddr.h       DDR-traffic counters for the profiler
│   ├── inference_irq.h, inference_rpu.h, rpu_ctrl.h   the interrupt waits, the R5 recorder, its protocol
│   └── inference_pcie.h      the BCU-1525 card from an x86 host (LINUX_PCIE)
├── src/
│   ├── inference.c           Weight ROM arrays, run_*() helpers, kernel_wait(),
│   │                         host-op helpers, init/deinit/run bodies
│   ├── inference_buf.c       DMA buffer alloc/sync (Linux XRT BOs, bare-metal Xil, or LINUX_PCIE:
│   │                         host copies + card ranges, DMA syncs, the drivers' Initialize on BAR0)
│   ├── inference_prof.c, inference_ddr.c, inference_ddr_backend.h, ddr/zuplus_apm.c,
│   │   inference_rpu.c (the R5 recorder), inference_irq.c (the waits on the kernels' interrupts),
│   │   inference_pcie.c, inference_seq.c (LINUX_PCIE: the card, its command sequencer)
├── test/test_inference.c     On-device test: ramp fill → run → compare vs GT
├── scripts/check_inference_setup.sh
├── driver/                   Kernel driver sources, flat (copied or stub README.md)
├── rpu/rpu_host.c            The gate of the project on the Cortex-R5 (runtime/rpu/, RPU_PLAN B1):
│                         the library with inference_rpu_attach() against itself, bit for bit;
│                         built by the LINUX CMake as `rpu_host`
├── weights/                  External .dat files: weights > 4096 elems, host tables > 64 KiB
├── expected/                 External .dat files for large GT expected arrays (> 4096 elems)
├── report.md                 Model summary (unless --no-report; single-entry only)
└── timeline.html             With --plan / --plan-report: the predicted execution
```

## Source Layout

```
inference_scheduler.py   CLI entry point — ONNX → C project
simplify_onnx.py         CLI entry point — ONNX → ONNX (onnxsim + BN-fusion)
run_remote_tests.py      On-board correctness runner (SSH)
run_remote_perf.py       On-board kernel benchmark runner (SSH; bench_src/; --json OUT)
upload_bitstream.py      Load .bit + xclbin + .dtbo on the board (src/bitstream/)
perf_calibrate.py        Performance-model campaign for --plan: cases / run / fit / host /
                         simulate / rowops / all (--refine, --resume)
tools/fit_cost_model.py  Refit the engine cost model's board terms (src/cost_model.py) to a campaign
requirements.txt, pyproject.toml (ruff)
runtime/                 inference_prof / inference_ddr sources copied into projects; inference_rpu.[ch]
                         the Cortex-R5 recorder (src/inference_rpu.c of every project: with
                         inference_rpu_attach() the kernel calls, Starts and waits are recorded into a
                         command ring the R5 firmware replays with interrupt-driven waits; the host
                         ops and the outputs stay on the A53); runtime/rpu/ the firmware itself —
                         model-independent, one build per bitstream (rpu_main.c, rpu_irq.c, the
                         protocol rpu_ctrl.h, lscript.ld, CMake / toolchain) and the gate harness
                         rpu_host.c — ../doc/plans/RPU_PLAN.md §9; inference_irq.[ch] the A53's
                         waits on the kernels' UIO interrupts while it drives them (§12);
                         inference_pcie.[ch] the BCU-1525 card from an x86 host (the XDMA device
                         files, BAR0, DMA, the card-memory allocator the host's libraries share) and
                         inference_seq.c its command sequencer behind the R5 recorder's API (the
                         recorder's functions copied from inference_rpu.c, test_runtime_seq.py keeps
                         them equal) — ../doc/plans/BCU1525_PLAN.md §3.2, BCU1525_SEQ_PLAN.md §5;
                         test/ the C tests (test_inference_seq.c: a fake card)
rpu_board.py             Board tool: builds the firmware against the BSP (../tools/rpu/), loads it
                         through remoteproc (../board/kv260/rpu/rpu.dts), builds each project on the
                         board and runs its rpu_host (N inferences on the R5, bit for bit against
                         the A53); --mode irq: the A53 sleeping on the kernels' interrupts against
                         polling (no firmware; --spin-us)
bench_src/               C benchmark project used by run_remote_perf.py; calib_runner.c
                         times perf_calibrate.py's kernel-call batches on the board
perf_models/<platform>/  <bitstream-id>.cases / .calib / .json (kernel model), host.json
                         (host-op model); perf_models/README.md
src/
  dtype.py               DataType abstraction (ap_fixed<W,I>, float32)
  layout.py              TensorLayout frozen dataclass (numel, alloc, n_chunks, chunk, stride)
  tensor.py              TensorInfo: metadata + C declaration emitters
  kernels.py             KERNEL_REGISTRY: per-kernel driver files, UIO default, init param
  nodes.py               ScheduledNode (VectorOP), MatmulNode, ConvNode, MatmulConvNode,
                         PoolNode, ReshapeNode, SpaceToDepthNode
  host_nodes.py          HostNode family (Softmax, LayerNorm, Gelu, Transpose, Slice,
                         Resize, Concat, Gather, OneHot, Cast): numpy reference + C helpers
  vectorop_act.py        LeakyRelu / SiLU / Gelu on VectorOPKernel's activation unit (ops 6-9, acts 3-6)
  vectorop_smx.py, smx_nodes.py
                         VectorOPKernel's softmax (ops 10 / 11): its integer specification; its nodes
  llm_nodes.py           axi.llm ops (LlmEmbed, LlmRMSNorm, LlmResAdd, LlmAttention,
                         LlmSiluMul, LlmGeluMul, LlmSelectRow, LlmDequant, LlmToHost, LlmAttnPrep /
                         LlmAttnSoftmax / LlmAttnMerge) + LlmAttnConvNode (FPGA q·Kᵀ / P·V;
                         static keys for the vision encoder); LlmAttnPrep with int8 caches is the
                         8-bit platform's host prep (heads beyond the unit's ROPE: Gemma 3, hprep)
  graph_builder.py       the frontends' shared plumbing (GraphBuilder: an entry graph's tensors with
                         their axi.numeric metadata, its float32 initializers, nodes, the ModelProto and
                         its info record; ExponentTable: the formats JSONs, a missing class an error;
                         the FPGA attention's exponents, q-image kernel width and per-group call order)
  llama.py               Llama frontend: config.json + safetensors + formats → entry graphs
                         (image_rows: a VLM text model's prefill reads image-feature rows;
                         i8k16: the 8-bit policy with an int16 K cache — Qwen3, ../doc/plans/CHAT_PLAN.md §33;
                         an 8-bit context beyond 1024 — Qwen3's 4096: the V cache interleaved by 2
                         (≤ 2048) or 4, q·Kᵀ in key ranges of 1280, a prefill's softmax beyond 1024
                         keys on the A53)
  llm_arch.py            the Llama config parser and its guard (problems(): every config.json key
                         the block does not implement, an unknown one); the study loads it by path
  checkpoint.py          safetensors checkpoints (one file or shards; bf16 / f16 / f32 → float32),
                         LazySafetensors / Tracked record the tensors read, check_consumed
  weight_store.py        the generators' weights on disk (active(): a store beside the output, deleted
                         at the end; spill(): arrays >= 64 KiB as read-only mapped views of its files —
                         TensorInfo / HostTable attributes, the frontends' initializers as references,
                         load(): an ONNX file's initializers moved in as it is read; zero pages as holes;
                         trim(), once the entries' graphs are built: a file goes when its last view does;
                         link(): a project's .dat a hard link to the store's file of a kernel image held
                         as storage words); the frontends write MatMul weights encoded (graph_builder
                         _mm_init, axi.numeric "wenc"); AXI_WEIGHT_STORE=off keeps them in memory —
                         ../doc/scheduler/INFERENCE_SCHEDULER.md §Generator memory
  llm_weights.py         the block's linears (LINEARS) and a checkpoint under the plain Llama names with
                         the extras folded in (fused q/k/v and gate/up, partial rotation's q/k
                         permutation, yarn / longrope's attention factor, Granite's multipliers, the
                         tied head) — study and frontend
  rope.py                RoPE: the scalings (linear, llama3, dynamic, yarn, longrope), partial and
                         interleaved rotation (Moonshine's), the tables
  vit.py                 Vision-encoder frontend (SmolVLM: SigLIP ViT + Idefics3 connector)
                         → the `vision` entry of a multi-entry project (attn_split=R:
                         softmax / P·V in R query-row parts, default 1; with rowops + vsmx
                         query_major scores for the softmax unit's row mode and the linears /
                         row ops in two pipelined row pieces, ../doc/plans/VLA_PLAN.md §4; i8: the
                         8-bit platform's — W8A16 linears on ConvKernel8, int8 K / V caches, the
                         keys-major 8-bit attention, ../doc/plans/INT8_PLAN.md §11.11 step 6)
  vit_nodes.py           the vision host ops (VitLayerNorm / AttnPrep / AttnSoftmax / Gelu /
                         ResAdd / EmbedAdd / PixelShuffle / SumDequant) + VIT_C helpers
  piper.py               Piper (VITS) text-to-speech frontend: the flow + HiFi-GAN decoder as the
                         fixed-size `chunk` entry (Conv exponents, folded 1-D convs, polyphase);
                         the text encoder as `encode_<T>` entries (length buckets, MatMuls and
                         attention on ConvKernel, one weight image shared by the buckets)
  tts_nodes.py           the TTS host ops (TtsPrep / Gate / Sum / FlowOut / Interleave / Pcm; the
                         encoder's TtsEmbed / RowPrep / AttnSoftmax / AttnRelAdd / AttnMerge / ResNorm /
                         EncOut) + TTS_C / TTS_ENC_C
  stereo.py              LightStereo-S stereo depth frontend: the PyTorch checkpoint (read without
                         torch) + calibrated formats -> one graph (BN folded, polyphase deconvs,
                         split stripes, exponent solver, per-channel conv weights via chexp)
  stereo_nodes.py        its ops: StereoVop / StereoSoftmax (VectorOP kernel nodes),
                         StereoInstanceNorm / PadEdge / Correlation / Upsample (host) + STEREO_C
  moonshine.py           Moonshine speech-to-text frontend: config + checkpoint + calibrated formats ->
                         encode_<T> buckets (the conv stem, the encoder over a runtime valid length, the
                         cross K / V states) and the decode entry (doc/plans/ASR_PLAN.md)
  asr_nodes.py           its ops: AsrFrames / AsrStemNorm / AsrStemGelu / AsrFrameCount / AsrArgmax
                         (host) and AsrCrossPrep / AsrCrossQ / AsrSwiGLU (row-ops nodes) + ASR_C
  vjepa2.py              V-JEPA 2 video-classifier frontend: config + checkpoint + calibrated formats -> the clip
                         entry (3-D RoPE on the row-ops unit, query parts of the 2048-token attention,
                         the attentive pooler; ../doc/plans/VJEPA2_PLAN.md)
  vjepa2_nodes.py        its ops: VjResCopy (row-ops COPY into / out of the int32 residual), VjCrossAttn
                         (the pooler's one-row cross attention, host), VjLogits (host) + VJ_C
  numeric.py             axi.numeric metadata: power-of-two exponents (MatMul and Conv weight
                         encoding; chexp: per-channel Conv exponents), host tensors, states
  fusion.py              Constant folding, Split lowering, LayerNorm / GELU fusion,
                         constant-broadcast normalisation
  matmul_lowering.py     MatMul → ConvKernel lowering pass (engine choice, geometry, row
                         split; _plan_matmul under --plan)
  planning.py            the opt-in --plan mode (options, model lookup, report line) —
                         ../doc/plans/TACTICS_PLAN.md
  perf_calls.py          KernelCall: the register values of a kernel call (every kernel node's
                         kernel_calls()), the bitstream id
  perf_model.py          per-bitstream kernel model (exact calls + fitted families), error bands
  perf_fit.py            fitting it from a calibration campaign (NNLS + k-NN correction)
  host_model.py          host-op timing model from board profiles
  tactics.py             a MatMul's tactics (conv geometries / row splits, tiled, GEMV / image)
  order_search.py        issue-order search on the timed event-stream replay (codegen/timing.py)
  matmul_gemv.py         MatmulKernel GEMV / image pass (B in ConvKernel's image)
  fc_conv.py             fully-connected Convs -> Flatten + MatMul + Reshape (+ bias Add)
  llm_entries.py         Llama entry graphs: prefill kernel widths shared with the
                         GEMV decode, one copy of every weight
  cost_model.py          ConvKernel / MatmulKernel (tiled + GEMV) cycle estimates
  bank_phase.py          DRAM bank phases of the pool slots (--bank-phase), their 4 KiB page starts
  _conv_hw_config.py, _matmul_hw_config.py, _pool_hw_config.py, _rowops_hw_config.py,
  _vectorop_hw_config.py platform JSON resolvers (kernels.{conv,matmul,pool,rowops,vectorop})
  rpu_policy.py          who drives the kernels when the Cortex-R5 firmware runs: the R5's
                         overhead (1.0 µs a call, 10.6 µs a batch, 61 µs an inference, 38 µs every
                         further R5 wake, fitted on the board) against
                         the predicted inference time (the perf model, else the analytic cost
                         model); <= 5 % -> the R5, else the A53 (INFERENCE_RPU_RECOMMENDED in
                         the header, per entry; report.md "Cortex-R5") — RPU_PLAN §9.3
  int8_spec.py           the 8-bit configuration's integer specification (../doc/plans/INT8_PLAN.md
                         §6): int8 weights per output channel, blocked int8 activations (a 3-bit
                         shift per block of 32, the producers' block rule), the exact block-shifted
                         MatMul and its 40-bit accumulator, requantization, the packed DSP pair,
                         the unsigned offset — the studies' i8 policies load it (llm_study.py)
  bert8.py               BERT-SQuAD on the 8-bit platform (../doc/plans/INT8_PLAN.md §11.11 step 5):
                         rewrite() turns bertsquad-12 into the 8-bit library's graph (W8A16 linears,
                         the int8-cache attention of Piper's 8-bit encoder, the token type a Gather)
                         and its host op BertMaskLen (the mask's valid length) — demo/bert_squad's
                         scripts write it into build_kv260_i8/ (test_bert8.py)
  rowops_spec.py         the row-ops unit's integer specification (rne / sat16, rsqrt and sigmoid
                         tables, layer_norm / rms_norm / silu_mul / rope, fold, the register constants,
                         the parameter block and the 64 KiB table image)
  rowops_nodes.py        its kernel nodes (LayerNormRoNode; ResAdd / RMSNorm / SiluMul and the prefill
                         AttnPrep — RoPE, the q image, the KV caches — for Llama; ResAddBias /
                         LayerNorm32 / VitAttnPrep for the vision and TTS encoders, TtsRowPrep for
                         the TTS encoder; RPU_PLAN A1: Transpose, TtsSum / TtsInterleave / TtsRelBand,
                         Dequant (into a float32 DMA tensor, dma: f32), SelectRow, PixelShuffle, the
                         vision EmbedAdd; FOLD,
                         op 9: TtsPrep as FoldRoNode where the platform says kernels.rowops.fold; RPU_PLAN
                         §14: GATE, op 10: TtsGate as GateRoNode (kernels.rowops.gate), the SCALE flag:
                         the split ÷ 3 stage averages as TtsSumRoNodes (kernels.rowops.scale)) + the
                         factories graph.py merges over the host ops when the platform has the unit
  graph.py               OnnxGraph: ONNX parsing, shape inference, tensor registry
  schedule.py            Dag: data-flow DAG over scheduled nodes (+ state RAW / WAR / WAW
                         edges); topological order, predecessors/successors,
                         independent-pair queries
  report.py              ReportGenerator → report.md
  timeline_html.py       timeline.html: the predicted execution (codegen/timing.simulate's spans;
                         with a board profile, measured per-layer times vs Timeline.windows)
                         as a self-contained Nsight-style page (canvas, LOD merging, search, deps)
  bitstream/             upload_bitstream.py implementation (convert, hwh, xclbin,
                         board, loader, platforms/kv260.py)
  remote/                SSH session, config defaults, preflight checks, the board lock
                         (lock.py, `python -m src.remote.locked`; shared by run_remote_tests.py /
                         run_remote_perf.py / upload_bitstream.py / perf_calibrate.py)
                         cma.py: the board's CMA clean-up (`python -m src.remote.cma --config CFG
                         [--check] [--min-mb N]`: drop the page cache, compact memory, report CmaFree
                         and the processes holding FPGA buffers; deploy / llm_board / rpu_board call it);
                         cma_boot.py: the CMA area's size, the kernel's cma= (`python -m src.remote.cma_boot
                         --config CFG [--set 1400M] [--reboot]`: the boot script via flash-kernel, backups in
                         /root/cma_backup, the reboot checked)
  codegen/
    __init__.py          CodeGenerator (assembles all mixins)
    _core.py             _compute_event_stream() → list of comment/start/wait/drain/cpu events
                         _compute_live_intervals() → event-stream-based intervals
                         _compute_tensor_layouts() → TensorLayout; pool slot colouring
    _header.py           generate_header()  → include/inference.h
    _source.py           generate_source()  → src/inference.c
    _buf_impl.py         generate_buf_impl() → src/inference_buf.c; generate_setup_script()
    _simulate.py         Fixed-point forward simulation; generate_expected_dat()
    _test.py             generate_test()    → test/test_inference.c
    _cmake.py            generate_cmake()   → CMakeLists.txt
    _banners.py          File-header banner helpers
    multi.py             MultiEntryGenerator (--entry): several graphs, one weight pool
    runtime_files.py     RUNTIME_FILES: the runtime/ files both project writers copy
    timing.py            simulate(): timed replay of the event stream (lane / CPU busy
                         times, CPU waits) for --plan and perf_calibrate.py simulate
test/
  gen_*_models.py        Test ONNX model generators; gen_all_models.py runs them all
  helpers.py             _model(), _models_exist() shared by test modules
  host_emu.py            Builds a generated project on the host against software
                         VectorOP / Matmul / Conv / RowOps kernels and runs test_inference
  models/                Generated ONNX models (single_add.onnx, etc.)
  c/                     C harness for test_profiler_overlap.py
  test_*.py              114 pytest modules, 2092 tests, all pass (test_bert_base.py
                         downloads bertsquad-12, 435 MB, on its first run) — includes
                         test_dag.py (DAG correctness), test_parallel_waits.py (split
                         start/wait emission), test_nop_corner_cases.py (NOP-layer
                         corner cases), test_profiler_overlap.py (overlapping brackets),
                         test_cache_coherency.py (sync audit), test_host_ops.py,
                         test_llm_ops.py, test_llama.py, test_vit.py, test_matmul_on_conv.py,
                         test_planning.py (--plan options, state edges, reordered code),
                         test_perf_calls.py (kernel_calls() == emitted C), test_timing.py,
                         test_generator_memory.py (lean simulation, weightless shape
                         inference, lazy entry models / checkpoints, shared arrays),
                         test_weight_store.py (the weight store; projects byte-identical
                         with it, the blockwise conversions == the whole-tensor ones),
                         test_conv_exp.py (Conv with power-of-two exponents),
                         test_tts_ops.py (the TTS C helpers), test_piper.py (the Piper
                         chunk and encode entries == the specification, stitching,
                         buckets, host_emu; the C duration predictor == its spec),
                         test_stereo_nodes.py / test_stereo.py (the stereo ops, the
                         LightStereo frontend on host_emu),
                         test_vjepa2.py (the V-JEPA 2 clip entry == the specification
                         demo/video_classification/scripts/vjepa2_q.py, host_emu; the library
                         demo/video_classification/src/vjepa2_api.c on host_emu),
                         test_moonshine.py (the Moonshine entries == the specification
                         demo/asr/scripts/moonshine_q.py, host_emu; the library
                         demo/asr/src/asr_api.c on host_emu == transcribe_long),
                         test_rowops_spec.py / test_rowops_unit.py (the row-ops unit's
                         specification; its nodes, the Llama / ViT / Piper graphs on it, host_emu),
                         test_bert_base.py (BERT-base on the real model),
                         test_fetch_assets.py (the BERT demo's downloader, local server)
```

## Key Abstractions

### DataType (`src/dtype.py`)

Encapsulates everything type-specific. The rest of the codebase is type-agnostic.

```python
from src.dtype import AP_FIXED_16_8, FLOAT32, ApFixed

g  = OnnxGraph("model.onnx", dtype=AP_FIXED_16_8)   # default
cg = CodeGenerator(g, "model.onnx", dtype=AP_FIXED_16_8)
```

| Type | `name` | `bytes_per_elem` | `align_elems` | Range |
|------|--------|-----------------|----------------|-------|
| `AP_FIXED_16_8` | `ap_fixed<16,8>` | 2 | 8 | [-128, 127.996] |
| `FLOAT32` | `float32` | 4 | 4 | IEEE 754 |

Key methods:
- `quantize(x)` — round-to-nearest onto the representable grid (weights, inputs)
- `truncate(x)` / `truncate_div(x)` — floor (AP_TRN) / toward zero (Div): kernel outputs in simulation
- `encode_weight(data)` → list of C literal strings (`"0x0100"`)
- `float_to_storage(x)` → numpy array with `np_storage` dtype
- `dat_bytes(data)` → little-endian bytes for external `.dat` files
- `storage_words(data)` / `is_words(data)` / `image_values(data)` — a kernel image as its
  storage words (how a weight store holds a large `packed_data`), and its values from either form
- `c_display(ptr, idx)` → C expression for `printf("%.4f")` display
- `c_fill_rhs(pos_expr)` → RHS of test ramp-fill assignment

Adding a new type: subclass `DataType`, implement all abstract methods, pass
the instance to `OnnxGraph` and `CodeGenerator`.

### Node Classes (`src/nodes.py`, `src/host_nodes.py`, `src/llm_nodes.py`, `src/vit_nodes.py`)

**ScheduledNode** — VectorOPKernel element-wise ops:

| ONNX op | Opcode | Arity | Notes |
|---------|--------|-------|-------|
| `Add` | `OP_ADD` (0) | binary | |
| `Sub` | `OP_SUB` (1) | binary | |
| `Mul` | `OP_MUL` (2) | binary | |
| `Div` | `OP_DIV` (3) | binary | |
| `Relu` | `OP_RELU` (4) | unary | b=NULL |
| `Clip(min=0,max=6)` | `OP_RELU6` (5) | unary | exact bounds required |
| `LeakyRelu` / SiLU / `Gelu` | `OP_LEAKY_RELU` (6) / `OP_SILU` (7) / `OP_GELU`, `OP_GELU_TANH` (8, 9) | unary | activation unit only (`src/vectorop_act.py`) |

With `OnnxGraph(fuse_act=True)` (CLI default) a following `Relu` /
`Clip(0,6)` (with the activation unit also a `LeakyRelu` / SiLU / `Gelu`) is
folded into the producing ScheduledNode (`act`, emitted as `run_op_act()`).

**MatmulNode** — MatmulKernel: `MatMul`. Tiled 2-D matrix multiply; supports
batched matmul and row-strided decomposition for alignment-gapped buffers.
A constant B read only by tiled MatMuls is packed tile-major (`b_packed = 1`).
MatMuls take the kernel's GEMV / image path (`gemv_kw`, `src/matmul_gemv.py`)
where it is estimated faster — on the HLS kernel of older bitstreams only
single-row ones: B through both read ports, row-major or — with
`OnnxGraph(matmul_gemv_kw={name: kw})` — in ConvKernel's kw image, which is
how a Llama project's entries share one copy of each weight
(`src/llm_entries.py`; on the RTL kernel a pinned weight is always read in
its image, `matmul_lowering.shared_weight_layouts`).  `run_matmul()` writes `gemv_kw` and `a_to_b` on
every call; `kernels.matmul.gemv_max_m = 0` turns the path (and those
register writes) off.

**ConvNode** — ConvKernel: `Conv`. NCHW 2-D convolution with optional bias,
configurable kernel/stride/pad (incl. `auto_pad`)/dilation. `group=1` or
depthwise (`group=in_ch`); other grouped convolutions are rejected.  A
batch-1 depthwise Conv runs as several 16- / 32- / 64-channel calls
(`dw_slice`, `run_conv_dw_at()`) where `cost_model.dw_slice` says that is
faster: fewer channels per call give taller output-row chunks
(`../doc/scheduler/INFERENCE_SCHEDULER.md` §Depthwise channel slices).

**MatmulConvNode** — ConvKernel: a `MatMul` lowered by
`src/matmul_lowering.py` (`OnnxGraph(matmul_on_conv="auto")`, the default)
with swapped operand roles: `C[N][M] = A[N][K]·B[K][M]` is a conv with
`out_ch = N`, `in_ch = K/kw`, a `1×kw` kernel with stride `(1, kw)`, output
`out_h × out_w = M`, A (row-major = the packed weight layout when
`K % (16·kw) == 0`) as the weight and B as `x` (as is for `kw = 1`; a
constant B read only by this MatMul is re-imaged by
`nodes.conv_lowered_b_image` for `kw > 1`).  Engine and `(kw, out_w)` are
chosen with `src/cost_model.py`: the geometry ranked by the ConvKernel model of
`kernels.conv.impl` (`conv_cycles`: the RTL kernel's pipeline recurrence
`rtl_conv_walk`, or the HLS kernel's conv-cycle-model port), priced on the
board (`conv_board_cycles`) against the MatmulKernel model of
`kernels.matmul.impl` (the RTL kernel's structural model, or the HLS kernel's
board-calibrated block model).  Batched MatMuls with per-item weights (attention)
emit one `run_conv_at()` per item.  When every one-call plan is
accumulator-limited (fewer than 16 output rows per chunk), the rows are
split over several `run_conv_at()` calls, with B shared.  Without `--plan`
only SmolVLM's 1024-token vision linears qualify.  The simulator treats it exactly like a
`MatmulNode` — the two kernels are bit-identical.  See
`../doc/scheduler/INFERENCE_SCHEDULER.md` §"MatMul on ConvKernel".

**PoolNode** — PoolingKernel: `MaxPool`, `AveragePool`, `LpPool` (p=1 or 2),
`GlobalMaxPool`, `GlobalAveragePool`, `GlobalLpPool`. Full 2-D NCHW geometry
including dilation and `count_include_pad`; `ceil_mode=1` is rejected.

`PoolNode.from_onnx_node` validates the model against the kernel's
compile-time bounds (`pool_h ≤ POOL_MAX_KH`, `pool_w ≤ POOL_MAX_KW`,
`(pool_h - 1) * dil_h + 1 ≤ POOL_MAX_LINE_BUF_ROWS`,
`(pool_w - 1) * dil_w + 1 ≤ POOL_MAX_LINE_BUF_COLS`) and raises `SchedulerError`
naming the violated bound + the JSON field to bump.  The bounds come
from the **same platform JSON the C++ build reads**
(`platforms/<AXI_PLATFORM>.json`, `kernels.pool` object — see
[`../doc/build-and-test/PLATFORM_CONFIGURATION.md`](../doc/build-and-test/PLATFORM_CONFIGURATION.md)
for the full field reference across all five kernels, and
[`../doc/kernels/POOL_OPTIMISATION.md`](../doc/kernels/POOL_OPTIMISATION.md) §4 for the
pool-specific knobs); the RTL PoolingKernel's constants
(`kernels/pool_rtl/rtl/pl_pkg.sv`) must match it, which CMake checks at configure time.
`src/_pool_hw_config.py::resolve(platform_name)` is the resolver:

- `platform_name=None` (default) reads `AXI_PLATFORM` env var (defaults
  to `kv260`).  Mirrors the CMake cache var of the same name so CLI
  invocations targeting a non-default board can stay in sync with
  `cmake -DAXI_PLATFORM=<name>`.
- Raises `PoolHwConfigError` on missing file, missing `kernels.pool`
  object, missing required field, or wrong field type — no silent
  fallback to defaults.

`tile_c` and `ow_parallel` are not validated: any C runs (channel
tiling) and any out_w runs (residual-lane padding) inside the kernel,
so models cannot violate them.  `MatmulNode` checks `K ≤ MATMUL_MAX_K`
(`kernels.matmul.max_k`) the same way; ConvNode checks the
`kernels.conv` bounds.

**ReshapeNode** — zero-cost buffer alias: `Reshape`, `Squeeze`, `Unsqueeze`,
`Flatten`, `Dropout`, `Identity` (`RESHAPE_OP_TYPES`) and a `Cast` within one
storage kind. `emit_call()` returns `""`. Output pointer is assigned
`= source` in `inference_init()`; NULLed without free in `inference_deinit()`.
Requires equal `numel` between source and output.

**SpaceToDepthNode** — host-CPU reorder: ONNX `SpaceToDepth`, and the
stride-2 stem rewrite (`OnnxGraph(s2d_stem=True)`, CLI default).

**HostNode** (`src/host_nodes.py`) — `Softmax`, `LayerNormalization`, `Gelu`,
`Transpose`, `Slice` (every `Split` output), `Resize`, `Concat`, `Gather`, `OneHot`, `Cast`:
C helpers run inside `inference_run()`, numpy `reference()` for the
simulator; a contiguous 64-byte-aligned `Slice` piece becomes a zero-cost
sub-buffer view instead (`OnnxGraph._choose_slice_views`).  Where the platform
has the units, `Softmax` runs on VectorOPKernel's softmax unit (`src/smx_nodes.py`)
and `LayerNormalization` on the row-ops unit (`src/rowops_nodes.py`).
**LlmNode** / **LlmAttnConvNode** (`src/llm_nodes.py`) — the `axi.llm`
domain ops of the Llama frontend; **VitNode** (`src/vit_nodes.py`, an
`LlmNode`) — those of the vision encoder.

Every kernel node lists the calls it issues with `kernel_calls(layouts)`
(`src/perf_calls.py` `KernelCall`: the register values), which the
performance models, `perf_calibrate.py` and `--plan` key on.

`Gemm` is decomposed to `MatMul` + optional `Add` by `OnnxGraph._preprocess_model()`
at load time, before any node class sees it (`alpha=1, beta=1, transA=0`;
`transB=1` only with a constant 2-D B, transposed into a `<B>_T` initializer).
`Constant` nodes are folded into initializers and `Split` is lowered to one
`Slice` per output before dispatch.

**Broadcasting**: One input per binary op may broadcast. Rules:
- Right-align input shape to output shape
- All broadcast dimensions (size 1) must form a **contiguous leading block**
  (size-1 output dims are neutral)
- Valid: `[1, 1, 64]` broadcasts to `[4, 32, 64]` (dims 0,1 broadcast)
- Invalid: `[4, 1, 64]` to `[4, 32, 64]` (broadcast dim between matching dims)

When broadcasting, `emit_call()` emits one `run_op()` call; the kernel runs
the outer loop itself (`outer`, `a_inc`, `b_inc` registers; an input that
repeats has increment 0):
```c
run_op(X, bias, Y, INFERENCE_Y_CHUNK, VECTOROP_ADD,
       128u, INFERENCE_Y_CHUNK_STRIDE, 0u);
```

### CodeGenerator (`src/codegen/`)

Multi-mixin class. `_CoreMixin.__init__` computes padded allocation sizes for all
tensors accounting for broadcast alignment gaps. All other mixins read `self._alloc_sizes`.

Allocation rules (`_compute_tensor_layouts` → `TensorLayout`):
- Phase 1: all tensors seeded as `TensorLayout.flat(numel)`
- Phase 2: broadcast VectorOP nodes set advancing/repeating layouts with alignment-padded strides
- Phase 3: layout propagates forward through non-broadcast, non-MatmulNode chains
- MatmulNode reads row strides directly from `TensorLayout.gap` at emit time

### Memory layout — event-stream liveness

Pool-slot colouring uses interval-graph greedy first-fit. The
**intervals are derived from the event stream**, not from node-index
order, so two tensors share a slot only when one is fully drained
before the other's producer starts under the parallel-wait emission.

For each intermediate tensor `T` that is not an alias (Reshape alias or
Slice view):

- `start_event` = event index of `T`'s producer Start (or `cpu` event)
- `end_event`   = max event index of any `kernel_wait` that drains a
  consumer on its lane (a host consumer's own `cpu` event)
- Consumers reached via a ReshapeNode chain (`RESHAPE_OP_TYPES`) or a
  Slice view extend `T`'s interval through the alias: a
  `Pool → Squeeze → MatMul` chain keeps Pool's output buffer live until the
  Matmul lane drains.

This is what makes parallel branches correct: in `parallel_two_chains`,
`ca1` (consumed by Pool) and `cb0` (written by Conv-B in parallel) have
overlapping event intervals, so the colouring places them in different
slots even though their node indices look disjoint. Coloring is still
valid for the strictly-sequential case — every node-index interval is
also an event-index interval.  Weights, then DMA states, precede the slot
region; host-memory intermediates get their own arena coloured the same way
(`_compute_host_layout`).  A slot of 64 KiB or more starts on a 4 KiB page of
the pool (`bank_phase.page_start`): a kernel's bursts never straddle a page
(MatmulKernel's GEMV linears ran 3–6 % slower on 64-byte-aligned weights,
`../doc/plans/RPU_PLAN.md` §13.12).

The Dag invariant *"if two tensors share a pool offset, their event
intervals must be strictly disjoint"* is enforced by
`test/test_nop_corner_cases.py::TestNopFixturesNoSlotAliasing` across
every NOP fixture.

### Schedule (DAG) — `src/schedule.py`

See [`doc/SCHEDULER_DAG.md`](doc/SCHEDULER_DAG.md) for the full
algorithm reference (DAG construction, event-stream walk,
event-timeline liveness, slot coloring, worked examples on
`parallel_two_chains`, `squeeze_then_matmul`,
`asymmetric_nested_branches`, and the invariants tested in CI).

`Dag.from_graph(OnnxGraph)` builds a producer/consumer DAG over the
scheduled node list:

- Edge `u → v` iff some intermediate tensor produced by `u` is consumed
  by `v`. Graph inputs, constant initializers and persistent states no
  node of the graph produces are **external** — they impose no producer
  edges (they're already available before `inference_run()` enters its body).
- Persistent states add ordering edges in list order
  (`from_graph(state_edges=True)`, the default): a read after a write (RAW),
  a write after reads (WAR) and a write after a write (WAW), from the
  nodes' state inputs and `state_updates()` / `state_writes()` — so any
  order that respects the DAG (the `--plan` order search) keeps every state
  access where the list put it.
- ReshapeNodes appear as ordinary DAG nodes (`kernel_name == ""`), so
  consumers of an alias are correctly ordered after the producer of the
  underlying source. The event-stream walker traverses through them
  when it needs the *real* producing kernel for wait emission.

Public API: `predecessors(idx)`, `successors(idx)`, `roots()`,
`leaves()`, `topological_order()` (deterministic Kahn), `ancestors()`,
`independent_pairs()`. The DAG is the foundation for the parallel-wait
scheduler — it answers "which nodes have all their data ready" and
"which nodes are concurrency-independent".

### Parallel kernel execution (`kernel_wait`)

Each kernel-bearing node lives on exactly one hardware lane (`Conv`,
`Pool`, `Matmul`, `VectorOP`, `RowOps`); only one of each IP exists on the FPGA.
The codegen overlaps work across **different** lanes.  Host nodes have no
lane: they wait for their producers, run inline and are never waited on.

**Helpers** are non-blocking: `run_op()` / `run_op_act()` / `run_matmul()` /
`run_conv()` / `run_pool()` / `run_rowops()` program the AXI-Lite registers, call
`XKernel_Start()`, and return immediately. (`run_matmul_at()` — used only
inside the 4D×3D outer loop where iterations would race on the same Matmul
registers — remains synchronous; the per-item `run_conv_at()` loop of a
batched MatMul on ConvKernel waits on `KERNEL_CONV` before each call after
the first and leaves the last in flight.)

**Sync** funnels through a single weak-symbol primitive emitted into the
generated source:

```c
typedef enum {
    KERNEL_VECTOROP, KERNEL_MATMUL, KERNEL_CONV, KERNEL_POOL,
    KERNEL_ROWOPS,                 // only with the row-ops unit
    KERNEL_COUNT
} kernel_id_t;

__attribute__((weak))
void kernel_wait(kernel_id_t k);
```

Who waits, in this order: the Cortex-R5 while it drives the kernels (the
wait is recorded, `runtime/inference_rpu.h`); on Linux, the kernel's
interrupt when the lane's Start armed it (`runtime/inference_irq.h`: the
generated `X<Kernel>_Start` macro calls `inference_irq_start()`, which clears
the ISR and raises GIE; `INFERENCE_KERNEL_EXPECT(k, µs)` before each node's
Start gives its calls' predicted length — `_source.py _kernel_expect_us`: the
bitstream's performance model, else the analytic cost model, the node's
shortest call — and the wait sleeps on a timer, the line armed, until
`INFERENCE_IRQ_EARLY_US` = 100 µs before the predicted end; then it spins
`INFERENCE_IRQ_SPIN_US` = 300 µs, then sleeps in `poll()` on the kernel's UIO
device; `INFERENCE_WAIT=poll` turns it off); otherwise `IsDone()` in a tight loop (bare metal, the host emulation).
`inference_init()` opens each kernel's UIO interrupt after its driver.  The
function stays weak, so a deployment can still replace it at link time.

**Row-ops descriptor chains** (`kernels.rowops.chains`, `AXI_ROWOPS_CHAINS`,
`../doc/plans/RPU_PLAN.md` §13.3): a row-ops node of two or more jobs
(`RowOpsNode.chain_jobs`) is emitted between `ro_chain_begin(&s_ro_ch_<i>)`
and `ro_chain_end()`; meanwhile `run_rowops()` writes descriptors into the
node's region at the end of the pool (`CodeGenerator._ro_chains`) and
`kernel_wait(KERNEL_ROWOPS)` returns at once (a replaced `kernel_wait` must
keep that check); the jobs start as chains of ≤ 16.  The performance model
prices a chained node as its jobs plus `PerfModel.chain_adjust_us` (the
`rowops_chain` term `perf_calibrate.py` fits from its `Q` cases).

**Event stream** — `CodeGenerator._compute_event_stream()` is the single
source of truth for the schedule. It walks `graph.nodes` once (or a
candidate `order` against a given `dag`, for the `--plan` order search),
tracks `pending[lane] → node_idx`, and emits a deterministic sequence:

```
('comment', node_idx)              ─ node header
('start',   node_idx)              ─ non-blocking Start
('start_sync', node_idx)           ─ Start whose helper drains internally
('wait',    kid, drained_idx)      ─ kernel_wait(KERNEL_*) call
('drain',   kid, drained_idx)      ─ final wait before output cache sync
('reshape', node_idx)              ─ ReshapeNode / Slice view (no kernel work)
('cpu',     node_idx)              ─ SpaceToDepthNode / HostNode (host code, inline)
```

Both the body emitter (`_inference_function`) and the live-interval
analyser (`_compute_live_intervals`) consume this stream verbatim, so
the buffer-slot colouring and the emitted waits cannot disagree about
which lanes are in flight at any point; `codegen/timing.py` replays the
same stream with modelled durations.

A wait fires only when (a) some predecessor is still in flight on its
lane, or (b) the target lane has a different op pending. Predecessor
analysis walks **through** ReshapeNode chains to reach the real
producing kernel.

### Cache Coherency Model

The kernel's AXI master reads/writes DDR using **physical addresses** programmed
into AXI-Lite registers. CPU cache must be explicitly managed (on Linux the
XRT buffer objects are mapped cacheable by default):

- `inference_buf_sync_to_device(buf)` — clean CPU cache → DDR (before a kernel reads **or writes**)
- `inference_buf_sync_from_device(buf)` — invalidate CPU cache (after a kernel wrote)

**Contract** (full table: `../doc/scheduler/INFERENCE_SCHEDULER.md` §Cache coherency):
- `inference_init()`: syncs the weight pool **once** after `memcpy` from ROM
- `inference_run()`: cleans all graph **inputs and outputs** at the top, invalidates all graph **outputs** at the bottom; `kernel_wait` calls drain in-flight kernels before the output sync
- Host ops: invalidate a kernel-written input after its lane drained, flush their output before a kernel reads it; KV-cache DMA states are flushed with `llm_cache_flush`
- `run_*()` helpers: pure AXI-Lite register writes + Start (no sync, no poll)
- Internal kernel-to-kernel buffers (intermediates): **no sync ever needed**

`test/test_cache_coherency.py` audits every test model's `inference_run()`
against these rules; `test/host_emu.py` (`incoherent=True`) checks them
dynamically.

### Large Tensor Handling

Tensors exceeding the threshold are written to external binary `.dat` files and
loaded at runtime via `fread()`:

| Threshold | Constant | Files |
|-----------|----------|-------|
| `LARGE_WEIGHT_THRESHOLD = 4096` | in `tensor.py` | `weights/<c_name>.dat` |
| `LARGE_EXPECTED_THRESHOLD = 4096` | in `codegen/_simulate.py` | `expected/<c_name>.dat` |
| `TABLE_FILE_BYTES = 64 KiB` | in `llm_nodes.py` | `weights/<name>.dat` (host tables) |

Both `.dat` files contain little-endian elements in the DMA-buffer layout
(packed images for Conv weights / MatMul B; alignment gaps are zero-filled
for broadcast tensors).

## Generated C API

```c
// inference.h
typedef uint16_t Data_t;              // ap_fixed<16,8> raw bits
#define INFERENCE_BYTES_PER_ELEM  2u
#define INFERENCE_ALIGN_BYTES     16u
#define INFERENCE_ALIGN_ELEMS     (INFERENCE_ALIGN_BYTES / INFERENCE_BYTES_PER_ELEM)
#define INFERENCE_<TENSOR>_SIZE   N   // alloc elements, one per graph input / output
#define INFERENCE_BUF_POOL_SIZE_BYTES N  // advisory upper bound (no slot reuse)

// For broadcast nodes only:
#define INFERENCE_<TENSOR>_CHUNK        chunk_size
#define INFERENCE_<TENSOR>_CHUNK_STRIDE INFERENCE_ALIGN_UP(INFERENCE_<TENSOR>_CHUNK)

// One instance name per active kernel, registry order (VectorOP, Matmul, Conv, Pool, RowOps);
// defaults INFERENCE_<KERNEL>_INSTANCE ("VectorOPKernel_0", ...)
int  inference_init(const char *vectoropkernel_instance /*, ... */);
// bare metal: int inference_init(UINTPTR vectoropkernel_base /*, ... */);
// kernel_id_t, INFERENCE_RPU_{N_IN,N_OUT,IO_SIZES,RUN};
// INFERENCE_RPU_{CALLS,BATCHES,PREDICTED_US,OVERHEAD_US,RECOMMENDED}[_<ENTRY>] (src/rpu_policy.py)
// inference_rpu.h (Linux): inference_init() attaches when the R5 firmware runs; each run then
// follows INFERENCE_RPU_RECOMMENDED (env INFERENCE_RPU=0 / 1 overrides)
int  inference_rpu_set_mode(int mode);            // INFERENCE_RPU_MODE_A53 / _AUTO / _R5
int  inference_rpu_attach(unsigned ring_bytes);   // attach + the R5 drives every run
void inference_rpu_detach(void);
void inference_run(inference_buf_t *in, inference_buf_t *out);
// signature lists all graph inputs then all graph outputs; host-memory tensors
// (axi.numeric) are plain pointers; --entry projects: inference_run_<name>()
void inference_deinit(void);
unsigned           inference_num_layers(void);
const char *const *inference_layer_names_ptr(void);

// inference_buf.c (platform-specific)
inference_buf_t *inference_buf_alloc(unsigned n_elem);
void             inference_buf_free(inference_buf_t *buf);     // == release (refcounted)
void             inference_buf_init_view(inference_buf_t *view, inference_buf_t *base,
                                         unsigned offset_elems, unsigned count_elems);
Data_t          *inference_buf_ptr(inference_buf_t *buf);         // virtual address (CPU)
uint64_t         inference_buf_phys(const inference_buf_t *buf);  // physical address (AXI)
unsigned         inference_buf_count(const inference_buf_t *buf);
int              inference_buf_is_cached(const inference_buf_t *buf);  // static inline
void             inference_buf_sync_to_device(inference_buf_t *buf);
void             inference_buf_sync_from_device(inference_buf_t *buf);
```

Bare metal (`BARE_METAL`) takes the kernels' AXI-Lite base addresses in `inference_init()`
(`CfgInitialize`, no `_sinit.c`) and carves the DMA buffers from the region
`inference_buf_pool_set(base, bytes)` was given.  On Linux the Cortex-R5 firmware, when it
runs, can drive the kernels (`../doc/plans/RPU_PLAN.md` §9): `inference_init()` attaches, and
each `inference_run*()` follows its entry's `INFERENCE_RPU_RECOMMENDED` — small models (the R5's
per-call overhead above 5 % of the predicted time) stay on the A53, large ones go to the R5;
`INFERENCE_RPU=0` / `1` in the environment overrides.  On the R5 the generated code's Starts and
waits are recorded (the drivers write a shadow page) and flushed to the firmware before every
host op and before the output sync; `rpu/rpu_host.c` is the gate (`make rpu_host`).

Build knobs: `-DINFERENCE_TARGET=BARE_METAL|LINUX|LINUX_PCIE` (`LINUX_PCIE`: env `INFERENCE_PCIE_DEV`,
`INFERENCE_PCIE_MEM` (default: C0 from 4 GiB, 8 GiB; on design layout 3 the interleaved window `0x4400000000`), `INFERENCE_SEQ=0` for host issue, `INFERENCE_SEQ_STATS=1`; the wait on the
sequencer: `INFERENCE_SEQ_EARLY_US` (1000, `off`), `INFERENCE_SEQ_SPIN_US` (100), `INFERENCE_SEQ_WAIT=poll`;
the programs kept in card memory on a sequencer of ISA 2: `INFERENCE_SEQ_CACHE_KB` (16384, 0 = off),
`../doc/plans/CONV8_WIDE_PLAN.md` §9),
`-DINFERENCE_BUF_CACHEABLE=ON|OFF`
(env `INFERENCE_BUF_CACHEABLE`), `-DINFERENCE_HOST_THREADS=N` (env
`INFERENCE_HOST_THREADS`, host ops only), `-DINFERENCE_PROFILING=ON`,
`-DINFERENCE_WEIGHTS_DIR=...`, `-DINFERENCE_<KERNEL>_INSTANCE=...`.

## Testing

Tests live in `test/`. Run with `pytest`:

```bash
.venv/bin/python -m pytest test/ -v                        # all tests
.venv/bin/python -m pytest test/test_source.py -v          # generated inference.c
.venv/bin/python -m pytest test/test_broadcast.py -v       # broadcast logic
.venv/bin/python -m pytest test/ -k "test_relu" -v         # filter by name
.venv/bin/python -m pytest test/test_bert_base.py -v       # BERT-base on the real model (downloads it once;
                                                           # BERT_SQUAD_MODEL / BERT_SQUAD_ASSETS override the paths)
```

Most test classes are decorated `@unittest.skipUnless(_models_exist(), ...)` —
run all `gen_*.py` scripts first if tests are skipped (see Quick Start).

**Hardware-bound fixtures.** The `gen_conv_models.py`, `gen_matmul_models.py`
and `gen_pool_models.py` "must raise" / "at_limit" generators read their
geometry constants from the platform JSON via the same `_<kernel>_hw_config`
resolvers the scheduler uses (`MATMUL_MAX_K`, `POOL_MAX_KH/KW/LINE_BUF_*`,
`CONV_MAX_IN_CH/OUT_CH/KH/KW/LINE_BUF_*/ACC_PERSIST_ENTRIES`). The matching
`test_*.py` assertions read the same constants. Don't hard-code a bound
literal in a fixture or its assertion — a JSON bump (e.g. `max_k: 2048 →
4096`) would otherwise silently turn a "must raise" model into a legal
one, masking validator regressions. Re-run the generator after any
`platforms/<name>.json` change.

## On-Device Testing and Benchmarking

Four scripts drive KV260 hardware over SSH:

| Script | Purpose | Config |
|--------|---------|--------|
| `upload_bitstream.py` | Load the bitstream, xclbin and device-tree overlay | `bitstream_config_kv260.json.example` |
| `run_remote_tests.py` | **Correctness** — generates a C project per model, builds on board, compares every output element against Python GT | `remote_config.json.example` (159 models) |
| `run_remote_perf.py` | **Performance** — builds one benchmark project for all five kernels, runs parametric cases and reports latency (ms) and throughput (GB/s / GOps/s); `--json OUT` also writes the results as JSON | `perf_config.json.example` (72 cases) |
| `perf_calibrate.py run` | **Calibration** for `--plan` — times batches of kernel calls with `bench_src/calib_runner.c` (two passes), then `fit` writes `perf_models/<platform>/<bitstream-id>.json` (`../doc/plans/TACTICS_PLAN.md` §4.3) | `--config` in the `run_remote_perf.py` format |

All share the same SSH/driver config schema. See `doc/REMOTE_TESTING.md` for
the full reference including the `benchmarks` config section and per-kernel
case field definitions.  `run_remote_tests.py` keys `remote.uio_devices` by
the `KERNEL_REGISTRY` names (`PoolKernel`); `run_remote_perf.py` uses
`PoolingKernel`.

`run_remote_perf.py` validates each `VectorOPKernel` case's `op` against the
kernel-supported set (`OP_ADD..OP_SOFTMAX_T`, 0..11) when it loads the cases and
exits with `config error: VectorOPKernel case '<label>': unsupported op=…`
before it connects to the board (`_load_cases()` runs right after the config
is loaded), so a bad case costs no remote build.  A `PoolingKernel` case's
window is checked the same way against the platform JSON's `kernels.pool`
bounds (`pool_h` / `pool_w` ≤ `max_kh` / `max_kw`, the dilated window within
the line buffer): the kernels of bitstream `1d28630fbfa4` and older hang on a
larger one and wedge the HPC port (`../doc/kernels/POOL_OPTIMISATION.md` §2.14.1).

## Driver Sources

Each hardware kernel has its own driver, generated by `make driver_conv_rtl` /
`driver_matmul_rtl` / `driver_vectorop_rtl` / `driver_pool_rtl` / `driver_rowops_rtl` (the RTL
kernels', with the HLS drivers' API: `build/kernels/conv_rtl/driver/ConvKernel_v1_0/src`,
`build/kernels/matmul_rtl/driver/MatmulKernel_v1_0/src`,
`build/kernels/vectorop_rtl/driver/VectorOPKernel_v1_0/src`,
`build/kernels/pool_rtl/driver/PoolingKernel_v1_0/src`,
`build/kernels/rowops_rtl/driver/RowOpsKernel_v1_0/src`).
When `--driver-dir` is omitted, `driver/` is left empty except for a stub
`README.md` listing the files the model's kernels need.

| Kernel | Driver prefix | Required files |
|--------|--------------|----------------|
| VectorOPKernel | `xvectoropkernel` | `xvectoropkernel.h`, `xvectoropkernel_hw.h`, `xvectoropkernel.c`, `xvectoropkernel_sinit.c`, `xvectoropkernel_linux.c` |
| MatmulKernel | `xmatmulkernel` | `xmatmulkernel.h`, `xmatmulkernel_hw.h`, `xmatmulkernel.c`, … |
| ConvKernel | `xconvkernel` | `xconvkernel.h`, `xconvkernel_hw.h`, `xconvkernel.c`, … |
| PoolKernel | `xpoolingkernel` | `xpoolingkernel.h`, `xpoolingkernel_hw.h`, `xpoolingkernel.c`, … |
| RowOpsKernel | `xrowopskernel` | `xrowopskernel.h`, `xrowopskernel_hw.h`, `xrowopskernel.c`, … |
